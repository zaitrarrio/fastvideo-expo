//! C ABI for on-device FastWan generation; see `include/fastwan_engine.h`
//! for the contract the Swift side builds against and `README.md` for the
//! route choice (native wgpu -> Metal on iOS) and build instructions.
//!
//! The generation loops mirror `fastwan-web`'s mobile `run()` (clip,
//! 3-step DMD) and `run_long()` (causal blocks over a K/V cache:
//! Self-Forcing sf4 and LongLive 1.0 ll4, whose merged-LoRA weights run
//! the identical rollout — see [`CausalKind`]), plus the Real-ESRGAN
//! upscaler, with the same mobile memory
//! settings — but synchronous: native wgpu has blocking readback, so
//! there is no async plumbing, and cancellation/progress/frame delivery
//! are plain callbacks between DMD steps, TAEHV chunks, and causal
//! blocks. The v1 symbols (`fw_engine_create` / `fw_engine_generate`)
//! remain as wrappers (auto attention = dense at matrix lengths,
//! no upscale, f16 kernels off).

use fastwan_core::{
    config::{TaeConfig, WanConfig},
    plan::{plan, Device},
    quant::WeightQuant,
    rng::Rng,
    weights::SafetensorsDir,
    Backend, DmdSchedule, Geometry,
};
use fastwan_model::{
    causal::{CausalConfig, CausalRollout},
    upscale::UpConfig,
    Attention, TaeHv, Upscaler, WanDit,
};
use fastwan_wgpu::{Wgpu, WgpuOptions};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::Path;

/// UMT5 embedding width (`WanConfig::fastwan_1_3b().text_dim`).
pub const TEXT_DIM: usize = 4096;
/// Rows the DiT attends to; shorter prompts are zero-padded to this.
pub const TEXT_LEN: usize = 512;

pub const FW_OK: c_int = 0;
pub const FW_ERR_CANCELLED: c_int = 1;
pub const FW_ERR_INVALID_ARGUMENT: c_int = 2;
pub const FW_ERR_ENGINE: c_int = 3;

/// Mobile settings from `fastwan-web` (`mobile: true`):
/// submit every 8 dispatches (GPU watchdog), FFN hidden state in chunks of
/// 1024 tokens, TAEHV one latent frame per chunk (clip path; the long
/// causal path decodes one 3-latent-frame block at a time, as the web
/// engine does). `half_kv` is a per-call long-mode option.
const MOBILE_SUBMIT_EVERY: usize = 8;
const MOBILE_FFN_CHUNK: usize = 1024;
const MOBILE_TAE_CHUNK: usize = 1;

const DEFAULT_WIDTH: u32 = 480;
const DEFAULT_HEIGHT: u32 = 272;
const DEFAULT_FRAMES: u32 = 33;
const DEFAULT_STEPS: u32 = 3;

/// Long (Self-Forcing causal) limits: 3 latent frames/block decode to
/// 9 pixel frames for the first block and 12 per block after, so valid
/// lengths are 9 + 12k. The web UI offers 165..969; the ABI accepts any
/// 9 + 12k up to 969.
pub const LONG_MIN_FRAMES: u32 = 9;
pub const LONG_MAX_FRAMES: u32 = 969;
pub const LONG_BLOCK_LATENT_FRAMES: usize = 3;
const DEFAULT_CACHE_FRAMES: u32 = 12;
/// VSA sparsity the web engine uses (`setAttention("vsa")`).
const VSA_SPARSITY: f64 = 0.8;

/// Which causal checkpoint a long rollout runs. Both are Wan2.1-T2V-1.3B
/// causal generators over the same `WanDit` + `CausalRollout` on
/// fastwan-wgpu; they differ in weights and in the preset source:
///
/// * Self-Forcing (sf4): `fastwan_model::CausalConfig::self_forcing()`.
/// * LongLive 1.0 (ll4): Wan2.1-T2V-1.3B + rank-256 LoRA, merged
///   offline into the single f4 safetensors the manifest publishes.
///   Its preset is taken from the pinned longlive-rs
///   (`longlive_model::CausalConfig::longlive()`, rev 6b2d342), which
///   is field-for-field the Self-Forcing rollout (3-frame blocks,
///   12-frame KV window, 3-frame sink, DMD timesteps 1000/750/500/250
///   warped onto shift 5, window memory, guidance 1) — LongLive 1.0 is
///   a weights difference, not a separate model type or runtime.
///   `longlive_causal_config` maps that preset onto the fastwan
///   `CausalConfig` and refuses anything it cannot honour exactly
///   (Infinity-RoPE relative memory, TriAttention, UniPC, CFG, shot
///   sinks: named exclusions, not silent approximations). Prompt-switch
///   recache exists only in longlive-model's rollout (it retains clean
///   latent history); fastwan's pinned `CausalRollout` exposes no
///   recache, so mid-stream prompt switching is excluded on device
///   rather than faked by restarting the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CausalKind {
    SelfForcing,
    LongLive,
}

impl CausalKind {
    fn label(self) -> &'static str {
        match self {
            CausalKind::SelfForcing => "long",
            CausalKind::LongLive => "longlive",
        }
    }
}

/// Diagnostics mode selector for `fw_engine_diagnostics`:
/// 0 = clip, 1 = long (Self-Forcing), 2 = longlive (LongLive 1.0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiagMode {
    Clip,
    Long,
    LongLive,
}

impl DiagMode {
    fn from_code(code: c_int) -> Result<Self, String> {
        match code {
            0 => Ok(DiagMode::Clip),
            1 => Ok(DiagMode::Long),
            2 => Ok(DiagMode::LongLive),
            other => Err(format!(
                "diagnostics mode {other} is not supported (0 = clip, 1 = long, 2 = longlive)"
            )),
        }
    }
    fn label(self) -> &'static str {
        match self {
            DiagMode::Clip => "clip",
            DiagMode::Long => "long",
            DiagMode::LongLive => "longlive",
        }
    }
}

/// Map the pinned longlive-rs LongLive 1.0 preset onto fastwan's
/// `CausalConfig`, then apply the iPhone matrix cache/sink/half-KV.
/// Fails loudly if the preset ever carries a feature this engine does
/// not implement, instead of silently running a different rollout.
fn longlive_causal_config(
    cache_frames: usize,
    sink_frames: usize,
    half_kv: bool,
) -> Result<CausalConfig, String> {
    let preset = longlive_model::causal::CausalConfig::longlive();
    use longlive_model::causal::{Memory as LlMemory, Sampler as LlSampler};
    if preset.memory != LlMemory::Window {
        return Err(format!(
            "LongLive preset memory {:?} is not implemented on device (window only;              Infinity-RoPE/MemRoPE are excluded)",
            preset.memory
        ));
    }
    if preset.sampler != LlSampler::Dmd {
        return Err(
            "LongLive preset sampler is not DMD (UniPC is LongLive 2.0/Plug, excluded)".into(),
        );
    }
    if preset.tri.is_some() {
        return Err("TriAttention KV compression is not implemented on device".into());
    }
    if preset.kv_quant || preset.independent_first_frame || preset.shot_sink
        || preset.shot_clean_recache || preset.guidance_scale != 1.0
    {
        return Err(
            "LongLive preset carries a 2.0 feature (kv_quant / independent first frame /              shot sink / CFG) that is not implemented on device"
                .into(),
        );
    }
    if preset.block_frames != LONG_BLOCK_LATENT_FRAMES {
        return Err(format!(
            "LongLive preset block_frames {} != {LONG_BLOCK_LATENT_FRAMES}",
            preset.block_frames
        ));
    }
    let mut cfg = CausalConfig::self_forcing();
    // Take the schedule from the LongLive preset itself, not from the
    // Self-Forcing copy: if upstream ever retunes LongLive's ladder,
    // this engine follows the pinned preset (and the unit test below
    // pins the current equivalence).
    cfg.block_frames = preset.block_frames;
    cfg.timesteps = preset.timesteps;
    cfg.cache_frames(cache_frames, sink_frames);
    cfg.half_kv = half_kv;
    Ok(cfg)
}

pub struct Engine {
    be: Wgpu,
    dit: WanDit<Wgpu>,
    tae: TaeHv<Wgpu>,
    /// Real-ESRGAN upscaler, loaded only when create2 got a path.
    up: Option<Upscaler<Wgpu>>,
    cfg: WanConfig,
    tcfg: TaeConfig,
    /// On-disk weights bytes (DiT + TAE + upscaler when loaded), for the
    /// preflight memory estimate. File bytes are the resident proxy.
    weights_bytes: u64,
}

type ProgressCb = Option<extern "C" fn(*mut c_void, f32, *const c_char)>;
type FrameCb = Option<extern "C" fn(*mut c_void, *const u8, u32, u32, u32)>;

struct Callbacks {
    ctx: *mut c_void,
    progress: ProgressCb,
    frame: FrameCb,
    cancel_flag: *const c_int,
}

impl Callbacks {
    fn cancelled(&self) -> bool {
        // SAFETY: caller guarantees cancel_flag is either NULL or points to a
        // live `volatile int` for the whole call (see header).
        !self.cancel_flag.is_null() && unsafe { std::ptr::read_volatile(self.cancel_flag) } != 0
    }

    fn progress(&self, value: f32, phase: &std::ffi::CString) {
        if let Some(cb) = self.progress {
            cb(self.ctx, value.clamp(0.0, 1.0), phase.as_ptr());
        }
    }

    fn frame(&self, rgb: &[u8], width: u32, height: u32, index: u32) {
        if let Some(cb) = self.frame {
            cb(self.ctx, rgb.as_ptr(), width, height, index);
        }
    }
}

// ---------- iPhone support matrix (defense in depth) ----------
//
// Exactly the fastwan.dev mobile matrix, mirroring the app's
// src/supportMatrix.ts. Each layer (TS UI, TS bridge, Swift, Rust)
// validates independently and rejects outside-matrix configs with a
// clear error instead of crashing in wgpu/Metal or jetsam. Widening
// requires phone verification first.

/// Clip matrix: f4 (variant enforced in Swift/TS), 480x272, 17/33f,
/// attention auto, upscale off/x2, f16 off (enforced at create).
fn validate_matrix_clip(
    width: u32,
    height: u32,
    frames: u32,
    attention: c_int,
    upscale: c_int,
) -> Result<(), String> {
    if (width, height) != (480, 272) {
        return Err(format!(
            "{width}x{height} is not a supported iPhone clip size (supported: 480x272)"
        ));
    }
    if ![17, 33].contains(&frames) {
        return Err(format!(
            "{frames} frames is not supported at 480x272 on iPhone (supported: 17/33)"
        ));
    }
    if attention != 0 {
        return Err(
            "attention must be auto on iPhone (auto resolves to dense at 17/33 frames)".into(),
        );
    }
    validate_upscale(upscale)?;
    Ok(())
}

/// Long/LongLive matrix: sf4/ll4 (variant enforced in Swift/TS),
/// 320x192 165/321/477f cache 12, 480x272 165/321f cache 9, sink 3,
/// half-KV locked on, upscale off/x2, f16 off (enforced at create).
/// Identical geometry for both causal checkpoints.
#[allow(clippy::too_many_arguments)]
fn validate_matrix_long(
    kind: CausalKind,
    width: u32,
    height: u32,
    frames: u32,
    cache_frames: u32,
    sink_frames: u32,
    half_kv: c_int,
    upscale: c_int,
) -> Result<(), String> {
    let mode = kind.label();
    let (supported_frames, supported_cache): (&[u32], u32) = match (width, height) {
        (320, 192) => (&[165, 321, 477], 12),
        (480, 272) => (&[165, 321], 9),
        _ => {
            return Err(format!(
                "{width}x{height} is not a supported iPhone {mode} size \
                 (supported: 320x192, 480x272)"
            ))
        }
    };
    if !supported_frames.contains(&frames) {
        return Err(format!(
            "{frames} frames is not supported at {width}x{height} on iPhone \
             (supported: {})",
            supported_frames
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join("/")
        ));
    }
    let cache = if cache_frames == 0 {
        DEFAULT_CACHE_FRAMES
    } else {
        cache_frames
    };
    if cache != supported_cache {
        return Err(format!(
            "cache_frames {cache} is not the iPhone matrix cache for {width}x{height} \
             ({supported_cache} latent frames)"
        ));
    }
    if sink_frames != 3 {
        return Err(format!(
            "sink_frames {sink_frames} is not the iPhone matrix sink (3)"
        ));
    }
    if half_kv == 0 {
        return Err(
            "half_kv is locked on for {mode} mode on iPhone \
             (an f32 K/V cache would double cache memory)"
                .into(),
        );
    }
    validate_upscale(upscale)?;
    Ok(())
}

/// Resident-memory estimate for a matrix config, mirroring the TS
/// estimate (src/supportMatrix.ts): weights file bytes + K/V cache at
/// its actual half/full size + cross-attention K/V + DiT workspace +
/// TAEHV decode peak. An estimate/floor, not a measurement: buffer
/// pool reuse, encoder buffers and the app itself add more.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MemoryEstimate {
    weights_bytes: u64,
    kv_cache_bytes: u64,
    cross_kv_bytes: u64,
    workspace_bytes: u64,
    total_bytes: u64,
}

fn estimate_memory(
    long: bool,
    width: u32,
    height: u32,
    frames: u32,
    cache_frames: u32,
    half_kv_actual: bool,
    weights_bytes: u64,
) -> MemoryEstimate {
    // Wan2.1-T2V-1.3B shape (WanConfig::fastwan_1_3b).
    let (layers, dim, head_dim, ffn_dim, text_len) = (30u64, 1536u64, 128u64, 8960u64, 512u64);
    let (lh, lw) = ((height / 8) as u64, (width / 8) as u64);
    let tokens_per_frame = (lh / 2) * (lw / 2);
    let kv_cache_bytes = if long {
        layers * 2 * cache_frames as u64 * tokens_per_frame * dim
            * if half_kv_actual { 2 } else { 4 }
    } else {
        0
    };
    let cross_kv_bytes = layers * 2 * text_len * dim * 4;
    let latent_frames = if long {
        LONG_BLOCK_LATENT_FRAMES as u64
    } else {
        ((frames - 1) / 4 + 1) as u64
    };
    let tokens = latent_frames * tokens_per_frame;
    let ffn_chunk = tokens.min(MOBILE_FFN_CHUNK as u64);
    let dit_elems = 10 * tokens * dim
        + ffn_chunk * ffn_dim
        + tokens * 64
        + 3 * 16 * latent_frames * lh * lw;
    let dit_bytes = dit_elems * 4 + tokens * head_dim * 4;
    // TAEHV decode peak (widths [256,128,64,64], tgrow [1,2,2]):
    // clip decodes 1 latent frame/chunk, long one 3-frame block.
    let chunk = if long { 3u64 } else { 1 };
    let px = lh * lw;
    let (s0, s1, s2) = (chunk * 256 * px, chunk * 128 * 4 * px, chunk * 2 * 64 * 16 * px);
    let out = chunk * 4 * 64 * 64 * px;
    let decode_bytes = (5 * s0).max(5 * s1).max(5 * s2).max(s2 + 2 * out) * 4;
    // Long keeps the rollout workspace resident while decoding.
    let workspace_bytes = if long {
        dit_bytes + decode_bytes
    } else {
        dit_bytes.max(decode_bytes)
    };
    MemoryEstimate {
        weights_bytes,
        kv_cache_bytes,
        cross_kv_bytes,
        workspace_bytes,
        total_bytes: weights_bytes + kv_cache_bytes + cross_kv_bytes + workspace_bytes,
    }
}

fn format_estimate(est: &MemoryEstimate, long: bool, cache_frames: u32, half: bool) -> String {
    let gb = |b: u64| b as f64 / 1e9;
    let kv = if long {
        format!(
            "K/V cache {:.2} GB ({} latent frames, {}) + ",
            gb(est.kv_cache_bytes),
            cache_frames,
            if half { "half-KV" } else { "f32, half-KV unavailable" }
        )
    } else {
        String::new()
    };
    format!(
        "est. resident >={:.2} GB = weights {:.2} GB + {}cross-K/V {:.2} GB + \
         workspace/decode {:.2} GB",
        gb(est.total_bytes),
        gb(est.weights_bytes),
        kv,
        gb(est.cross_kv_bytes),
        gb(est.workspace_bytes)
    )
}

/// Validate the embedding arguments; returns the row count on success.
/// Pure logic, unit-tested below.
fn validate_embeds(embeds_len: usize, seq_len: u32) -> Result<usize, String> {
    let seq = seq_len as usize;
    if seq == 0 || seq > TEXT_LEN {
        return Err(format!(
            "seq_len {seq_len} is outside 1..={TEXT_LEN} (prompt_embeds is [seq_len, {TEXT_DIM}] f16)"
        ));
    }
    if embeds_len != seq * TEXT_DIM {
        return Err(format!(
            "embeds_len {embeds_len} != seq_len * {TEXT_DIM} = {}",
            seq * TEXT_DIM
        ));
    }
    Ok(seq)
}

/// Resolve 0 = default and validate geometry/steps. Pure logic.
fn resolve_geometry(
    width: u32,
    height: u32,
    frames: u32,
    steps: u32,
) -> Result<(Geometry, u32), String> {
    let width = if width == 0 { DEFAULT_WIDTH } else { width };
    let height = if height == 0 { DEFAULT_HEIGHT } else { height };
    let frames = if frames == 0 { DEFAULT_FRAMES } else { frames };
    let steps = if steps == 0 { DEFAULT_STEPS } else { steps };
    if steps != DEFAULT_STEPS {
        return Err(format!(
            "steps {steps} is not supported: FastWan's DMD schedule is the fixed \
             {DEFAULT_STEPS}-step ladder [1000, 757, 522] (pass 0 or {DEFAULT_STEPS})"
        ));
    }
    let g = Geometry {
        width: width as usize,
        height: height as usize,
        frames: frames as usize,
    };
    g.validate(&WanConfig::fastwan_1_3b())
        .map_err(|e| e.to_string())?;
    Ok((g, steps))
}

/// f16 kernel mode for `fw_engine_create2`: 0 = off, 1 = on,
/// 2 = attention only. Returns `(f16, f16_attn_only)` for `WgpuOptions`.
fn validate_f16_mode(mode: c_int) -> Result<(bool, bool), String> {
    match mode {
        0 => Ok((false, false)),
        1 => Ok((true, false)),
        2 => Ok((true, true)),
        other => Err(format!(
            "f16_mode {other} is not supported (0 = off, 1 = on, 2 = attention only)"
        )),
    }
}

/// Attention selector for `fw_engine_generate2`: 0 = auto (the engine
/// picks VSA 0.8 only at >= 81 frames on a VSA checkpoint, dense
/// otherwise), 1 = dense, 2 = VSA at sparsity 0.8. `None` is auto,
/// passed through to `WanDit::workspace`.
fn validate_attention(attention: c_int) -> Result<Option<Attention>, String> {
    match attention {
        0 => Ok(None),
        1 => Ok(Some(Attention::Dense)),
        2 => Ok(Some(Attention::Vsa {
            sparsity: VSA_SPARSITY,
        })),
        other => Err(format!(
            "attention {other} is not supported (0 = auto, 1 = dense, 2 = vsa)"
        )),
    }
}

/// Upscale selector, iPhone matrix: 0 = off, 2 = Real-ESRGAN x2 (the
/// x4 network plus a 2x2 box filter). x4 is outside the matrix.
fn validate_upscale(upscale: c_int) -> Result<u32, String> {
    match upscale {
        0 => Ok(0),
        2 => Ok(2),
        other => Err(format!(
            "upscale {other} is not in the verified iPhone matrix (0 = off, 2 only)"
        )),
    }
}

/// Long-mode length rule: frames = 9 + 12k, 9..=969. Returns the block
/// count (each block is 3 latent frames: 9 pixel frames first, then 12).
fn validate_long_frames(frames: u32) -> Result<usize, String> {
    if frames < LONG_MIN_FRAMES || frames > LONG_MAX_FRAMES || (frames - LONG_MIN_FRAMES) % 12 != 0
    {
        return Err(format!(
            "long-mode frames {frames} is not 9 + 12k within {LONG_MIN_FRAMES}..={LONG_MAX_FRAMES} \
             (e.g. 165, 321, 477, 969)"
        ));
    }
    Ok(((frames - LONG_MIN_FRAMES) / 12 + 1) as usize)
}

/// Long-mode K/V cache shape. `cache_frames` 0 = default 12; the cache
/// must hold the sink plus one 3-latent-frame block (the engine's own
/// rule). Returns `(cache_frames, sink_frames)`.
fn validate_cache(cache_frames: u32, sink_frames: u32) -> Result<(usize, usize), String> {
    let cache = if cache_frames == 0 {
        DEFAULT_CACHE_FRAMES
    } else {
        cache_frames
    };
    if cache > 64 {
        return Err(format!(
            "cache_frames {cache} is unreasonably large (max 64 latent frames)"
        ));
    }
    if (cache as usize) < sink_frames as usize + LONG_BLOCK_LATENT_FRAMES {
        return Err(format!(
            "cache of {cache} latent frames cannot hold a {sink_frames}-frame sink \
             and a {LONG_BLOCK_LATENT_FRAMES}-frame block"
        ));
    }
    Ok((cache as usize, sink_frames as usize))
}

/// Long-mode geometry: positive multiples of 16, length per
/// [`validate_long_frames`]. Returns `(geometry, blocks)`.
fn resolve_long_geometry(
    width: u32,
    height: u32,
    frames: u32,
) -> Result<(Geometry, usize), String> {
    let blocks = validate_long_frames(frames)?;
    let g = Geometry {
        width: width as usize,
        height: height as usize,
        frames: frames as usize,
    };
    g.validate(&WanConfig::fastwan_1_3b())
        .map_err(|e| e.to_string())?;
    debug_assert_eq!(g.latent().0, blocks * LONG_BLOCK_LATENT_FRAMES);
    Ok((g, blocks))
}

/// `[seq, TEXT_DIM]` f16 bits -> `[TEXT_LEN, TEXT_DIM]` f32, zero-padded.
/// This is exactly `fastwan-web`'s `read_embeds` padding: no mask, the DiT
/// attends to the zero rows.
fn pad_embeds(embeds_f16: &[u16]) -> Vec<f32> {
    let mut out = vec![0.0f32; TEXT_LEN * TEXT_DIM];
    for (dst, &bits) in out.iter_mut().zip(embeds_f16.iter()) {
        *dst = half::f16::from_bits(bits).to_f32();
    }
    out
}

impl Engine {
    fn create_with(
        dit_path: &Path,
        tae_path: &Path,
        upscaler_path: Option<&Path>,
        f16_mode: c_int,
    ) -> Result<Self, String> {
        let (f16, f16_attn_only) = validate_f16_mode(f16_mode)?;
        if f16_mode != 0 {
            return Err(
                "f16 kernels are not in the verified iPhone matrix (f16_mode must be 0/off)"
                    .into(),
            );
        }
        let cfg = WanConfig::fastwan_1_3b();
        debug_assert_eq!((cfg.text_dim, cfg.text_len), (TEXT_DIM, TEXT_LEN));
        let tcfg = TaeConfig::from_file_name(&tae_path.to_string_lossy())
            .unwrap_or_else(TaeConfig::taew2_1);
        if tcfg.latent_channels != cfg.in_channels {
            return Err(format!(
                "TAEHV at {} decodes {}-channel latents, the DiT makes {}",
                tae_path.display(),
                tcfg.latent_channels,
                cfg.in_channels
            ));
        }

        // Native wgpu: on iOS this selects the Metal backend. Synchronous
        // construction (pollster inside fastwan-wgpu) — no webview, no JS.
        // f16 math kernels default OFF (f16_mode 0), matching fastwan-web's
        // default when the page does not request them; weights are still
        // stored f16/Q4. Mode 1 = f16 kernels, 2 = f16 attention only
        // (the web page's hidden engine flags, exposed as advanced options).
        let opts = WgpuOptions {
            f16,
            f16_attn_only,
            submit_every: Some(MOBILE_SUBMIT_EVERY),
            ..WgpuOptions::default()
        };
        let be = Wgpu::with_options(opts).map_err(|e| format!("wgpu init: {e}"))?;

        // SafetensorsDir::open memory-maps the files; tensors are uploaded
        // to the GPU during load and the maps are dropped on return, so the
        // only resident copy afterwards is the device weights.
        let dit_src = SafetensorsDir::open(dit_path)
            .map_err(|e| format!("open DiT weights {}: {e}", dit_path.display()))?;
        if let Some(found) = dit_src.wan_config() {
            if found != cfg {
                return Err(format!(
                    "DiT weights at {} are not FastWan 1.3B ({} layers, dim {}, text_dim {})",
                    dit_path.display(),
                    found.layers,
                    found.dim(),
                    found.text_dim
                ));
            }
        }
        // WeightQuant::Native: a stored-quantized checkpoint (the f4 file's
        // `.weight.q4` tensors) overrides this per linear in the loader, so
        // the f4 weights load as Q4 exactly as stored; the non-block
        // linears load at native (f16-packed) precision.
        let dit = WanDit::load_with(&be, cfg.clone(), &dit_src, WeightQuant::Native)
            .map_err(|e| format!("load DiT weights {}: {e}", dit_path.display()))?;
        drop(dit_src);

        let tae_src = SafetensorsDir::open(tae_path)
            .map_err(|e| format!("open TAEHV weights {}: {e}", tae_path.display()))?;
        let tae = TaeHv::load(&be, tcfg.clone(), &tae_src)
            .map_err(|e| format!("load TAEHV weights {}: {e}", tae_path.display()))?;
        drop(tae_src);

        // Optional Real-ESRGAN upscaler (realesr-animevideov3, ~2.5 MB):
        // loaded only when the caller passed a path, so clip/long runs
        // without upscaling never pay for it.
        let up = match upscaler_path {
            Some(path) => {
                let src = SafetensorsDir::open(path)
                    .map_err(|e| format!("open upscaler weights {}: {e}", path.display()))?;
                let up = Upscaler::load(&be, UpConfig::anime_video_v3(), &src)
                    .map_err(|e| format!("load upscaler weights {}: {e}", path.display()))?;
                drop(src);
                Some(up)
            }
            None => None,
        };

        be.sync();
        if let Some(fault) = be.fault() {
            return Err(format!("GPU fault while loading weights: {fault}"));
        }
        let file_bytes = |path: &Path| {
            std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
        };
        let weights_bytes = file_bytes(dit_path)
            + file_bytes(tae_path)
            + upscaler_path.map(file_bytes).unwrap_or(0);
        Ok(Self {
            be,
            dit,
            tae,
            up,
            cfg,
            tcfg,
            weights_bytes,
        })
    }

    /// Convert a recorded GPU fault into an engine error. NOTE: in the
    /// pinned fastwan-wgpu (rev e04cd14) the uncaptured-error and
    /// device-lost handlers are installed only on wasm32
    /// (fastwan-wgpu lib.rs, `#[cfg(target_arch = "wasm32")]`), so
    /// natively `fault()` is always None and wgpu's default handler
    /// panics instead — those panics are caught at the C ABI boundary
    /// (catch_unwind) and surfaced with their payload. This check is
    /// still made after every step/block so an upstream native-handler
    /// fix is picked up without app changes. The device/queue are not
    /// exposed by fastwan-wgpu, so the app cannot install its own
    /// handlers without forking upstream (not done: no upstream push).
    fn check_fault(&self, stage: &str) -> Result<(), (c_int, String)> {
        match self.be.fault() {
            Some(fault) => Err((FW_ERR_ENGINE, format!("GPU fault at {stage}: {fault}"))),
            None => Ok(()),
        }
    }

    /// One-line diagnostics for the phone panel: adapter/backend,
    /// limits, kv_caps, fault state, and the preflight memory estimate
    /// at the cache size the GPU actually supports.
    fn diagnostics(
        &self,
        mode: DiagMode,
        width: u32,
        height: u32,
        frames: u32,
        cache_frames: u32,
    ) -> String {
        let long = mode != DiagMode::Clip;
        let (strided, can_half) = self.be.kv_caps(self.cfg.head_dim);
        let cache = if long {
            if cache_frames == 0 {
                DEFAULT_CACHE_FRAMES
            } else {
                cache_frames
            }
        } else {
            0
        };
        let est = estimate_memory(
            long,
            width,
            height,
            frames,
            cache,
            can_half,
            self.weights_bytes,
        );
        format!(
            "{} | {} | maxBinding {} MiB | kv_caps strided={} half={} | fault={} | {} {}x{} {}f | {}",
            self.be.name(),
            self.be.limits_text(),
            self.be.max_binding() >> 20,
            strided,
            can_half,
            self.be.fault().as_deref().unwrap_or("none recorded"),
            mode.label(),
            width,
            height,
            frames,
            format_estimate(&est, long, cache, can_half)
        )
    }

    /// Check an upscale request against the loaded upscaler and this
    /// GPU's binding limit, and set the output scale. Upscaling runs one
    /// frame at a time (the web engine's mobile batch is 1): native
    /// streaming to MP4 keeps memory bounded by a single frame's
    /// activations plus its x2/x4 output, unlike the web playback window.
    fn prepare_upscale(
        &mut self,
        upscale: u32,
        width: usize,
        height: usize,
    ) -> Result<(), (c_int, String)> {
        if upscale == 0 {
            return Ok(());
        }
        let Some(up) = self.up.as_mut() else {
            return Err((
                FW_ERR_ENGINE,
                format!(
                    "upscale x{upscale} requested but no upscaler weights are loaded \
                     (pass upscaler_path to fw_engine_create2)"
                ),
            ));
        };
        // Widest activation is the 64-channel feature map (f32); the x4
        // output word buffer is smaller. Refuse before denoising if even
        // one frame cannot bind.
        let widest = (up.cfg.feat.max(3 * up.cfg.scale * up.cfg.scale) * height * width * 4) as u64;
        if widest > self.be.max_binding() {
            return Err((
                FW_ERR_ENGINE,
                format!(
                    "upscaling {}x{} needs a {} MiB GPU buffer for one frame; \
                     this device allows {} MiB ({}). Pick a smaller size or no upscale.",
                    width,
                    height,
                    widest >> 20,
                    self.be.max_binding() >> 20,
                    self.be.limits_text()
                ),
            ));
        }
        up.set_output_scale(upscale as usize)
            .map_err(|e| (FW_ERR_ENGINE, format!("upscale x{upscale}: {e}")))?;
        Ok(())
    }

    /// Deliver `count` packed RGB8 frames of `width`x`height`, upscaling
    /// each frame first when `upscale` is 2 or 4 (frame_cb then sees
    /// `width*upscale` x `height*upscale`). One frame at a time through
    /// the upscaler — see [`Engine::prepare_upscale`].
    fn deliver_frames(
        &self,
        rgb: &[u8],
        count: usize,
        width: usize,
        height: usize,
        upscale: u32,
        delivered: &mut u32,
        cb: &Callbacks,
    ) {
        let frame_bytes = width * height * 3;
        debug_assert_eq!(rgb.len(), count * frame_bytes);
        if upscale == 0 {
            for i in 0..count {
                cb.frame(
                    &rgb[i * frame_bytes..(i + 1) * frame_bytes],
                    width as u32,
                    height as u32,
                    *delivered,
                );
                *delivered += 1;
            }
            return;
        }
        let up = self
            .up
            .as_ref()
            .expect("prepare_upscale checked the upscaler is loaded");
        for i in 0..count {
            let chunk = up.launch(
                &self.be,
                &rgb[i * frame_bytes..(i + 1) * frame_bytes],
                1,
                height,
                width,
            );
            let raw = self.be.download(&chunk.out);
            let rgba = chunk.rgba8(&raw);
            let out_rgb = fastwan_core::backend::rgba_to_rgb(&rgba);
            cb.frame(
                &out_rgb,
                (width * chunk.scale) as u32,
                (height * chunk.scale) as u32,
                *delivered,
            );
            *delivered += 1;
        }
    }

    fn generate_clip(
        &mut self,
        embeds_f16: &[u16],
        seq_len: u32,
        seed: u64,
        width: u32,
        height: u32,
        frames: u32,
        steps: u32,
        attention: c_int,
        upscale: c_int,
        cb: &Callbacks,
    ) -> Result<(), (c_int, String)> {
        let invalid = |m: String| (FW_ERR_INVALID_ARGUMENT, m);
        validate_embeds(embeds_f16.len(), seq_len).map_err(invalid)?;
        // Resolve 0-defaults first so the legacy entry point (0,0,0,0)
        // lands on the matrix default 480x272x33, then matrix-gate.
        let (g, _steps) = resolve_geometry(width, height, frames, steps).map_err(invalid)?;
        validate_matrix_clip(g.width as u32, g.height as u32, g.frames as u32, attention, upscale)
            .map_err(invalid)?;
        let attention = validate_attention(attention).map_err(invalid)?;
        let upscale = validate_upscale(upscale).map_err(invalid)?;
        if matches!(attention, Some(Attention::Vsa { .. })) && !self.dit.has_vsa_gates() {
            return Err(invalid(
                "attention vsa needs a checkpoint with to_gate_compress in every block; \
                 this DiT has none (use auto or dense)"
                    .into(),
            ));
        }
        self.prepare_upscale(upscale, g.width, g.height)?;
        if cb.cancelled() {
            return Err((FW_ERR_CANCELLED, "cancelled".into()));
        }

        let be = &self.be;
        // Refuse a size this GPU cannot bind before spending the denoise.
        let p = plan(
            &self.cfg,
            &self.tcfg,
            &g,
            &Device {
                budget_bytes: u64::MAX,
                max_binding_bytes: be.max_binding(),
                weight_bytes: 2,
                act_bytes: 4,
            },
        );
        if p.largest_binding > be.max_binding() {
            return Err((
                FW_ERR_ENGINE,
                format!(
                    "{}x{}x{} needs a {} MiB GPU buffer; this device allows {} MiB ({})",
                    g.width,
                    g.height,
                    g.frames,
                    p.largest_binding >> 20,
                    be.max_binding() >> 20,
                    be.limits_text()
                ),
            ));
        }

        let phase_preflight = std::ffi::CString::new("preflight").unwrap();
        cb.progress(0.0, &phase_preflight);
        self.check_fault("clip preflight")?;
        let phase_prepare = std::ffi::CString::new("prepare").unwrap();
        let phase_denoise = std::ffi::CString::new("denoise").unwrap();
        let phase_decode = std::ffi::CString::new("decode").unwrap();
        let phase_done = std::ffi::CString::new("done").unwrap();
        cb.progress(0.0, &phase_prepare);

        let embeds = pad_embeds(embeds_f16);
        let schedule = DmdSchedule::fastwan_1_3b();
        let latent = {
            let prompt = self.dit.prepare_prompt(be, &embeds);
            let mods: Vec<_> = schedule
                .timesteps
                .iter()
                .map(|&ts| self.dit.step_mods(be, ts))
                .collect();
            let ffn_chunk = p.ffn_chunk.min(MOBILE_FFN_CHUNK);
            // `attention`: None = auto (VSA 0.8 only at >= 81 frames on a
            // VSA checkpoint, dense otherwise — the engine's own rule,
            // mirroring fastwan-web run()); the legacy fw_engine_generate
            // wrapper passes dense explicitly, its historical behaviour.
            let ws = self.dit.workspace(be, g.latent(), ffn_chunk, attention);
            be.sync();
            cb.progress(0.05, &phase_prepare);

            let n = g.latent_len(&self.cfg);
            let mut rng = Rng::new(seed);
            let x = be.upload(&rng.normal(n));
            let v = be.alloc(n);
            let noise = be.alloc(n);
            for (i, m) in mods.iter().enumerate() {
                if cb.cancelled() {
                    be.trim_pool();
                    return Err((FW_ERR_CANCELLED, "cancelled".into()));
                }
                self.dit.forward(be, &ws, &x, m, &prompt, &v);
                let (st, sn, renoise) = schedule.step_args(i);
                if renoise {
                    be.write(&noise, &rng.normal(n));
                }
                be.dmd_step(&x, &v, renoise.then_some(&noise), st, sn, n);
                be.sync();
                self.check_fault(&format!("clip denoise step {i}"))?;
                // Denoise is the bulk of the wall time: map it to 0.05..0.85.
                let done = (i + 1) as f32 / mods.len() as f32;
                cb.progress(0.05 + 0.80 * done, &phase_denoise);
            }
            be.download(&x)
            // ws / prompt / mods / v / noise drop here, before decode peaks.
        };

        // TAEHV decode, one latent frame per chunk (mobile): chunking does
        // not change the frames, each MemBlock carries its state across.
        let (lt, lh, lw) = g.latent();
        let c = self.tae.cfg.latent_channels;
        let plane = lh * lw;
        let mut st = self.tae.state();
        let mut delivered: u32 = 0;
        let mut f0 = 0;
        while f0 < lt {
            if cb.cancelled() {
                be.trim_pool();
                return Err((FW_ERR_CANCELLED, "cancelled".into()));
            }
            let nfr = MOBILE_TAE_CHUNK.min(lt - f0);
            // [C, T, H, W] slice -> [nfr, C, H, W] frame-major.
            let mut z = Vec::with_capacity(nfr * c * plane);
            for f in f0..f0 + nfr {
                for ch in 0..c {
                    z.extend_from_slice(&latent[(ch * lt + f) * plane..][..plane]);
                }
            }
            let chunk = self.tae.launch_chunk(be, &mut st, &z, nfr, lh, lw);
            let packed = chunk.pack(be);
            let rgba = be.download_rgba8(&packed);
            let (count, h, w) = chunk.dims();
            let rgb = fastwan_core::backend::rgba_to_rgb(&rgba[..count * h * w * 4]);
            self.deliver_frames(&rgb, count, w, h, upscale, &mut delivered, cb);
            self.check_fault("clip decode")?;
            f0 += nfr;
            let done = delivered as f32 / g.frames as f32;
            cb.progress(0.85 + 0.15 * done.min(1.0), &phase_decode);
        }

        // Free buffers kept for reuse: the next run may use other sizes.
        be.trim_pool();
        if delivered as usize != g.frames {
            return Err((
                FW_ERR_ENGINE,
                format!("decoded {delivered} frames, expected {}", g.frames),
            ));
        }
        cb.progress(1.0, &phase_done);
        Ok(())
    }
    /// Long causal generation (Self-Forcing or LongLive 1.0; `kind`
    /// selects the preset and labels), mirroring fastwan-web's
    /// `run_long` synchronously: blocks of 3 latent frames over a rolling
    /// K/V cache (4 denoise steps/block inside `CausalRollout`), each
    /// block TAEHV-decoded from the device latent and delivered before
    /// the next block starts. Cancellation is checked between blocks:
    /// the current block always finishes and its frames are delivered,
    /// then FW_ERR_CANCELLED is returned with the partial video already
    /// in the caller's hands (the caller keeps it). There is no
    /// re-prompt/extend: one prompt for the whole rollout.
    #[allow(clippy::too_many_arguments)]
    fn generate_long(
        &mut self,
        kind: CausalKind,
        embeds_f16: &[u16],
        seq_len: u32,
        seed: u64,
        width: u32,
        height: u32,
        frames: u32,
        cache_frames: u32,
        sink_frames: u32,
        half_kv: c_int,
        upscale: c_int,
        cb: &Callbacks,
    ) -> Result<(), (c_int, String)> {
        let invalid = |m: String| (FW_ERR_INVALID_ARGUMENT, m);
        validate_embeds(embeds_f16.len(), seq_len).map_err(invalid)?;
        validate_matrix_long(
            kind,
            width,
            height,
            frames,
            cache_frames,
            sink_frames,
            half_kv,
            upscale,
        )
        .map_err(invalid)?;
        let (g, blocks) = resolve_long_geometry(width, height, frames).map_err(invalid)?;
        let (cache_frames, sink_frames) =
            validate_cache(cache_frames, sink_frames).map_err(invalid)?;
        let upscale = validate_upscale(upscale).map_err(invalid)?;
        self.prepare_upscale(upscale, g.width, g.height)?;
        // Half-KV must actually engage: upstream silently falls back to
        // an f32 cache (double memory) when kv_caps says no, which is
        // exactly the jetsam risk the matrix exists to avoid. Refuse
        // before allocating the cache, with the numbers.
        let (kv_strided, kv_can_half) = self.be.kv_caps(self.cfg.head_dim);
        if !kv_can_half || !kv_strided {
            let est = estimate_memory(
                true,
                width,
                height,
                frames,
                cache_frames as u32,
                false,
                self.weights_bytes,
            );
            return Err((
                FW_ERR_ENGINE,
                format!(
                    "half-KV is unavailable on this GPU (kv_caps strided={kv_strided} \
                     half={kv_can_half}; flash3 needs >=28160 B workgroup storage): \
                     refusing to silently allocate the f32 K/V cache. {}. {}",
                    format_estimate(&est, true, cache_frames as u32, false),
                    self.be.limits_text()
                ),
            ));
        }
        let phase_preflight = std::ffi::CString::new("preflight").unwrap();
        cb.progress(0.0, &phase_preflight);
        self.check_fault(&format!("{} preflight", kind.label()))?;

        let be = &self.be;
        let ccfg = match kind {
            CausalKind::SelfForcing => {
                let mut cfg = CausalConfig::self_forcing();
                cfg.cache_frames(cache_frames, sink_frames);
                cfg.half_kv = half_kv != 0;
                cfg
            }
            CausalKind::LongLive => {
                longlive_causal_config(cache_frames, sink_frames, half_kv != 0)
                    .map_err(|m| (FW_ERR_ENGINE, m))?
            }
        };
        // Binding pre-checks like the web engine: plan one block's
        // activations, plus one layer of the K/V cache.
        let block = Geometry {
            frames: (ccfg.block_frames - 1) * 4 + 1,
            ..g
        };
        let p = plan(
            &self.cfg,
            &self.tcfg,
            &block,
            &Device {
                budget_bytes: u64::MAX,
                max_binding_bytes: be.max_binding(),
                weight_bytes: 2,
                act_bytes: 4,
            },
        );
        let (_lt, lh, lw) = g.latent();
        let tpf = (lh / self.cfg.patch) * (lw / self.cfg.patch);
        let kv_bytes = if ccfg.half_kv && be.kv_caps(self.cfg.head_dim).1 {
            2
        } else {
            4
        };
        let cache_layer = (cache_frames * tpf * self.cfg.dim() * kv_bytes) as u64;
        let largest = p.largest_binding.max(cache_layer);
        if largest > be.max_binding() {
            return Err((
                FW_ERR_ENGINE,
                format!(
                    "{}x{} {} video (cache {} latent frames{}) needs a {} MiB GPU buffer; \
                     this device allows {} MiB ({}). Pick a smaller size or cache.",
                    g.width,
                    g.height,
                    kind.label(),
                    cache_frames,
                    if kv_bytes == 2 { ", half-KV" } else { "" },
                    largest >> 20,
                    be.max_binding() >> 20,
                    be.limits_text()
                ),
            ));
        }

        let phase_prepare = std::ffi::CString::new("prepare").unwrap();
        let phase_block = std::ffi::CString::new("block").unwrap();
        let phase_done = std::ffi::CString::new("done").unwrap();
        cb.progress(0.0, &phase_prepare);

        let embeds = pad_embeds(embeds_f16);
        let prompt = self.dit.prepare_prompt(be, &embeds);
        let ffn_chunk = p.ffn_chunk.min(MOBILE_FFN_CHUNK);
        let mut roll = CausalRollout::new(be, &self.dit, ccfg, (lh, lw), ffn_chunk, seed)
            .map_err(|e| (FW_ERR_ENGINE, format!("causal rollout: {e}")))?;
        be.sync();
        cb.progress(0.01, &phase_prepare);

        let bf = LONG_BLOCK_LATENT_FRAMES;
        let mut st = self.tae.state();
        let mut delivered: u32 = 0;
        for b in 0..blocks {
            // Stop = finish the current block, keep the partial video:
            // the flag is only consulted here, between blocks.
            if cb.cancelled() {
                be.trim_pool();
                return Err((FW_ERR_CANCELLED, "cancelled".into()));
            }
            let x = roll
                .next_block(be, &prompt)
                .map_err(|e| (FW_ERR_ENGINE, format!("causal block {b}: {e}")))?;
            self.check_fault(&format!("{} block {b}", kind.label()))?;
            // Decode from the device latent: first block yields 9 pixel
            // frames (3 priming frames trimmed), later blocks 12 each,
            // totalling exactly `frames` = 9 + 12k.
            let chunk = self.tae.launch_chunk_dev(be, &mut st, x, bf, lh, lw);
            let packed = chunk.pack(be);
            let rgba = be.download_rgba8(&packed);
            let (count, h, w) = chunk.dims();
            let rgb = fastwan_core::backend::rgba_to_rgb(&rgba[..count * h * w * 4]);
            self.deliver_frames(&rgb, count, w, h, upscale, &mut delivered, cb);
            self.check_fault(&format!("{} block {b} decode", kind.label()))?;
            let done = delivered as f32 / g.frames as f32;
            cb.progress(0.01 + 0.98 * done.min(1.0), &phase_block);
        }

        be.trim_pool();
        if delivered as usize != g.frames {
            return Err((
                FW_ERR_ENGINE,
                format!("decoded {delivered} frames, expected {}", g.frames),
            ));
        }
        cb.progress(1.0, &phase_done);
        Ok(())
    }
}

/// Write `msg` NUL-terminated into the caller's buffer, truncating safely.
fn write_err(err_buf: *mut c_char, err_len: usize, msg: &str) {
    if err_buf.is_null() || err_len == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(err_len - 1);
    // SAFETY: caller guarantees err_buf holds err_len writable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf as *mut u8, n);
        *err_buf.add(n) = 0;
    }
}

/// Extract a panic payload message so a native wgpu panic (the pinned
/// fastwan-wgpu installs error handlers only on wasm32; natively wgpu
/// panics) surfaces its real cause instead of a generic string.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".into()
    }
}

fn path_arg<'a>(p: *const c_char, what: &str) -> Result<&'a Path, String> {
    if p.is_null() {
        return Err(format!("{what} is NULL"));
    }
    // SAFETY: caller guarantees a NUL-terminated C string (see header).
    let s = unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| format!("{what} is not valid UTF-8"))?;
    if s.is_empty() {
        return Err(format!("{what} is empty"));
    }
    Ok(Path::new(s))
}

/// Shared create path for `fw_engine_create` / `fw_engine_create2`.
fn create_engine(
    dit_path: *const c_char,
    tae_path: *const c_char,
    upscaler_path: *const c_char,
    f16_mode: c_int,
    err_buf: *mut c_char,
    err_len: usize,
) -> *mut c_void {
    let result = std::panic::catch_unwind(|| -> Result<Engine, String> {
        let dit = path_arg(dit_path, "dit_path")?;
        let tae = path_arg(tae_path, "tae_path")?;
        // NULL upscaler_path = no upscaler loaded (upscale requests then
        // fail honestly at generate time).
        let up = if upscaler_path.is_null() {
            None
        } else {
            Some(path_arg(upscaler_path, "upscaler_path")?)
        };
        Engine::create_with(dit, tae, up, f16_mode)
    });
    match result {
        Ok(Ok(engine)) => Box::into_raw(Box::new(engine)) as *mut c_void,
        Ok(Err(msg)) => {
            write_err(err_buf, err_len, &msg);
            std::ptr::null_mut()
        }
        Err(payload) => {
            write_err(
                err_buf,
                err_len,
                &format!("panic while creating the engine: {}", panic_message(&*payload)),
            );
            std::ptr::null_mut()
        }
    }
}

/// See `include/fastwan_engine.h`. Legacy entry point: no upscaler,
/// f16 kernels off.
#[no_mangle]
pub extern "C" fn fw_engine_create(
    dit_path: *const c_char,
    tae_path: *const c_char,
    err_buf: *mut c_char,
    err_len: usize,
) -> *mut c_void {
    create_engine(dit_path, tae_path, std::ptr::null(), 0, err_buf, err_len)
}

/// See `include/fastwan_engine.h`.
#[no_mangle]
pub extern "C" fn fw_engine_create2(
    dit_path: *const c_char,
    tae_path: *const c_char,
    upscaler_path: *const c_char,
    f16_mode: c_int,
    err_buf: *mut c_char,
    err_len: usize,
) -> *mut c_void {
    create_engine(
        dit_path,
        tae_path,
        upscaler_path,
        f16_mode,
        err_buf,
        err_len,
    )
}

/// Shared generate plumbing: argument checks, slice formation, panic
/// containment. `run` does the actual clip/long generation.
#[allow(clippy::too_many_arguments)]
fn run_generate(
    handle: *mut c_void,
    embeds_f16: *const u16,
    embeds_len: usize,
    seq_len: u32,
    ctx: *mut c_void,
    progress_cb: ProgressCb,
    frame_cb: FrameCb,
    cancel_flag: *const c_int,
    err_buf: *mut c_char,
    err_len: usize,
    run: impl FnOnce(&mut Engine, &[u16], &Callbacks) -> Result<(), (c_int, String)>,
) -> c_int {
    if handle.is_null() {
        write_err(err_buf, err_len, "handle is NULL");
        return FW_ERR_INVALID_ARGUMENT;
    }
    if embeds_f16.is_null() {
        write_err(err_buf, err_len, "embeds_f16 is NULL");
        return FW_ERR_INVALID_ARGUMENT;
    }
    // Validate before forming a slice so a bogus embeds_len cannot make us
    // read out of bounds: a valid call has embeds_len == seq_len * 4096
    // with seq_len <= 512, i.e. at most 2M elements.
    if let Err(msg) = validate_embeds(embeds_len, seq_len) {
        write_err(err_buf, err_len, &msg);
        return FW_ERR_INVALID_ARGUMENT;
    }
    // SAFETY: handle came from fw_engine_create{,2} and the caller keeps
    // it alive and unshared for the call; embeds_f16 holds embeds_len u16s.
    let engine = unsafe { &mut *(handle as *mut Engine) };
    let embeds = unsafe { std::slice::from_raw_parts(embeds_f16, embeds_len) };
    let cb = Callbacks {
        ctx,
        progress: progress_cb,
        frame: frame_cb,
        cancel_flag,
    };
    let result =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(engine, embeds, &cb)));
    match result {
        Ok(Ok(())) => FW_OK,
        Ok(Err((code, msg))) => {
            write_err(err_buf, err_len, &msg);
            code
        }
        Err(payload) => {
            write_err(
                err_buf,
                err_len,
                &format!("panic during generation: {}", panic_message(&*payload)),
            );
            FW_ERR_ENGINE
        }
    }
}

/// See `include/fastwan_engine.h`. Legacy clip entry point: dense
/// attention, no upscale, explicit steps (0 or 3).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fw_engine_generate(
    handle: *mut c_void,
    embeds_f16: *const u16,
    embeds_len: usize,
    seq_len: u32,
    seed: u64,
    width: u32,
    height: u32,
    frames: u32,
    steps: u32,
    ctx: *mut c_void,
    progress_cb: ProgressCb,
    frame_cb: FrameCb,
    cancel_flag: *const c_int,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    run_generate(
        handle,
        embeds_f16,
        embeds_len,
        seq_len,
        ctx,
        progress_cb,
        frame_cb,
        cancel_flag,
        err_buf,
        err_len,
        |engine, embeds, cb| {
            // 0 = auto attention (dense at matrix lengths), 0 = no upscale.
            engine.generate_clip(
                embeds, seq_len, seed, width, height, frames, steps, 0, 0, cb,
            )
        },
    )
}

/// See `include/fastwan_engine.h`. Clip generation with attention and
/// upscale selectors; steps are fixed at 3 internally.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fw_engine_generate2(
    handle: *mut c_void,
    embeds_f16: *const u16,
    embeds_len: usize,
    seq_len: u32,
    seed: u64,
    width: u32,
    height: u32,
    frames: u32,
    attention: c_int,
    upscale: c_int,
    ctx: *mut c_void,
    progress_cb: ProgressCb,
    frame_cb: FrameCb,
    cancel_flag: *const c_int,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    run_generate(
        handle,
        embeds_f16,
        embeds_len,
        seq_len,
        ctx,
        progress_cb,
        frame_cb,
        cancel_flag,
        err_buf,
        err_len,
        |engine, embeds, cb| {
            engine.generate_clip(
                embeds,
                seq_len,
                seed,
                width,
                height,
                frames,
                DEFAULT_STEPS,
                attention,
                upscale,
                cb,
            )
        },
    )
}

/// Shared causal entry plumbing for `fw_engine_generate_long`
/// (Self-Forcing) and `fw_engine_generate_longlive` (LongLive 1.0):
/// identical signature and contracts, different preset/labels.
#[allow(clippy::too_many_arguments)]
fn generate_causal_ffi(
    kind: CausalKind,
    handle: *mut c_void,
    embeds_f16: *const u16,
    embeds_len: usize,
    seq_len: u32,
    seed: u64,
    width: u32,
    height: u32,
    frames: u32,
    cache_frames: u32,
    sink_frames: u32,
    half_kv: c_int,
    upscale: c_int,
    ctx: *mut c_void,
    progress_cb: ProgressCb,
    frame_cb: FrameCb,
    cancel_flag: *const c_int,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    run_generate(
        handle,
        embeds_f16,
        embeds_len,
        seq_len,
        ctx,
        progress_cb,
        frame_cb,
        cancel_flag,
        err_buf,
        err_len,
        |engine, embeds, cb| {
            engine.generate_long(
                kind,
                embeds,
                seq_len,
                seed,
                width,
                height,
                frames,
                cache_frames,
                sink_frames,
                half_kv,
                upscale,
                cb,
            )
        },
    )
}

/// See `include/fastwan_engine.h`. Long causal (Self-Forcing)
/// generation; cancellation between blocks returns FW_ERR_CANCELLED
/// with the partial video's frames already delivered.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fw_engine_generate_long(
    handle: *mut c_void,
    embeds_f16: *const u16,
    embeds_len: usize,
    seq_len: u32,
    seed: u64,
    width: u32,
    height: u32,
    frames: u32,
    cache_frames: u32,
    sink_frames: u32,
    half_kv: c_int,
    upscale: c_int,
    ctx: *mut c_void,
    progress_cb: ProgressCb,
    frame_cb: FrameCb,
    cancel_flag: *const c_int,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    generate_causal_ffi(
        CausalKind::SelfForcing,
        handle, embeds_f16, embeds_len, seq_len, seed, width, height,
        frames, cache_frames, sink_frames, half_kv, upscale, ctx,
        progress_cb, frame_cb, cancel_flag, err_buf, err_len,
    )
}

/// See `include/fastwan_engine.h`. LongLive 1.0 generation (ll4 merged
/// weights, preset from pinned longlive-rs); same contracts as
/// `fw_engine_generate_long`, including Stop-keeps-partial.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fw_engine_generate_longlive(
    handle: *mut c_void,
    embeds_f16: *const u16,
    embeds_len: usize,
    seq_len: u32,
    seed: u64,
    width: u32,
    height: u32,
    frames: u32,
    cache_frames: u32,
    sink_frames: u32,
    half_kv: c_int,
    upscale: c_int,
    ctx: *mut c_void,
    progress_cb: ProgressCb,
    frame_cb: FrameCb,
    cancel_flag: *const c_int,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    generate_causal_ffi(
        CausalKind::LongLive,
        handle, embeds_f16, embeds_len, seq_len, seed, width, height,
        frames, cache_frames, sink_frames, half_kv, upscale, ctx,
        progress_cb, frame_cb, cancel_flag, err_buf, err_len,
    )
}

/// See `include/fastwan_engine.h`. Writes the one-line diagnostics
/// string (adapter, limits, kv_caps, fault, memory estimate) for a
/// config into `out_buf`. Does not allocate generation buffers.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fw_engine_diagnostics(
    handle: *mut c_void,
    long_mode: c_int,
    width: u32,
    height: u32,
    frames: u32,
    cache_frames: u32,
    out_buf: *mut c_char,
    out_len: usize,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    if handle.is_null() {
        write_err(err_buf, err_len, "handle is NULL");
        return FW_ERR_INVALID_ARGUMENT;
    }
    let mode = match DiagMode::from_code(long_mode) {
        Ok(mode) => mode,
        Err(msg) => {
            write_err(err_buf, err_len, &msg);
            return FW_ERR_INVALID_ARGUMENT;
        }
    };
    // SAFETY: handle came from fw_engine_create{,2} and is unshared.
    let engine = unsafe { &*(handle as *const Engine) };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.diagnostics(mode, width, height, frames, cache_frames)
    }));
    match result {
        Ok(text) => {
            write_err(out_buf, out_len, &text);
            FW_OK
        }
        Err(payload) => {
            write_err(
                err_buf,
                err_len,
                &format!("panic in diagnostics: {}", panic_message(&*payload)),
            );
            FW_ERR_ENGINE
        }
    }
}

/// See `include/fastwan_engine.h`.
#[no_mangle]
pub extern "C" fn fw_engine_destroy(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    // SAFETY: handle came from fw_engine_create{,2} and is destroyed once.
    let _ = std::panic::catch_unwind(|| unsafe {
        drop(Box::from_raw(handle as *mut Engine));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embeds_shape_is_seq_by_4096() {
        // The verified gallery example: 33 tokens.
        assert_eq!(validate_embeds(33 * 4096, 33), Ok(33));
        assert_eq!(validate_embeds(512 * 4096, 512), Ok(512));
        assert!(validate_embeds(33 * 4096, 32).is_err());
        assert!(validate_embeds(0, 0).is_err());
        assert!(validate_embeds(513 * 4096, 513).is_err());
    }

    #[test]
    fn padding_zero_fills_to_512_rows() {
        let seq = 33;
        let mut src = vec![0u16; seq * TEXT_DIM];
        src[0] = half::f16::from_f32(1.5).to_bits();
        src[seq * TEXT_DIM - 1] = half::f16::from_f32(-2.0).to_bits();
        let padded = pad_embeds(&src);
        assert_eq!(padded.len(), TEXT_LEN * TEXT_DIM);
        assert_eq!(padded[0], 1.5);
        assert_eq!(padded[seq * TEXT_DIM - 1], -2.0);
        assert!(padded[seq * TEXT_DIM..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn geometry_defaults_and_rules() {
        let (g, steps) = resolve_geometry(0, 0, 0, 0).unwrap();
        assert_eq!((g.width, g.height, g.frames, steps), (480, 272, 33, 3));
        assert_eq!(g.latent(), (9, 34, 60));
        assert!(resolve_geometry(480, 272, 33, 4).is_err());
        assert!(resolve_geometry(481, 272, 33, 3).is_err());
        assert!(resolve_geometry(480, 272, 32, 3).is_err());
    }

    #[test]
    fn err_buf_truncates_and_terminates() {
        let mut buf = [0x7fi8; 8];
        write_err(buf.as_mut_ptr(), buf.len(), "a longer message");
        assert_eq!(&buf[..7], b"a longe".map(|b| b as i8).as_slice());
        assert_eq!(buf[7], 0);
        write_err(std::ptr::null_mut(), 0, "ignored");
    }
    #[test]
    fn f16_attention_upscale_selectors() {
        assert_eq!(validate_f16_mode(0), Ok((false, false)));
        assert_eq!(validate_f16_mode(1), Ok((true, false)));
        assert_eq!(validate_f16_mode(2), Ok((true, true)));
        assert!(validate_f16_mode(3).is_err());
        assert!(validate_f16_mode(-1).is_err());

        assert_eq!(validate_attention(0), Ok(None));
        assert_eq!(validate_attention(1), Ok(Some(Attention::Dense)));
        assert_eq!(
            validate_attention(2),
            Ok(Some(Attention::Vsa { sparsity: 0.8 }))
        );
        assert!(validate_attention(3).is_err());

        assert_eq!(validate_upscale(0), Ok(0));
        assert_eq!(validate_upscale(2), Ok(2));
        assert!(validate_upscale(4).is_err()); // x4 outside the iPhone matrix
        assert!(validate_upscale(1).is_err());
        assert!(validate_upscale(3).is_err());
        assert!(validate_upscale(-2).is_err());
    }

    #[test]
    fn long_frames_are_9_plus_12k() {
        // Web UI lengths and their block counts (9 first, then 12/block).
        assert_eq!(validate_long_frames(165), Ok(14));
        assert_eq!(validate_long_frames(321), Ok(27));
        assert_eq!(validate_long_frames(477), Ok(40));
        assert_eq!(validate_long_frames(969), Ok(81));
        assert_eq!(validate_long_frames(9), Ok(1));
        assert_eq!(validate_long_frames(21), Ok(2));
        // 4n+1 clip lengths that are not 9+12k, and out-of-range values.
        for bad in [0, 8, 17, 49, 164, 166, 981, 1005] {
            assert!(validate_long_frames(bad).is_err(), "{bad}");
        }
        // Delivered total: 9 + 12*(blocks-1) == requested, latent = 3*blocks.
        for frames in [9u32, 165, 321, 477, 969] {
            let (g, blocks) = resolve_long_geometry(480, 272, frames).unwrap();
            assert_eq!(9 + 12 * (blocks - 1), frames as usize);
            assert_eq!(g.latent(), (3 * blocks, 34, 60));
        }
        assert!(resolve_long_geometry(481, 272, 165).is_err());
        assert!(resolve_long_geometry(480, 272, 49).is_err());
    }

    #[test]
    fn iphone_matrix_clip_and_long() {
        // Supported exactly.
        assert!(validate_matrix_clip(480, 272, 17, 0, 0).is_ok());
        assert!(validate_matrix_clip(480, 272, 33, 0, 2).is_ok());
        assert!(validate_matrix_long(CausalKind::SelfForcing, 320, 192, 165, 12, 3, 1, 0).is_ok());
        assert!(validate_matrix_long(CausalKind::SelfForcing, 320, 192, 477, 12, 3, 1, 2).is_ok());
        assert!(validate_matrix_long(CausalKind::SelfForcing, 480, 272, 321, 9, 3, 1, 0).is_ok());
        // Every desktop-range combination is rejected, not warned.
        for (w, h, f) in [(832, 480, 81), (480, 832, 33), (640, 352, 33), (480, 272, 49), (480, 272, 81)] {
            assert!(validate_matrix_clip(w, h, f, 0, 0).is_err(), "clip {w}x{h}x{f}");
        }
        assert!(validate_matrix_clip(480, 272, 33, 1, 0).is_err()); // dense
        assert!(validate_matrix_clip(480, 272, 33, 2, 0).is_err()); // vsa
        assert!(validate_matrix_clip(480, 272, 33, 0, 4).is_err()); // x4
        for (w, h, f, c) in [
            (640, 352, 165, 9),
            (320, 192, 969, 12),
            (480, 272, 477, 9),
            (480, 272, 165, 12), // wrong cache for size
            (320, 192, 165, 9),
        ] {
            assert!(validate_matrix_long(CausalKind::SelfForcing, w, h, f, c, 3, 1, 0).is_err(), "long {w}x{h}x{f} c{c}");
        }
        assert!(validate_matrix_long(CausalKind::SelfForcing, 320, 192, 165, 12, 0, 1, 0).is_err()); // sink
        assert!(validate_matrix_long(CausalKind::SelfForcing, 320, 192, 165, 12, 3, 0, 0).is_err()); // half-kv off
        assert!(validate_matrix_long(CausalKind::SelfForcing, 320, 192, 165, 12, 3, 1, 4).is_err()); // x4
    }

    #[test]
    fn memory_estimate_matches_audit_numbers() {
        // Smallest long config: sf4 weights + half-KV cache 0.53 GB +
        // cross-K/V 0.19 GB; total is a >1.7 GB floor.
        let weights = 837_162_584 + 22_642_902;
        let est = estimate_memory(true, 320, 192, 165, 12, true, weights);
        assert_eq!(est.kv_cache_bytes, 530_841_600);
        assert_eq!(est.cross_kv_bytes, 188_743_680);
        assert!(est.total_bytes > 1_700_000_000, "{}", est.total_bytes);
        // f32 cache doubles exactly.
        let full = estimate_memory(true, 320, 192, 165, 12, false, weights);
        assert_eq!(full.kv_cache_bytes, 2 * est.kv_cache_bytes);
        // 480x272 long cache (9 frames) is larger despite fewer frames.
        let big = estimate_memory(true, 480, 272, 165, 9, true, weights);
        assert_eq!(big.kv_cache_bytes, 846_028_800);
        assert!(big.total_bytes > est.total_bytes);
        // Clip has no K/V cache.
        let clip = estimate_memory(false, 480, 272, 33, 0, false, 877_080_928 + 22_642_902);
        assert_eq!(clip.kv_cache_bytes, 0);
    }

    #[test]
    fn cache_shape_rules() {
        assert_eq!(validate_cache(0, 3), Ok((12, 3))); // 0 = default 12
        assert_eq!(validate_cache(12, 3), Ok((12, 3)));
        assert_eq!(validate_cache(9, 3), Ok((9, 3))); // mobile 480x272
        assert_eq!(validate_cache(6, 3), Ok((6, 3))); // sink + one block
        assert!(validate_cache(5, 3).is_err());
        assert!(validate_cache(12, 10).is_err());
        assert!(validate_cache(65, 3).is_err());
    }
    #[test]
    fn iphone_matrix_longlive_matches_long() {
        // Same geometry/cache/sink/half-KV/upscale matrix as SFwan long.
        for (w, h, f, c) in [
            (320, 192, 165, 12),
            (320, 192, 321, 12),
            (320, 192, 477, 12),
            (480, 272, 165, 9),
            (480, 272, 321, 9),
        ] {
            assert!(
                validate_matrix_long(CausalKind::LongLive, w, h, f, c, 3, 1, 0).is_ok(),
                "longlive {w}x{h}x{f} c{c}"
            );
            assert!(
                validate_matrix_long(CausalKind::LongLive, w, h, f, c, 3, 1, 2).is_ok(),
                "longlive x2 {w}x{h}x{f} c{c}"
            );
        }
        for (w, h, f, c) in [
            (640, 352, 165, 9),
            (832, 480, 165, 9),
            (320, 192, 969, 12),
            (480, 272, 477, 9),
            (480, 272, 165, 12),
            (320, 192, 165, 9),
        ] {
            assert!(
                validate_matrix_long(CausalKind::LongLive, w, h, f, c, 3, 1, 0).is_err(),
                "longlive {w}x{h}x{f} c{c}"
            );
        }
        assert!(validate_matrix_long(CausalKind::LongLive, 320, 192, 165, 12, 0, 1, 0).is_err());
        assert!(validate_matrix_long(CausalKind::LongLive, 320, 192, 165, 12, 3, 0, 0).is_err());
        assert!(validate_matrix_long(CausalKind::LongLive, 320, 192, 165, 12, 3, 1, 4).is_err());
        // Error labels name the mode, so a LongLive rejection never reads
        // as an SFwan one (and vice versa).
        let err = validate_matrix_long(CausalKind::LongLive, 640, 352, 165, 9, 3, 1, 0)
            .unwrap_err();
        assert!(err.contains("longlive"), "{err}");
    }

    #[test]
    fn longlive_preset_is_the_self_forcing_rollout() {
        // Pinned longlive-rs (6b2d342) CausalConfig::longlive() mapped
        // onto fastwan's CausalConfig: identical block/schedule/cache
        // shape to self_forcing() at the same matrix cache. This is the
        // evidence that ll4 is a weights difference over the existing
        // causal path, not a separate model type.
        let ll = longlive_causal_config(12, 3, true).unwrap();
        let mut sf = CausalConfig::self_forcing();
        sf.cache_frames(12, 3);
        sf.half_kv = true;
        assert_eq!(ll.block_frames, 3);
        assert_eq!(ll.block_frames, sf.block_frames);
        assert_eq!(ll.cap_frames, sf.cap_frames);
        assert_eq!(ll.sink_frames, sf.sink_frames);
        assert_eq!(ll.timesteps, sf.timesteps);
        assert_eq!(ll.timesteps.len(), 4);
        assert_eq!(ll.half_kv, sf.half_kv);
        // 480x272 matrix cache (9) applies on top of the preset window.
        let ll9 = longlive_causal_config(9, 3, true).unwrap();
        assert_eq!((ll9.cap_frames, ll9.sink_frames), (9, 3));
        // The preset itself: 12-frame window, 3-frame sink.
        let preset = longlive_model::causal::CausalConfig::longlive();
        assert_eq!((preset.cap_frames, preset.sink_frames), (12, 3));
    }

    #[test]
    fn diagnostics_mode_codes() {
        assert_eq!(DiagMode::from_code(0), Ok(DiagMode::Clip));
        assert_eq!(DiagMode::from_code(1), Ok(DiagMode::Long));
        assert_eq!(DiagMode::from_code(2), Ok(DiagMode::LongLive));
        assert!(DiagMode::from_code(3).is_err());
        assert!(DiagMode::from_code(-1).is_err());
        assert_eq!(CausalKind::LongLive.label(), "longlive");
    }

}
