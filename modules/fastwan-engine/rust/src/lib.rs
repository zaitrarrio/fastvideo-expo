//! C ABI for on-device FastWan generation; see `include/fastwan_engine.h`
//! for the contract the Swift side builds against and `README.md` for the
//! route choice (native wgpu -> Metal on iOS) and build instructions.
//!
//! The generation loop mirrors `fastwan-web`'s mobile `run()` (same mobile
//! memory settings), but synchronous: native wgpu has blocking readback, so
//! there is no async plumbing, and cancellation/progress/frame delivery are
//! plain callbacks between DMD steps and TAEHV chunks.

use fastwan_core::{
    config::{TaeConfig, WanConfig},
    plan::{plan, Device},
    quant::WeightQuant,
    rng::Rng,
    weights::SafetensorsDir,
    Backend, DmdSchedule, Geometry,
};
use fastwan_model::{Attention, TaeHv, WanDit};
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
/// 1024 tokens, TAEHV one latent frame per chunk. (`half_kv` in the web
/// engine only affects the long-video causal path, which this ABI does not
/// expose; the clip path has no K/V cache to halve.)
const MOBILE_SUBMIT_EVERY: usize = 8;
const MOBILE_FFN_CHUNK: usize = 1024;
const MOBILE_TAE_CHUNK: usize = 1;

const DEFAULT_WIDTH: u32 = 480;
const DEFAULT_HEIGHT: u32 = 272;
const DEFAULT_FRAMES: u32 = 33;
const DEFAULT_STEPS: u32 = 3;

pub struct Engine {
    be: Wgpu,
    dit: WanDit<Wgpu>,
    tae: TaeHv<Wgpu>,
    cfg: WanConfig,
    tcfg: TaeConfig,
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
    fn create(dit_path: &Path, tae_path: &Path) -> Result<Self, String> {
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
        // f16 math kernels stay OFF, matching fastwan-web's default when the
        // page does not request them; weights are still stored f16/Q4.
        let opts = WgpuOptions {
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

        be.sync();
        Ok(Self {
            be,
            dit,
            tae,
            cfg,
            tcfg,
        })
    }

    fn generate(
        &self,
        embeds_f16: &[u16],
        seq_len: u32,
        seed: u64,
        width: u32,
        height: u32,
        frames: u32,
        steps: u32,
        cb: &Callbacks,
    ) -> Result<(), (c_int, String)> {
        let invalid = |m: String| (FW_ERR_INVALID_ARGUMENT, m);
        validate_embeds(embeds_f16.len(), seq_len).map_err(invalid)?;
        let (g, _steps) = resolve_geometry(width, height, frames, steps).map_err(invalid)?;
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
            // Dense attention explicitly: VSA is opt-in upstream and
            // duplicates subjects at this size (see fastwan-rs PR #25).
            let ws = self
                .dit
                .workspace(be, g.latent(), ffn_chunk, Some(Attention::Dense));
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
            let frame_bytes = w * h * 3;
            for i in 0..count {
                cb.frame(
                    &rgb[i * frame_bytes..(i + 1) * frame_bytes],
                    w as u32,
                    h as u32,
                    delivered,
                );
                delivered += 1;
            }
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

/// See `include/fastwan_engine.h`.
#[no_mangle]
pub extern "C" fn fw_engine_create(
    dit_path: *const c_char,
    tae_path: *const c_char,
    err_buf: *mut c_char,
    err_len: usize,
) -> *mut c_void {
    let result = std::panic::catch_unwind(|| -> Result<Engine, String> {
        let dit = path_arg(dit_path, "dit_path")?;
        let tae = path_arg(tae_path, "tae_path")?;
        Engine::create(dit, tae)
    });
    match result {
        Ok(Ok(engine)) => Box::into_raw(Box::new(engine)) as *mut c_void,
        Ok(Err(msg)) => {
            write_err(err_buf, err_len, &msg);
            std::ptr::null_mut()
        }
        Err(_) => {
            write_err(err_buf, err_len, "panic while creating the engine");
            std::ptr::null_mut()
        }
    }
}

/// See `include/fastwan_engine.h`.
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
    // SAFETY: handle came from fw_engine_create and the caller keeps it
    // alive and unshared for the call; embeds_f16 holds embeds_len u16s.
    let engine = unsafe { &*(handle as *const Engine) };
    let embeds = unsafe { std::slice::from_raw_parts(embeds_f16, embeds_len) };
    let cb = Callbacks {
        ctx,
        progress: progress_cb,
        frame: frame_cb,
        cancel_flag,
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.generate(embeds, seq_len, seed, width, height, frames, steps, &cb)
    }));
    match result {
        Ok(Ok(())) => FW_OK,
        Ok(Err((code, msg))) => {
            write_err(err_buf, err_len, &msg);
            code
        }
        Err(_) => {
            write_err(err_buf, err_len, "panic during generation");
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
    // SAFETY: handle came from fw_engine_create and is destroyed once.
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
}
