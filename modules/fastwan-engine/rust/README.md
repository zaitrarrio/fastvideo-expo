# fastwan-engine-ffi — on-device FastWan for the FastVideo Expo app

Rust crate (`staticlib` + `rlib`) exposing a small C ABI
([`include/fastwan_engine.h`](include/fastwan_engine.h)) over
[zaitrarrio/fastwan-rs](https://github.com/zaitrarrio/fastwan-rs) pinned at
rev `e04cd1401560518b094777a0d05cc5ead7c56f05` (verified main tip,
2026-12-14; the repo is **public**, so EAS can fetch the git dependencies
with no credentials), plus the LongLive 1.0 preset from
[zaitrarrio/longlive-rs](https://github.com/zaitrarrio/longlive-rs) pinned
at rev `6b2d342b1953d6a0a52339833a145721fd335096` (also public, verified
2026-12-14). Only `longlive-model`'s `CausalConfig::longlive()` preset is
consumed — it is field-for-field the Self-Forcing causal rollout
(3-frame blocks, 12-frame KV window, 3-frame sink, 4 DMD steps), and the
merged ll4 weights load through the existing `WanDit`/`CausalRollout`
path. The separate longlive-core/model/wgpu runtime is not linked. The Swift side downloads the weights, parses the
gallery embedding file, calls this library on a background queue, receives
packed RGB8 frames, and encodes the MP4. Nothing here does networking.

**iPhone support matrix only** (exactly the fastwan.dev mobile matrix;
desktop ranges are rejected with a clear error, not warned through):

| Mode | Variant | Sizes | Lengths | Cache / other |
|---|---|---|---|---|
| Clip (FastWan, 3-step DMD) | f4 only | 480×272 | 17/33 frames | attention auto (=dense), f16 off, half-KV n/a |
| Long (SFwan, Self-Forcing causal) | sf4 only | 320×192 | 165/321/477 frames | K/V cache 12 latent frames, sink 3, half-KV locked on |
| Long (SFwan) | sf4 only | 480×272 | 165/321 frames | K/V cache 9 latent frames, sink 3, half-KV locked on |
| LongLive 1.0 | ll4 only (merged LoRA, manifest file/bytes) | 320×192 | 165/321/477 frames | K/V cache 12 latent frames, sink 3, half-KV locked on |
| LongLive 1.0 | ll4 only | 480×272 | 165/321 frames | K/V cache 9 latent frames, sink 3, half-KV locked on |
| Upscale (all modes) | Real-ESRGAN realesr-animevideov3 | output = size ×2 | — | off or ×2 only; frames stream to MP4 one at a time |

Exclusions: local-engine/server modes, decode-only latents,
self-test/bench diagnostics, Save PNG/WebM, MemRoPE/History-Forcing
(no manifest variant), negative/CFG/i2v, re-prompt/extend, LongLive
mid-stream prompt switch (recache lives only in longlive-model's
rollout; fastwan's pinned `CausalRollout` has no recache — excluded,
not faked), Infinity-RoPE, TriAttention, LongLive 2.0 5B, Plug,
stories. LongLive 1.0 weights are CC BY-NC-SA; ll4 is the merged-LoRA
f4 file named by the weights manifest (never hardcoded here).

## SFwan crash analysis (build 8) — proven vs inferred

**Not claimed fixed until a phone retest passes.** This change adds
guardrails (matrix + clamping + native rejection), error surfacing, and
diagnostics; the root cause on hardware is still to be confirmed.

Proven (from code/audit):

- No FFI mismatch; `catch_unwind` covers `generate_long`; Swift handles
  errors. A native crash is therefore not an ABI/marshalling bug.
- TS defects: `halfKv` was sent in clip mode (validation throw with
  defaults), `attention` leaked clip → long (throw), and persisted
  settings were restored unvalidated. All three are fixed (strip
  irrelevant options; clamp persisted settings into the matrix).
- Build 8 shipped desktop ranges (i8/f16/si8/sf16, 832×480,
  640×352, 969f, ×4, f16 kernels, half-KV off) with warnings only.
  Those are now disabled in the UI with reasons and rejected by the TS
  bridge, Swift, and Rust.
- In pinned fastwan-wgpu (rev e04cd14), uncaptured-error and
  device-lost handlers are installed **only on wasm32**; `fault()`
  documents "browser only; natively wgpu panics", and readback uses
  `expect()`. The app now checks `fault()` after every step/block
  (future-proofing; natively it is always `None` today), surfaces panic
  payloads through the C ABI instead of a generic string, and cannot
  install its own handlers because fastwan-wgpu does not expose the
  device/queue. Fixing that properly needs an upstream fastwan-rs
  change (not done here; no upstream push).
- Half-KV silently did not engage if workgroup storage < 28,160 B
  (flash3 shared-memory requirement), doubling the cache. The engine
  now refuses before allocating, with kv_caps + the f32 estimate in
  the error, instead of silently doubling.

Inferred (ranked, needs phone evidence):

1. Native wgpu uncaptured error / device-lost panic or abort in the
   causal-only shaders (`kv_store`, `flash3_kv`) first compiled in long
   mode via wgpu→Metal on iOS — never phone-verified.
2. Jetsam: smallest sf4 long config is ≳1.7 GB resident by estimate
   (weights 0.84 + half-KV cache 0.53 @320×192 + cross-K/V 0.19 +
   workspace/decode); build 8's 480×272 default was ≳2.1 GB, with no
   increased-memory entitlement. The entitlement
   (`com.apple.developer.kernel.increased-memory-limit`) was requested
   in `app.json` and EAS build 9 failed signing: the provisioning
   profile does not include the Increased Memory Limit capability.
   It was reverted to ship; enabling it is a credential/profile gate
   (enable the capability on the App ID, regenerate the profile,
   re-add the entitlement), not a code fix.
3. Causal shader compile failure on the phone's Metal driver.

Diagnostics: the on-device panel shows the matrix selection, cache
shape, and memory estimate, plus the native diagnostics line (adapter,
limits, kv_caps, fault, estimate) emitted before generation allocates
and persisted across relaunch — read it back after any crash.

## Route chosen: native wgpu (wgpu → Metal on iOS), no upstream patch

Two native options were evaluated against the pinned source:

**`fastwan-wgpu` native — chosen.** It already runs natively (Vulkan /
Metal / DX12) with synchronous construction (`Wgpu::with_options`, non-wasm)
and blocking readback (`download`, `download_rgba8`, `sync`), which is
exactly what a blocking C ABI needs. Its only `cfg` gates are
`target_arch = "wasm32"` (canvas + async readback); there is no
`target_os` gating in `fastwan-core`, `fastwan-model`, or `fastwan-wgpu`,
so nothing in the pinned tree needs widening for iOS. The same backend and
kernels already run the full DiT + TAEHV on phones in the browser
(`fastwan-web` mobile mode); native wgpu on iOS drives Metal directly
instead of going through a WebGPU webview, per the standing decision.
Dependencies are plain crates.io (`wgpu 30`, `pollster`, `bytemuck`,
`half`, `memmap2`, `safetensors`, `thiserror`, plus `rayon` via
`fastwan-cpu`, which `fastwan-model` depends on).

**`fastwan-metal` — not chosen.** It is `cfg(target_os = "macos")` only:
on every other target it compiles a stub whose `new()` reports that Metal
requires macOS, and the `metal` crate dependency itself is declared under
`cfg(target_os = "macos")`. Using it on iOS would require an upstream
patch (widen both cfgs to `any(macos, ios)`, then audit the imp for
macOS-only Metal API — e.g. `MTLLanguageVersion::V2_4` shader compilation
and `StorageModeShared` assumptions — with no way to test the audit from
this Linux VM). That is strictly more surgery and more risk than wgpu for
the same GPU. If wgpu-on-Metal performance or watchdog behaviour proves
inadequate on a real phone, revisiting fastwan-metal with that patch is
the fallback; it is not needed to get generation running.

**No `[patch]`, no `fastwan-rs-ios.patch`** — the design needs zero changes
to fastwan-rs. If the first real `cargo check --target aarch64-apple-ios`
(see Verification status) turns up a dependency that does not compile for
iOS, that finding, not a guess, is what would justify an upstream patch.

## ABI summary (authoritative version: the header)

```c
void *fw_engine_create(const char *dit_path, const char *tae_path,
                       char *err_buf, size_t err_len);   // legacy wrapper
void *fw_engine_create2(const char *dit_path, const char *tae_path,
                        const char *upscaler_path, /* NULL = none */
                        int f16_mode, /* 0 off, 1 on, 2 attn-only */
                        char *err_buf, size_t err_len);
int fw_engine_generate(handle, embeds, len, seq, seed, w, h, frames, steps,
                       ctx, progress, frame, cancel, err, err_len);
                       // legacy clip wrapper: dense, no upscale
int fw_engine_generate2(handle, embeds, len, seq, seed, w, h, frames,
                        attention, /* 0 auto, 1 dense, 2 vsa (0.8) */
                        upscale,   /* 0, 2, 4 */
                        ctx, progress, frame, cancel, err, err_len);
int fw_engine_generate_long(handle, embeds, len, seq, seed, w, h, frames,
                            cache_frames, sink_frames, half_kv, upscale,
                            ctx, progress, frame, cancel, err, err_len);
int fw_engine_generate_longlive(handle, embeds, len, seq, seed, w, h, frames,
                                cache_frames, sink_frames, half_kv, upscale,
                                ctx, progress, frame, cancel, err, err_len);
                                // same contracts; LongLive preset/labels
int fw_engine_diagnostics(handle, long_mode, /* 0 clip, 1 long, 2 longlive */
                          w, h, frames, cache_frames,
                          out, out_len, err, err_len);
void fw_engine_destroy(void *handle);
```

- `fw_engine_create{,2}` memory-maps the safetensors files
  (`SafetensorsDir::open`), uploads weights to the GPU, and drops the maps;
  afterwards only device weights are resident. Stored-quantized DiT
  tensors (`.weight.q4` / int8) load exactly as stored (the loader's
  stored format overrides the requested `WeightQuant::Native`); the rest
  load f16-packed. A DiT whose shapes are not FastWan 1.3B is rejected.
  The upscaler loads only when a path is passed; requesting upscale
  without it is an error.
- Return codes: `0` ok, `1` cancelled, `2` invalid argument, `3` engine
  error. Failures also write a NUL-terminated UTF-8 message to `err_buf`.
- Clip: width/height multiples of 16, frames `4n+1`, 3 DMD steps fixed
  (ladder `[1000, 757, 522]`; the legacy entry point takes steps 0/3).
  Attention auto = VSA sparsity 0.8 only at ≥81 frames on a VSA
  checkpoint, dense otherwise (the engine's own rule).
- Long/LongLive: width/height multiples of 16, frames `9 + 12k` within 9..969
  (blocks of 3 latent frames decode to 9 pixel frames first, then
  12/block, totalling exactly `frames`), `cache_frames` 0 = default 12,
  cache must hold sink + one block, `half_kv` stores the cache 16-bit
  where supported. Mirrors fastwan-web `run_long` synchronously,
  including its binding pre-checks (one-block plan + one cache layer).
- Upscale: decoded RGB frames run through Real-ESRGAN **one frame at a
  time** (the web engine's mobile batch; native MP4 streaming bounds
  memory by one frame, so ×4 is offered with a UI memory warning rather
  than the web's ×2 phone cap). ×2 is the ×4 net + 2×2 box filter.
  A one-frame binding pre-check refuses un-bindable sizes up front.
- Frames arrive via `frame_cb` one at a time, packed RGB8 row-major
  (dims include any upscale, index `0..frames-1`); the pointer is valid
  only during the callback. Progress phases: `"prepare"`, `"denoise"`,
  `"decode"` (clip), `"block"` (long, per block), `"done"`, monotonic
  in `[0, 1]`.
- Cancellation: set `*cancel_flag` non-zero from any thread. Clip stops
  at the next step/chunk boundary and returns `1` (caller discards).
  Long/LongLive checks only between blocks: the current block finishes, its
  frames are delivered, then `1` is returned with the partial video in
  the caller's hands (caller keeps it). All calls block; use a
  background queue, one handle per concurrent generation.

## Prompt embedding shape (exact)

Confirmed from `fastwan-web`'s `read_embeds` + `WanConfig::fastwan_1_3b`
(`text_dim = 4096`, `text_len = 512`) and the live gallery files:

- Gallery safetensors holds one tensor (name contains `"embed"`) of shape
  **`[seq_len, 4096]`, dtype F16** little-endian, row-major. `seq_len` is
  the UMT5 token count, variable per prompt (verified example: 33 tokens,
  270,592-byte file = 256-byte header + 33×4096×2 payload).
- Swift parses the safetensors and passes the raw f16 payload as
  `embeds_f16` with `embeds_len = seq_len * 4096` and that `seq_len`
  (`1 <= seq_len <= 512`). **No attention mask exists.**
- Rust converts f16 → f32 and **zero-pads rows `seq_len..512`**, producing
  the `[512, 4096]` f32 tensor `WanDit::prepare_prompt` asserts on. The
  DiT attends to the padded zero rows — identical to the web engine. Do
  not pre-pad in Swift and do not inflate `seq_len`.

## Mobile memory settings (from `fastwan-web` `mobile: true`)

| Setting | Value | Why |
|---|---|---|
| `WgpuOptions.submit_every` | 8 dispatches | No single command buffer runs long enough to trip the iOS GPU watchdog. |
| FFN chunk | `min(plan.ffn_chunk, 1024)` tokens | FFN hidden state 1024×8960 f32 ≈ 35 MiB instead of the full-token buffer. |
| TAEHV chunk | 1 latent frame (clip); 1 block = 3 latent frames (long, from device latent) | Halves clip decoder peak vs 2; chunking does not change frames (MemBlock state carries across). |
| Buffer pool | `trim_pool()` after each run | Frees recycled activation buffers between runs. |
| Binding check | `plan().largest_binding` (+ cache layer / upscale frame) vs device `max_binding()` | Refuses un-bindable sizes before denoising, with the limits in the error. |
| f16 math kernels | off only (matrix; create rejects otherwise) | Weights are still f16/quantized; the optional `shader-f16` math path stays off until phone-verified. |
| Attention (clip) | auto only (matrix) | Auto resolves to dense at 17/33f, including via the legacy entry point. |
| Half-KV (long/LongLive) | locked on; refusal if kv_caps says unavailable | 16-bit K/V cache halves cache memory. Silent f32 fallback (double memory) is refused pre-allocation with the estimate. |
| Upscale batch | 1 frame | Web mobile batch; bounds upscale memory by one frame at any length. |

## Building the staticlib for iOS

On a Mac (or EAS macOS worker) with Rust installed:

```bash
rustup target add aarch64-apple-ios aarch64-apple-ios-sim
cd modules/fastwan-engine/rust
CARGO_TARGET_DIR=$PWD/target cargo build --release --target aarch64-apple-ios
# -> target/aarch64-apple-ios/release/libfastwan_engine_ffi.a
CARGO_TARGET_DIR=$PWD/target cargo build --release --target aarch64-apple-ios-sim
# -> target/aarch64-apple-ios-sim/release/libfastwan_engine_ffi.a
```

Package both slices as an XCFramework for the Expo module to vendor/link:

```bash
xcodebuild -create-xcframework \
  -library target/aarch64-apple-ios/release/libfastwan_engine_ffi.a \
  -headers include \
  -library target/aarch64-apple-ios-sim/release/libfastwan_engine_ffi.a \
  -headers include \
  -output FastwanEngineFFI.xcframework
```

Notes:

- Link system frameworks wgpu's Metal backend needs: `Metal`,
  `QuartzCore`, `Foundation`, `CoreGraphics` (and `libSystem`, `libc++`
  via the usual Swift link). If the podspec/XCFramework link step reports
  undefined symbols, they will name the missing framework.
- The staticlib is large (wgpu + Naga shader compiler). `strip` the final
  app binary as usual; do not strip the `.a` before linking.
- Keep `CARGO_TARGET_DIR` under the workspace/home volume, not `/tmp`
  (small tmpfs on some builders).
- EAS: either vendor the built XCFramework in the module, or run the cargo
  build in a config-plugin/`eas-build-pre-install` step on the macOS
  worker. Vendoring is simpler and reproducible; rebuild when the pinned
  rev changes.

## Verification status

Verified on the authoring Linux VM (no Xcode): `cargo test` (pure-logic
unit tests: embedding shape, zero-padding, clip/long geometry, cache
shape, f16/attention/upscale selectors, error-buffer truncation),
`cargo check` (host), and `cargo check --target aarch64-apple-ios`
(check-only; linking needs the Apple SDK). See the commit message /
task report for the exact numbers from the run that landed this.

Gate before trusting this on device:

```bash
cd modules/fastwan-engine/rust
cargo test
cargo check --target aarch64-apple-ios
cargo build --release --target aarch64-apple-ios   # on a Mac / EAS worker
```

Then: link into the Expo module, load real weights on a phone, generate
clip + long + LongLive from a gallery embedding (sf4 and ll4
320×192×165 upscale off first, then step up; with/without ×2 upscale,
and a stopped causal run), and compare against the web engine's output
for the same seed/embedding. **On-device generation is not claimed
working until that phone check passes.**

## Known gaps

- No VAE decoder, no on-device LoRA loading (ll4 is merged offline),
  no MemRoPE/History-Forcing, no negative/CFG/i2v, no
  re-prompt/extend, no LongLive prompt-switch recache — see the
  exclusions at the top.
- Clip step count is fixed at 3 by the DMD schedule; long is 4
  forwards/block. The ABI rejects other counts.
- f16 kernels default off; on/attn-only are exposed to measure on
  device, not defaults to flip blind.
- Cancellation granularity is one DMD step / TAEHV chunk (clip) or one
  causal block (long/LongLive — by design, so Stop keeps whole blocks).
- Peak memory on device is unmeasured; the preflight estimate is a
  floor (smallest long config ≳1.7 GB). Native iOS jetsam limits and
  the increased-memory entitlement are the real test — phone retest
  required, starting sf4 320×192×165 upscale off.
- One engine handle is not thread-safe for concurrent generation; the
  Swift side serializes on one queue.
