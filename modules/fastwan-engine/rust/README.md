# fastwan-engine-ffi — on-device FastWan for the FastVideo Expo app

Rust crate (`staticlib` + `rlib`) exposing a small C ABI
([`include/fastwan_engine.h`](include/fastwan_engine.h)) over
[zaitrarrio/fastwan-rs](https://github.com/zaitrarrio/fastwan-rs) pinned at
rev `e04cd1401560518b094777a0d05cc5ead7c56f05` (verified main tip,
2026-12-14; the repo is **public**, so EAS can fetch the git dependencies
with no credentials). The Swift side downloads the weights, parses the
gallery embedding file, calls this library on a background queue, receives
packed RGB8 frames, and encodes the MP4. Nothing here does networking.

Defaults: **480×272×33 frames, 3 DMD steps, TAEHV decode**, dense attention.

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
                       char *err_buf, size_t err_len);
int fw_engine_generate(void *handle, const uint16_t *embeds_f16,
                       size_t embeds_len, uint32_t seq_len, uint64_t seed,
                       uint32_t width, uint32_t height, uint32_t frames,
                       uint32_t steps, void *ctx,
                       fw_progress_cb progress_cb, fw_frame_cb frame_cb,
                       volatile int *cancel_flag,
                       char *err_buf, size_t err_len);
void fw_engine_destroy(void *handle);
```

- `fw_engine_create` memory-maps both safetensors files
  (`SafetensorsDir::open`), uploads weights to the GPU, and drops the maps;
  afterwards only device weights are resident. The f4 DiT file's stored
  `.weight.q4` tensors load as Q4 exactly as stored (the loader's stored
  format overrides the requested `WeightQuant::Native`); non-block linears
  load f16-packed. A DiT whose shapes are not FastWan 1.3B is rejected.
- Return codes: `0` ok, `1` cancelled, `2` invalid argument, `3` engine
  error. Failures also write a NUL-terminated UTF-8 message to `err_buf`.
- `width`/`height`/`frames`/`steps` = 0 → 480/272/33/3. Width/height must
  be multiples of 16, frames `4n+1`, steps must be 0 or 3 (fixed DMD ladder
  `[1000, 757, 522]`; other counts are rejected, not approximated).
- Frames arrive via `frame_cb` one at a time, packed RGB8 row-major
  (`width*height*3` bytes, index `0..frames-1`); the pointer is valid only
  during the callback. Progress phases: `"prepare"`, `"denoise"` (per
  completed step), `"decode"`, `"done"`, monotonic in `[0, 1]`.
- Cancellation: set `*cancel_flag` non-zero from any thread; generation
  stops at the next step/chunk boundary and returns `1`. All calls block;
  use a background queue, one handle per concurrent generation.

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
| TAEHV chunk | 1 latent frame | Halves decoder peak vs 2; chunking does not change frames (MemBlock state carries across). |
| Buffer pool | `trim_pool()` after each run | Frees recycled activation buffers between clips. |
| Binding check | `plan().largest_binding` vs device `max_binding()` | Refuses un-bindable sizes before denoising, with the limits in the error. |
| f16 math kernels | off (web default) | Weights are still f16/Q4; only the optional `shader-f16` math path is off until measured on device. |
| Attention | dense, explicitly | VSA is opt-in upstream and duplicates subjects at this size. |

`half_kv` from the web mobile mode only affects the long-video causal
path, which this ABI does not expose.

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

**Not yet compiled.** This crate was authored on a Linux VM with no Xcode,
and the cloned fastwan-rs tree tripped the environment's execution-risk
check, so building/testing the upstream code here was blocked pending the
user's explicit go-ahead. The API usage above was verified by reading the
pinned source (signatures for `Wgpu::with_options`, `WanDit::load_with`,
`TaeHv::load`/`launch_chunk`/`Chunk::dims`, `DmdSchedule::step_args`,
`plan`, `SafetensorsDir::open`/`wan_config`, `Backend` ops). Unit tests for
the pure logic (embedding shape validation, zero-padding, geometry rules,
error-buffer truncation) are in `src/lib.rs` but have not been run.

Gate before trusting this on device, in order:

```bash
cd modules/fastwan-engine/rust
cargo test                                   # pure-logic unit tests (host)
cargo check                                  # host
cargo check --target aarch64-apple-ios       # iOS compile gate (check-only;
                                             # linking needs the Apple SDK)
cargo build --release --target aarch64-apple-ios   # on a Mac / EAS worker
```

Then: link into the Expo module, load the real f4 + TAEHV weights on a
phone, generate 480×272×33 from a gallery embedding, and compare against
the web engine's output for the same seed/embedding. **On-device
generation is not claimed working until that phone check passes.**

## Known gaps

- No long-video/causal mode, no upscaler, no VAE decoder, no LoRA — clip
  generation only, matching the app's current need.
- Step count is fixed at 3 by the DMD schedule; the ABI rejects others.
- f16 math kernels off; enabling them (`WgpuOptions.f16`) is a one-line
  change to measure on device, not a default to flip blind.
- Cancellation granularity is one DMD step / one TAEHV chunk; a step at
  480×272×33 is the longest uninterruptible unit.
- Peak memory on device (weights ≈ 0.9 GB f4 DiT + activations) is
  unmeasured; the mobile settings above are the web engine's proven phone
  settings, but native iOS jetsam limits are the real test.
- One engine handle is not thread-safe for concurrent generation; the
  Swift side should serialize on one queue.
