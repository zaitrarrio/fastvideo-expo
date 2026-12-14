# fastwan-engine (local Expo module)

On-device FastWan2.1-T2V-1.3B (clip) + Self-Forcing Wan2.1-T2V-1.3B
(long causal) + LongLive 1.0 (Wan2.1-T2V-1.3B + rank-256 LoRA merged,
ll4) video generation for the FastVideo app, with optional
Real-ESRGAN ×2 upscaling: a Rust staticlib engine (in `rust/`) driven
from Swift through the Expo Modules API, with weights downloaded on
first use. **iPhone support matrix only** — exactly the mobile matrix
fastwan.dev offers on phones, not desktop ranges:

| Mode | Variant | Sizes | Lengths | Cache / other |
|---|---|---|---|---|
| Clip (FastWan, 3-step DMD) | f4 only | 480×272 | 17/33 frames | attention auto (=dense), f16 off, half-KV n/a |
| Long (SFwan, Self-Forcing causal) | sf4 only | 320×192 | 165/321/477 frames | K/V cache 12 latent frames, sink 3, half-KV locked on |
| Long (SFwan) | sf4 only | 480×272 | 165/321 frames | K/V cache 9 latent frames, sink 3, half-KV locked on |
| LongLive 1.0 | ll4 only | 320×192 | 165/321/477 frames | K/V cache 12 latent frames (12-frame window), sink 3, half-KV locked on |
| LongLive 1.0 | ll4 only | 480×272 | 165/321 frames | K/V cache 9 latent frames, sink 3, half-KV locked on |
| Upscale (all modes) | Real-ESRGAN realesr-animevideov3 | output = size ×2 | — | off or ×2 only; frames stream to MP4 one at a time |

Everything outside the matrix (i8/f16/si8/sf16, other sizes/lengths,
×4, attention dense/vsa, f16 kernels, half-KV off) is disabled in the
app UI with reasons, clamped out of persisted settings, and rejected
by the TS bridge, Swift, and Rust with a clear error. Irrelevant
cross-mode options (`halfKv` in clip, `attention` in long/LongLive)
are stripped instead of throwing (a proven build-8 defect). LongLive
1.0 is a real on-device mode (`longlive`/`ll4`): its preset comes from
pinned longlive-rs (`CausalConfig::longlive()`, rev 6b2d342, public
repo) and is field-for-field the Self-Forcing causal rollout, so the
merged ll4 weights run the existing `WanDit`/`CausalRollout` path on
fastwan-wgpu — no second runtime stack, no on-device LoRA loader.
SFwan weights are Self-Forcing and are never labelled LongLive (and
vice versa: sf4 in LongLive mode and ll4 in long mode both reject).
The ll4 file name and byte size are read from the weights manifest at
runtime, never hardcoded; until `variants.ll4` is published at
weights.fastwan.dev/v1/ (causal + mobile), prepareWeights for ll4
fails with that exact message. Licence: CC BY-NC-SA.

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

Exclusions: local-engine/server modes, decode-only latents,
self-test/bench diagnostics, Save PNG/WebM (MP4 save/share exists),
MemRoPE/History-Forcing (no manifest variant), negative/CFG/i2v (do not
exist), long re-prompt/extend (does not exist), LongLive mid-stream
prompt switch (recache exists only in longlive-model's rollout, which
retains clean latent history; fastwan's pinned `CausalRollout` exposes
no recache, so it is excluded rather than faked), Infinity-RoPE,
TriAttention, LongLive 2.0 5B, Plug, stories.
**iOS only in v1** — Android registers a stub that reports
`available: false` and rejects every operation; nothing fakes success.

No config plugin and no `app.json` entry are needed: Expo Autolinking
discovers local modules in `./modules/` (SDK 58 default
`nativeModulesDir`) via `expo-module.config.json`. A development or
production build is required — Expo Go does not include this module.

## Layout

```
modules/fastwan-engine/
  index.ts                     re-exports the TS bridge
  src/index.ts                 TS bridge (public API, see below)
  src/manifest.ts              pure manifest/gallery parsing + validation (unit-tested)
  src/__tests__/manifest.test.mjs
  expo-module.config.json      autolinking: apple + android module classes
  package.json
  ios/
    FastwanEngine.podspec      links the Rust staticlib (see below)
    FastwanEngine.h            public header; imports rust/include/fastwan_engine.h
    FastwanEngineRustFallback.h  ABI declarations used only if rust/ is absent
    FastwanEngineModule.swift  Expo module definition (Name "FastwanEngine")
    FastwanEngineCore.swift    storage, downloads, gallery, safetensors parsing
    FastwanGenerate.swift      generation orchestration + Rust C callbacks
    FastwanVideoEncoder.swift  RGB8 frames -> H.264 MP4 (AVAssetWriter, 16 fps)
    FastwanDownloader.swift    URLSession downloads with progress
  android/                     stub module (available: false)
  scripts/build-rust-ios.sh    cargo build + stage libfastwan_engine.a
  rust/                        Rust engine crate (separate owner; do not edit here)
```

## TS bridge API (`src/index.ts`)

```ts
isNativeAvailable(): boolean
getWeightsState(variant = 'f4', includeUpscaler = false):
  Promise<{ status: 'missing'|'partial'|'ready', variant, ditBytes, taeBytes,
    upscalerBytes, expectedDitBytes, expectedTaeBytes, expectedUpscalerBytes,
    includeUpscaler }>
prepareWeights(options?: { variant?, includeUpscaler? },
  onProgress?: (p: { phase, fraction, downloadedBytes, totalBytes }) => void): Promise<void>
listGallery(): Promise<Array<{ id: string, prompt: string }>>
generateOnDevice(opts: { galleryId?: string, embedsBase64?: string, seqLen?: number,
    seed, width, height, frames, steps,
    variant?: 'f4'|'sf4'|'ll4', mode?: 'clip'|'long'|'longlive', // iPhone matrix only
    upscale?: 0|2, attention?: 'auto',
    f16Mode?: 'off'|'on'|'attn-only', halfKv?: boolean },
  onProgress?: (p: { phase, fraction }) => void):
  Promise<{ videoUri: string, framesWritten: number, stopped: boolean }>
cancelGenerate(): Promise<void>  // clip: discard; long: stop, keep partial
```

- Import from the app as `../../modules/fastwan-engine` (relative path).
- `isNativeAvailable()` is false in Expo Go, on web, and on Android (v1).
  In that state `getWeightsState()` reports `missing` with the expected
  sizes, `listGallery()` still works by fetching the public manifest +
  gallery JSON, `cancelGenerate()` is a no-op, and
  `prepareWeights()` / `generateOnDevice()` reject with a clear error.
- Progress callbacks are implemented over native events
  (`onWeightsProgress`, `onGenerateProgress`); the wrapper subscribes
  before the call and unsubscribes when it settles. Events are throttled
  natively (≥0.5% / ≥1% fraction change or ≥250 ms).
- `generateOnDevice` requires exactly one of `galleryId` (an `id` from
  `listGallery()`, i.e. the embed file name) or `embedsBase64` (raw
  little-endian f16, `seqLen × 4096`; `seqLen` is derived from the byte
  length when omitted). Gallery embeds are the same UMT5 family for
  LongLive, so gallery prompts are reused as-is; custom prompts use
  the same encoder endpoint. Matrix only: clip f4 480×272 17/33f;
  long sf4 / LongLive ll4 320×192 165/321/477f or 480×272 165/321f,
  half-KV locked on, upscale off/×2, attention auto, f16 off.
  Outside-matrix rejects; irrelevant cross-mode options are stripped.
  It resolves with a `file://` URI to an MP4 in app storage (encoder
  dims include any upscale), the frames written, and `stopped`
  (long/LongLive Stop kept a partial video). It rejects on
  missing weights, unknown gallery id, encoder/engine failure, or clip
  cancellation.

## Weights and gallery (download on first use, never bundled)

Base URL `https://weights.fastwan.dev/v1/` (verified live 2026-12-14):

- `manifest.json` — all variants (`f4` 877,080,928 B `mobile: true`,
  `i8` 1,562,717,184 B, `f16` 2,979,733,280 B, `sf4` 837,162,584 B
  `causal/mobile: true`, `si8` 1,489,624,408 B `causal`, `sf16`
  2,838,076,944 B `causal`), `tae` (`taew2_1.safetensors`, 22,642,902
  bytes), and `upscaler` (`realesr-animevideov3.safetensors`, 2,490,032
  bytes, `scale: 4`). Extra keys (`label`/`name`/`causal`/`mobile`) are
  tolerated by both parsers. The manifest carries no hash, so integrity
  is exact byte-size verification against the live manifest.
- **LongLive integration point:** publish `variants.ll4` in that same
  manifest as one merged f4 safetensors with `causal: true`,
  `mobile: true`, and its real `file`/`bytes`. Nothing in the app
  hardcodes the ll4 file name or size: TS (`EXPECTED_VARIANTS.ll4` is a
  0-byte sentinel, `VARIANT_BYTES.ll4` is null), Swift (ll4 is a
  manifest-only variant, no fallback table entry), and Rust (weights
  load by path) all resolve it from the manifest at download time.
  `prepareWeights({variant: 'll4'})` validates the entry's
  causal/mobile flags before downloading; before publication it fails
  naming the missing `variants.ll4` entry.
- `gallery/gallery.json` — `{ prompts: [{ prompt, tokens, file }] }`,
  16 prompts. Embeddings are per-prompt safetensors files under
  `gallery/` (~4.3 MB total), each holding one F16 `prompt_embeds`
  tensor of shape `[tokens, 4096]`.

`prepareWeights({ variant, includeUpscaler })` fetches and caches the
manifest + gallery JSON, then downloads that variant's DiT, TAE, the
upscaler when requested, and all 16 embed files into
`Application Support/fastwan/` (`weights/`, `gallery/`, `videos/`),
excluded from iCloud backup. Already-complete files are skipped
(size-verified for weights; safetensors-header-validated for embeds).
Wrong-size or corrupt files are deleted and re-downloaded; downloads land
in a temporary location and are only moved into place complete, so a
failed download never leaves a partial file at the destination (v1 does
not use URLSession resume data — an interrupted 877 MB download restarts;
that is the honest tradeoff until resume is added). Variant files coexist under their manifest names. Generated videos are
written to `videos/fastwan-<variant>-<epoch>-<seed>[-x2|-x4].mp4` and
deleted on failure or clip cancellation (a stopped long run keeps its
partial MP4). If `generateOnDevice` is called with a gallery id whose
embed file is not cached yet, that single file is downloaded on demand.

## Rust engine ABI (contract with `rust/`)

Swift calls the C ABI declared in `rust/include/fastwan_engine.h` when
present, imported through `ios/FastwanEngine.h` (the pod's public header,
so Swift sees the declarations without a bridging header). The same
contract is mirrored in `ios/FastwanEngineRustFallback.h`:

```c
typedef void (*fw_progress_cb)(void *ctx, float progress, const char *phase);
typedef void (*fw_frame_cb)(void *ctx, const uint8_t *rgb, uint32_t width,
                            uint32_t height, uint32_t frame_index);

void *fw_engine_create(const char *dit_path, const char *tae_path,
                       char *err_buf, size_t err_len);   // legacy wrapper
void *fw_engine_create2(const char *dit_path, const char *tae_path,
                        const char *upscaler_path /* or NULL */,
                        int f16_mode /* 0 off, 1 on, 2 attn-only */,
                        char *err_buf, size_t err_len);
int fw_engine_generate(...);        // legacy clip: auto attention, no upscale
int fw_engine_generate2(handle, embeds, len, seq, seed, w, h, frames,
                        attention /* 0 auto, 1 dense, 2 vsa */, upscale,
                        ctx, progress, frame, cancel, err, err_len);
int fw_engine_generate_long(handle, embeds, len, seq, seed, w, h, frames,
                            cache_frames, sink_frames, half_kv, upscale,
                            ctx, progress, frame, cancel, err, err_len);
int fw_engine_generate_longlive(handle, embeds, len, seq, seed, w, h, frames,
                                cache_frames, sink_frames, half_kv, upscale,
                                ctx, progress, frame, cancel, err, err_len);
int fw_engine_diagnostics(handle, long_mode, /* 0 clip, 1 long, 2 longlive */
                          w, h, frames, cache_frames,
                          out, out_len, err, err_len);
void fw_engine_destroy(void *handle);
```

Semantics the Swift side relies on:

- `embeds_len` is the number of f16 elements (`seq_len * 4096`),
  `1 <= seq_len <= 512`; the engine zero-pads rows to 512 internally.
- Clip geometry: width/height multiples of 16, frames `4n+1`, 3 DMD
  steps fixed. Long/LongLive geometry: multiples of 16, frames `9 + 12k` within
  9..969, cache must hold sink + one 3-latent-frame block. Upscale is
  0/2/4 and errors when no upscaler weights were loaded. The TS bridge,
  Swift, and Rust all validate this.
- `frame_cb` receives packed RGB8 once per frame in order (dims already
  include any upscale; pointer valid only during the call) and returns
  void; to abort (e.g. encoder failure) Swift sets the cancel flag and
  reports the real cause itself.
- `cancel_flag` is polled by the engine; the caller sets it to 1 from
  another thread (`cancelGenerate()`). Clip stops at the next
  step/chunk and Swift discards the partial. Long checks only between
  blocks: the current block finishes and is delivered, then
  `FW_ERR_CANCELLED` returns and Swift finalizes the partial MP4
  (`stopped: true`) when ≥1 frame was written.
- Progress phases: `loading`, `diagnostics` (native adapter limits +
  kv_caps + memory estimate, before allocation), `preflight`,
  `prepare`, `denoise`, `decode` (clip), `block` (long, per completed
  block), `encoding`, `ready`/`done`.
- Return codes: `FW_OK` (0), `FW_ERR_CANCELLED` (1),
  `FW_ERR_INVALID_ARGUMENT` (2), `FW_ERR_ENGINE` (3), with a message in
  `err_buf` that Swift surfaces in the rejection.
- The engine is created and destroyed per generation (weights load/mmap
  each time; upscaler loaded only when the run upscales) so
  cancel/failure states stay isolated. Long cache: 12 latent frames at
  320×192, 9 at larger sizes, sink 3 (mobile settings).

**If the header changes, adapt `ios/FastwanGenerate.swift` to the
header** — the header wins; then mirror the change in the fallback file.

## Building the Rust engine and linking it

`scripts/build-rust-ios.sh` runs `cargo build --release` for
`aarch64-apple-ios` (device) and `aarch64-apple-ios-sim` (Apple-silicon
simulator), then stages the produced staticlib as
`rust/prebuilt/<target>/libfastwan_engine.a` (normalizing the name, so
the crate's own lib name — currently `libfastwan_engine_ffi.a` — does
not matter as long as exactly one `lib*.a` is produced). The podspec:

- runs the script as its `prepare_command` (i.e. at `pod install`,
  including during EAS Build),
- adds SDK-conditional `LIBRARY_SEARCH_PATHS` pointing at
  `rust/prebuilt/aarch64-apple-ios` (iphoneos) /
  `rust/prebuilt/aarch64-apple-ios-sim` (iphonesimulator),
- links `-lfastwan_engine -lc++ -liconv` plus the Metal / AVFoundation /
  Security / SystemConfiguration frameworks.

The script is deliberately forgiving at pod-install time: if `cargo` is
missing but prebuilt libraries are already staged, it succeeds; if
neither exists it prints a loud warning and still exits 0 so JS-only
workflows can install pods — the Xcode **link** step will then fail with
a missing `libfastwan_engine.a` until the library is built. Set
`FASTWAN_REQUIRE_RUST=1` to make it fail hard instead (recommended in CI).

### Local development build (Mac)

```sh
# one-time: Rust toolchain + iOS targets (script also runs rustup target add)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

cd fastvideo-expo
bash modules/fastwan-engine/scripts/build-rust-ios.sh   # or let pod install do it
npx expo prebuild --clean        # generates ios/ (CNG) + pod install
npx expo run:ios --device        # physical device recommended (Metal + 877 MB weights)
```

### EAS Build

EAS runs `pod install`, which triggers the podspec `prepare_command`,
**but the EAS macOS image must provide `cargo`/`rustup`** for that to
build the engine. If it does not, either:

1. stage prebuilt libraries before submitting the build — run
   `bash modules/fastwan-engine/scripts/build-rust-ios.sh` on a Mac and
   make sure `modules/fastwan-engine/rust/prebuilt/**` is included in the
   uploaded project (check `.gitignore` / `.easignore`), or
2. add an EAS pre-install hook in the app `package.json`, e.g.
   `"eas-build-pre-install": "bash modules/fastwan-engine/scripts/build-rust-ios.sh"`,
   after installing Rust in that hook or via a custom EAS image.

Then `npx eas-cli@latest build --profile development --platform ios`
(existing `eas.json` profiles already target physical devices:
`ios.simulator: false`).

Intel (x86_64) simulator is not built; use an Apple-silicon simulator or
a physical device. Generation performance/memory on the simulator is not
representative anyway.

## Verification status

Verified in the authoring environment (Linux, no Xcode):

- `node --test modules/fastwan-engine/src/__tests__/manifest.test.mjs` —
  pure TS manifest/gallery/validation logic (fixtures from the live
  manifest/gallery shapes).
- App `npm run typecheck` including this module's TS.
- Manifest and gallery shapes fetched live from
  `weights.fastwan.dev` (sizes, 16 prompts, safetensors header
  `[33, 4096]` F16 for the first embed).

**Not verified** (needs a Mac / physical iPhone):

- Swift compilation, podspec correctness, Rust linking, EAS build.
- URLSession download of the weights on device, AVAssetWriter output
  playback, clip/long generation speed/memory/thermals, upscaling,
  cancellation/stop latency.
- The Rust ABI match at compile/link time (Swift was adapted to the
  landed header by reading it; no compiler has checked the match).

Risky spots to check first on a Mac: C callback signature import in
`FastwanGenerate.swift` (must match the real header exactly),
`promise.resolve` of dictionaries/arrays in `FastwanEngineModule.swift`,
podspec `prepare_command` working directory and `user_target_xcconfig`
search paths, and whether the Rust staticlib needs additional system
libraries/frameworks at link time.
