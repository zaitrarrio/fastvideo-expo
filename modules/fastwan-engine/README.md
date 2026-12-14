# fastwan-engine (local Expo module)

On-device FastWan2.1-T2V-1.3B video generation for the FastVideo app:
a Rust staticlib engine (in `rust/`, owned separately) driven from Swift
through the Expo Modules API, with weights downloaded on first use.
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
getWeightsState(): Promise<{ status: 'missing'|'partial'|'ready',
  ditBytes, taeBytes, expectedDitBytes, expectedTaeBytes }>
prepareWeights(onProgress?: (p: { phase, fraction, downloadedBytes, totalBytes }) => void): Promise<void>
listGallery(): Promise<Array<{ id: string, prompt: string }>>
generateOnDevice(opts: { galleryId?: string, embedsBase64?: string, seqLen?: number,
    seed, width, height, frames, steps },
  onProgress?: (p: { phase, fraction }) => void): Promise<{ videoUri: string }>
cancelGenerate(): Promise<void>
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
  length when omitted). Width/height must be even (H.264). It resolves
  with a `file://` URI to an MP4 in app storage and rejects on missing
  weights, unknown gallery id, encoder/engine failure, or cancellation.

## Weights and gallery (download on first use, never bundled)

Base URL `https://weights.fastwan.dev/v1/` (verified live 2026-12-14):

- `manifest.json` — selects `variants.f4`
  (`fastwan-1.3b-f4.safetensors`, 877,080,928 bytes, `mobile: true`) and
  `tae` (`taew2_1.safetensors`, 22,642,902 bytes). The manifest carries no
  hash, so integrity is exact byte-size verification against the live
  manifest.
- `gallery/gallery.json` — `{ prompts: [{ prompt, tokens, file }] }`,
  16 prompts. Embeddings are per-prompt safetensors files under
  `gallery/` (~4.3 MB total), each holding one F16 `prompt_embeds`
  tensor of shape `[tokens, 4096]`.

`prepareWeights()` fetches and caches the manifest + gallery JSON, then
downloads DiT, TAE, and all 16 embed files into
`Application Support/fastwan/` (`weights/`, `gallery/`, `videos/`),
excluded from iCloud backup. Already-complete files are skipped
(size-verified for weights; safetensors-header-validated for embeds).
Wrong-size or corrupt files are deleted and re-downloaded; downloads land
in a temporary location and are only moved into place complete, so a
failed download never leaves a partial file at the destination (v1 does
not use URLSession resume data — an interrupted 877 MB download restarts;
that is the honest tradeoff until resume is added). Generated videos are
written to `videos/fastwan-<epoch>-<seed>.mp4` and deleted on failure or
cancellation. If `generateOnDevice` is called with a gallery id whose
embed file is not cached yet, that single file is downloaded on demand.

## Rust engine ABI (contract with `rust/`)

Swift calls the C ABI declared in `rust/include/fastwan_engine.h` when
present, imported through `ios/FastwanEngine.h` (the pod's public header,
so Swift sees the declarations without a bridging header). The assumed
contract, also encoded in `ios/FastwanEngineRustFallback.h`:

```c
typedef void (*fw_progress_cb)(void *ctx, float progress, const char *phase);
typedef void (*fw_frame_cb)(void *ctx, const uint8_t *rgb, uint32_t width,
                            uint32_t height, uint32_t frame_index);

void *fw_engine_create(const char *dit_path, const char *tae_path,
                       char *err_buf, size_t err_len);
int fw_engine_generate(void *handle, const uint16_t *embeds_f16,
                       size_t embeds_len, uint32_t seq_len, uint64_t seed,
                       uint32_t width, uint32_t height, uint32_t frames,
                       uint32_t steps, void *ctx, fw_progress_cb progress_cb,
                       fw_frame_cb frame_cb, volatile int *cancel_flag,
                       char *err_buf, size_t err_len);
void fw_engine_destroy(void *handle);
```

Semantics the Swift side relies on:

- `embeds_len` is the number of f16 elements (`seq_len * 4096`),
  `1 <= seq_len <= 512`; the engine zero-pads rows to 512 internally.
- Geometry: width/height multiples of 16, frames `4n+1`, steps fixed at
  3 (DMD schedule). The TS bridge and Swift both validate this.
- `frame_cb` receives packed RGB8 (`width*height*3` bytes, valid only
  during the call) once per frame in order and returns void; to abort
  (e.g. encoder failure) Swift sets the cancel flag and reports the real
  cause itself.
- `cancel_flag` is polled by the engine; the caller sets it to 1 from
  another thread (`cancelGenerate()`).
- `fw_engine_generate` returns `FW_OK` (0), `FW_ERR_CANCELLED` (1),
  `FW_ERR_INVALID_ARGUMENT` (2), or `FW_ERR_ENGINE` (3), with a message
  in `err_buf` that Swift surfaces in the rejection.
- The engine is created and destroyed per generation (weights load/mmap
  each time) so cancel/failure states stay isolated.

The Swift side was adapted to the landed header on 2026-12-14
(`err_buf` parameters, `fw_progress_cb(ctx, progress, phase)` argument
order, void `fw_frame_cb`, `void *` handle). **If the header changes,
adapt `ios/FastwanGenerate.swift` to the header** — the header wins;
then mirror the change in the fallback file.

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
- URLSession download of the 877 MB weights on device, AVAssetWriter
  output playback, generation speed/memory/thermals, cancellation latency.
- The Rust ABI match at compile/link time (Swift was adapted to the
  landed header by reading it; no compiler has checked the match).

Risky spots to check first on a Mac: C callback signature import in
`FastwanGenerate.swift` (must match the real header exactly),
`promise.resolve` of dictionaries/arrays in `FastwanEngineModule.swift`,
podspec `prepare_command` working directory and `user_target_xcconfig`
search paths, and whether the Rust staticlib needs additional system
libraries/frameworks at link time.
