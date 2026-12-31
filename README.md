# FastVideo (Expo)

iOS-first Expo app to debut the FastVideo models: **H3** (h3-rs), **FastWan**
(fastwan-rs), **SFwan** (Self-Forcing Wan2.1-T2V-1.3B causal streaming, via
fastwan-rs causal mode), **LTX-2.5 distilled**, and **LongLive** (1.3B + 2.0 5B).

| Model | DiT size (encoder excluded) | Runtime | Audio |
|---|---|---|---|
| FastWan 1.3B | f4 0.88 GB · i8 1.56 GB · f16 2.98 GB | **On device (default)** · Remote GPU option | No |
| SFwan (Self-Forcing) 1.3B | sf4 0.84 GB · si8 1.49 GB · sf16 2.84 GB | **On device (default)** · Remote GPU option | No |
| LongLive 1.3B / 2.0 5B | ~2.7 GB fp16 / ~10 GB bf16 | 1.3B on-device candidate · 2.0 remote | No |
| H3 | ~42 GB class | Remote GPU only | Yes |
| LTX-2.5 Distilled 22B | ~38 GB + connectors/VAE ~8 GB | Remote GPU only | Yes |

SFwan is causal long video: 3 latent frames per block, 4 forwards per
block over a rolling KV cache (sink 3; mobile half-KV, cache 9 latent frames
at 480×272 / 12 at 320×192). Stop finishes the current block and keeps the
partial video; there is no re-prompt/extend. fastwan-rs causal mode runs the
Self-Forcing checkpoint (GPU-verified coherent Dec 3, 2026, 9/9 causal
configs).

**FastWan and SFwan generate on device by default** (see below); H3 and LTX-2.5 run on **remote GPU**; LongLive is unavailable (see below) (FastVideo Studio → RunPod serverless or a
rented pod) — their DiT weights/VRAM far exceed an iPhone. FastWan and SFwan
also keep a Remote (Studio) mode toggle. Model sizes in the app are **DiT-only**: text
encoding is served by the text-encoder service
([zaitrarrio/text-encoder-rs](https://github.com/zaitrarrio/text-encoder-rs)),
so no UMT5/Qwen3-VL/Gemma encoder is resident with the DiT.

## On-device FastWan + SFwan

Both cards have an **On device / Remote (Studio)** toggle; On device is the
default. On-device generation runs locally via the `fastwan-engine` native
module (`modules/fastwan-engine`, Rust core over fastwan-rs native wgpu →
Metal), mirroring every mode fastwan.dev offers on device:

| Mode | Variant | Sizes | Lengths | Cache / other |
|---|---|---|---|---|
| Clip (FastWan, 3-step DMD) | f4 only | 480×272 | 17/33 frames | attention auto (=dense), f16 off, half-KV n/a |
| Long (SFwan, Self-Forcing causal) | sf4 only | 320×192 | 165/321/477 frames | K/V cache 12 latent frames, sink 3, half-KV locked on |
| Long (SFwan) | sf4 only | 480×272 | 165/321 frames | K/V cache 9 latent frames, sink 3, half-KV locked on |
| Upscale (both modes) | Real-ESRGAN realesr-animevideov3 | output = size ×2 | — | off or ×2 only; frames stream to MP4 one at a time |

Unsupported options are **disabled in the UI with reason text** (variant,
size, frames, upscale, attention, f16, half-KV), changing one control
re-validates/clamps dependent controls (480×272 clamps 477f → 321f),
persisted build-8 settings clamp into the matrix on load, and the TS
bridge, Swift, and Rust each reject outside-matrix configs with a clear
error. Safest defaults: clip f4 480×272×33; long sf4 320×192×165,
upscale off, half-KV on, f16 off. The single source of truth is
`src/supportMatrix.ts` (unit-tested: every disabled combination +
clamping). LongLive's card is selectable and honest: on-device disabled
(weights not converted/published for this engine yet, non-commercial
licence; on-device long is Self-Forcing), remote labelled `cli_only` /
not job-enabled (verified against the live Studio catalog), with an
"Open SFwan long (Self-Forcing) instead" button. SF weights are never
labelled LongLive.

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

**Weights download.** Per selected variant: the DiT file above + TAEHV
(22,642,902 B) + gallery embeds, plus the 2.49 MB upscaler when upscale is
on, from weights.fastwan.dev with exact-size verification. Variant files
coexist, so switching variants only downloads the new DiT. The panel shows
the selected variant's weights state (missing / partial / ready).

**Prompts: gallery vs custom.** UMT5-XXL (the text encoder) does **not** run
on device. Two prompt sources:

- **Gallery prompts** — 16 precomputed text embeddings. Fully offline once
  weights are downloaded.
- **Custom prompts** — the prompt is sent to a configurable text-encoder
  endpoint (field in the on-device panel, persisted with other settings)
  serving [text-encoder-rs](https://github.com/zaitrarrio/text-encoder-rs)
  `POST /v1/encode {prompt}` → binary `EMB1` embedding blob (verified against
  that repo's README + `format.rs`, 2026-12-14; the app converts bf16/fp32
  payloads to the f16 the bridge expects, and also accepts an assumed
  `{embeds_base64, seq_len, dtype:'f16'}` JSON shape). **No live encoder
  deployment is verified yet** — the endpoint is unset by default, and when
  unset or unreachable custom generation fails with a clear message. It never
  silently substitutes a gallery prompt.

**Exclusions / honest limits:**

- Needs a **development build** with the native module — in Expo Go the
  on-device panel shows "needs a development build" and generation is gated
  (Remote (Studio) still works). Nothing is faked.
- **Android is a stub** for the native engine; iOS is the on-device target.
- **Stock Wan VAE is not on-device** — on-device decoding is TAEHV only
  (stock VAE remains a remote-mode decoder choice).
- Not implemented (not on-device modes on fastwan.dev, or out of scope):
  local-engine/server modes, decode-only latents, self-test/bench
  diagnostics, Save PNG/WebM (MP4 save/share exists),
  MemRoPE/History-Forcing (no manifest variant), negative prompt / CFG /
  image-to-video (do not exist in this engine), re-prompt/extend for long
  video (does not exist).
- The custom-prompt encoder endpoint contract is verified from source, but
  **no live deployment** has been tested from the app.
- **Not phone-verified yet**: weights download, gallery/custom generation
  in either mode, upscaling, playback of locally generated files, and
  cancel/stop all need a dev build on a real iPhone.

JS logic lives in `src/supportMatrix.ts` (iPhone matrix, clamping,
memory estimate) and `src/ondevice.ts` (defensive native-bridge adapter,
weights UI state, generate gating, encoder request/response parsing)
with node tests in `tests/supportMatrix.test.mjs` +
`tests/ondevice.test.mjs` (mock bridge; no native module needed).

## Endpoint contract (FastVideo Studio)

No stable public endpoint URL is recorded in the Studio repo — configure the
endpoint in the app's Endpoint section (Studio Worker URL, or a pod's
`studio-worker serve` URL) plus the bearer token (stored in SecureStore).

- `GET /api/health`, `GET /api/catalog` (public)
- `POST /api/jobs` — `{op:"generate", engine, model, task:"t2v", prompt,
  negative_prompt?, width, height, frames, seed, options, backend:"serverless"|"pod"}`
  → `{id, status}`
- `GET /api/jobs/:id` — `{id, status: IN_QUEUE|IN_PROGRESS|COMPLETED|FAILED,
  progress?, output?: {video_url (presigned MP4, 24 h), audio_url?, thumbnail_url},
  error?}`
- `POST /api/jobs/:id/cancel`

Engines: `h3`, `fastwan`, `ltx`, `longlive`. Catalog model ids include
`fasth3-v2` (H3 default, 1344×768×124), `fastwan-1.3b` (480×272×33 Q4 tiny
profile default in-app; 832×480×81 also served), LTX-2.5 distilled family,
`longlive-1.3b`. SFwan submits under engine `fastwan` with model
`self-forcing-1.3b` / `history-forcing-1.3b`, task `long` (640×352×165,
4 steps/block defaults) — the live catalog ids, verified 2026-12-14. Every
variant id in `src/models.ts` was checked against the live `/api/catalog`
that day (LTX under engine `fastvideo`: `ltx25-distill-sol` family;
LongLive: `longlive2-rs` / `longlive-rs-1.0`, task `long`). Note: at the catalog commit researched, Studio jobs cannot
select FastWan's stock VAE decoder (no catalog knob) even though
`fastwan serve` supports `decoder:"taehv"|"vae"` per request — the app sends it
in `options` for when the knob lands.

**Demo mode** (off by default; toggle in Endpoint) simulates a job and plays
a stock sample video, labelled DEMO everywhere. It never presents sample
footage as model output. With demo off and no token entered, Generate says
so instead of silently falling back to demo.

## Run / build

```bash
npm install
npm test            # API client unit tests (mocked fetch)
node --test tests/ondevice.test.mjs   # on-device logic tests (mock bridge)
npm run typecheck
npx expo start      # dev server; native modules need a development build
npx eas-cli@latest build --profile preview --platform ios
```

App name "FastVideo", bundle id `ai.advancedai.fastvideo`. EAS profiles:
development / preview (internal) / production in `eas.json`.

## Status

Functional: model/variant/decoder pickers with real catalog names, prompt
composer + examples, size/frames/steps/seed, submit→poll→playback
(expo-video), save to camera roll, share sheet, local history, endpoint +
SecureStore API key, connection test, honest error/demo states. On-device
FastWan + SFwan UI/logic (mode toggles, variant/size/length/upscale/seed/
advanced pickers, per-variant weights panel + download progress, gallery /
custom prompt sources with encoder-endpoint gating, progress + cancel/stop,
ON-DEVICE history) is implemented against the `fastwan-engine` bridge
contract in `src/ondevice.ts`.

Not yet verified: on-device FastWan/SFwan on a real phone (needs a development
build with the native module; weights download, generation speed/quality in
clip and long modes, upscaling, local-file playback, cancel/stop), a live text-encoder endpoint for custom
prompts, and a live remote generation end-to-end from the app. Blockers as of
2026-12-14: RunPod balance was -$0.10 (serverless `studio` endpoint exists,
scale-to-zero, Blackwell 96 GB — jobs need balance), the studio token must
be entered in-app once, and on-device playback needs the first EAS build
(Apple credential setup still open).

## iOS fvd comparison

In a new native build, tap Generate & compare · fvd desktop. Start the current fvd serve on a private network, paste its session link and choose models. This comparison sheet uses the paired desktop for all 11 profiles. It runs independently of the on-device and Studio generation buttons. Install the weights on the paired computer first. CUDA previews require the corresponding OTS environment. Javis and Kandinsky prompt encoding requires explicit opt-in and the desktop's configured HTTPS encoder. Reports contain the prompt and timings but no access token. Choose Native to avoid client trimming. A new native build is required after changes to the local module.
