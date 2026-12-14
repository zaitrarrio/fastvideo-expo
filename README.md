# FastVideo (Expo)

iOS-first Expo app to debut the FastVideo models: **H3** (h3-rs), **FastWan**
(fastwan-rs), **SFwan** (Self-Forcing Wan2.1-T2V-1.3B causal streaming, via
fastwan-rs causal mode), **LTX-2.5 distilled**, and **LongLive** (1.3B + 2.0 5B).

| Model | DiT size (encoder excluded) | Runtime | Audio |
|---|---|---|---|
| FastWan 1.3B | Q4 0.88 GB | **On device (default)** · Remote GPU option | No |
| SFwan (Self-Forcing) 1.3B | ~2.6 GB bf16 · Q4 ~0.9 GB (estimate) | Remote GPU · on-device candidate | No |
| LongLive 1.3B / 2.0 5B | ~2.7 GB fp16 / ~10 GB bf16 | 1.3B on-device candidate · 2.0 remote | No |
| H3 | ~42 GB class | Remote GPU only | Yes |
| LTX-2.5 Distilled 22B | ~38 GB + connectors/VAE ~8 GB | Remote GPU only | Yes |

SFwan is autoregressive streaming: 3 latent frames per block, 4 forwards per
block over cached KV, re-promptable mid-stream (upstream: 17 FPS, sub-second
latency on H100). fastwan-rs causal mode runs the Self-Forcing and
History-Forcing checkpoints, GPU-verified coherent Dec 3, 2026 (9/9 causal
configs). Published generator file is 5.7 GB fp32.

**FastWan generates on device by default** (see below); H3, SFwan, LTX-2.5 and
LongLive run on **remote GPU** (FastVideo Studio → RunPod serverless or a rented
pod) — their DiT weights/VRAM far exceed an iPhone. FastWan also keeps a
Remote (Studio) mode toggle. SFwan and LongLive 1.3B remain on-device
candidates, not running in-app today. Model sizes in the app are **DiT-only**: text
encoding is served by the text-encoder service
([zaitrarrio/text-encoder-rs](https://github.com/zaitrarrio/text-encoder-rs)),
so no UMT5/Qwen3-VL/Gemma encoder is resident with the DiT.

## On-device FastWan

FastWan's card has an **On device / Remote (Studio)** toggle; On device is the
default. On-device generation runs the FastWan f4 DiT + TAEHV decoder locally
via the `fastwan-engine` native module (`modules/fastwan-engine`, Rust core),
at 480×272×33, 3 steps by default (size/frames/steps/seed editable). Progress
(phase + %) streams into the same result flow as remote jobs: playback,
save to camera roll, share, and history (marked ON-DEVICE, never demo).
Cancel calls into the native engine. Demo mode never applies to on-device
generation — it is real local generation or an honest error/gate.

**Weights download.** First use downloads the f4 DiT (877,080,928 B) + TAEHV
(22,642,902 B) — ~900 MB total — from weights.fastwan.dev, with a progress bar;
partial downloads can resume. The panel always shows the weights state
(missing / partial / ready).

**Prompts: gallery vs custom.** UMT5-XXL (the text encoder) does **not** run
on device. Two prompt sources:

- **Gallery prompts** — precomputed text embeddings bundled with the app.
  Fully offline once weights are downloaded.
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
- **SFwan on-device is not included** (remote only); same for H3/LTX/LongLive.
- **Android is a stub** for the native engine; iOS is the on-device target.
- **Stock Wan VAE is not on-device** — on-device decoding is TAEHV only
  (stock VAE remains a remote-mode decoder choice).
- The custom-prompt encoder endpoint contract is verified from source, but
  **no live deployment** has been tested from the app.
- **Not phone-verified yet**: weights download, gallery/custom generation,
  playback of locally generated files, and cancel all need a dev build on a
  real iPhone.

JS logic lives in `src/ondevice.ts` (defensive native-bridge adapter, weights
UI state, generate gating, encoder request/response parsing) with node tests
in `tests/ondevice.test.mjs` (mock bridge; no native module needed).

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
FastWan UI/logic (mode toggle, weights panel + download progress, gallery /
custom prompt sources with encoder-endpoint gating, progress + cancel,
ON-DEVICE history) is implemented against the `fastwan-engine` bridge
contract in `src/ondevice.ts`.

Not yet verified: on-device FastWan on a real phone (needs a development
build with the native module; weights download, generation speed/quality,
local-file playback, cancel), a live text-encoder endpoint for custom
prompts, and a live remote generation end-to-end from the app. Blockers as of
2026-12-14: RunPod balance was -$0.10 (serverless `studio` endpoint exists,
scale-to-zero, Blackwell 96 GB — jobs need balance), the studio token must
be entered in-app once, and on-device playback needs the first EAS build
(Apple credential setup still open).
