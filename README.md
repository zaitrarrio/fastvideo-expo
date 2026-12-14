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

**FastWan and SFwan generate on device by default** (see below); H3, LTX-2.5
and LongLive run on **remote GPU** (FastVideo Studio → RunPod serverless or a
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

| Mode | Variants (DiT download) | Sizes | Lengths | Notes |
|---|---|---|---|---|
| Clip (FastWan, 3-step DMD) | f4 877,080,928 B · i8 1,562,717,184 B · f16 2,979,733,280 B | 832×480, 480×832, 640×352, 480×272 | 81/49/33/17 frames | Attention auto (VSA 0.8 only ≥81f) / dense / vsa; Cancel discards |
| Long (SFwan, Self-Forcing causal) | sf4 837,162,584 B · si8 1,489,624,408 B · sf16 2,838,076,944 B | 320×192, 480×272, 640×352 | 165/321/477/969 frames (9 + 12k) | 3 latent frames/block, 4 forwards/block, KV cache; **Stop keeps the partial video** |
| Upscale (both modes) | Real-ESRGAN realesr-animevideov3, 2,490,032 B, lazy download | output = size ×2 or ×4 | — | ×2 is the ×4 net + box filter; frames stream to MP4 one at a time |

Only **f4** and **sf4** carry the manifest's `mobile: true` flag; the other
variants are offered with a "not phone-flagged" warning, as are ×4 upscale
(the web version caps phones at ×2 for playback-window memory; native
streaming to MP4 bounds memory by one frame, but ×4 is still the heaviest
option) and 832×480. Advanced options expose the web engine's hidden flags:
f16 kernels off/on/attention-only, clip attention, long half-KV. Seed has a
dice/random button. Selections persist in settings; history records
mode/variant/size/length/upscale (and stopped-partial). Progress streams
into the same result flow as remote jobs: playback, save to camera roll,
share, history (marked ON-DEVICE, never demo). Demo mode never applies to
on-device generation — it is real local generation or an honest error/gate.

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

JS logic lives in `src/ondevice.ts` (defensive native-bridge adapter, mode
constants/warnings, weights UI state, generate gating, encoder
request/response parsing) with node tests in `tests/ondevice.test.mjs`
(mock bridge; no native module needed).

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
