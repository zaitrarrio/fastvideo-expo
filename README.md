# FastVideo (Expo)

iOS-first Expo app to debut the FastVideo models: **H3** (h3-rs), **FastWan**
(fastwan-rs), **LTX-2.5 distilled**, and **LongLive** (1.3B + 2.0 5B).

Models run on **remote GPU** (FastVideo Studio → RunPod serverless or a rented
pod), not on-device — DiT weights/VRAM far exceed an iPhone. FastWan's Q4 tiny
profile is browser-proven and an on-device native candidate for a future path;
v1 is remote for every model. Model sizes in the app are **DiT-only**: text
encoding is served by the text-encoder service
([zaitrarrio/text-encoder-rs](https://github.com/zaitrarrio/text-encoder-rs)),
so no UMT5/Qwen3-VL/Gemma encoder is resident with the DiT.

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
`longlive-1.3b`. Note: at the catalog commit researched, Studio jobs cannot
select FastWan's stock VAE decoder (no catalog knob) even though
`fastwan serve` supports `decoder:"taehv"|"vae"` per request — the app sends it
in `options` for when the knob lands.

**Demo mode** (default on) simulates a job and plays a stock sample video,
labelled DEMO everywhere. It never presents sample footage as model output.

## Run / build

```bash
npm install
npm test            # API client unit tests (mocked fetch)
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
SecureStore API key, connection test, honest error/demo states.

Not yet verified: a live generation against a real Studio endpoint from the
app (needs endpoint URL + token), and on-device playback — first EAS build
result is reported with the release that adds it.
