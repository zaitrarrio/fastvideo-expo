import { test } from 'node:test';
import assert from 'node:assert';
import {
  CLIP_LENGTHS, CLIP_SIZES, EXPECTED_TOTAL_BYTES, LONG_LENGTHS, LONG_SIZES,
  bytesToBase64, clampFraction, defaultVariantForMode, encoderUrl,
  f32BitsToF16Bits, fetchCustomEmbeds, formatBytes, generateGate,
  historyVariantLabel, loadNativeBridge, longCacheFrames, nativeAvailable,
  onDeviceWarnings, outputDims, parseEncoderBlob, parseEncoderJson,
  progressLabel, runOnDeviceGenerate, variantInfo, variantsForMode, weightsUiState,
} from '../src/ondevice.ts';

const ready = { status: 'ready', ditBytes: 877080928, taeBytes: 22642902, expectedDitBytes: 877080928, expectedTaeBytes: 22642902 };
const missing = { ...ready, status: 'missing', ditBytes: 0, taeBytes: 0 };

test('weights UI: unavailable / missing / partial / ready', () => {
  const un = weightsUiState(false, null);
  assert.equal(un.kind, 'unavailable'); assert.equal(un.canGenerate, false);
  assert.match(un.detail, /development build/);
  const mi = weightsUiState(true, missing);
  assert.equal(mi.kind, 'missing'); assert.equal(mi.canDownload, true); assert.equal(mi.canGenerate, false);
  assert.match(mi.detail, /900 MB/); assert.match(mi.detail, /weights\.fastwan\.dev/);
  const pa = weightsUiState(true, { ...ready, status: 'partial', ditBytes: 400_000_000, taeBytes: 0 });
  assert.equal(pa.kind, 'partial'); assert.ok(pa.fraction > 0.4 && pa.fraction < 0.5);
  const re = weightsUiState(true, ready);
  assert.equal(re.kind, 'ready'); assert.equal(re.canGenerate, true); assert.equal(re.fraction, 1);
  assert.equal(EXPECTED_TOTAL_BYTES, 877080928 + 22642902);
  assert.equal(formatBytes(EXPECTED_TOTAL_BYTES), '900 MB');
});

test('generate gating reasons are honest and specific', () => {
  const base = { available: true, weights: ready, promptSource: 'gallery', galleryId: 'fox' };
  assert.equal(generateGate(base).ok, true);
  assert.match(generateGate({ ...base, available: false }).reason, /development build/);
  assert.match(generateGate({ ...base, weights: missing }).reason, /Download the on-device weights/);
  assert.match(generateGate({ ...base, galleryId: null }).reason, /gallery prompt/);
  assert.match(generateGate({ ...base, promptSource: 'custom', customPrompt: '', encoderEndpoint: 'https://e.dev' }).reason, /custom prompt/i);
  const noEp = generateGate({ ...base, promptSource: 'custom', customPrompt: 'a fox', encoderEndpoint: '' });
  assert.equal(noEp.ok, false); assert.match(noEp.reason, /text-encoder endpoint/);
  assert.equal(generateGate({ ...base, promptSource: 'custom', customPrompt: 'a fox', encoderEndpoint: 'https://e.dev' }).ok, true);
  assert.match(generateGate({ ...base, busy: true }).reason, /already running/);
});

test('progress + fraction normalization', () => {
  assert.equal(clampFraction(42), 0.42);
  assert.ok(Math.abs(clampFraction(1.4) - 0.014) < 1e-9); // >1 treated as percent
  assert.equal(clampFraction(-1), 0);
  assert.equal(clampFraction('x'), 0);
  assert.match(progressLabel({ phase: 'Denoising', fraction: 0.5 }), /Denoising — 50%/);
  assert.match(progressLabel({ phase: 'Downloading DiT', fraction: 0.5, downloadedBytes: 100_000_000, totalBytes: 200_000_000 }), /100 MB \/ 200 MB/);
});

test('base64 + f16 conversion known values', () => {
  assert.equal(bytesToBase64(new Uint8Array([0x66, 0x6f, 0x6f])), 'Zm9v');
  assert.equal(bytesToBase64(new Uint8Array([0xff])), '/w==');
  assert.equal(f32BitsToF16Bits(0x3f800000), 0x3c00); // 1.0
  assert.equal(f32BitsToF16Bits(0x00000000), 0x0000); // 0
  assert.equal(f32BitsToF16Bits(0xc0000000), 0xc000); // -2.0
  assert.equal(f32BitsToF16Bits(0x7f800000), 0x7c00); // inf
});

function emb1Blob(dtypeCode, tokens, dim, payload) {
  const head = new Uint8Array(14);
  head.set([0x45, 0x4d, 0x42, 0x31, 1, dtypeCode]); // EMB1
  const v = new DataView(head.buffer);
  v.setUint32(6, tokens, false); v.setUint32(10, dim, false);
  const out = new Uint8Array(14 + payload.length);
  out.set(head); out.set(payload, 14);
  return out;
}

test('parseEncoderBlob: fp16 passthrough, bf16/fp32 converted to f16', () => {
  // tokens=1, dim=4096, all 1.0
  const fp16 = new Uint8Array(4096 * 2);
  for (let i = 0; i < 4096; i++) { fp16[i * 2] = 0x00; fp16[i * 2 + 1] = 0x3c; }
  const a = parseEncoderBlob(emb1Blob(2, 1, 4096, fp16));
  assert.equal(a.seqLen, 1); assert.equal(a.sourceDtype, 'fp16');
  assert.equal(a.embedsBase64, bytesToBase64(fp16));

  const bf16 = new Uint8Array(4096 * 2); // bf16 1.0 = 0x3f80 LE
  for (let i = 0; i < 4096; i++) { bf16[i * 2] = 0x80; bf16[i * 2 + 1] = 0x3f; }
  const b = parseEncoderBlob(emb1Blob(1, 1, 4096, bf16));
  assert.equal(b.sourceDtype, 'bf16'); assert.equal(b.embedsBase64, bytesToBase64(fp16));

  const fp32 = new Uint8Array(4096 * 4);
  const fv = new DataView(fp32.buffer);
  for (let i = 0; i < 4096; i++) fv.setFloat32(i * 4, 1.0, true);
  const c = parseEncoderBlob(emb1Blob(3, 1, 4096, fp32));
  assert.equal(c.sourceDtype, 'fp32'); assert.equal(c.embedsBase64, bytesToBase64(fp16));
});

test('parseEncoderBlob rejects bad magic / dim / truncation', () => {
  assert.throws(() => parseEncoderBlob(new Uint8Array([1, 2, 3])), /too short/);
  assert.throws(() => parseEncoderBlob(emb1Blob(2, 1, 768, new Uint8Array(768 * 2))), /dim 768/);
  assert.throws(() => parseEncoderBlob(emb1Blob(2, 4, 4096, new Uint8Array(100))), /truncated/);
  const bad = emb1Blob(2, 1, 4096, new Uint8Array(8192)); bad[0] = 0x58;
  assert.throws(() => parseEncoderBlob(bad), /not an EMB1/);
});

test('parseEncoderJson assumed fallback validates dtype + size', () => {
  const b64 = bytesToBase64(new Uint8Array(2 * 4096 * 2));
  const ok = parseEncoderJson({ embeds_base64: b64, seq_len: 2, dtype: 'f16' });
  assert.equal(ok.seqLen, 2);
  assert.throws(() => parseEncoderJson({ embeds_base64: b64, seq_len: 2, dtype: 'bf16' }), /not f16/);
  assert.throws(() => parseEncoderJson({ embeds_base64: 'AAAA', seq_len: 2, dtype: 'f16' }), /does not match/);
  assert.throws(() => parseEncoderJson({}), /embeds_base64/);
});

test('encoderUrl appends /v1/encode once', () => {
  assert.equal(encoderUrl('https://enc.dev/'), 'https://enc.dev/v1/encode');
  assert.equal(encoderUrl('https://enc.dev/v1/encode'), 'https://enc.dev/v1/encode');
});

test('fetchCustomEmbeds: binary EMB1, JSON fallback, honest failures', async () => {
  const fp16 = new Uint8Array(4096 * 2);
  const blob = emb1Blob(2, 1, 4096, fp16);
  let seenUrl, seenBody;
  const fakeBin = async (url, init) => {
    seenUrl = url; seenBody = JSON.parse(init.body);
    return { ok: true, status: 200, headers: { get: () => 'application/octet-stream' },
      arrayBuffer: async () => blob.buffer.slice(blob.byteOffset, blob.byteOffset + blob.byteLength) };
  };
  const r = await fetchCustomEmbeds('https://enc.dev', 'a fox', fakeBin);
  assert.equal(seenUrl, 'https://enc.dev/v1/encode'); assert.equal(seenBody.prompt, 'a fox');
  assert.equal(r.seqLen, 1);

  const fakeJson = async () => ({ ok: true, status: 200, headers: { get: () => 'application/json' },
    json: async () => ({ embeds_base64: bytesToBase64(new Uint8Array(8192)), seq_len: 1, dtype: 'f16' }) });
  assert.equal((await fetchCustomEmbeds('https://enc.dev', 'x', fakeJson)).seqLen, 1);

  await assert.rejects(() => fetchCustomEmbeds('', 'x', fakeBin), /No text-encoder endpoint/);
  await assert.rejects(
    () => fetchCustomEmbeds('https://enc.dev', 'x', async () => { throw new Error('ECONNREFUSED'); }),
    /unreachable.*gallery prompts still work offline/);
  await assert.rejects(
    () => fetchCustomEmbeds('https://enc.dev', 'x', async () => ({ ok: false, status: 503, text: async () => 'no gpu' })),
    /HTTP 503: no gpu/);
});

test('runOnDeviceGenerate with mock bridge; gating blocks before bridge call', async () => {
  let calls = 0;
  const bridge = {
    isNativeAvailable: () => true,
    getWeightsState: async () => ready,
    prepareWeights: async () => {},
    listGallery: async () => [{ id: 'fox', prompt: 'a fox' }],
    generateOnDevice: async (opts, onProgress) => {
      calls++; assert.equal(opts.galleryId, 'fox');
      onProgress?.({ phase: 'Denoising', fraction: 0.5 });
      return { videoUri: 'file:///tmp/out.mp4' };
    },
    cancelGenerate: async () => {},
  };
  const gate = { available: true, weights: ready, promptSource: 'gallery', galleryId: 'fox' };
  const seen = [];
  const out = await runOnDeviceGenerate(bridge, gate,
    { galleryId: 'fox', seed: 7, width: 480, height: 272, frames: 33, steps: 3 },
    (p) => seen.push(p.phase));
  assert.equal(out.videoUri, 'file:///tmp/out.mp4'); assert.deepEqual(seen, ['Denoising']);

  await assert.rejects(
    () => runOnDeviceGenerate(bridge, { ...gate, weights: missing }, { seed: 7, width: 480, height: 272, frames: 33, steps: 3 }),
    /Download the on-device weights/);
  assert.equal(calls, 1); // gated call never reached the bridge

  const emptyBridge = { ...bridge, generateOnDevice: async () => ({}) };
  await assert.rejects(
    () => runOnDeviceGenerate(emptyBridge, gate, { galleryId: 'fox', seed: 7, width: 480, height: 272, frames: 33, steps: 3 }),
    /no video URI/);
});

test('native bridge absent in node / Expo Go-like context -> unavailable, no throw', () => {
  assert.equal(loadNativeBridge(), null);
  assert.equal(nativeAvailable(null), false);
  assert.equal(nativeAvailable({ isNativeAvailable: () => { throw new Error('no native'); } }), false);
});

test('on-device mode constants: all options listed, matrix disables unsupported', () => {
  assert.deepEqual(CLIP_SIZES.map((s) => s.label),
    ['320\u00d7192', '480\u00d7272', '640\u00d7352', '832\u00d7480', '480\u00d7832']);
  assert.deepEqual(LONG_SIZES.map((s) => s.label), CLIP_SIZES.map((s) => s.label));
  assert.deepEqual(CLIP_LENGTHS, [17, 33, 49, 81]);
  assert.deepEqual(LONG_LENGTHS, [165, 321, 477, 969]);
  assert.deepEqual(variantsForMode('clip').map((v) => v.key), ['f4', 'i8', 'f16']);
  // Causal modes list the other causal checkpoint disabled-with-reason.
  assert.deepEqual(variantsForMode('long').map((v) => v.key), ['sf4', 'si8', 'sf16', 'll4']);
  assert.deepEqual(variantsForMode('longlive').map((v) => v.key), ['ll4', 'sf4', 'si8', 'sf16']);
  assert.equal(defaultVariantForMode('clip'), 'f4');
  assert.equal(defaultVariantForMode('long'), 'sf4');
  assert.equal(defaultVariantForMode('longlive'), 'll4');
  assert.equal(variantInfo('f4').mobile, true);
  assert.equal(variantInfo('sf4').mobile, true);
  assert.equal(variantInfo('ll4').mobile, true);
  assert.equal(variantInfo('ll4').causal, true);
  assert.equal(variantInfo('ll4').mode, 'longlive');
  // ll4 file size is manifest-only, never hardcoded.
  assert.equal(variantInfo('ll4').bytes, null);
  assert.equal(variantInfo('f16').mobile, false);
  assert.equal(variantInfo('sf16').bytes, 2838076944);
  assert.equal(longCacheFrames(320, 192), 12);
  assert.equal(longCacheFrames(480, 272), 9);
  assert.equal(longCacheFrames(640, 352), 0); // unsupported size
  assert.deepEqual(outputDims({ width: 480, height: 272, upscale: 2 }), { width: 960, height: 544 });
  assert.deepEqual(outputDims({ width: 480, height: 272, upscale: 0 }), { width: 480, height: 272 });
});

test('on-device warnings are matrix violations; quiet defaults', () => {
  const clip = { mode: 'clip', variant: 'f4', width: 480, height: 272, frames: 33, upscale: 0, attention: 'auto', f16Mode: 'off', halfKv: false };
  assert.deepEqual(onDeviceWarnings(clip), []);
  const long = { mode: 'long', variant: 'sf4', width: 480, height: 272, frames: 165, upscale: 2, attention: 'auto', f16Mode: 'off', halfKv: true };
  assert.deepEqual(onDeviceWarnings(long), []);
  const loud = onDeviceWarnings({ ...clip, variant: 'f16', width: 832, height: 480, frames: 81, upscale: 4 });
  assert.ok(loud.length >= 3);
  assert.match(loud.join(' '), /not phone-flagged/);
  assert.match(loud.join(' '), /832\u00d7480/);
  assert.match(
    onDeviceWarnings({ ...long, variant: 'si8', width: 320, height: 192, frames: 969, upscale: 0 }).join(' '),
    /not phone-flagged.*969 frames/s);
});

test('history label + gate per variant/upscale', () => {
  assert.equal(
    historyVariantLabel({ mode: 'long', variant: 'sf4', width: 480, height: 272, frames: 165, upscale: 2 }),
    'on-device long (SFwan) sf4 · 480×272 · 165f · ×2');
  assert.equal(
    historyVariantLabel({ mode: 'longlive', variant: 'll4', width: 320, height: 192, frames: 165, upscale: 0 }),
    'on-device LongLive ll4 · 320×192 · 165f');
  assert.match(
    historyVariantLabel({ mode: 'long', variant: 'sf4', width: 480, height: 272, frames: 165, upscale: 0, stopped: true }),
    /stopped \(partial\)/);
  const sf4Ready = { status: 'ready', variant: 'sf4', ditBytes: 837162584, taeBytes: 22642902, upscalerBytes: 2490032, expectedDitBytes: 837162584, expectedTaeBytes: 22642902, expectedUpscalerBytes: 2490032, includeUpscaler: true };
  const base = { available: true, weights: sf4Ready, promptSource: 'gallery', galleryId: 'fox', variant: 'sf4', mode: 'long', upscale: 2 };
  assert.equal(generateGate(base).ok, true);
  assert.match(generateGate({ ...base, variant: 'f4' }).reason, /cannot run in long mode/);
  assert.match(generateGate({ ...base, weights: { ...sf4Ready, variant: 'si8' }, variant: 'sf4' }).reason, /Weights state is for variant si8/);
  assert.match(generateGate({ ...base, weights: { ...sf4Ready, includeUpscaler: false } }).reason, /Real-ESRGAN/);
  assert.match(generateGate({ ...base, upscale: 4 }).reason, /off or ×2 on iPhone/);
  const ui = weightsUiState(true, { ...sf4Ready, status: 'missing', ditBytes: 0, taeBytes: 0, upscalerBytes: 0 }, 'sf4');
  assert.match(ui.detail, /sf4 DiT \+ TAEHV \+ Real-ESRGAN upscaler/);
  // LongLive gate: ll4 weights + longlive mode; sf4 weights reject.
  const llReady = { ...sf4Ready, variant: 'll4' };
  const llBase = { available: true, weights: llReady, promptSource: 'gallery', galleryId: 'fox', variant: 'll4', mode: 'longlive', upscale: 2 };
  assert.equal(generateGate(llBase).ok, true);
  assert.match(generateGate({ ...llBase, variant: 'sf4' }).reason, /cannot run in longlive mode/);
  assert.match(generateGate({ ...llBase, mode: 'long' }).reason, /cannot run in long mode/);
  // ll4 weights UI before the manifest is read: no invented size.
  const llUi = weightsUiState(true,
    { status: 'missing', variant: 'll4', ditBytes: 0, taeBytes: 0, expectedDitBytes: 0, expectedTaeBytes: 22642902 },
    'll4');
  assert.equal(llUi.canDownload, true);
  assert.match(llUi.detail, /read from the live manifest/);
});
