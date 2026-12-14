// Pure-logic tests for src/manifest.ts. Runnable without a build step:
//   node --test modules/fastwan-engine/src/__tests__/manifest.test.mjs
// (Node >= 22 strips erasable TypeScript types on import.)
import assert from 'node:assert/strict';
import test from 'node:test';

import {
  EXPECTED_DIT_BYTES,
  EXPECTED_TAE_BYTES,
  EXPECTED_UPSCALER_BYTES,
  base64DecodedLength,
  isValidLongFrames,
  parseGallery,
  parseManifest,
  resolveSeqLen,
  validateGenerateOptions,
  variantMode,
  weightsStatus,
  weightsStatusForVariant,
} from '../manifest.ts';

// Shape verified live 2026-12-14 from https://weights.fastwan.dev/v1/manifest.json
const manifestFixture = {
  model: 'fastwan',
  name: 'FastWan2.1-T2V-1.3B',
  variants: {
    f4: { file: 'fastwan-1.3b-f4.safetensors', bytes: 877080928, label: '4-bit', mobile: true },
    i8: { file: 'fastwan-1.3b-i8.safetensors', bytes: 1562717184, label: 'int8 (half the download)' },
    f16: { file: 'fastwan-1.3b-f16.safetensors', bytes: 2979733280, label: 'f16' },
    sf4: { file: 'self-forcing-1.3b-f4.safetensors', bytes: 837162584, label: 'Long video (Self-Forcing) · 4-bit', name: 'Self-Forcing Wan2.1-T2V-1.3B', causal: true, mobile: true },
    si8: { file: 'self-forcing-1.3b-i8.safetensors', bytes: 1489624408, label: 'Long video (Self-Forcing) · int8', name: 'Self-Forcing Wan2.1-T2V-1.3B', causal: true },
    sf16: { file: 'self-forcing-1.3b-f16.safetensors', bytes: 2838076944, label: 'Long video (Self-Forcing) · f16', name: 'Self-Forcing Wan2.1-T2V-1.3B', causal: true },
  },
  tae: { file: 'taew2_1.safetensors', bytes: 22642902 },
  upscaler: { file: 'realesr-animevideov3.safetensors', bytes: 2490032, scale: 4 },
  gallery: 'gallery/gallery.json',
};

// Shape verified live 2026-12-14 from .../v1/gallery/gallery.json (16 prompts)
const galleryFixture = {
  prompts: [
    {
      prompt:
        'A red fox trots through fresh snow in a birch forest at dawn, its breath steaming, low golden sunlight, shallow depth of field.',
      tokens: 33,
      file: '01-a-red-fox-trots-through-fresh-snow-in-a.safetensors',
    },
    {
      prompt: 'A surfer rides inside a turquoise barrel wave at golden hour, spray catching the light, tracking shot.',
      tokens: 26,
      file: '15-a-surfer-rides-inside-a-turquoise-barrel.safetensors',
    },
  ],
};

test('parseManifest selects the f4 variant and tae', () => {
  const manifest = parseManifest(manifestFixture);
  assert.equal(manifest.dit.file, 'fastwan-1.3b-f4.safetensors');
  assert.equal(manifest.dit.bytes, EXPECTED_DIT_BYTES);
  assert.equal(manifest.tae.bytes, EXPECTED_TAE_BYTES);
  assert.equal(manifest.galleryPath, 'gallery/gallery.json');
});

test('parseManifest rejects malformed manifests', () => {
  assert.throws(() => parseManifest(null), /not an object/);
  assert.throws(() => parseManifest({ variants: {}, tae: manifestFixture.tae, gallery: 'g' }), /variants\.f4/);
  assert.throws(
    () => parseManifest({ ...manifestFixture, variants: { f4: { file: 'a/b.safetensors', bytes: 1 } } }),
    /plain file name/
  );
  assert.throws(
    () => parseManifest({ ...manifestFixture, tae: { file: 't.safetensors', bytes: 0 } }),
    /positive integer/
  );
});

test('parseGallery uses the embed file name as id', () => {
  const entries = parseGallery(galleryFixture);
  assert.equal(entries.length, 2);
  assert.equal(entries[0].id, '01-a-red-fox-trots-through-fresh-snow-in-a.safetensors');
  assert.equal(entries[0].tokens, 33);
  assert.match(entries[1].prompt, /surfer/);
});

test('parseGallery rejects malformed galleries', () => {
  assert.throws(() => parseGallery({}), /prompts array/);
  assert.throws(() => parseGallery({ prompts: [{ prompt: 'x', tokens: 0, file: 'a.safetensors' }] }), /tokens/);
  assert.throws(() => parseGallery({ prompts: [{ prompt: 'x', tokens: 3, file: '../a' }] }), /plain file name/);
});

test('weightsStatus', () => {
  assert.equal(weightsStatus(EXPECTED_DIT_BYTES, EXPECTED_TAE_BYTES), 'ready');
  assert.equal(weightsStatus(0, 0), 'missing');
  assert.equal(weightsStatus(EXPECTED_DIT_BYTES, 0), 'partial');
  assert.equal(weightsStatus(123, EXPECTED_TAE_BYTES), 'partial');
});

test('base64DecodedLength and resolveSeqLen', () => {
  assert.equal(base64DecodedLength('AAAA'), 3);
  assert.equal(base64DecodedLength('AAA='), 2);
  assert.equal(base64DecodedLength('AA=='), 1);
  assert.throws(() => base64DecodedLength('not base64!'), /not valid base64/);
  // 33 tokens x 4096 dims x 2 bytes, matching the first gallery embed payload.
  assert.equal(resolveSeqLen(33 * 4096 * 2), 33);
  assert.equal(resolveSeqLen(33 * 4096 * 2, 33), 33);
  assert.throws(() => resolveSeqLen(100), /not a whole number/);
  assert.throws(() => resolveSeqLen(33 * 4096 * 2, 32), /requires/);
});

test('validateGenerateOptions', () => {
  const base = { seed: 42, width: 480, height: 272, frames: 33, steps: 3 };
  assert.equal(validateGenerateOptions({ ...base, galleryId: 'x.safetensors' }).galleryId, 'x.safetensors');
  assert.throws(() => validateGenerateOptions(base), /exactly one/);
  assert.throws(
    () => validateGenerateOptions({ ...base, galleryId: 'x', embedsBase64: 'AAAA' }),
    /exactly one/
  );
  assert.throws(() => validateGenerateOptions({ ...base, galleryId: 'x', width: 500 }), /multiples of 16/);
  assert.throws(() => validateGenerateOptions({ ...base, galleryId: 'x', frames: 32 }), /4n\+1/);
  assert.throws(() => validateGenerateOptions({ ...base, galleryId: 'x', steps: 4 }), /steps must be 3/);
  assert.throws(() => validateGenerateOptions({ ...base, galleryId: 'x', seed: -1 }), /seed/);
  // base64 embeds: 4096 f16 values = 8192 bytes -> seqLen 1
  const embedsBase64 = Buffer.alloc(8192).toString('base64');
  assert.equal(validateGenerateOptions({ ...base, embedsBase64 }).seqLen, 1);
});

test('parseManifest parses all variants + upscaler, tolerating extra keys', () => {
  const manifest = parseManifest(manifestFixture);
  assert.deepEqual(Object.keys(manifest.variants).sort(), ['f16', 'f4', 'i8', 'sf16', 'sf4', 'si8']);
  assert.equal(manifest.variants.f4.mobile, true);
  assert.equal(manifest.variants.f4.causal, false);
  assert.equal(manifest.variants.i8.mobile, false);
  assert.equal(manifest.variants.sf4.causal, true);
  assert.equal(manifest.variants.sf4.mobile, true);
  assert.equal(manifest.variants.si8.causal, true);
  assert.equal(manifest.variants.sf16.bytes, 2838076944);
  assert.equal(manifest.upscaler.file, 'realesr-animevideov3.safetensors');
  assert.equal(manifest.upscaler.bytes, EXPECTED_UPSCALER_BYTES);
  assert.equal(manifest.upscaler.scale, 4);
  assert.equal(variantMode('f4'), 'clip');
  assert.equal(variantMode('sf16'), 'long');
  // Upscaler is optional in the manifest shape.
  const { upscaler, ...withoutUpscaler } = manifestFixture;
  assert.equal(parseManifest(withoutUpscaler).upscaler, undefined);
});

test('weightsStatusForVariant with and without upscaler', () => {
  const dit = 837162584; // sf4
  assert.equal(weightsStatusForVariant(dit, EXPECTED_TAE_BYTES, 0, dit), 'ready');
  assert.equal(
    weightsStatusForVariant(dit, EXPECTED_TAE_BYTES, 0, dit, EXPECTED_TAE_BYTES, EXPECTED_UPSCALER_BYTES, true),
    'partial'
  );
  assert.equal(
    weightsStatusForVariant(dit, EXPECTED_TAE_BYTES, EXPECTED_UPSCALER_BYTES, dit, EXPECTED_TAE_BYTES, EXPECTED_UPSCALER_BYTES, true),
    'ready'
  );
  assert.equal(weightsStatusForVariant(0, 0, 0, dit), 'missing');
});

test('validateGenerateOptions long mode, upscale, variant/mode match', () => {
  const long = { galleryId: 'x', seed: 1, width: 480, height: 272, frames: 165, steps: 4 };
  // Mode/variant default to clip/f4 unless requested; long is explicit here
  // (165f/4 steps without a mode is rejected as a clip):
  assert.throws(() => validateGenerateOptions(long), /steps must be 3/);
  assert.equal(validateGenerateOptions({ ...long, mode: 'long' }).variant, 'sf4');
  assert.equal(validateGenerateOptions({ ...long, variant: 'si8' }).mode, 'long');
  assert.equal(validateGenerateOptions({ ...long, mode: 'long', upscale: 2 }).upscale, 2);
  for (const frames of [165, 321, 477, 969, 9, 21]) {
    assert.equal(isValidLongFrames(frames), true, `${frames}`);
    assert.equal(validateGenerateOptions({ ...long, mode: 'long', frames }).frames, frames);
  }
  for (const frames of [17, 49, 164, 166, 981]) {
    assert.equal(isValidLongFrames(frames), false, `${frames}`);
    assert.throws(() => validateGenerateOptions({ ...long, mode: 'long', frames }), /9 \+ 12k/);
  }
  assert.throws(() => validateGenerateOptions({ ...long, mode: 'long', steps: 3 }), /steps must be 4/);
  assert.throws(() => validateGenerateOptions({ ...long, mode: 'long', upscale: 3 }), /upscale must be 0, 2, or 4/);
  assert.throws(() => validateGenerateOptions({ ...long, mode: 'long', variant: 'f4' }), /cannot run in long mode/);
  assert.throws(
    () => validateGenerateOptions({ galleryId: 'x', seed: 1, width: 480, height: 272, frames: 33, steps: 3, variant: 'sf4' }),
    /steps must be 4/ // variant sf4 implies long, so clip steps are rejected
  );
  assert.throws(
    () => validateGenerateOptions({ galleryId: 'x', seed: 1, width: 480, height: 272, frames: 33, steps: 3, mode: 'clip', variant: 'sf4' }),
    /cannot run in clip mode/
  );
  assert.throws(() => validateGenerateOptions({ ...long, mode: 'long', attention: 'vsa' }), /clip mode only/);
  assert.throws(
    () => validateGenerateOptions({ galleryId: 'x', seed: 1, width: 480, height: 272, frames: 33, steps: 3, halfKv: true }),
    /long mode only/
  );
  const clip = validateGenerateOptions({
    galleryId: 'x', seed: 1, width: 832, height: 480, frames: 81, steps: 3,
    variant: 'i8', upscale: 4, attention: 'vsa', f16Mode: 'attn-only',
  });
  assert.deepEqual(
    { mode: clip.mode, variant: clip.variant, upscale: clip.upscale, attention: clip.attention, f16Mode: clip.f16Mode },
    { mode: 'clip', variant: 'i8', upscale: 4, attention: 'vsa', f16Mode: 'attn-only' }
  );
});
