import { test } from 'node:test';
import assert from 'node:assert';
import {
  ALL_ATTENTION, ALL_CLIP_LENGTHS, ALL_F16_MODES, ALL_LONG_LENGTHS, ALL_SIZES,
  ALL_UPSCALES, ALL_VARIANT_KEYS, attentionOptionState, cacheFramesFor,
  clampSelection, defaultSelection, estimateOnDeviceMemoryBytes,
  f16OptionState, formatMemoryEstimate, framesOptionState, halfKvOptionState,
  sizeOptionState, supportedFrames, upscaleOptionState, validateSelection,
  variantOptionState,
} from '../src/supportMatrix.ts';
import {
  OD_DEFAULT_SETTINGS, clampOdSettings, runOnDeviceGenerate, selectionForMode,
} from '../src/ondevice.ts';
import { MODELS } from '../src/models.ts';

test('matrix defaults are the safest configs', () => {
  assert.deepEqual(defaultSelection('clip'), {
    mode: 'clip', variant: 'f4', width: 480, height: 272, frames: 33,
    upscale: 0, attention: 'auto', f16Mode: 'off', halfKv: false,
  });
  assert.deepEqual(defaultSelection('long'), {
    mode: 'long', variant: 'sf4', width: 320, height: 192, frames: 165,
    upscale: 0, attention: 'auto', f16Mode: 'off', halfKv: true,
  });
  // LongLive defaults: safest long config, ll4.
  assert.deepEqual(defaultSelection('longlive'), {
    mode: 'longlive', variant: 'll4', width: 320, height: 192, frames: 165,
    upscale: 0, attention: 'auto', f16Mode: 'off', halfKv: true,
  });
  assert.deepEqual(OD_DEFAULT_SETTINGS, {
    clipVariant: 'f4', longVariant: 'sf4', longliveVariant: 'll4',
    upscale: 0, attention: 'auto', f16Mode: 'off', halfKv: true,
    clipWidth: 480, clipHeight: 272, clipFrames: 33,
    longWidth: 320, longHeight: 192, longFrames: 165,
    longliveWidth: 320, longliveHeight: 192, longliveFrames: 165,
  });
});

test('every supported combination validates clean', () => {
  for (const frames of [17, 33]) {
    for (const upscale of [0, 2]) {
      assert.deepEqual(validateSelection({
        ...defaultSelection('clip'), frames, upscale,
      }), []);
    }
  }
  for (const mode of ['long', 'longlive']) {
    for (const [width, height, framesList, cache] of [
      [320, 192, [165, 321, 477], 12],
      [480, 272, [165, 321], 9],
    ]) {
      assert.deepEqual(supportedFrames(mode, width, height), framesList);
      assert.equal(cacheFramesFor(mode, width, height), cache);
      for (const frames of framesList) {
        for (const upscale of [0, 2]) {
          assert.deepEqual(validateSelection({
            ...defaultSelection(mode), width, height, frames, upscale,
          }), [], `${mode} ${width}x${height} ${frames}f x${upscale}`);
        }
      }
    }
  }
});

test('every disabled combination has a reason', () => {
  // Variants: only f4 clip / sf4 long / ll4 longlive. SFwan weights are
  // not LongLive weights and vice versa (cross-mode checkpoint reason).
  for (const mode of ['clip', 'long', 'longlive']) {
    for (const variant of ALL_VARIANT_KEYS) {
      const state = variantOptionState(mode, variant);
      const supported = variant === (mode === 'clip' ? 'f4' : mode === 'long' ? 'sf4' : 'll4');
      assert.equal(state.supported, supported, `${mode}/${variant}`);
      if (!supported) assert.match(state.reason, /checkpoint|not phone-flagged/);
    }
  }
  assert.match(variantOptionState('longlive', 'sf4').reason, /long checkpoint/);
  assert.match(variantOptionState('long', 'll4').reason, /longlive checkpoint/);
  // Sizes.
  for (const mode of ['clip', 'long', 'longlive']) {
    for (const size of ALL_SIZES) {
      const state = sizeOptionState(mode, size.width, size.height);
      const supported = mode === 'clip'
        ? size.label === '480×272'
        : ['320×192', '480×272'].includes(size.label);
      assert.equal(state.supported, supported, `${mode}/${size.label}`);
      if (!supported) assert.match(state.reason, /not a supported iPhone/);
    }
  }
  // Frames per size.
  for (const frames of ALL_CLIP_LENGTHS) {
    const state = framesOptionState('clip', 480, 272, frames);
    assert.equal(state.supported, [17, 33].includes(frames), `clip ${frames}`);
    if (!state.supported) assert.match(state.reason, /not supported/);
  }
  for (const mode of ['long', 'longlive']) {
    for (const frames of ALL_LONG_LENGTHS) {
      assert.equal(framesOptionState(mode, 320, 192, frames).supported,
        [165, 321, 477].includes(frames), `${mode} 320 ${frames}`);
      assert.equal(framesOptionState(mode, 480, 272, frames).supported,
        [165, 321].includes(frames), `${mode} 480 ${frames}`);
    }
  }
  // Upscale / attention / f16 / half-KV.
  for (const upscale of ALL_UPSCALES) {
    assert.equal(upscaleOptionState(upscale).supported, upscale !== 4);
  }
  assert.match(upscaleOptionState(4).reason, /×2 only/);
  for (const attention of ALL_ATTENTION) {
    assert.equal(attentionOptionState('clip', attention).supported, attention === 'auto');
    assert.equal(attentionOptionState('long', attention).supported, false);
    assert.match(attentionOptionState('long', attention).reason, /does not apply to long/);
    assert.equal(attentionOptionState('longlive', attention).supported, false);
    assert.match(attentionOptionState('longlive', attention).reason, /does not apply to longlive/);
  }
  for (const f16Mode of ALL_F16_MODES) {
    assert.equal(f16OptionState(f16Mode).supported, f16Mode === 'off');
  }
  assert.equal(halfKvOptionState('long', true).supported, true);
  assert.equal(halfKvOptionState('long', false).supported, false);
  assert.match(halfKvOptionState('long', false).reason, /locked on/);
  assert.equal(halfKvOptionState('longlive', true).supported, true);
  assert.equal(halfKvOptionState('longlive', false).supported, false);
  assert.match(halfKvOptionState('longlive', false).reason, /locked on for longlive/);
  assert.equal(halfKvOptionState('clip', true).supported, false);
  assert.equal(halfKvOptionState('clip', false).supported, false);
  assert.match(halfKvOptionState('clip', true).reason, /does not apply to clip/);
});

test('validateSelection rejects desktop ranges, ignores irrelevant leaks', () => {
  const desktopClip = {
    mode: 'clip', variant: 'f16', width: 832, height: 480, frames: 81,
    upscale: 4, attention: 'vsa', f16Mode: 'on', halfKv: true,
  };
  const errors = validateSelection(desktopClip);
  assert.ok(errors.length >= 5, errors.join(' | '));
  // halfKv in clip is irrelevant: not an error by itself.
  assert.deepEqual(validateSelection({ ...defaultSelection('clip'), halfKv: true }), []);
  // attention in long is irrelevant: not an error by itself.
  assert.deepEqual(validateSelection({ ...defaultSelection('long'), attention: 'vsa' }), []);
  assert.ok(validateSelection({ ...defaultSelection('long'), halfKv: false }).length > 0);
  // LongLive: same leak rules; sf4 weights in longlive mode reject.
  assert.deepEqual(validateSelection({ ...defaultSelection('longlive'), attention: 'vsa' }), []);
  assert.ok(validateSelection({ ...defaultSelection('longlive'), halfKv: false }).length > 0);
  assert.ok(validateSelection({ ...defaultSelection('longlive'), variant: 'sf4' }).length > 0);
  assert.ok(validateSelection({ ...defaultSelection('long'), variant: 'll4' }).length > 0);
  assert.ok(validateSelection({ ...defaultSelection('longlive'), upscale: 4 }).length > 0);
});

test('clamping: dependent controls re-validate together', () => {
  // Size change 320 -> 480 clamps 477f to 321f.
  assert.equal(clampSelection({ mode: 'long', width: 480, height: 272, frames: 477 }).frames, 321);
  assert.equal(clampSelection({ mode: 'long', width: 320, height: 192, frames: 969 }).frames, 477);
  assert.equal(clampSelection({ mode: 'clip', frames: 81 }).frames, 33);
  assert.equal(clampSelection({ mode: 'clip', frames: 49 }).frames, 33);
  assert.equal(clampSelection({ mode: 'clip', frames: 17 }).frames, 17);
  // Unsupported size falls back to the safest size for the mode.
  const long640 = clampSelection({ mode: 'long', width: 640, height: 352, frames: 969 });
  assert.deepEqual([long640.width, long640.height, long640.frames], [320, 192, 477]);
  const clip832 = clampSelection({ mode: 'clip', width: 832, height: 480, frames: 81 });
  assert.deepEqual([clip832.width, clip832.height, clip832.frames], [480, 272, 33]);
  // Variants / upscale / attention / f16 / half-KV.
  assert.equal(clampSelection({ mode: 'clip', variant: 'i8' }).variant, 'f4');
  assert.equal(clampSelection({ mode: 'long', variant: 'sf16' }).variant, 'sf4');
  assert.equal(clampSelection({ mode: 'long', variant: 'f4' }).variant, 'sf4');
  assert.equal(clampSelection({ mode: 'long', variant: 'll4' }).variant, 'sf4');
  assert.equal(clampSelection({ mode: 'longlive', variant: 'sf4' }).variant, 'll4');
  assert.equal(clampSelection({ mode: 'longlive', width: 480, height: 272, frames: 477 }).frames, 321);
  assert.equal(clampSelection({ mode: 'longlive', width: 640, height: 352, frames: 969 }).width, 320);
  assert.equal(clampSelection({ mode: 'longlive', halfKv: false }).halfKv, true);
  assert.equal(clampSelection({ mode: 'clip', upscale: 4 }).upscale, 2);
  assert.equal(clampSelection({ mode: 'clip', upscale: 3 }).upscale, 0);
  assert.equal(clampSelection({ mode: 'clip', attention: 'vsa' }).attention, 'auto');
  assert.equal(clampSelection({ mode: 'long', f16Mode: 'on' }).f16Mode, 'off');
  assert.equal(clampSelection({ mode: 'long', halfKv: false }).halfKv, true);
  assert.equal(clampSelection({ mode: 'clip', halfKv: true }).halfKv, false);
  // Garbage in, safest defaults out; result always validates.
  for (const garbage of [null, undefined, {}, { mode: 'banana', width: 'x', frames: NaN }]) {
    const clamped = clampSelection(garbage);
    assert.deepEqual(validateSelection(clamped), []);
  }
});

test('persisted build-8 settings clamp on load', () => {
  const build8 = {
    clipVariant: 'f16', longVariant: 'si8', upscale: 4, attention: 'vsa',
    f16Mode: 'attn-only', halfKv: false,
    clipWidth: 832, clipHeight: 480, clipFrames: 81,
    longWidth: 480, longHeight: 272, longFrames: 477,
  };
  const clamped = clampOdSettings(build8);
  assert.deepEqual(clamped, {
    clipVariant: 'f4', longVariant: 'sf4', longliveVariant: 'll4',
    upscale: 2, attention: 'auto', f16Mode: 'off', halfKv: true,
    clipWidth: 480, clipHeight: 272, clipFrames: 33,
    longWidth: 480, longHeight: 272, longFrames: 321, // 477 clamped by size
    longliveWidth: 320, longliveHeight: 192, longliveFrames: 165,
  });
  assert.deepEqual(validateSelection(selectionForMode(clamped, 'clip')), []);
  assert.deepEqual(validateSelection(selectionForMode(clamped, 'long')), []);
  assert.deepEqual(validateSelection(selectionForMode(clamped, 'longlive')), []);
  // A persisted LongLive selection clamps independently of SFwan's.
  const ll = clampOdSettings({
    ...OD_DEFAULT_SETTINGS, longliveWidth: 480, longliveHeight: 272, longliveFrames: 477,
  });
  assert.equal(ll.longliveFrames, 321);
  assert.equal(ll.longFrames, 165); // SFwan settings untouched
  assert.deepEqual(clampOdSettings(null), OD_DEFAULT_SETTINGS);
  assert.deepEqual(clampOdSettings('junk'), OD_DEFAULT_SETTINGS);
  // A supported build-8 selection survives untouched.
  const supported = { ...OD_DEFAULT_SETTINGS, longWidth: 480, longHeight: 272, longFrames: 321, upscale: 2 };
  assert.deepEqual(clampOdSettings(supported), supported);
});

test('memory estimate matches the audit numbers', () => {
  const smallest = estimateOnDeviceMemoryBytes(defaultSelection('long'));
  assert.equal(smallest.kvCacheBytes, 530_841_600); // half-KV, cache 12 @320x192
  assert.equal(smallest.crossKvBytes, 188_743_680);
  assert.equal(smallest.cacheFrames, 12);
  assert.ok(smallest.totalBytes > 1_700_000_000, formatMemoryEstimate(smallest));
  const full = estimateOnDeviceMemoryBytes(defaultSelection('long'), false);
  assert.equal(full.kvCacheBytes, 2 * smallest.kvCacheBytes); // f32 doubles
  assert.match(formatMemoryEstimate(full), /half-KV unavailable/);
  const big = estimateOnDeviceMemoryBytes({
    ...defaultSelection('long'), width: 480, height: 272,
  });
  assert.equal(big.kvCacheBytes, 846_028_800);
  assert.ok(big.totalBytes > smallest.totalBytes);
  const clip = estimateOnDeviceMemoryBytes(defaultSelection('clip'));
  assert.equal(clip.kvCacheBytes, 0);
  // LongLive estimate: same cache/workspace as long; DiT bytes are
  // manifest-only, so without an override the estimate is a floor that
  // says so, and with the manifest size it matches the long total at
  // the same DiT size.
  const llUnknown = estimateOnDeviceMemoryBytes(defaultSelection('longlive'));
  assert.equal(llUnknown.kvCacheBytes, smallest.kvCacheBytes);
  assert.equal(llUnknown.cacheFrames, 12);
  assert.equal(llUnknown.ditBytesKnown, false);
  assert.match(formatMemoryEstimate(llUnknown), /LongLive DiT.*manifest/);
  const llKnown = estimateOnDeviceMemoryBytes(
    defaultSelection('longlive'), undefined, 837_162_584);
  assert.equal(llKnown.ditBytesKnown, true);
  assert.equal(llKnown.totalBytes, smallest.totalBytes);
});

test('runOnDeviceGenerate strips cross-mode leaks before the bridge', async () => {
  const seen = [];
  const bridge = {
    isNativeAvailable: () => true,
    getWeightsState: async () => ({ status: 'ready' }),
    prepareWeights: async () => {},
    listGallery: async () => [],
    generateOnDevice: async (opts) => { seen.push(opts); return { videoUri: 'file:///x.mp4' }; },
    cancelGenerate: async () => {},
  };
  const ready = {
    status: 'ready', variant: 'f4', ditBytes: 1, taeBytes: 1,
    expectedDitBytes: 1, expectedTaeBytes: 1,
  };
  const gate = { available: true, weights: ready, promptSource: 'gallery', galleryId: 'fox' };
  // halfKv=true in clip (the exact build-8 default leak) must not throw
  // and must not reach the bridge.
  await runOnDeviceGenerate(bridge, gate, {
    galleryId: 'fox', seed: 7, width: 480, height: 272, frames: 33, steps: 3,
    mode: 'clip', variant: 'f4', halfKv: true, attention: 'auto', f16Mode: 'off', upscale: 0,
  });
  assert.equal('halfKv' in seen[0], false);
  // attention leaked into long likewise.
  await runOnDeviceGenerate(bridge,
    { ...gate, weights: { ...ready, variant: 'sf4' } },
    {
      galleryId: 'fox', seed: 7, width: 320, height: 192, frames: 165, steps: 4,
      mode: 'long', variant: 'sf4', attention: 'vsa', halfKv: true, upscale: 0,
    });
  assert.equal('attention' in seen[1], false);
  assert.equal(seen[1].halfKv, true);
  // LongLive: attention leak stripped, halfKv locked, ll4/mode kept.
  await runOnDeviceGenerate(bridge,
    { ...gate, weights: { ...ready, variant: 'll4' } },
    {
      galleryId: 'fox', seed: 7, width: 320, height: 192, frames: 165, steps: 4,
      mode: 'longlive', variant: 'll4', attention: 'vsa', halfKv: true, upscale: 2,
    });
  assert.equal('attention' in seen[2], false);
  assert.equal(seen[2].halfKv, true);
  assert.equal(seen[2].mode, 'longlive');
  assert.equal(seen[2].variant, 'll4');
  // Relevant unsupported values reject before the bridge.
  await assert.rejects(() => runOnDeviceGenerate(bridge, gate, {
    galleryId: 'fox', seed: 7, width: 832, height: 480, frames: 81, steps: 3, mode: 'clip',
  }), /not a supported iPhone clip size/);
  await assert.rejects(() => runOnDeviceGenerate(bridge, gate, {
    galleryId: 'fox', seed: 7, width: 480, height: 272, frames: 33, steps: 3,
    mode: 'clip', upscale: 4,
  }), /×2 only/);
  assert.equal(seen.length, 3);
});

test('LongLive copy: real on-device 1.0, SFwan never labelled LongLive', () => {
  const longlive = MODELS.find((m) => m.id === 'longlive');
  assert.match(longlive.tagline, /ON DEVICE/);
  assert.match(longlive.tagline, /ll4/);
  assert.match(longlive.tagline, /merged/);
  assert.match(longlive.tagline, /No mid-stream prompt switch/);
  assert.doesNotMatch(longlive.tagline + longlive.runtime, /NOT available on device/);
  assert.doesNotMatch(longlive.tagline + longlive.runtime, /cli_only/);
  assert.equal(longlive.variants.length, 1);
  assert.match(longlive.variants[0].label, /LongLive 1\.0/);
  assert.deepEqual(longlive.defaults, { width: 320, height: 192, frames: 165, steps: 4 });
  // SFwan is Self-Forcing, never LongLive.
  const sfwan = MODELS.find((m) => m.id === 'sfwan');
  assert.match(sfwan.tagline, /Self-Forcing/);
  assert.doesNotMatch(sfwan.tagline, /LongLive/);
});
