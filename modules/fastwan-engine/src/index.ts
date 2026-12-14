import { NativeModule, requireOptionalNativeModule } from 'expo';

import {
  EXPECTED_TAE_BYTES,
  EXPECTED_UPSCALER_BYTES,
  EXPECTED_VARIANTS,
  MANIFEST_URL,
  WEIGHTS_BASE_URL,
  parseGallery,
  parseManifest,
  validateGenerateOptions,
  type GenerateOptions,
  type VariantKey,
  type WeightsStatus,
} from './manifest';

export type {
  AttentionMode,
  F16Mode,
  GenerateMode,
  GenerateOptions,
  VariantKey,
  VariantSpec,
  WeightsStatus,
} from './manifest';
export {
  CLIP_VARIANT_KEYS,
  LONGLIVE_VARIANT_KEYS,
  EMBED_DIM,
  EXPECTED_DIT_BYTES,
  EXPECTED_TAE_BYTES,
  EXPECTED_UPSCALER_BYTES,
  EXPECTED_VARIANTS,
  LONG_VARIANT_KEYS,
  WEIGHTS_BASE_URL,
  isValidLongFrames,
  variantMode,
} from './manifest';

export type WeightsState = {
  status: WeightsStatus;
  /** Variant this state describes (default 'f4'). */
  variant: VariantKey;
  ditBytes: number;
  taeBytes: number;
  upscalerBytes: number;
  expectedDitBytes: number;
  expectedTaeBytes: number;
  expectedUpscalerBytes: number;
  /** Whether `status` required the upscaler file too. */
  includeUpscaler: boolean;
};

export type PrepareWeightsOptions = {
  /** DiT variant to download (default 'f4'). Files for other variants coexist. */
  variant?: VariantKey;
  /** Also download the 2.49 MB Real-ESRGAN upscaler (default false). */
  includeUpscaler?: boolean;
};

export type GenerateResult = {
  videoUri: string;
  /** Native diagnostics line (adapter limits, kv_caps, memory estimate). */
  diagnostics?: string;
  /** Frames actually written (== requested, or fewer for a stopped long run). */
  framesWritten: number;
  /** Long/LongLive mode only: true when Stop ended the run early and this is the partial video. */
  stopped: boolean;
};

export type WeightsProgress = {
  /** 'manifest' | 'dit' | 'tae' | 'upscaler' | 'gallery' | 'verify' | 'ready' */
  phase: string;
  /** Overall fraction across all downloads, 0..1. */
  fraction: number;
  downloadedBytes: number;
  totalBytes: number;
};

export type GenerateProgress = {
  /** Engine phase: 'loading' | 'diagnostics' | 'prepare' | 'denoise' | 'decode' | 'block' | 'encoding' | 'ready'. */
  phase: string;
  fraction: number;
  /** Set on the 'diagnostics' phase: adapter limits, kv_caps, memory estimate. */
  diagnostics?: string;
};

export type GalleryPrompt = {
  /** Embed file name, e.g. "01-a-red-fox-....safetensors". Pass back as galleryId. */
  id: string;
  prompt: string;
};

type FastwanEngineEvents = {
  onWeightsProgress(event: WeightsProgress): void;
  onGenerateProgress(event: GenerateProgress): void;
};

declare class FastwanEngineNativeModule extends NativeModule<FastwanEngineEvents> {
  /** false on platforms with only a stub implementation (Android in v1). */
  readonly available: boolean;
  getWeightsState(variant: string, includeUpscaler: boolean): Promise<WeightsState>;
  prepareWeights(variant: string, includeUpscaler: boolean): Promise<void>;
  listGallery(): Promise<GalleryPrompt[]>;
  generateOnDevice(opts: GenerateOptions): Promise<GenerateResult>;
  cancelGenerate(): Promise<void>;
}

const nativeModule = requireOptionalNativeModule<FastwanEngineNativeModule>('FastwanEngine');

const UNAVAILABLE_MESSAGE =
  'FastWan on-device generation is not available in this build ' +
  '(iOS development/production build with the fastwan-engine native module required; ' +
  'not available in Expo Go, on web, or on Android in v1)';

/** True only when the native iOS engine is linked into this build. */
export function isNativeAvailable(): boolean {
  return nativeModule !== null && nativeModule.available === true;
}

function requireNative(): FastwanEngineNativeModule {
  if (!isNativeAvailable() || nativeModule === null) {
    throw new Error(UNAVAILABLE_MESSAGE);
  }
  return nativeModule;
}

/**
 * On-disk weights state. When the native engine is unavailable this reports
 * `missing` with the expected sizes from the published manifest, so the UI
 * can render download affordances (disabled) instead of crashing. For ll4
 * the expected DiT size is 0 until the live manifest has been read (its
 * file/bytes are manifest-only, never hardcoded).
 */
export async function getWeightsState(
  variant: VariantKey = 'f4',
  includeUpscaler: boolean = false
): Promise<WeightsState> {
  if (!isNativeAvailable() || nativeModule === null) {
    return {
      status: 'missing',
      variant,
      ditBytes: 0,
      taeBytes: 0,
      upscalerBytes: 0,
      expectedDitBytes: EXPECTED_VARIANTS[variant].bytes,
      expectedTaeBytes: EXPECTED_TAE_BYTES,
      expectedUpscalerBytes: EXPECTED_UPSCALER_BYTES,
      includeUpscaler,
    };
  }
  return nativeModule.getWeightsState(variant, includeUpscaler);
}

/**
 * Download-on-first-use: fetches the manifest, then the selected DiT
 * variant (f4 ~877 MB by default; sf4 Self-Forcing, ll4 LongLive 1.0
 * whose file name/size come from the manifest at runtime),
 * the TAE decoder (~23 MB), optionally the Real-ESRGAN upscaler
 * (2.49 MB, `includeUpscaler`), gallery.json and all 16 gallery embed
 * files (~4.3 MB) into app storage, verifying exact byte sizes.
 * Variant files coexist; already-complete files are skipped;
 * partial/wrong-size files are deleted and re-downloaded. Rejects if
 * the native engine is unavailable. Accepts the legacy
 * prepareWeights(onProgress) call shape too.
 */
export async function prepareWeights(
  optionsOrOnProgress?: PrepareWeightsOptions | ((p: WeightsProgress) => void),
  maybeOnProgress?: (p: WeightsProgress) => void
): Promise<void> {
  const options: PrepareWeightsOptions =
    typeof optionsOrOnProgress === 'function' ? {} : (optionsOrOnProgress ?? {});
  const onProgress =
    typeof optionsOrOnProgress === 'function' ? optionsOrOnProgress : maybeOnProgress;
  const variant = options.variant ?? 'f4';
  if (variant !== 'f4' && variant !== 'sf4' && variant !== 'll4') {
    throw new Error(
      `variant ${variant} is not in the verified iPhone matrix (only f4/sf4/ll4); refusing to download it`
    );
  }
  const native = requireNative();
  const subscription = onProgress
    ? native.addListener('onWeightsProgress', onProgress)
    : null;
  try {
    await native.prepareWeights(variant, options.includeUpscaler ?? false);
  } finally {
    subscription?.remove();
  }
}

/**
 * Gallery prompts. Uses the native cache when available; otherwise (Expo Go,
 * web, Android stub) fetches manifest + gallery.json over HTTPS so the UI
 * can still list prompts. Embeds are only downloaded by prepareWeights()
 * (or on demand by generateOnDevice for a single galleryId).
 */
export async function listGallery(): Promise<GalleryPrompt[]> {
  if (isNativeAvailable() && nativeModule !== null) {
    return nativeModule.listGallery();
  }
  const manifestResponse = await fetch(MANIFEST_URL);
  if (!manifestResponse.ok) {
    throw new Error(`FastWan manifest fetch failed: HTTP ${manifestResponse.status}`);
  }
  const manifest = parseManifest(await manifestResponse.json());
  const galleryResponse = await fetch(`${WEIGHTS_BASE_URL}${manifest.galleryPath}`);
  if (!galleryResponse.ok) {
    throw new Error(`FastWan gallery fetch failed: HTTP ${galleryResponse.status}`);
  }
  return parseGallery(await galleryResponse.json()).map(({ id, prompt }) => ({ id, prompt }));
}

/**
 * Generate a video entirely on device, iPhone matrix only: clip (3-step
 * DMD, f4, 480x272, 17/33f), long causal Self-Forcing (sf4) or LongLive
 * 1.0 (ll4, merged LoRA; both 320x192 165/321/477f or 480x272
 * 165/321f, half-KV on), optionally upscaled x2
 * with Real-ESRGAN. Unsupported combinations reject with a clear error;
 * irrelevant cross-mode options (halfKv in clip, attention in long) are
 * stripped instead of throwing. Exactly one of `galleryId` (from
 * listGallery) or `embedsBase64` (raw little-endian f16, seqLen x 4096;
 * seqLen is derived from the byte length when omitted) must be given.
 * Resolves with a file:// URI to an H.264 MP4 (16 fps) in app storage,
 * the frames written, and (long/LongLive mode) whether Stop ended it early with
 * a partial video kept. Rejects with a clear error when weights are
 * missing, the gallery id is unknown, a clip is cancelled via
 * cancelGenerate(), or the native engine is unavailable.
 */
export async function generateOnDevice(
  opts: GenerateOptions,
  onProgress?: (p: GenerateProgress) => void
): Promise<GenerateResult> {
  const native = requireNative();
  const normalized = validateGenerateOptions(opts);
  const subscription = onProgress
    ? native.addListener('onGenerateProgress', onProgress)
    : null;
  try {
    return await native.generateOnDevice(normalized);
  } finally {
    subscription?.remove();
  }
}

/** Cancel/stop the in-flight generateOnDevice call, if any. Clip: discard. Long/LongLive: finish the current block and keep the partial video. No-op otherwise. */
export async function cancelGenerate(): Promise<void> {
  if (!isNativeAvailable() || nativeModule === null) {
    return;
  }
  await nativeModule.cancelGenerate();
}
