import { NativeModule, requireOptionalNativeModule } from 'expo';

import {
  EXPECTED_DIT_BYTES,
  EXPECTED_TAE_BYTES,
  MANIFEST_URL,
  WEIGHTS_BASE_URL,
  parseGallery,
  parseManifest,
  validateGenerateOptions,
  type GenerateOptions,
  type WeightsStatus,
} from './manifest';

export type { GenerateOptions, WeightsStatus };
export { EMBED_DIM, EXPECTED_DIT_BYTES, EXPECTED_TAE_BYTES, WEIGHTS_BASE_URL } from './manifest';

export type WeightsState = {
  status: WeightsStatus;
  ditBytes: number;
  taeBytes: number;
  expectedDitBytes: number;
  expectedTaeBytes: number;
};

export type WeightsProgress = {
  /** 'manifest' | 'dit' | 'tae' | 'gallery' | 'verify' | 'ready' */
  phase: string;
  /** Overall fraction across all downloads, 0..1. */
  fraction: number;
  downloadedBytes: number;
  totalBytes: number;
};

export type GenerateProgress = {
  /** Engine phase: 'loading' | 'prepare' | 'denoise' | 'decode' | 'encoding' | 'ready'. */
  phase: string;
  fraction: number;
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
  getWeightsState(): Promise<WeightsState>;
  prepareWeights(): Promise<void>;
  listGallery(): Promise<GalleryPrompt[]>;
  generateOnDevice(opts: GenerateOptions): Promise<{ videoUri: string }>;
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
 * can render download affordances (disabled) instead of crashing.
 */
export async function getWeightsState(): Promise<WeightsState> {
  if (!isNativeAvailable() || nativeModule === null) {
    return {
      status: 'missing',
      ditBytes: 0,
      taeBytes: 0,
      expectedDitBytes: EXPECTED_DIT_BYTES,
      expectedTaeBytes: EXPECTED_TAE_BYTES,
    };
  }
  return nativeModule.getWeightsState();
}

/**
 * Download-on-first-use: fetches the manifest, then the f4 DiT weights
 * (~877 MB), the TAE decoder (~23 MB), gallery.json and all 16 gallery
 * embed files (~4.3 MB) into app storage, verifying exact byte sizes.
 * Already-complete files are skipped; partial/wrong-size files are deleted
 * and re-downloaded. Rejects if the native engine is unavailable.
 */
export async function prepareWeights(
  onProgress?: (p: WeightsProgress) => void
): Promise<void> {
  const native = requireNative();
  const subscription = onProgress
    ? native.addListener('onWeightsProgress', onProgress)
    : null;
  try {
    await native.prepareWeights();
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
 * Generate a video entirely on device. Exactly one of `galleryId` (from
 * listGallery) or `embedsBase64` (raw little-endian f16, seqLen x 4096;
 * seqLen is derived from the byte length when omitted) must be given.
 * Resolves with a file:// URI to an H.264 MP4 (16 fps) in app storage.
 * Rejects with a clear error when weights are missing, the gallery id is
 * unknown, generation is cancelled via cancelGenerate(), or the native
 * engine is unavailable.
 */
export async function generateOnDevice(
  opts: GenerateOptions,
  onProgress?: (p: GenerateProgress) => void
): Promise<{ videoUri: string }> {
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

/** Cancel the in-flight generateOnDevice call, if any. No-op otherwise. */
export async function cancelGenerate(): Promise<void> {
  if (!isNativeAvailable() || nativeModule === null) {
    return;
  }
  await nativeModule.cancelGenerate();
}
