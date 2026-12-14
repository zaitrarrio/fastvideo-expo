/**
 * Pure parsing / validation logic for the FastWan weights manifest and
 * prompt gallery. No React Native or Expo imports: this file is unit-tested
 * directly with `node --test` (Node >= 22 type stripping), so keep the
 * TypeScript here erasable-only (no enums, namespaces, or parameter
 * properties).
 *
 * Verified live 2026-12-14:
 *   GET https://weights.fastwan.dev/v1/manifest.json
 *     variants.f4 = { file: "fastwan-1.3b-f4.safetensors", bytes: 877080928, mobile: true }
 *     tae         = { file: "taew2_1.safetensors",         bytes: 22642902 }
 *     gallery     = "gallery/gallery.json"
 *   GET https://weights.fastwan.dev/v1/gallery/gallery.json
 *     { prompts: [{ prompt, tokens, file: "01-....safetensors" }, ...] }  (16 entries)
 *   Each gallery file is a safetensors file with one F16 tensor
 *   `prompt_embeds` of shape [tokens, 4096].
 */

export const WEIGHTS_BASE_URL = 'https://weights.fastwan.dev/v1/';
export const MANIFEST_URL = `${WEIGHTS_BASE_URL}manifest.json`;

/** UMT5 embedding width used by FastWan gallery embeds. */
export const EMBED_DIM = 4096;
/** Bytes per f16 element. */
export const EMBED_BYTES_PER_ELEMENT = 2;

/**
 * Expected sizes from the manifest as verified 2026-12-14. The native side
 * re-reads the live manifest in prepareWeights() and verifies against the
 * sizes it finds there; these constants let getWeightsState() and the
 * unavailable-platform stub report expected sizes before any fetch.
 */
export const EXPECTED_DIT_BYTES = 877_080_928;
export const EXPECTED_TAE_BYTES = 22_642_902;
export const EXPECTED_DIT_FILE = 'fastwan-1.3b-f4.safetensors';
export const EXPECTED_TAE_FILE = 'taew2_1.safetensors';

export type WeightsFileSpec = {
  file: string;
  bytes: number;
};

export type WeightsManifest = {
  dit: WeightsFileSpec;
  tae: WeightsFileSpec;
  /** Path of gallery.json relative to WEIGHTS_BASE_URL, e.g. "gallery/gallery.json". */
  galleryPath: string;
};

export type GalleryEntry = {
  /** Stable id: the embed file name, e.g. "01-a-red-fox-....safetensors". */
  id: string;
  prompt: string;
  tokens: number;
  file: string;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parseFileSpec(value: unknown, label: string): WeightsFileSpec {
  if (!isRecord(value)) {
    throw new Error(`FastWan manifest: ${label} is missing or not an object`);
  }
  const file = value.file;
  const bytes = value.bytes;
  if (typeof file !== 'string' || file.length === 0 || file.includes('/')) {
    throw new Error(`FastWan manifest: ${label}.file is not a plain file name`);
  }
  if (typeof bytes !== 'number' || !Number.isInteger(bytes) || bytes <= 0) {
    throw new Error(`FastWan manifest: ${label}.bytes is not a positive integer`);
  }
  return { file, bytes };
}

/** Parse manifest.json, selecting the mobile f4 DiT variant. Throws on any shape mismatch. */
export function parseManifest(json: unknown): WeightsManifest {
  if (!isRecord(json)) {
    throw new Error('FastWan manifest: top level is not an object');
  }
  const variants = json.variants;
  if (!isRecord(variants)) {
    throw new Error('FastWan manifest: variants is missing or not an object');
  }
  const dit = parseFileSpec(variants.f4, 'variants.f4');
  const tae = parseFileSpec(json.tae, 'tae');
  const galleryPath = json.gallery;
  if (typeof galleryPath !== 'string' || galleryPath.length === 0) {
    throw new Error('FastWan manifest: gallery path is missing');
  }
  return { dit, tae, galleryPath };
}

/** Parse gallery.json into entries whose id is the embed file name. Throws on shape mismatch. */
export function parseGallery(json: unknown): GalleryEntry[] {
  if (!isRecord(json) || !Array.isArray(json.prompts)) {
    throw new Error('FastWan gallery: prompts array is missing');
  }
  return json.prompts.map((entry, index) => {
    if (!isRecord(entry)) {
      throw new Error(`FastWan gallery: prompts[${index}] is not an object`);
    }
    const { prompt, tokens, file } = entry;
    if (typeof prompt !== 'string' || prompt.length === 0) {
      throw new Error(`FastWan gallery: prompts[${index}].prompt is missing`);
    }
    if (typeof tokens !== 'number' || !Number.isInteger(tokens) || tokens <= 0) {
      throw new Error(`FastWan gallery: prompts[${index}].tokens is not a positive integer`);
    }
    if (typeof file !== 'string' || file.length === 0 || file.includes('/')) {
      throw new Error(`FastWan gallery: prompts[${index}].file is not a plain file name`);
    }
    return { id: file, prompt, tokens, file };
  });
}

export type WeightsStatus = 'missing' | 'partial' | 'ready';

/** ready iff both files are present at exactly the expected size. */
export function weightsStatus(
  ditBytes: number,
  taeBytes: number,
  expectedDitBytes: number = EXPECTED_DIT_BYTES,
  expectedTaeBytes: number = EXPECTED_TAE_BYTES
): WeightsStatus {
  if (ditBytes === expectedDitBytes && taeBytes === expectedTaeBytes) {
    return 'ready';
  }
  if (ditBytes > 0 || taeBytes > 0) {
    return 'partial';
  }
  return 'missing';
}

/** Decoded byte length of a base64 string, without decoding it. Throws on invalid input. */
export function base64DecodedLength(base64: string): number {
  const trimmed = base64.replace(/\s+/g, '');
  if (trimmed.length === 0 || trimmed.length % 4 !== 0 || !/^[A-Za-z0-9+/]+={0,2}$/.test(trimmed)) {
    throw new Error('embedsBase64 is not valid base64');
  }
  const padding = trimmed.endsWith('==') ? 2 : trimmed.endsWith('=') ? 1 : 0;
  return (trimmed.length / 4) * 3 - padding;
}

/**
 * Resolve the sequence length for caller-supplied f16 embeds.
 * Embeds must be exactly seqLen * EMBED_DIM f16 values.
 */
export function resolveSeqLen(embedsByteLength: number, seqLen?: number): number {
  const bytesPerToken = EMBED_DIM * EMBED_BYTES_PER_ELEMENT;
  if (seqLen !== undefined) {
    if (!Number.isInteger(seqLen) || seqLen <= 0 || seqLen > 512) {
      throw new Error(`seqLen must be an integer between 1 and 512, got ${seqLen}`);
    }
    if (embedsByteLength !== seqLen * bytesPerToken) {
      throw new Error(
        `embeds are ${embedsByteLength} bytes but seqLen ${seqLen} requires ` +
          `${seqLen * bytesPerToken} bytes (${seqLen} x ${EMBED_DIM} f16)`
      );
    }
    return seqLen;
  }
  if (embedsByteLength === 0 || embedsByteLength % bytesPerToken !== 0) {
    throw new Error(
      `embeds are ${embedsByteLength} bytes, not a whole number of ${EMBED_DIM}-wide f16 rows; ` +
        'pass seqLen explicitly if these are not UMT5 embeds'
    );
  }
  return embedsByteLength / bytesPerToken;
}

export type GenerateOptions = {
  galleryId?: string;
  embedsBase64?: string;
  seqLen?: number;
  seed: number;
  width: number;
  height: number;
  frames: number;
  steps: number;
};

/** Validate generate options; returns a normalized copy (seqLen resolved for base64 embeds). */
export function validateGenerateOptions(opts: GenerateOptions): GenerateOptions {
  const hasGallery = typeof opts.galleryId === 'string' && opts.galleryId.length > 0;
  const hasEmbeds = typeof opts.embedsBase64 === 'string' && opts.embedsBase64.length > 0;
  if (hasGallery === hasEmbeds) {
    throw new Error('generateOnDevice requires exactly one of galleryId or embedsBase64');
  }
  for (const [label, value] of [
    ['width', opts.width],
    ['height', opts.height],
    ['frames', opts.frames],
    ['steps', opts.steps],
  ] as const) {
    if (!Number.isInteger(value) || value <= 0) {
      throw new Error(`${label} must be a positive integer, got ${value}`);
    }
  }
  // Engine geometry rules (rust/include/fastwan_engine.h): width/height are
  // multiples of 16 (VAE 8x * patch 2), frames is 4n+1, and steps is fixed
  // at 3 (the DMD schedule [1000, 757, 522]).
  if (opts.width % 16 !== 0 || opts.height % 16 !== 0) {
    throw new Error(`width and height must be multiples of 16, got ${opts.width}x${opts.height}`);
  }
  if (opts.frames % 4 !== 1) {
    throw new Error(`frames must be 4n+1 (e.g. 33, 49), got ${opts.frames}`);
  }
  if (opts.steps !== 3) {
    throw new Error(`steps must be 3 (FastWan's fixed DMD schedule), got ${opts.steps}`);
  }
  if (!Number.isInteger(opts.seed) || opts.seed < 0) {
    throw new Error(`seed must be a non-negative integer, got ${opts.seed}`);
  }
  if (hasEmbeds) {
    const seqLen = resolveSeqLen(base64DecodedLength(opts.embedsBase64 as string), opts.seqLen);
    return { ...opts, seqLen };
  }
  return { ...opts };
}
