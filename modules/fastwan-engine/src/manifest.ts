/**
 * Pure parsing / validation logic for the FastWan weights manifest and
 * prompt gallery. No React Native or Expo imports: this file is unit-tested
 * directly with `node --test` (Node >= 22 type stripping), so keep the
 * TypeScript here erasable-only (no enums, namespaces, or parameter
 * properties).
 *
 * Verified live 2026-12-14:
 *   GET https://weights.fastwan.dev/v1/manifest.json
 *     variants.f4  = { file: "fastwan-1.3b-f4.safetensors",       bytes: 877080928,  mobile: true }
 *     variants.i8  = { file: "fastwan-1.3b-i8.safetensors",       bytes: 1562717184 }
 *     variants.f16 = { file: "fastwan-1.3b-f16.safetensors",      bytes: 2979733280 }
 *     variants.sf4 = { file: "self-forcing-1.3b-f4.safetensors",  bytes: 837162584,  causal: true, mobile: true }
 *     variants.si8 = { file: "self-forcing-1.3b-i8.safetensors",  bytes: 1489624408, causal: true }
 *     variants.sf16= { file: "self-forcing-1.3b-f16.safetensors", bytes: 2838076944, causal: true }
 *     tae          = { file: "taew2_1.safetensors",               bytes: 22642902 }
 *     upscaler     = { file: "realesr-animevideov3.safetensors",   bytes: 2490032, scale: 4 }
 *     gallery      = "gallery/gallery.json"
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
export const EXPECTED_UPSCALER_BYTES = 2_490_032;
export const EXPECTED_UPSCALER_FILE = 'realesr-animevideov3.safetensors';

/** DiT variant keys in the manifest. Clip: f4/i8/f16. Long (Self-Forcing
 *  causal): sf4/si8/sf16. LongLive 1.0 causal: ll4. */
export type VariantKey = 'f4' | 'i8' | 'f16' | 'sf4' | 'si8' | 'sf16' | 'll4';
export const CLIP_VARIANT_KEYS: VariantKey[] = ['f4', 'i8', 'f16'];
export const LONG_VARIANT_KEYS: VariantKey[] = ['sf4', 'si8', 'sf16'];
export const LONGLIVE_VARIANT_KEYS: VariantKey[] = ['ll4'];

export type VariantSpec = {
  file: string;
  bytes: number;
  label?: string;
  name?: string;
  /** Long causal checkpoint (Self-Forcing sf4/si8/sf16, LongLive ll4). */
  causal: boolean;
  /** Flagged mobile in the manifest (f4, sf4, and ll4). */
  mobile: boolean;
};

/** Fallback variant specs from the manifest as verified 2026-12-14. */
export const EXPECTED_VARIANTS: Record<VariantKey, VariantSpec> = {
  f4: { file: 'fastwan-1.3b-f4.safetensors', bytes: 877_080_928, label: '4-bit', causal: false, mobile: true },
  i8: { file: 'fastwan-1.3b-i8.safetensors', bytes: 1_562_717_184, label: 'int8', causal: false, mobile: false },
  f16: { file: 'fastwan-1.3b-f16.safetensors', bytes: 2_979_733_280, label: 'f16', causal: false, mobile: false },
  sf4: { file: 'self-forcing-1.3b-f4.safetensors', bytes: 837_162_584, label: 'Long video (Self-Forcing) · 4-bit', causal: true, mobile: true },
  si8: { file: 'self-forcing-1.3b-i8.safetensors', bytes: 1_489_624_408, label: 'Long video (Self-Forcing) · int8', causal: true, mobile: false },
  sf16: { file: 'self-forcing-1.3b-f16.safetensors', bytes: 2_838_076_944, label: 'Long video (Self-Forcing) · f16', causal: true, mobile: false },
  // Manifest-only sentinel: file '' / bytes 0 mean "unknown until the
  // live manifest is read" (prepareWeights/getWeightsState resolve the
  // real file name and byte size from manifest.json at runtime).
  ll4: { file: '', bytes: 0, label: 'LongLive 1.0 · 4-bit (merged LoRA)', causal: true, mobile: true },
};

export function isVariantKey(value: unknown): value is VariantKey {
  return typeof value === 'string' && value in EXPECTED_VARIANTS;
}

/** 'clip' f4/i8/f16, 'long' Self-Forcing sf4/si8/sf16, 'longlive' ll4. */
export function variantMode(variant: VariantKey): 'clip' | 'long' | 'longlive' {
  if (variant === 'll4') return 'longlive';
  return EXPECTED_VARIANTS[variant].causal ? 'long' : 'clip';
}

export type WeightsFileSpec = {
  file: string;
  bytes: number;
};

export type WeightsManifest = {
  /** All DiT variants keyed by variant key (extra manifest keys tolerated). */
  variants: Record<string, VariantSpec>;
  /** The mobile clip variant (variants.f4), kept for existing callers. */
  dit: WeightsFileSpec;
  tae: WeightsFileSpec;
  /** Real-ESRGAN upscaler spec, when the manifest carries one. */
  upscaler?: WeightsFileSpec & { scale?: number };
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

function parseVariantSpec(value: unknown, label: string): VariantSpec {
  const spec = parseFileSpec(value, label);
  const record = value as Record<string, unknown>;
  return {
    ...spec,
    label: typeof record.label === 'string' ? record.label : undefined,
    name: typeof record.name === 'string' ? record.name : undefined,
    causal: record.causal === true,
    mobile: record.mobile === true,
  };
}

/**
 * Parse manifest.json: every DiT variant (with label/causal/mobile/name
 * when present; unknown extra keys are tolerated), the TAE decoder, the
 * optional upscaler, and the gallery path. Throws on any shape mismatch.
 */
export function parseManifest(json: unknown): WeightsManifest {
  if (!isRecord(json)) {
    throw new Error('FastWan manifest: top level is not an object');
  }
  const rawVariants = json.variants;
  if (!isRecord(rawVariants)) {
    throw new Error('FastWan manifest: variants is missing or not an object');
  }
  const variants: Record<string, VariantSpec> = {};
  for (const [key, value] of Object.entries(rawVariants)) {
    variants[key] = parseVariantSpec(value, `variants.${key}`);
  }
  if (!variants.f4) {
    throw new Error('FastWan manifest: variants.f4 is missing or not an object');
  }
  const dit = variants.f4;
  const tae = parseFileSpec(json.tae, 'tae');
  let upscaler: WeightsManifest['upscaler'];
  if (json.upscaler !== undefined) {
    const spec = parseFileSpec(json.upscaler, 'upscaler');
    const scale = (json.upscaler as Record<string, unknown>).scale;
    upscaler = { ...spec, scale: typeof scale === 'number' ? scale : undefined };
  }
  const galleryPath = json.gallery;
  if (typeof galleryPath !== 'string' || galleryPath.length === 0) {
    throw new Error('FastWan manifest: gallery path is missing');
  }
  return { variants, dit, tae, upscaler, galleryPath };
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

/**
 * ready iff the variant DiT + TAE (and the upscaler, when included) are
 * present at exactly the expected size.
 */
export function weightsStatusForVariant(
  ditBytes: number,
  taeBytes: number,
  upscalerBytes: number,
  expectedDitBytes: number,
  expectedTaeBytes: number = EXPECTED_TAE_BYTES,
  expectedUpscalerBytes: number = EXPECTED_UPSCALER_BYTES,
  includeUpscaler: boolean = false
): WeightsStatus {
  const ready =
    ditBytes === expectedDitBytes &&
    taeBytes === expectedTaeBytes &&
    (!includeUpscaler || upscalerBytes === expectedUpscalerBytes);
  if (ready) {
    return 'ready';
  }
  if (ditBytes > 0 || taeBytes > 0 || (includeUpscaler && upscalerBytes > 0)) {
    return 'partial';
  }
  return 'missing';
}

export type GenerateMode = 'clip' | 'long' | 'longlive';
export type AttentionMode = 'auto' | 'dense' | 'vsa';
export type F16Mode = 'off' | 'on' | 'attn-only';

export type GenerateOptions = {
  galleryId?: string;
  embedsBase64?: string;
  seqLen?: number;
  seed: number;
  width: number;
  height: number;
  frames: number;
  /** Clip: fixed 3 (DMD). Long: 4 forwards/block (informational; engine-fixed). */
  steps: number;
  /** DiT variant; default f4 (clip) / sf4 (long) / ll4 (longlive). Must match `mode`. */
  variant?: VariantKey;
  /** Default: derived from `variant`, else 'clip'. */
  mode?: GenerateMode;
  /** Real-ESRGAN upscale: 0 (off, default) or 2. x4 is outside the iPhone matrix. */
  upscale?: 0 | 2 | 4;
  /** Clip only, 'auto' only on iPhone. Ignored (stripped) in long/LongLive mode. */
  attention?: AttentionMode;
  /** f16 math kernels: 'off' only on iPhone. */
  f16Mode?: F16Mode;
  /** Long/LongLive only, locked on. Ignored (stripped) in clip mode. */
  halfKv?: boolean;
};

/** Long-mode length rule: frames = 9 + 12k within 9..969. */
export function isValidLongFrames(frames: number): boolean {
  return (
    Number.isInteger(frames) && frames >= 9 && frames <= 969 && (frames - 9) % 12 === 0
  );
}

/**
 * iPhone support matrix (mirror of the app's src/supportMatrix.ts; each
 * layer validates independently). Exactly the fastwan.dev mobile matrix:
 * clip f4 480x272 17/33f; long sf4 and LongLive ll4 320x192
 * 165/321/477f (cache 12) and 480x272 165/321f (cache 9), half-KV on;
 * upscale off/x2; attention auto; f16 off. Desktop ranges are rejected,
 * never warned-through.
 */
export const IPHONE_MATRIX = {
  clip: { variant: 'f4', sizes: [{ width: 480, height: 272, frames: [17, 33] }] },
  long: {
    variant: 'sf4',
    sizes: [
      { width: 320, height: 192, frames: [165, 321, 477] },
      { width: 480, height: 272, frames: [165, 321] },
    ],
  },
  longlive: {
    variant: 'll4',
    sizes: [
      { width: 320, height: 192, frames: [165, 321, 477] },
      { width: 480, height: 272, frames: [165, 321] },
    ],
  },
} as const;

/** Validate generate options against the iPhone matrix; returns a normalized copy (mode/variant/upscale/attention/f16Mode/halfKv defaulted, irrelevant cross-mode options stripped, seqLen resolved for base64 embeds). */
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
  const mode: GenerateMode = opts.mode ?? (opts.variant ? variantMode(opts.variant) : 'clip');
  if (mode !== 'clip' && mode !== 'long' && mode !== 'longlive') {
    throw new Error(`mode must be 'clip', 'long' or 'longlive', got ${opts.mode}`);
  }
  const longLike = mode !== 'clip';
  const variant: VariantKey =
    opts.variant ?? (mode === 'longlive' ? 'll4' : mode === 'long' ? 'sf4' : 'f4');
  if (!isVariantKey(variant)) {
    throw new Error(
      `variant must be one of ${Object.keys(EXPECTED_VARIANTS).join('/')}, got ${opts.variant}`
    );
  }
  if (variantMode(variant) !== mode) {
    throw new Error(
      `variant ${variant} is a ${variantMode(variant)} checkpoint and cannot run in ${mode} mode`
    );
  }
  const matrix = IPHONE_MATRIX[mode];
  if (variant !== matrix.variant) {
    throw new Error(
      `variant ${variant} is not in the verified iPhone matrix (only ${matrix.variant} ` +
        `for ${mode}; other variants are not phone-flagged and risk out-of-memory crashes)`
    );
  }
  const size = matrix.sizes.find((z) => z.width === opts.width && z.height === opts.height);
  if (!size) {
    throw new Error(
      `${opts.width}x${opts.height} is not a supported iPhone ${mode} size ` +
        `(supported: ${matrix.sizes.map((z) => `${z.width}x${z.height}`).join(', ')})`
    );
  }
  if (!(size.frames as readonly number[]).includes(opts.frames)) {
    throw new Error(
      `${opts.frames} frames is not supported at ${opts.width}x${opts.height} on iPhone ` +
        `(supported: ${size.frames.join('/')})`
    );
  }
  const upscale = opts.upscale ?? 0;
  if (upscale !== 0 && upscale !== 2) {
    throw new Error(
      `upscale must be 0 or 2 on iPhone (x4 is outside the verified matrix), got ${opts.upscale}`
    );
  }
  // Irrelevant cross-mode options are stripped, never thrown on: a leaked
  // halfKv in clip or attention in long was a proven build-8 defect.
  const attention: AttentionMode = longLike ? 'auto' : (opts.attention ?? 'auto');
  if (attention !== 'auto') {
    throw new Error(
      `attention must be 'auto' on iPhone (auto resolves to dense at 17/33 frames), got ${opts.attention}`
    );
  }
  const f16Mode: F16Mode = opts.f16Mode ?? 'off';
  if (f16Mode !== 'off') {
    throw new Error(`f16Mode must be 'off' on iPhone, got ${opts.f16Mode}`);
  }
  const halfKv = longLike;
  if (longLike && opts.halfKv === false) {
    throw new Error(
      `halfKv is locked on for ${mode} mode on iPhone (an f32 K/V cache would double cache memory)`
    );
  }
  if (mode === 'clip' && opts.steps !== 3) {
    throw new Error(`steps must be 3 (FastWan's fixed DMD schedule), got ${opts.steps}`);
  }
  if (longLike && opts.steps !== 4) {
    throw new Error(`steps must be 4 in ${mode} mode (4 DMD forwards/block), got ${opts.steps}`);
  }
  if (!Number.isInteger(opts.seed) || opts.seed < 0) {
    throw new Error(`seed must be a non-negative integer, got ${opts.seed}`);
  }
  const normalized: GenerateOptions = {
    ...opts,
    mode,
    variant,
    upscale,
    attention,
    f16Mode,
    halfKv,
  };
  if (hasEmbeds) {
    const seqLen = resolveSeqLen(base64DecodedLength(opts.embedsBase64 as string), opts.seqLen);
    return { ...normalized, seqLen };
  }
  return normalized;
}
