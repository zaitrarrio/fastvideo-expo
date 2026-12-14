// iPhone on-device support matrix — single source of truth.
//
// This is exactly the mobile matrix fastwan.dev offers on phones (audit
// 2026-12-14), NOT the desktop ranges build 8 shipped with warnings only.
// Anything outside this matrix is disabled in the UI with a reason,
// clamped out of persisted settings on load, stripped/ignored when it is
// an irrelevant cross-mode option, and rejected by the TS bridge, Swift,
// and Rust with a clear error. Widening this matrix requires phone
// verification first (memory: the smallest long config is already
// ≳1.7 GB resident; see estimateOnDeviceMemoryBytes).
//
// LongLive 1.0 (mode 'longlive', variant 'll4': Wan2.1-T2V-1.3B +
// rank-256 LoRA merged, f4) shares the long matrix exactly. Its DiT
// file/bytes come from the weights manifest at runtime (null below).
//
// Pure logic, no RN/Expo imports: unit-tested with node --test, so keep
// the TypeScript erasable-only.

export type OnDeviceMode = 'clip' | 'long' | 'longlive';
export type VariantKey = 'f4' | 'i8' | 'f16' | 'sf4' | 'si8' | 'sf16' | 'll4';
/** Long causal modes (SFwan Self-Forcing + LongLive 1.0): same phone matrix. */
export function isLongLikeMode(mode: OnDeviceMode): boolean { return mode !== 'clip'; }
export type AttentionMode = 'auto' | 'dense' | 'vsa';
export type F16Mode = 'off' | 'on' | 'attn-only';

export interface SizeOption { width: number; height: number; label: string }

export interface OnDeviceSelection {
  mode: OnDeviceMode;
  variant: VariantKey;
  width: number;
  height: number;
  frames: number;
  upscale: number;
  attention: AttentionMode;
  f16Mode: F16Mode;
  /** Long/LongLive only. Locked ON in the matrix; always false for clip. */
  halfKv: boolean;
}

/** Every variant that exists in the weights manifest (for disabled chips). */
export const ALL_VARIANT_KEYS: VariantKey[] = ['f4', 'i8', 'f16', 'sf4', 'si8', 'sf16', 'll4'];
/** Every size build 8 offered (for disabled chips). */
export const ALL_SIZES: SizeOption[] = [
  { width: 320, height: 192, label: '320×192' },
  { width: 480, height: 272, label: '480×272' },
  { width: 640, height: 352, label: '640×352' },
  { width: 832, height: 480, label: '832×480' },
  { width: 480, height: 832, label: '480×832' },
];
export const ALL_CLIP_LENGTHS = [17, 33, 49, 81];
export const ALL_LONG_LENGTHS = [165, 321, 477, 969];
export const ALL_UPSCALES = [0, 2, 4];
export const ALL_ATTENTION: AttentionMode[] = ['auto', 'dense', 'vsa'];
export const ALL_F16_MODES: F16Mode[] = ['off', 'on', 'attn-only'];

/**
 * DiT file sizes from the live weights manifest (2026-12-14).
 * `ll4` (LongLive 1.0, merged LoRA, f4) is null on purpose: its file
 * name and byte size are read from the manifest at runtime when the
 * weights are published, never hardcoded here.
 */
export const VARIANT_BYTES: Record<VariantKey, number | null> = {
  f4: 877_080_928,
  i8: 1_562_717_184,
  f16: 2_979_733_280,
  sf4: 837_162_584,
  si8: 1_489_624_408,
  sf16: 2_838_076_944,
  ll4: null,
};
export const TAE_BYTES = 22_642_902;
export const UPSCALER_BYTES = 2_490_032;

export const MATRIX_REASON =
  'Not in the verified iPhone matrix (fastwan.dev mobile) — disabled to avoid out-of-memory / GPU crashes.';

interface ModeMatrix {
  variant: VariantKey;
  /** Supported sizes with their supported frame counts and K/V cache. */
  sizes: Array<{ width: number; height: number; frames: number[]; cacheFrames: number }>;
  defaultSize: { width: number; height: number };
  defaultFrames: number;
}

export const SUPPORT_MATRIX: Record<OnDeviceMode, ModeMatrix> = {
  clip: {
    variant: 'f4',
    sizes: [{ width: 480, height: 272, frames: [17, 33], cacheFrames: 0 }],
    defaultSize: { width: 480, height: 272 },
    defaultFrames: 33,
  },
  long: {
    variant: 'sf4',
    sizes: [
      { width: 320, height: 192, frames: [165, 321, 477], cacheFrames: 12 },
      { width: 480, height: 272, frames: [165, 321], cacheFrames: 9 },
    ],
    defaultSize: { width: 320, height: 192 },
    defaultFrames: 165,
  },
  // LongLive 1.0 (ll4, merged rank-256 LoRA): exactly the long phone
  // matrix — 3-frame blocks, 12-frame KV window at 320x192 (9 at
  // 480x272), 3-frame sink, half-KV locked, x2 upscale max.
  longlive: {
    variant: 'll4',
    sizes: [
      { width: 320, height: 192, frames: [165, 321, 477], cacheFrames: 12 },
      { width: 480, height: 272, frames: [165, 321], cacheFrames: 9 },
    ],
    defaultSize: { width: 320, height: 192 },
    defaultFrames: 165,
  },
};

/** Sink frames kept forever in the long/LongLive K/V cache (mobile setting). */
export const LONG_SINK_FRAMES = 3;

export function isVariantKey(value: unknown): value is VariantKey {
  return typeof value === 'string' && (ALL_VARIANT_KEYS as string[]).includes(value);
}
export function variantModeOf(variant: VariantKey): OnDeviceMode {
  if (variant === 'll4') return 'longlive';
  return variant.startsWith('sf') || variant === 'si8' ? 'long' : 'clip';
}
export function defaultVariantForMode(mode: OnDeviceMode): VariantKey {
  return SUPPORT_MATRIX[mode].variant;
}
export function supportedSizes(mode: OnDeviceMode): SizeOption[] {
  return SUPPORT_MATRIX[mode].sizes.map((s) => ({
    width: s.width, height: s.height, label: `${s.width}×${s.height}`,
  }));
}
export function supportedFrames(mode: OnDeviceMode, width: number, height: number): number[] {
  const size = SUPPORT_MATRIX[mode].sizes.find((s) => s.width === width && s.height === height);
  return size ? [...size.frames] : [];
}
/** K/V cache latent frames for a supported long/LongLive size (0 for clip/unsupported). */
export function cacheFramesFor(mode: OnDeviceMode, width: number, height: number): number {
  const size = SUPPORT_MATRIX[mode].sizes.find((s) => s.width === width && s.height === height);
  return size ? size.cacheFrames : 0;
}

export interface OptionState { supported: boolean; reason?: string }
const ok: OptionState = { supported: true };
function no(reason: string): OptionState { return { supported: false, reason }; }

export function variantOptionState(mode: OnDeviceMode, variant: VariantKey): OptionState {
  if (variantModeOf(variant) !== mode) {
    return no(`${variant} is a ${variantModeOf(variant)} checkpoint and cannot run in ${mode} mode.`);
  }
  if (variant !== SUPPORT_MATRIX[mode].variant) {
    const bytes = VARIANT_BYTES[variant];
    return no(
      `${variant} is not phone-flagged in the weights manifest (only f4/sf4/ll4 are)` +
      (bytes != null ? ` and its DiT alone is ${(bytes / 1e9).toFixed(2)} GB` : '') +
      `. ${MATRIX_REASON}`);
  }
  return ok;
}
export function sizeOptionState(mode: OnDeviceMode, width: number, height: number): OptionState {
  return supportedFrames(mode, width, height).length > 0
    ? ok
    : no(`${width}×${height} is not a supported iPhone ${mode} size. ${MATRIX_REASON}`);
}
export function framesOptionState(
  mode: OnDeviceMode, width: number, height: number, frames: number,
): OptionState {
  const framesList = supportedFrames(mode, width, height);
  if (framesList.length === 0) return sizeOptionState(mode, width, height);
  return framesList.includes(frames)
    ? ok
    : no(`${frames} frames is not supported at ${width}×${height} on iPhone ` +
        `(supported: ${framesList.join('/')}). ${MATRIX_REASON}`);
}
export function upscaleOptionState(upscale: number): OptionState {
  if (upscale === 0 || upscale === 2) return ok;
  return no(`×${upscale} upscale is not in the iPhone matrix (off or ×2 only). ${MATRIX_REASON}`);
}
export function attentionOptionState(mode: OnDeviceMode, attention: AttentionMode): OptionState {
  if (isLongLikeMode(mode)) {
    return no(`Attention selection does not apply to ${mode} mode — the causal path is always dense.`);
  }
  if (attention === 'auto') return ok;
  return no(
    `Attention '${attention}' is not in the iPhone matrix — auto only ` +
    `(auto resolves to dense at 17/33 frames). ${MATRIX_REASON}`);
}
export function f16OptionState(f16Mode: F16Mode): OptionState {
  if (f16Mode === 'off') return ok;
  return no(`f16 kernels '${f16Mode}' are not in the iPhone matrix — off only. ${MATRIX_REASON}`);
}
export function halfKvOptionState(mode: OnDeviceMode, halfKv: boolean): OptionState {
  if (mode === 'clip') {
    return no('Half-KV does not apply to clip mode — clip has no K/V cache.');
  }
  if (halfKv) return ok;
  return no(
    `Half-KV is locked on for ${mode} mode on iPhone — an f32 K/V cache would double ` +
    `cache memory (≳1 GB at 480×272). ${MATRIX_REASON}`);
}

/**
 * Validate a full selection against the matrix. Irrelevant cross-mode
 * options (halfKv in clip, attention in long) are NOT errors here — they
 * are stripped by clampSelection / the bridge instead of leaking into a
 * throw, which was a proven build-8 defect. Everything relevant and
 * unsupported is an error string.
 */
export function validateSelection(sel: OnDeviceSelection): string[] {
  const errors: string[] = [];
  const checks: OptionState[] = [
    variantOptionState(sel.mode, sel.variant),
    sizeOptionState(sel.mode, sel.width, sel.height),
    framesOptionState(sel.mode, sel.width, sel.height, sel.frames),
    upscaleOptionState(sel.upscale),
    f16OptionState(sel.f16Mode),
  ];
  if (sel.mode === 'clip') checks.push(attentionOptionState(sel.mode, sel.attention));
  if (isLongLikeMode(sel.mode)) checks.push(halfKvOptionState(sel.mode, sel.halfKv));
  for (const check of checks) {
    if (!check.supported && check.reason && !errors.includes(check.reason)) {
      errors.push(check.reason);
    }
  }
  return errors;
}

function clampFrames(mode: OnDeviceMode, width: number, height: number, frames: unknown): number {
  const supported = supportedFrames(mode, width, height);
  const fallback = SUPPORT_MATRIX[mode].defaultFrames;
  if (supported.length === 0) return fallback;
  if (typeof frames !== 'number' || !Number.isFinite(frames)) {
    return supported.includes(fallback) ? fallback : supported[0];
  }
  if (supported.includes(frames)) return frames;
  // Nearest supported length at or below the request (477 at 480×272 ->
  // 321; 969 at 320×192 -> 477; 81/49 clip -> 33), else the smallest.
  const below = supported.filter((f) => f < frames);
  return below.length > 0 ? below[below.length - 1] : supported[0];
}

/**
 * Clamp any (possibly persisted build-8, possibly partial/garbage)
 * selection into the matrix. Changing one control re-validates the
 * dependent ones through this same function: e.g. size 480×272 with
 * 477 frames clamps frames to 321. Irrelevant options are normalized
 * away (clip halfKv -> false, long/LongLive attention -> 'auto') so they can
 * never leak into the bridge.
 */
export function clampSelection(input: Partial<OnDeviceSelection> | null | undefined): OnDeviceSelection {
  const mode: OnDeviceMode =
    input?.mode === 'long' || input?.mode === 'longlive' ? input.mode : 'clip';
  const matrix = SUPPORT_MATRIX[mode];
  const variant = isVariantKey(input?.variant) && variantOptionState(mode, input.variant).supported
    ? input.variant
    : matrix.variant;
  const sizeSupported =
    typeof input?.width === 'number' && typeof input?.height === 'number' &&
    supportedFrames(mode, input.width, input.height).length > 0;
  const width = sizeSupported ? (input as OnDeviceSelection).width : matrix.defaultSize.width;
  const height = sizeSupported ? (input as OnDeviceSelection).height : matrix.defaultSize.height;
  return {
    mode,
    variant,
    width,
    height,
    frames: clampFrames(mode, width, height, input?.frames),
    upscale: input?.upscale === 2 ? 2 : input?.upscale === 4 ? 2 : 0,
    attention: 'auto',
    f16Mode: 'off',
    halfKv: isLongLikeMode(mode),
  };
}

export function defaultSelection(mode: OnDeviceMode): OnDeviceSelection {
  return clampSelection({ mode });
}

export interface MemoryEstimate {
  weightsBytes: number;
  /** False when the DiT size is manifest-only and not known yet (ll4
   *  before the manifest is fetched): weightsBytes/totalBytes then
   *  exclude the DiT and are a floor, not the full estimate. */
  ditBytesKnown: boolean;
  kvCacheBytes: number;
  crossKvBytes: number;
  workspaceBytes: number;
  totalBytes: number;
  cacheFrames: number;
  /** True when the estimate assumed the 16-bit (half) K/V cache. */
  halfKvAssumed: boolean;
}

// Wan2.1-T2V-1.3B shape (fastwan-core WanConfig::fastwan_1_3b).
const LAYERS = 30;
const DIM = 1536; // 12 heads x 128
const HEAD_DIM = 128;
const FFN_DIM = 8960;
const TEXT_LEN = 512;

/**
 * Resident-memory estimate for a matrix selection, mirroring the Rust
 * preflight (weights file bytes + K/V cache at its actual half/full
 * size + cross-attention K/V + DiT workspace + TAEHV decode peak).
 * This is an estimate, not a measurement: buffer-pool reuse, encoder
 * buffers and the app itself add more, so treat the total as a floor.
 * `halfKvActual` lets the native side report what the GPU really
 * supports; the UI assumes half-KV (locked on) until diagnostics say
 * otherwise.
 */
export function estimateOnDeviceMemoryBytes(
  sel: OnDeviceSelection,
  halfKvActual: boolean = isLongLikeMode(sel.mode),
  /** DiT bytes from the live manifest / weights state, when known.
   *  Overrides the table (required for ll4, whose size is never
   *  hardcoded); pass weights.expectedDitBytes when it is > 0. */
  ditBytesOverride?: number,
): MemoryEstimate {
  const longLike = isLongLikeMode(sel.mode);
  const ditBytes = ditBytesOverride != null && ditBytesOverride > 0
    ? ditBytesOverride
    : VARIANT_BYTES[sel.variant];
  const weightsBytes = (ditBytes ?? 0) + TAE_BYTES +
    (sel.upscale > 0 ? UPSCALER_BYTES : 0);
  const cacheFrames = longLike ? cacheFramesFor(sel.mode, sel.width, sel.height) : 0;
  const latentH = sel.height / 8;
  const latentW = sel.width / 8;
  const tokensPerFrame = (latentH / 2) * (latentW / 2);
  const kvCacheBytes = longLike
    ? LAYERS * 2 * cacheFrames * tokensPerFrame * DIM * (halfKvActual ? 2 : 4)
    : 0;
  const crossKvBytes = LAYERS * 2 * TEXT_LEN * DIM * 4;
  // DiT workspace (fastwan-core plan::dit_activation_bytes, f32 acts):
  // clip runs all latent frames at once, long/LongLive one 3-frame block.
  const latentFrames = longLike ? 3 : (sel.frames - 1) / 4 + 1;
  const tokens = latentFrames * tokensPerFrame;
  const ffnChunk = Math.min(tokens, 1024);
  const ditElems = 10 * tokens * DIM + ffnChunk * FFN_DIM + tokens * 64 +
    3 * 16 * latentFrames * latentH * latentW;
  const ditWorkspaceBytes = ditElems * 4 + tokens * HEAD_DIM * 4;
  // TAEHV decode peak (plan::decode_peak_bytes, widths [256,128,64,64],
  // tgrow [1,2,2]): clip decodes 1 latent frame/chunk, long 3.
  const decodeChunk = longLike ? 3 : 1;
  const px = latentH * latentW;
  const s0 = decodeChunk * 256 * px;
  const s1 = decodeChunk * 1 * 128 * 4 * px;
  const s2 = decodeChunk * 2 * 64 * 16 * px;
  const out = decodeChunk * 4 * 64 * 64 * px;
  const decodeBytes = Math.max(5 * s0, 5 * s1, 5 * s2, s2 + 2 * out) * 4;
  // Long/LongLive keeps the rollout workspace resident while decoding;
  // clip frees the DiT workspace before decode.
  const workspaceBytes = longLike ? ditWorkspaceBytes + decodeBytes : Math.max(ditWorkspaceBytes, decodeBytes);
  return {
    weightsBytes,
    ditBytesKnown: ditBytes != null,
    kvCacheBytes,
    crossKvBytes,
    workspaceBytes,
    totalBytes: weightsBytes + kvCacheBytes + crossKvBytes + workspaceBytes,
    cacheFrames,
    halfKvAssumed: longLike ? halfKvActual : false,
  };
}

export function formatMemoryEstimate(est: MemoryEstimate): string {
  const gb = (bytes: number) => `${(bytes / 1e9).toFixed(2)} GB`;
  const kv = est.kvCacheBytes > 0
    ? `K/V cache ${gb(est.kvCacheBytes)} (${est.cacheFrames} latent frames, ${est.halfKvAssumed ? 'half-KV' : 'f32 — half-KV unavailable'}) + `
    : '';
  const ditNote = est.ditBytesKnown
    ? ''
    : ' + LongLive DiT (file size read from the weights manifest at download; not included above)';
  return `est. resident ≳${gb(est.totalBytes)} = weights ${gb(est.weightsBytes)} + ${kv}` +
    `cross-K/V ${gb(est.crossKvBytes)} + workspace/decode ${gb(est.workspaceBytes)}${ditNote}`;
}
