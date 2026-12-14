// On-device FastWan adapter + pure state logic.
//
// Native bridge: modules/fastwan-engine/src/index.ts (worker B). It may not
// exist yet, and in Expo Go the JS exists but the native module does not —
// both cases must degrade to an honest "needs a development build" state,
// never fake generation. The require below is literal so Metro bundles it
// once the module lands; @ts-ignore keeps typecheck green before it does,
// and the try/catch + isNativeAvailable() feature-detect at runtime.
//
// Text encoding: UMT5-XXL does NOT run on device. Gallery prompts carry
// precomputed embeds (offline after weights download). Custom prompts go to
// a configurable text-encoder endpoint.
//
// Encoder contract — VERIFIED against zaitrarrio/text-encoder-rs (README +
// crates/encoder-core/src/format.rs, read 2026-12-14):
//   POST {endpoint}/v1/encode  {prompt, encoder_id?, tenant?}
//     -> binary blob: 14-byte header (magic "EMB1", version u8,
//        dtype u8 1=bf16 2=fp16 3=fp32, tokens u32 BE, dim u32 BE)
//        + tokens*dim little-endian payload, trimmed (no padding).
//        Headers: X-Tokens, X-Dim, X-Cache.
//   Optional bearer auth via AUTH_TOKEN (not wired in-app yet).
// No live deployment of that service is verified — the endpoint is
// user-configured and unset by default; custom prompts fail honestly then.
// A JSON response {embeds_base64, seq_len, dtype:'f16'} is also accepted as
// a fallback for other encoder deployments (ASSUMED shape, unverified).
// Whatever the source dtype, embeds handed to the native bridge are
// little-endian f16, base64-encoded, dim 4096 (Wan UMT5-XXL width).

export const EXPECTED_DIT_BYTES = 877_080_928; // FastWan f4 DiT
export const EXPECTED_TAE_BYTES = 22_642_902; // TAEHV decoder
export const EXPECTED_TOTAL_BYTES = EXPECTED_DIT_BYTES + EXPECTED_TAE_BYTES;
export const EMBED_DIM = 4096;
export const ON_DEVICE_DEFAULTS = { width: 480, height: 272, frames: 33, steps: 3 };

export type WeightsStatus = 'missing' | 'partial' | 'ready';
export interface WeightsState {
  status: WeightsStatus;
  ditBytes: number;
  taeBytes: number;
  expectedDitBytes: number;
  expectedTaeBytes: number;
}
export interface GalleryItem { id: string; prompt: string }
export interface BridgeProgress {
  phase: string;
  fraction: number; // 0..1
  downloadedBytes?: number;
  totalBytes?: number;
}
export interface GenerateOpts {
  galleryId?: string;
  embedsBase64?: string;
  seqLen?: number;
  seed: number;
  width: number;
  height: number;
  frames: number;
  steps: number;
}
export interface NativeBridge {
  isNativeAvailable(): boolean;
  getWeightsState(): Promise<WeightsState>;
  prepareWeights(onProgress?: (p: BridgeProgress) => void): Promise<void>;
  listGallery(): Promise<GalleryItem[]>;
  generateOnDevice(opts: GenerateOpts, onProgress?: (p: BridgeProgress) => void): Promise<{ videoUri: string }>;
  cancelGenerate(): Promise<void>;
}

/** Load the native bridge if present; null when the module is absent. */
export function loadNativeBridge(): NativeBridge | null {
  try {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    // @ts-ignore - module lands with worker B; absent before that / in Expo Go JS-only contexts
    const mod = require('../modules/fastwan-engine/src/index');
    const bridge = (mod?.default ?? mod) as Partial<NativeBridge>;
    if (typeof bridge?.isNativeAvailable !== 'function') return null;
    return bridge as NativeBridge;
  } catch {
    return null;
  }
}

export function nativeAvailable(bridge: NativeBridge | null): boolean {
  try { return !!bridge && bridge.isNativeAvailable(); } catch { return false; }
}

// ---------- formatting / progress ----------

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '0 MB';
  // Decimal units: 877,080,928 + 22,642,902 B reads as ~900 MB total.
  if (bytes < 1000 * 1000) return `${Math.round(bytes / 1000)} KB`;
  if (bytes < 1000 * 1000 * 1000) return `${Math.round(bytes / (1000 * 1000))} MB`;
  return `${(bytes / (1000 * 1000 * 1000)).toFixed(2)} GB`;
}

export function clampFraction(f: unknown): number {
  const n = typeof f === 'number' ? f : Number(f);
  if (!Number.isFinite(n)) return 0;
  return Math.min(1, Math.max(0, n > 1 ? n / 100 : n));
}

export function progressLabel(p: BridgeProgress): string {
  const pct = Math.round(clampFraction(p.fraction) * 100);
  const bytes = p.downloadedBytes != null && p.totalBytes
    ? ` · ${formatBytes(p.downloadedBytes)} / ${formatBytes(p.totalBytes)}` : '';
  return `${p.phase || 'Working'} — ${pct}%${bytes}`;
}

// ---------- weights UI state ----------

export type WeightsUiKind = 'unavailable' | 'unknown' | 'missing' | 'partial' | 'ready';
export interface WeightsUi {
  kind: WeightsUiKind;
  label: string;
  detail: string;
  fraction: number; // downloaded fraction of expected total
  canDownload: boolean;
  canGenerate: boolean;
}

export function weightsUiState(available: boolean, state: WeightsState | null): WeightsUi {
  if (!available) {
    return {
      kind: 'unavailable', fraction: 0, canDownload: false, canGenerate: false,
      label: 'On-device engine unavailable',
      detail: 'FastWan on-device needs a development build with the fastwan-engine native module — it cannot run in Expo Go. Use Remote (Studio), or install a dev build.',
    };
  }
  if (!state) {
    return {
      kind: 'unknown', fraction: 0, canDownload: false, canGenerate: false,
      label: 'Checking weights…', detail: 'Reading on-device weights state.',
    };
  }
  const expected = (state.expectedDitBytes || EXPECTED_DIT_BYTES) + (state.expectedTaeBytes || EXPECTED_TAE_BYTES);
  const have = Math.max(0, state.ditBytes || 0) + Math.max(0, state.taeBytes || 0);
  const fraction = expected > 0 ? Math.min(1, have / expected) : 0;
  if (state.status === 'ready') {
    return {
      kind: 'ready', fraction: 1, canDownload: false, canGenerate: true,
      label: 'Weights ready',
      detail: `FastWan f4 DiT (${formatBytes(state.ditBytes)}) + TAEHV (${formatBytes(state.taeBytes)}) on device. Generation runs fully offline for gallery prompts.`,
    };
  }
  if (state.status === 'partial') {
    return {
      kind: 'partial', fraction, canDownload: true, canGenerate: false,
      label: 'Weights partially downloaded',
      detail: `${formatBytes(have)} of ${formatBytes(expected)} on device. Resume the download to finish (~${formatBytes(expected)} total).`,
    };
  }
  return {
    kind: 'missing', fraction, canDownload: true, canGenerate: false,
    label: 'Weights not downloaded',
    detail: `Download FastWan f4 DiT + TAEHV (~${formatBytes(expected)} total) from weights.fastwan.dev. One-time; gallery prompts then work offline.`,
  };
}

// ---------- generate gating ----------

export type PromptSource = 'gallery' | 'custom';
export interface GateInput {
  available: boolean;
  weights: WeightsState | null;
  promptSource: PromptSource;
  galleryId?: string | null;
  customPrompt?: string;
  encoderEndpoint?: string;
  busy?: boolean;
}
export interface Gate { ok: boolean; reason?: string }

export function generateGate(input: GateInput): Gate {
  if (input.busy) return { ok: false, reason: 'A generation is already running.' };
  if (!input.available) {
    return { ok: false, reason: 'On-device FastWan needs a development build (native module absent — e.g. Expo Go). Switch to Remote (Studio) or install a dev build.' };
  }
  if (!input.weights || input.weights.status !== 'ready') {
    return { ok: false, reason: 'Download the on-device weights first (~900 MB, one-time).' };
  }
  if (input.promptSource === 'gallery') {
    if (!input.galleryId) return { ok: false, reason: 'Pick a gallery prompt — its text embedding is precomputed and bundled.' };
    return { ok: true };
  }
  if (!input.customPrompt?.trim()) return { ok: false, reason: 'Enter a custom prompt, or switch to a gallery prompt.' };
  if (!input.encoderEndpoint?.trim()) {
    return { ok: false, reason: 'Custom prompts need a text-encoder endpoint (UMT5-XXL does not run on device). Set one below, or use a gallery prompt offline. No live encoder deployment is verified yet.' };
  }
  return { ok: true };
}

// ---------- encoder request / response parsing ----------

export function encoderUrl(endpoint: string): string {
  const base = endpoint.trim().replace(/\/+$/, '');
  return base.endsWith('/v1/encode') ? base : `${base}/v1/encode`;
}

export function buildEncoderRequest(endpoint: string, prompt: string): { url: string; init: RequestInit } {
  return {
    url: encoderUrl(endpoint),
    init: {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt }),
    },
  };
}

const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
export function bytesToBase64(bytes: Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.length; i += 3) {
    const a = bytes[i], b = bytes[i + 1], c = bytes[i + 2];
    out += B64[a >> 2];
    out += B64[((a & 3) << 4) | ((b ?? 0) >> 4)];
    out += b === undefined ? '=' : B64[((b & 15) << 2) | ((c ?? 0) >> 6)];
    out += c === undefined ? '=' : B64[c & 63];
  }
  return out;
}

/** IEEE-754 f32 bits -> f16 bits (round-to-nearest-even). */
export function f32BitsToF16Bits(bits: number): number {
  const sign = (bits >> 16) & 0x8000;
  const exp = ((bits >> 23) & 0xff) - 127 + 15;
  const frac = bits & 0x7fffff;
  if (exp >= 31) return sign | 0x7c00 | (frac ? 0x200 : 0); // inf / nan
  if (exp <= 0) {
    if (exp < -10) return sign;
    const m = frac | 0x800000;
    const shift = 14 - exp;
    let half = m >> shift;
    const rem = m & ((1 << shift) - 1);
    const halfway = 1 << (shift - 1);
    if (rem > halfway || (rem === halfway && (half & 1) === 1)) half += 1;
    return sign | half;
  }
  let half = sign | (exp << 10) | (frac >> 13);
  const rem = frac & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (half & 1) === 1)) half += 1;
  return half;
}

export interface ParsedEmbeds { embedsBase64: string; seqLen: number; dim: number; sourceDtype: string }

/**
 * Parse a text-encoder-rs EMB1 binary blob and convert the payload to
 * little-endian f16 base64 for the native bridge. Throws on any mismatch —
 * never substitutes another prompt's embedding.
 */
export function parseEncoderBlob(bytes: Uint8Array): ParsedEmbeds {
  if (bytes.length < 14) throw new Error(`Encoder response too short (${bytes.length} bytes) — not an EMB1 embedding blob.`);
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== 'EMB1') throw new Error(`Encoder response is not an EMB1 blob (magic "${magic}"). Check the encoder endpoint URL.`);
  if (bytes[4] !== 1) throw new Error(`Unsupported embedding blob version ${bytes[4]}.`);
  const dtypeCode = bytes[5];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tokens = view.getUint32(6, false); // BE
  const dim = view.getUint32(10, false);
  if (tokens === 0 || dim === 0) throw new Error(`Encoder returned empty embedding (tokens=${tokens}, dim=${dim}).`);
  if (dim !== EMBED_DIM) throw new Error(`Encoder dim ${dim} != ${EMBED_DIM} (Wan UMT5-XXL width) — wrong encoder for FastWan.`);
  const n = tokens * dim;
  const payload = bytes.subarray(14);
  const out = new Uint8Array(n * 2);
  const outView = new DataView(out.buffer);
  if (dtypeCode === 2) { // fp16: pass through
    if (payload.length < n * 2) throw new Error('Encoder fp16 payload truncated.');
    out.set(payload.subarray(0, n * 2));
    return { embedsBase64: bytesToBase64(out), seqLen: tokens, dim, sourceDtype: 'fp16' };
  }
  if (dtypeCode === 1) { // bf16 -> f16 via f32 bits (bf16 is truncated f32)
    if (payload.length < n * 2) throw new Error('Encoder bf16 payload truncated.');
    for (let i = 0; i < n; i++) {
      const bf16 = payload[i * 2] | (payload[i * 2 + 1] << 8);
      outView.setUint16(i * 2, f32BitsToF16Bits((bf16 << 16) >>> 0), true);
    }
    return { embedsBase64: bytesToBase64(out), seqLen: tokens, dim, sourceDtype: 'bf16' };
  }
  if (dtypeCode === 3) { // fp32 -> f16
    if (payload.length < n * 4) throw new Error('Encoder fp32 payload truncated.');
    const pv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
    for (let i = 0; i < n; i++) outView.setUint16(i * 2, f32BitsToF16Bits(pv.getUint32(i * 4, true)), true);
    return { embedsBase64: bytesToBase64(out), seqLen: tokens, dim, sourceDtype: 'fp32' };
  }
  throw new Error(`Unknown embedding dtype code ${dtypeCode} (expected 1=bf16, 2=fp16, 3=fp32).`);
}

/** ASSUMED/unverified JSON fallback: {embeds_base64, seq_len, dtype:'f16'}. */
export function parseEncoderJson(data: any): ParsedEmbeds {
  const b64 = data?.embeds_base64 ?? data?.embedsBase64 ?? data?.embedding_base64;
  const seqLen = data?.seq_len ?? data?.seqLen ?? data?.tokens;
  const dtype = String(data?.dtype ?? 'f16').toLowerCase();
  if (typeof b64 !== 'string' || !b64) throw new Error('Encoder JSON response has no embeds_base64 field.');
  if (!Number.isInteger(seqLen) || seqLen <= 0) throw new Error('Encoder JSON response has no valid seq_len.');
  if (!['f16', 'fp16', 'float16'].includes(dtype)) {
    throw new Error(`Encoder JSON dtype "${dtype}" is not f16 — the on-device bridge expects f16 embeds.`);
  }
  const approxBytes = Math.floor((b64.replace(/=+$/, '').length * 3) / 4);
  const expected = seqLen * EMBED_DIM * 2;
  if (Math.abs(approxBytes - expected) > 2) {
    throw new Error(`Encoder embeds size ~${approxBytes} B does not match seq_len ${seqLen} × ${EMBED_DIM} × 2 B (${expected} B).`);
  }
  return { embedsBase64: b64, seqLen, dim: EMBED_DIM, sourceDtype: dtype };
}

type FetchFn = typeof fetch;

/**
 * Fetch a custom prompt's embedding from the configured encoder endpoint.
 * Fails honestly (throws with a clear message) when unset/unreachable or
 * the response does not parse — never falls back to a gallery prompt.
 */
export async function fetchCustomEmbeds(
  endpoint: string, prompt: string, fetchFn: FetchFn = fetch,
): Promise<ParsedEmbeds> {
  if (!endpoint.trim()) throw new Error('No text-encoder endpoint configured for custom prompts.');
  if (!prompt.trim()) throw new Error('Custom prompt is empty.');
  const { url, init } = buildEncoderRequest(endpoint, prompt.trim());
  let res: Response;
  try {
    res = await fetchFn(url, init);
  } catch (e: any) {
    throw new Error(`Text-encoder endpoint unreachable (${url}): ${e?.message ?? e}. Custom prompts cannot be encoded; gallery prompts still work offline.`);
  }
  if (!res.ok) {
    let detail = '';
    try { detail = (await res.text()).slice(0, 200); } catch { /* ignore */ }
    throw new Error(`Text-encoder endpoint returned HTTP ${res.status}${detail ? `: ${detail}` : ''}`);
  }
  const contentType = res.headers?.get?.('content-type') ?? '';
  if (contentType.includes('application/json')) {
    return parseEncoderJson(await res.json());
  }
  const buf = await res.arrayBuffer();
  return parseEncoderBlob(new Uint8Array(buf));
}

// ---------- generate wrapper (mockable in tests) ----------

export async function runOnDeviceGenerate(
  bridge: NativeBridge | null,
  gate: GateInput,
  opts: GenerateOpts,
  onProgress?: (p: BridgeProgress) => void,
): Promise<{ videoUri: string }> {
  const g = generateGate(gate);
  if (!g.ok) throw new Error(g.reason);
  if (!bridge) throw new Error('On-device engine unavailable (native module absent).');
  const result = await bridge.generateOnDevice(opts, onProgress);
  if (!result?.videoUri) throw new Error('On-device generation returned no video URI.');
  return result;
}
