export type ModelId = 'fastwan' | 'sfwan' | 'h3' | 'ltx' | 'longlive';

export interface Variant {
  id: string;
  label: string;
  note: string;
}

export interface ModelCard {
  id: ModelId;
  name: string;
  tagline: string;
  /** DiT-only size. Text encoding is served by text-encoder-rs, not resident. */
  ditSize: string;
  runtime: string;
  engine: string;
  variants: Variant[];
  decoders?: string[];
  defaults: { width: number; height: number; frames: number; steps: number };
  examples: string[];
}

export const MODELS: ModelCard[] = [
  {
    id: 'fastwan', engine: 'fastwan',
    name: 'FastWan',
    tagline: 'Wan2.1-T2V-1.3B, distilled. Browser-proven Q4 tiny profile; remote GPU for v1, on-device native is a future path.',
    ditSize: 'DiT Q4 0.88 GB (peak VRAM 1.5–1.9 GB)',
    runtime: 'Remote GPU · on-device candidate',
    variants: [
      { id: 'fastwan-1.3b', label: 'FastWan 1.3B · Q4 tiny profile', note: 'default, browser-proven' },
      { id: 'native', label: 'Native fp16', note: 'reference quality' },
      { id: 'int8', label: 'INT8', note: '' },
      { id: 'int4', label: 'INT4', note: '' },
      { id: 'sim3', label: 'sim3 (3-bit sim)', note: 'simulation only, degraded' },
    ],
    decoders: ['taehv', 'vae'],
    defaults: { width: 480, height: 272, frames: 33, steps: 3 },
    examples: [
      'A red fox trotting through fresh snow at dawn, breath visible, cinematic',
      'A paper plane gliding over a miniature city at golden hour',
      'Ocean waves crashing against a lighthouse, slow motion spray',
    ],
  },
  {
    id: 'sfwan', engine: 'fastwan',
    name: 'SFwan',
    tagline: 'Self-Forcing Wan2.1-T2V-1.3B, causal streaming distill (gdhe17/Self-Forcing): 3 latent frames/block, 4 forwards/block, KV-cached, re-promptable mid-stream. No audio. Runs today via fastwan-rs causal mode (GPU-verified coherent Dec 3, 2026, 9/9 causal configs); upstream 17 FPS, sub-second latency on H100. Remote GPU for v1, on-device candidate.',
    ditSize: 'DiT ~2.6 GB bf16 (published generator 5.7 GB fp32) · Q4 ~0.9 GB (estimate)',
    runtime: 'Remote GPU · on-device candidate',
    variants: [
      { id: 'self-forcing', label: 'Self-Forcing', note: 'causal streaming, default' },
      { id: 'history-forcing', label: 'History-Forcing', note: 'causal, verified checkpoint' },
    ],
    decoders: ['taehv', 'vae'],
    defaults: { width: 832, height: 480, frames: 161, steps: 4 },
    examples: [
      'A continuous drone flight over a coastal cliff at sunrise, waves below',
      'Walking through a rainy neon street, reflections shifting as the camera moves',
      'A campfire in a pine forest at dusk, sparks rising, camera slowly circling',
    ],
  },
  {
    id: 'h3', engine: 'h3',
    name: 'H3',
    tagline: 'Flagship text/image/reference-to-video. DiT-only sizing; Qwen3-VL encoder served by text-encoder service.',
    ditSize: 'DiT ~42 GB class (encoder excluded)',
    runtime: 'Remote GPU only',
    variants: [
      { id: 'h3', label: 'H3', note: 'T2VA' },
      { id: 'h3-turbo4', label: 'H3 Turbo4', note: '4-step' },
      { id: 'h3-turbo8', label: 'H3 Turbo8', note: '8-step' },
      { id: 'h3-plug4', label: 'H3 Plug4', note: '' },
      { id: 'fasth3-v2', label: 'FastH3 v2', note: '' },
      { id: 'fasth3-omni', label: 'FastH3 Omni', note: '' },
      { id: 'pika-flex', label: 'Pika Flex', note: '' },
      { id: 'regen-2k', label: 'Regen 2K', note: '' },
    ],
    defaults: { width: 1344, height: 768, frames: 124, steps: 8 },
    examples: [
      'A drone shot sweeping over a neon-lit Tokyo alley in the rain',
      'A chef plating a dish in a sunlit kitchen, steam rising, close-up',
      'A vintage train crossing a desert trestle bridge at sunset',
    ],
  },
  {
    id: 'ltx', engine: 'ltx',
    name: 'LTX-2.5 Distilled',
    tagline: '22B, 8-step distilled. Gemma encoder via text-encoder service; DiT + connectors/VAE on remote GPU.',
    ditSize: 'DiT ~38 GB + connectors/VAE ~8 GB (encoder excluded)',
    runtime: 'Remote GPU only',
    variants: [
      { id: 'ltx25-distill', label: 'Distilled 8-step', note: 'default' },
      { id: 'ltx25-distill-inplace', label: 'Distilled in-place', note: 'latents resident' },
      { id: 'ltx25-full', label: 'Full', note: 'more steps' },
    ],
    defaults: { width: 768, height: 512, frames: 97, steps: 8 },
    examples: [
      'A ballerina spinning on a rooftop at blue hour, city lights below',
      'Macro shot of a bee landing on a sunflower, wings in slow motion',
      'A astronaut walking through a flooded forest on an alien planet',
    ],
  },
  {
    id: 'longlive', engine: 'longlive',
    name: 'LongLive',
    tagline: 'Realtime interactive long video. 1.3B is an on-device candidate at Q4; 2.0 5B is remote/desktop.',
    ditSize: '1.3B DiT ~2.7 GB fp16 / 1.4 GB int8 · 2.0 5B bf16 ~10 GB, NVFP4 ~2.5 GB',
    runtime: '1.3B on-device candidate · 2.0 remote GPU',
    variants: [
      { id: 'longlive-1.3b', label: 'LongLive 1.3B', note: 'Wan2.1-T2V-1.3B + LoRA ~256 MB' },
      { id: 'longlive-2.0-5b', label: 'LongLive 2.0 5B', note: 'Wan2.2-TI2V-5B, 720p realtime on GB200' },
    ],
    defaults: { width: 832, height: 480, frames: 161, steps: 4 },
    examples: [
      'A continuous walk through a bustling night market, lanterns swaying',
      'Flying over a river canyon that slowly turns into a waterfall',
      'A cat exploring a greenhouse, sunlight shifting through leaves',
    ],
  },
];
