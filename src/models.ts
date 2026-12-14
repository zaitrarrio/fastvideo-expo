export type ModelId = 'fastwan' | 'sfwan' | 'h3' | 'ltx' | 'longlive';

export interface Variant {
  id: string;
  label: string;
  note: string;
  /** Catalog task for this variant (default 't2v'; causal models use 'long'). */
  task?: string;
  defaults?: { width: number; height: number; frames: number; steps: number };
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
    tagline: 'Wan2.1-T2V-1.3B, distilled, 3-step DMD clip. Runs ON DEVICE by default (f4/i8/f16 DiT + TAEHV, optional Real-ESRGAN ×2/×4 upscale; gallery prompts offline, custom prompts via a text-encoder endpoint). Remote (Studio) GPU also available.',
    ditSize: 'DiT f4 0.88 GB · i8 1.56 GB · f16 2.98 GB (encoder excluded)',
    runtime: 'On device (default) · Remote GPU option',
    variants: [
      { id: 'fastwan-1.3b', label: 'FastWan 1.3B · 3 steps', note: 'live catalog model; tiny size default' },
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
    tagline: 'Self-Forcing Wan2.1-T2V-1.3B, causal long-video distill (gdhe17/Self-Forcing): 3 latent frames/block, 4 forwards/block, KV-cached, 165–969 frames, Stop keeps the partial video (no re-prompt/extend). No audio. Runs ON DEVICE by default (sf4/si8/sf16 DiT + TAEHV, optional Real-ESRGAN ×2/×4 upscale; gallery prompts offline, custom prompts via a text-encoder endpoint). Remote (Studio) GPU also available.',
    ditSize: 'DiT sf4 0.84 GB · si8 1.49 GB · sf16 2.84 GB (encoder excluded)',
    runtime: 'On device (default) · Remote GPU option',
    variants: [
      { id: 'self-forcing-1.3b', label: 'Self-Forcing 1.3B', note: 'causal streaming, default', task: 'long' },
      { id: 'history-forcing-1.3b', label: 'History-Forcing 1.3B', note: 'causal, verified checkpoint', task: 'long' },
    ],
    decoders: ['taehv', 'vae'],
    defaults: { width: 640, height: 352, frames: 165, steps: 4 },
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
      { id: 'fasth3-v2', label: 'FastH3 v2', note: 'catalog default, 8-step' },
      { id: 'h3-turbo4', label: 'H3 Turbo4', note: '4-step' },
      { id: 'h3-turbo8', label: 'H3 Turbo8', note: '8-step' },
      { id: 'h3-plug4', label: 'H3 Plug4', note: '' },
      { id: 'h3', label: 'H3', note: 'T2VA, 49-step' },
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
    id: 'ltx', engine: 'fastvideo',
    name: 'LTX-2.5 Distilled',
    tagline: '22B, 8-step distilled. Gemma encoder via text-encoder service; DiT + connectors/VAE on remote GPU.',
    ditSize: 'DiT ~38 GB + connectors/VAE ~8 GB (encoder excluded)',
    runtime: 'Remote GPU only',
    variants: [
      { id: 'ltx25-distill-sol', label: 'LTX-2.5 Turbo (Sol)', note: 'catalog default, audio' },
      { id: 'ltx25-distill-dense', label: 'LTX-2.5 Distilled (dense)', note: 'audio' },
      { id: 'ltx25-distill-sol-nvfp4-taehv', label: 'LTX-2.5 Turbo NVFP4 + TAEHV', note: 'audio' },
    ],
    defaults: { width: 832, height: 480, frames: 121, steps: 8 },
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
      { id: 'longlive2-rs', label: 'LongLive 2.0 5B', note: 'catalog default', task: 'long', defaults: { width: 1280, height: 704, frames: 253, steps: 4 } },
      { id: 'longlive-rs-1.0', label: 'LongLive 1.0 1.3B', note: 'Wan2.1-T2V-1.3B + LoRA', task: 'long', defaults: { width: 832, height: 480, frames: 237, steps: 4 } },
    ],
    defaults: { width: 1280, height: 704, frames: 253, steps: 4 },
    examples: [
      'A continuous walk through a bustling night market, lanterns swaying',
      'Flying over a river canyon that slowly turns into a waterfall',
      'A cat exploring a greenhouse, sunlight shifting through leaves',
    ],
  },
];
