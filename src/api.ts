// Remote inference client — FastVideo Studio contract (fastvideo-studio@cdbf808e).
// Models run on GPU pods/serverless, not on-device. Default endpoint is the live
// Studio Worker (verified 2026-12-14: /api/catalog public, /api/health + jobs
// need the studio token); endpoint stays configurable in-app.
//   GET  {endpoint}/api/health        -> health (Bearer auth)
//   GET  {endpoint}/api/catalog       -> public catalog
//   POST {endpoint}/api/jobs          -> {id, status}  body: job input + backend
//   GET  {endpoint}/api/jobs/{id}     -> {id,status,progress?,output?,error?}
//        status: IN_QUEUE|IN_PROGRESS|COMPLETED|FAILED; output.video_url = presigned MP4 (24h)
//   POST {endpoint}/api/jobs/{id}/cancel
// fv-serve native (/fv/v1/jobs) field aliases are also tolerated in parseJob.

export const DEFAULT_ENDPOINT = 'https://fastvideo-studio.maximalize.workers.dev';

export interface GenerateRequest {
  model: string;
  variant: string;
  prompt: string;
  negative_prompt?: string;
  width: number;
  height: number;
  frames: number;
  steps: number;
  seed: number;
  decoder?: string;
  engine?: string;
  task?: string;
  backend?: 'serverless' | 'pod';
}

export type JobStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled';

export interface Job {
  id: string;
  status: JobStatus;
  progress?: number; // 0..1
  videoUrl?: string;
  error?: string;
  raw?: unknown;
}

type FetchFn = typeof fetch;

export function normalizeBase(url: string): string {
  return url.trim().replace(/\/+$/, '');
}

export function mapStatus(s: unknown): JobStatus {
  const v = String(s ?? '').toLowerCase().replace(/_/g, ' ');
  if (['succeeded', 'success', 'done', 'complete', 'completed', 'finished'].includes(v)) return 'succeeded';
  if (['failed', 'error', 'errored'].includes(v)) return 'failed';
  if (['cancelled', 'canceled'].includes(v)) return 'cancelled';
  if (['queued', 'pending', 'waiting', 'submitted', 'in queue'].includes(v)) return 'queued';
  return 'running'; // incl. 'in progress'
}

export function parseJob(data: any, fallbackId = ''): Job {
  const id = String(data?.job_id ?? data?.id ?? data?.jobId ?? fallbackId);
  const videoUrl = data?.output?.video_url ?? data?.output?.url ?? data?.video_url ?? data?.videoUrl ?? data?.output_url ?? data?.url ?? data?.result?.video_url;
  let status = mapStatus(data?.status ?? data?.state);
  if (videoUrl && status === 'running' && !data?.status) status = 'succeeded';
  const progress = typeof data?.progress === 'number'
    ? (data.progress > 1 ? data.progress / 100 : data.progress)
    : undefined;
  return {
    id,
    status,
    progress,
    videoUrl: videoUrl ? String(videoUrl) : undefined,
    error: data?.error ? String(data.error?.message ?? data.error) : (data?.output?.error ? String(data.output.error) : undefined),
    raw: data,
  };
}

export class FastVideoClient {
  private base: string;
  private apiKey?: string;
  private fetchFn: FetchFn;
  constructor(base: string, apiKey?: string, fetchFn: FetchFn = fetch) {
    this.base = normalizeBase(base);
    this.apiKey = apiKey;
    this.fetchFn = fetchFn;
  }

  private headers(): Record<string, string> {
    const h: Record<string, string> = { 'Content-Type': 'application/json' };
    if (this.apiKey) h.Authorization = `Bearer ${this.apiKey}`;
    return h;
  }

  private async json(path: string, init?: RequestInit): Promise<any> {
    let res: Response;
    try {
      res = await this.fetchFn(`${this.base}${path}`, { ...init, headers: { ...this.headers(), ...(init?.headers ?? {}) } });
    } catch (e: any) {
      throw new Error(`Endpoint unreachable (${this.base}): ${e?.message ?? e}`);
    }
    const text = await res.text();
    let data: any = null;
    try { data = text ? JSON.parse(text) : null; } catch { /* non-JSON */ }
    if (!res.ok) {
      const err: any = new Error(`HTTP ${res.status} from ${path}: ${data?.error?.message ?? data?.error ?? text.slice(0, 200)}`);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  async health(): Promise<{ ok: boolean; detail: string }> {
    try {
      const data = await this.json('/api/health');
      return { ok: true, detail: `Studio unlocked: ${JSON.stringify(data).slice(0, 160)}` };
    } catch (e: any) {
      if (e?.status === 401) {
        return { ok: false, detail: 'Studio is reachable — enter the studio token below to unlock generation.' };
      }
    }
    try {
      await this.json('/api/catalog');
      return { ok: false, detail: 'Studio catalog reachable, but health check failed — check the studio token.' };
    } catch { /* unreachable */ }
    return { ok: false, detail: `No health/info route answered at ${this.base}` };
  }

  async submit(req: GenerateRequest): Promise<Job> {
    const body = {
      op: 'generate', engine: req.engine ?? req.model, model: req.variant, task: req.task ?? 't2v',
      prompt: req.prompt, negative_prompt: req.negative_prompt,
      width: req.width, height: req.height, frames: req.frames, seed: req.seed,
      options: { steps: req.steps, ...(req.decoder ? { decoder: req.decoder } : {}) },
      backend: req.backend ?? 'serverless',
      client: { app: 'fastvideo-expo' },
    };
    const data = await this.json('/api/jobs', { method: 'POST', body: JSON.stringify(body) });
    const job = parseJob(data);
    if (!job.id && !job.videoUrl) throw new Error(`Submit returned no job id: ${JSON.stringify(data).slice(0, 200)}`);
    return job;
  }

  async poll(id: string): Promise<Job> {
    const data = await this.json(`/api/jobs/${encodeURIComponent(id)}`);
    const job = parseJob(data, id);
    // Resolve relative video URLs against endpoint.
    if (job.videoUrl && job.videoUrl.startsWith('/')) job.videoUrl = `${this.base}${job.videoUrl}`;
    return job;
  }

  async cancel(id: string): Promise<void> {
    try { await this.json(`/api/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST', body: '{}' }); } catch { /* best effort */ }
  }
}

export const DEMO_VIDEO_URL =
  'https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ForBiggerJoyrides.mp4';

/** Clearly-labelled demo job: simulated progress, stock sample video. Never presented as model output. */
export async function runDemoJob(
  onProgress: (p: number) => void,
  isCancelled: () => boolean,
): Promise<Job> {
  for (let i = 1; i <= 10; i++) {
    if (isCancelled()) return { id: 'demo', status: 'cancelled' };
    await new Promise((r) => setTimeout(r, 350));
    onProgress(i / 10);
  }
  return { id: 'demo', status: 'succeeded', progress: 1, videoUrl: DEMO_VIDEO_URL };
}
