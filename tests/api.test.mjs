import { test } from 'node:test';
import assert from 'node:assert';
import { FastVideoClient, parseJob, mapStatus, normalizeBase } from '../src/api.ts';

test('normalizeBase strips trailing slash', () => {
  assert.equal(normalizeBase(' https://x.dev/// '), 'https://x.dev');
});
test('mapStatus aliases', () => {
  assert.equal(mapStatus('completed'), 'succeeded');
  assert.equal(mapStatus('errored'), 'failed');
  assert.equal(mapStatus('pending'), 'queued');
  assert.equal(mapStatus('denoising'), 'running');
});
test('parseJob aliases + progress percent', () => {
  const j = parseJob({ job_id: 'a1', status: 'running', progress: 42 });
  assert.equal(j.id, 'a1'); assert.equal(j.progress, 0.42);
  const done = parseJob({ id: 'b2', video_url: '/out/x.mp4' });
  assert.equal(done.status, 'succeeded');
});
test('client submit/poll/cancel with mocked fetch', async () => {
  const calls = [];
  const fake = async (url, init) => {
    calls.push([url, init?.method ?? 'GET']);
    const body = url.endsWith('/api/jobs')
      ? { job_id: 'j1', status: 'queued' }
      : url.endsWith('/cancel') ? { ok: true }
      : { id: 'j1', status: 'COMPLETED', output: { video_url: 'https://r2.example/j1.mp4' } };
    return { ok: true, status: 200, text: async () => JSON.stringify(body) };
  };
  const c = new FastVideoClient('https://pod.example/', 'secret', fake);
  const job = await c.submit({ model: 'fastwan', variant: 'f4', prompt: 'fox', width: 480, height: 272, frames: 33, steps: 3, seed: 7 });
  assert.equal(job.id, 'j1');
  const done = await c.poll('j1');
  assert.equal(done.status, 'succeeded');
  assert.equal(done.videoUrl, 'https://r2.example/j1.mp4');
  await c.cancel('j1');
  assert.equal(calls.length, 3);
});
test('client surfaces HTTP error with server message', async () => {
  const fake = async () => ({ ok: false, status: 503, text: async () => JSON.stringify({ error: 'no GPU worker' }) });
  const c = new FastVideoClient('https://pod.example', undefined, fake);
  await assert.rejects(() => c.submit({ model: 'h3', variant: 'h3', prompt: 'x', width: 1, height: 1, frames: 1, steps: 1, seed: 0 }), /no GPU worker/);
});
