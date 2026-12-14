import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator, Alert, Pressable, ScrollView, StyleSheet, Switch,
  Text, TextInput, View,
} from 'react-native';
import { StatusBar } from 'expo-status-bar';
import { useVideoPlayer, VideoView } from 'expo-video';
import AsyncStorage from '@react-native-async-storage/async-storage';
import * as SecureStore from 'expo-secure-store';
import { Directory, File, Paths } from 'expo-file-system';
import * as MediaLibrary from 'expo-media-library/legacy';
import * as Sharing from 'expo-sharing';
import { MODELS, ModelCard } from './src/models';
import { DEFAULT_ENDPOINT, FastVideoClient, Job, runDemoJob } from './src/api';
import {
  BridgeProgress, GalleryItem, ON_DEVICE_DEFAULTS, PromptSource, WeightsState,
  fetchCustomEmbeds, generateGate, loadNativeBridge, nativeAvailable,
  progressLabel, runOnDeviceGenerate, weightsUiState,
} from './src/ondevice';

interface HistoryItem {
  id: string; model: string; variant: string; prompt: string;
  videoUrl: string; demo: boolean; createdAt: number;
  onDevice?: boolean; // generated locally by fastwan-engine; demo is always false then
}
const HISTORY_KEY = 'fastvideo.history.v1';
const SETTINGS_KEY = 'fastvideo.settings.v2'; // v2: live Studio endpoint default, demo off

function Chip({ label, active, onPress }: { label: string; active?: boolean; onPress: () => void }) {
  return (
    <Pressable onPress={onPress} style={[styles.chip, active && styles.chipActive]}>
      <Text style={[styles.chipText, active && styles.chipTextActive]}>{label}</Text>
    </Pressable>
  );
}
function NumField({ label, value, onChange }: { label: string; value: number; onChange: (n: number) => void }) {
  return (
    <View style={styles.numField}>
      <Text style={styles.label}>{label}</Text>
      <TextInput style={styles.numInput} keyboardType="number-pad" value={String(value)}
        onChangeText={(t) => onChange(parseInt(t.replace(/[^0-9]/g, ''), 10) || 0)} />
    </View>
  );
}

export default function App() {
  const [model, setModel] = useState<ModelCard>(MODELS[0]);
  const [variant, setVariant] = useState(MODELS[0].variants[0].id);
  const [decoder, setDecoder] = useState('taehv');
  const [prompt, setPrompt] = useState(MODELS[0].examples[0]);
  const [negative, setNegative] = useState('');
  const [width, setWidth] = useState(MODELS[0].defaults.width);
  const [height, setHeight] = useState(MODELS[0].defaults.height);
  const [frames, setFrames] = useState(MODELS[0].defaults.frames);
  const [steps, setSteps] = useState(MODELS[0].defaults.steps);
  const [seed, setSeed] = useState(7);
  const [endpoint, setEndpoint] = useState(DEFAULT_ENDPOINT);
  const [apiKey, setApiKey] = useState('');
  const [demoMode, setDemoMode] = useState(false);
  const [health, setHealth] = useState('');
  // On-device FastWan (default for FastWan; other models stay remote).
  const [fastwanMode, setFastwanMode] = useState<'on-device' | 'remote'>('on-device');
  const [promptSource, setPromptSource] = useState<PromptSource>('gallery');
  const [gallery, setGallery] = useState<GalleryItem[]>([]);
  const [galleryId, setGalleryId] = useState<string | null>(null);
  const [customPrompt, setCustomPrompt] = useState('');
  const [encoderEndpoint, setEncoderEndpoint] = useState('');
  const [weights, setWeights] = useState<WeightsState | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [downloadProgress, setDownloadProgress] = useState<BridgeProgress | null>(null);
  const bridgeRef = useRef(loadNativeBridge());
  const bridge = bridgeRef.current;
  const onDevice = model.id === 'fastwan' && fastwanMode === 'on-device';
  const bridgeAvailable = nativeAvailable(bridge);
  const weightsUi = weightsUiState(bridgeAvailable, weights);
  const gate = generateGate({
    available: bridgeAvailable, weights, promptSource, galleryId,
    customPrompt, encoderEndpoint,
  });
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('Idle');
  const [progress, setProgress] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const [result, setResult] = useState<HistoryItem | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const cancelRef = useRef(false);
  const player = useVideoPlayer(result?.videoUrl ?? null, (p) => { p.loop = true; });

  useEffect(() => {
    (async () => {
      try {
        const h = await AsyncStorage.getItem(HISTORY_KEY);
        if (h) setHistory(JSON.parse(h));
        const s = await AsyncStorage.getItem(SETTINGS_KEY);
        if (s) { const v = JSON.parse(s); setEndpoint(v.endpoint || DEFAULT_ENDPOINT); setDemoMode(v.demoMode ?? false);
          setEncoderEndpoint(v.encoderEndpoint || ''); if (v.fastwanMode) setFastwanMode(v.fastwanMode); }
        const k = await SecureStore.getItemAsync('fastvideo.apiKey');
        if (k) setApiKey(k);
      } catch { /* first run */ }
    })();
  }, []);

  const persistSettings = useCallback(async (ep: string, demo: boolean, key: string, enc = encoderEndpoint, mode = fastwanMode) => {
    await AsyncStorage.setItem(SETTINGS_KEY, JSON.stringify({ endpoint: ep, demoMode: demo, encoderEndpoint: enc, fastwanMode: mode }));
    if (key) await SecureStore.setItemAsync('fastvideo.apiKey', key);
    else await SecureStore.deleteItemAsync('fastvideo.apiKey');
  }, [encoderEndpoint, fastwanMode]);

  const refreshOnDevice = useCallback(async () => {
    if (!bridge) return;
    // listGallery works without the native module (manifest fetch); weights need it.
    if (nativeAvailable(bridge)) {
      try { setWeights(await bridge.getWeightsState()); } catch { setWeights(null); }
    }
    try {
      const items = await bridge.listGallery();
      setGallery(items);
      setGalleryId((prev) => prev ?? items[0]?.id ?? null);
    } catch { setGallery([]); }
  }, [bridge]);
  useEffect(() => { if (onDevice) refreshOnDevice(); }, [onDevice, refreshOnDevice]);
  const downloadWeights = async () => {
    if (!bridge || downloading) return;
    setDownloading(true); setDownloadProgress(null);
    setStatus('Downloading on-device weights (~900 MB)…');
    try {
      await bridge.prepareWeights((p) => {
        setDownloadProgress(p); setProgress(p.fraction); setStatus(progressLabel(p));
      });
      setStatus('Weights ready — FastWan can now generate on device.');
    } catch (e: any) {
      setStatus(`Weights download failed: ${e?.message ?? e}`);
    } finally { setDownloading(false); refreshOnDevice(); }
  };

  const applyDefaults = (d: ModelCard['defaults']) => {
    setWidth(d.width); setHeight(d.height); setFrames(d.frames); setSteps(d.steps);
  };
  const selectModel = (m: ModelCard) => {
    setModel(m); setVariant(m.variants[0].id); setPrompt(m.examples[0]);
    applyDefaults(m.id === 'fastwan' && fastwanMode === 'on-device'
      ? ON_DEVICE_DEFAULTS : (m.variants[0].defaults ?? m.defaults));
    if (m.decoders) setDecoder(m.decoders[0]);
  };
  const selectVariant = (id: string) => {
    setVariant(id);
    const v = model.variants.find((x) => x.id === id);
    if (v?.defaults) applyDefaults(v.defaults);
  };
  const client = useMemo(
    () => (endpoint ? new FastVideoClient(endpoint, apiKey || undefined) : null),
    [endpoint, apiKey],
  );
  const testConnection = async () => {
    if (!client) { setHealth('Set an endpoint URL first (your GPU pod / fastvideo-serve).'); return; }
    setHealth('Checking…');
    const r = await client.health();
    setHealth(r.ok ? `Connected: ${r.detail}` : `Unreachable: ${r.detail}`);
  };
  const finish = async (job: Job, demo: boolean) => {
    if (job.status === 'succeeded' && job.videoUrl) {
      const item: HistoryItem = {
        id: job.id || String(Date.now()), model: model.name, variant,
        prompt, videoUrl: job.videoUrl, demo, createdAt: Date.now(),
      };
      setResult(item);
      setHistory((prev) => {
        const next = [item, ...prev].slice(0, 50);
        AsyncStorage.setItem(HISTORY_KEY, JSON.stringify(next)).catch(() => {});
        return next;
      });
      setStatus(demo ? 'Demo complete (sample video, not model output)' : 'Generation complete');
      try { player.replace(job.videoUrl); player.play(); } catch { /* source prop updates */ }
    } else if (job.status === 'cancelled') setStatus('Cancelled');
    else setStatus(`Failed: ${job.error ?? 'unknown server error'}`);
  };
  const finishOnDevice = (videoUri: string, promptText: string) => {
    const item: HistoryItem = {
      id: `ondevice-${Date.now()}`, model: model.name, variant: 'on-device f4 + TAEHV',
      prompt: promptText, videoUrl: videoUri, demo: false, onDevice: true, createdAt: Date.now(),
    };
    setResult(item);
    setHistory((prev) => {
      const next = [item, ...prev].slice(0, 50);
      AsyncStorage.setItem(HISTORY_KEY, JSON.stringify(next)).catch(() => {});
      return next;
    });
    setStatus('Generation complete — generated on device');
    try { player.replace(videoUri); player.play(); } catch { /* source prop updates */ }
  };
  const generateOnDevice = async () => {
    // Demo mode never applies here: on-device means real local generation or an honest gate.
    if (!gate.ok) { setStatus(gate.reason ?? 'On-device generation unavailable.'); return; }
    cancelRef.current = false;
    setBusy(true); setProgress(0); setElapsed(0); setResult(null);
    const started = Date.now();
    const tick = setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 500);
    try {
      const galleryItem = gallery.find((g) => g.id === galleryId);
      let opts: Parameters<typeof runOnDeviceGenerate>[2] = {
        seed, width, height, frames, steps,
      };
      let promptText = '';
      if (promptSource === 'gallery') {
        opts = { ...opts, galleryId: galleryId ?? undefined };
        promptText = galleryItem?.prompt ?? galleryId ?? '';
        setStatus('Generating on device from gallery prompt (offline)…');
      } else {
        promptText = customPrompt.trim();
        setStatus('Encoding custom prompt via the text-encoder endpoint (UMT5-XXL is not on device)…');
        const embeds = await fetchCustomEmbeds(encoderEndpoint, promptText);
        if (cancelRef.current) { setStatus('Cancelled'); return; }
        opts = { ...opts, embedsBase64: embeds.embedsBase64, seqLen: embeds.seqLen };
        setStatus('Generating on device…');
      }
      const { videoUri } = await runOnDeviceGenerate(
        bridge,
        { available: bridgeAvailable, weights, promptSource, galleryId, customPrompt, encoderEndpoint },
        opts,
        (p) => { setProgress(p.fraction); setStatus(`On device · ${progressLabel(p)}`); },
      );
      setProgress(1);
      finishOnDevice(videoUri, promptText);
    } catch (e: any) {
      setStatus(cancelRef.current ? 'Cancelled' : `Failed: ${e?.message ?? e}`);
    } finally { clearInterval(tick); setBusy(false); }
  };
  const cancelCurrent = () => {
    cancelRef.current = true;
    if (onDevice && bridge) bridge.cancelGenerate().catch(() => {});
    setStatus('Cancelling…');
  };
  const generate = async () => {
    if (onDevice) { await generateOnDevice(); return; }
    if (!prompt.trim()) { Alert.alert('Prompt required'); return; }
    cancelRef.current = false;
    setBusy(true); setProgress(0); setElapsed(0); setResult(null);
    const started = Date.now();
    const tick = setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 500);
    try {
      if (demoMode) {
        setStatus('Demo mode — simulated job');
        const job = await runDemoJob(setProgress, () => cancelRef.current);
        await finish(job, true);
        return;
      }
      if (!client) { setStatus('Set the Studio endpoint below first.'); return; }
      if (!apiKey) {
        setStatus('Enter the studio token in Endpoint below — generation is locked without it. (Or turn on Demo mode for sample video.)');
        return;
      }
      setStatus('Submitting to FastVideo Studio (GPU worker may cold-start)…');
      let job = await client.submit({
        model: model.id, engine: model.engine, variant, task: model.variants.find((v) => v.id === variant)?.task, prompt, negative_prompt: negative || undefined,
        width, height, frames, steps, seed,
        decoder: model.decoders ? decoder : undefined,
      });
      while (!['succeeded', 'failed', 'cancelled'].includes(job.status)) {
        if (cancelRef.current) { await client.cancel(job.id); job = { ...job, status: 'cancelled' }; break; }
        setStatus(`Job ${job.id}: ${job.status}`);
        if (job.progress != null) setProgress(job.progress);
        await new Promise((r) => setTimeout(r, 2000));
        job = await client.poll(job.id);
      }
      if (job.progress != null) setProgress(job.progress);
      await finish(job, false);
    } catch (e: any) {
      setStatus(`Failed: ${e?.message ?? e}`);
    } finally { clearInterval(tick); setBusy(false); }
  };
  const downloadToCache = async (item: HistoryItem): Promise<string> => {
    if (item.videoUrl.startsWith('file://')) return item.videoUrl; // on-device output is already local
    const dir = new Directory(Paths.cache, 'fastvideo');
    try { dir.create({ intermediates: true }); } catch { /* exists */ }
    const file = await File.downloadFileAsync(item.videoUrl, new File(dir, `${item.id}.mp4`));
    return file.uri;
  };
  const saveToLibrary = async () => {
    if (!result) return;
    try {
      const perm = await MediaLibrary.requestPermissionsAsync(false, ['video']);
      if (!perm.granted) { Alert.alert('Photo library permission denied'); return; }
      await MediaLibrary.saveToLibraryAsync(await downloadToCache(result));
      Alert.alert('Saved to camera roll');
    } catch (e: any) { Alert.alert('Save failed', String(e?.message ?? e)); }
  };
  const share = async () => {
    if (!result) return;
    try {
      const uri = await downloadToCache(result);
      if (await Sharing.isAvailableAsync()) await Sharing.shareAsync(uri, { mimeType: 'video/mp4' });
    } catch (e: any) { Alert.alert('Share failed', String(e?.message ?? e)); }
  };

  return (
    <ScrollView style={styles.root} contentContainerStyle={styles.content}>
      <StatusBar style="light" />
      <Text style={styles.hero}>FastVideo</Text>
      <Text style={styles.sub}>
        Debuting H3 · FastWan · LTX-2.5 · LongLive. FastWan generates ON DEVICE
        by default; H3 · SFwan · LTX · LongLive run on remote GPU (sizes are DiT-only).
      </Text>
      {demoMode && !onDevice && <Text style={styles.demoBanner}>DEMO MODE — results are sample video, not model output (demo never applies to on-device FastWan)</Text>}
      {MODELS.map((m) => (
        <Pressable key={m.id} onPress={() => selectModel(m)} style={[styles.card, model.id === m.id && styles.cardActive]}>
          <Text style={styles.cardTitle}>{m.name}</Text>
          <Text style={styles.cardBody}>{m.tagline}</Text>
          <Text style={styles.cardMeta}>{m.ditSize} · {m.runtime}</Text>
        </Pressable>
      ))}
      {model.id === 'fastwan' && (
        <>
          <Text style={styles.h2}>FastWan mode</Text>
          <View style={styles.row}>
            <Chip label="On device" active={fastwanMode === 'on-device'}
              onPress={() => { setFastwanMode('on-device'); applyDefaults(ON_DEVICE_DEFAULTS); persistSettings(endpoint, demoMode, apiKey, encoderEndpoint, 'on-device'); }} />
            <Chip label="Remote (Studio)" active={fastwanMode === 'remote'}
              onPress={() => { setFastwanMode('remote'); persistSettings(endpoint, demoMode, apiKey, encoderEndpoint, 'remote'); }} />
          </View>
        </>
      )}
      {onDevice && (
        <View style={styles.panel}>
          <Text style={styles.cardTitle}>{weightsUi.label}</Text>
          <Text style={styles.cardBody}>{weightsUi.detail}</Text>
          {weightsUi.canDownload && (
            <Pressable style={[styles.generate, downloading && styles.generateBusy]} onPress={downloadWeights} disabled={downloading}>
              <Text style={styles.generateText}>{downloading ? 'Downloading weights…' : 'Download weights (~900 MB)'}</Text>
            </Pressable>
          )}
          {downloading && downloadProgress && (
            <>
              <View style={styles.progressTrack}><View style={[styles.progressFill, { width: `${Math.round(downloadProgress.fraction * 100)}%` }]} /></View>
              <Text style={styles.status}>{progressLabel(downloadProgress)}</Text>
            </>
          )}
          <Text style={styles.h2}>Prompt source</Text>
          <View style={styles.row}>
            <Chip label="Gallery prompt (offline)" active={promptSource === 'gallery'} onPress={() => setPromptSource('gallery')} />
            <Chip label="Custom prompt (encoder endpoint)" active={promptSource === 'custom'} onPress={() => setPromptSource('custom')} />
          </View>
          {promptSource === 'gallery' ? (
            gallery.length === 0 ? (
              <Text style={styles.status}>{bridgeAvailable
                ? 'No gallery prompts are bundled yet — custom prompts need an encoder endpoint below.'
                : 'Gallery prompts could not be loaded (needs network for the manifest, or a development build).'}</Text>
            ) : (
              <>
                <View style={styles.row}>
                  {gallery.map((g) => (
                    <Chip key={g.id} label={g.prompt.slice(0, 42) + '…'} active={galleryId === g.id} onPress={() => setGalleryId(g.id)} />
                  ))}
                </View>
                {!!galleryId && <Text style={styles.cardBody}>{gallery.find((g) => g.id === galleryId)?.prompt}</Text>}
              </>
            )
          ) : (
            <>
              <TextInput style={[styles.input, styles.prompt]} multiline value={customPrompt} onChangeText={setCustomPrompt}
                placeholder="Custom prompt — encoded by your text-encoder endpoint, never faked or substituted"
                placeholderTextColor="#8a8f98" />
              <TextInput style={styles.input} placeholder="Text-encoder endpoint (https://… — no live deployment verified yet)"
                placeholderTextColor="#8a8f98" autoCapitalize="none" autoCorrect={false} value={encoderEndpoint}
                onChangeText={(t) => { setEncoderEndpoint(t); persistSettings(endpoint, demoMode, apiKey, t); }} />
              <Text style={styles.status}>UMT5-XXL does not run on device. The endpoint must serve text-encoder-rs POST /v1/encode; when unset or unreachable, generation stops with an error instead of substituting a gallery prompt.</Text>
            </>
          )}
          {!gate.ok && !busy && <Text style={styles.gateNote}>{gate.reason}</Text>}
        </View>
      )}
      {!onDevice && (<>
      <Text style={styles.h2}>Variant</Text>
      <View style={styles.row}>
        {model.variants.map((v) => (
          <Chip key={v.id} label={v.note ? `${v.label} — ${v.note}` : v.label} active={variant === v.id} onPress={() => selectVariant(v.id)} />
        ))}
      </View>
      {model.decoders && (
        <>
          <Text style={styles.h2}>Decoder</Text>
          <View style={styles.row}>
            {model.decoders.map((d) => (
              <Chip key={d} label={d === 'taehv' ? 'TAEHV (tiny, fast)' : 'Stock Wan VAE'} active={decoder === d} onPress={() => setDecoder(d)} />
            ))}
          </View>
        </>
      )}
      <Text style={styles.h2}>Prompt</Text>
      <TextInput style={[styles.input, styles.prompt]} multiline value={prompt} onChangeText={setPrompt} />
      <View style={styles.row}>
        {model.examples.map((e) => <Chip key={e} label={e.slice(0, 42) + '…'} onPress={() => setPrompt(e)} />)}
      </View>
      <TextInput style={styles.input} placeholder="Negative prompt (optional)" placeholderTextColor="#8a8f98" value={negative} onChangeText={setNegative} />
      </>)}
      <View style={styles.row}>
        <NumField label="Width" value={width} onChange={setWidth} />
        <NumField label="Height" value={height} onChange={setHeight} />
        <NumField label="Frames" value={frames} onChange={setFrames} />
        <NumField label="Steps" value={steps} onChange={setSteps} />
        <NumField label="Seed" value={seed} onChange={setSeed} />
      </View>
      <Pressable style={[styles.generate, busy && styles.generateBusy]} onPress={busy ? cancelCurrent : generate}>
        <Text style={styles.generateText}>{busy ? 'Cancel' : onDevice ? 'Generate on device' : `Generate with ${model.name}`}</Text>
      </Pressable>
      <View style={styles.progressTrack}><View style={[styles.progressFill, { width: `${Math.round(progress * 100)}%` }]} /></View>
      <Text style={styles.status}>{status}{busy ? ` · ${elapsed}s` : ''}</Text>
      {busy && <ActivityIndicator color="#5eead4" />}
      {result && (
        <View>
          <Text style={styles.h2}>{result.demo ? 'Demo result (sample video)' : result.onDevice ? 'Result (on device)' : 'Result'} — {result.model} / {result.variant}</Text>
          <VideoView style={styles.video} player={player} nativeControls allowsPictureInPicture contentFit="contain" />
          <View style={styles.row}>
            <Chip label="Save to camera roll" onPress={saveToLibrary} />
            <Chip label="Share" onPress={share} />
            <Chip label="Retry" onPress={generate} />
          </View>
        </View>
      )}
      <Text style={styles.h2}>Endpoint</Text>
      <TextInput style={styles.input} placeholder="https://your-pod-or-serve.example" placeholderTextColor="#8a8f98"
        autoCapitalize="none" autoCorrect={false} value={endpoint}
        onChangeText={(t) => { setEndpoint(t); persistSettings(t, demoMode, apiKey); }} />
      <TextInput style={styles.input} placeholder="Studio token (stored in SecureStore)" placeholderTextColor="#8a8f98"
        autoCapitalize="none" autoCorrect={false} secureTextEntry value={apiKey}
        onChangeText={(t) => { setApiKey(t); persistSettings(endpoint, demoMode, t); }} />
      <View style={styles.row}>
        <Chip label="Test connection" onPress={testConnection} />
        <View style={styles.switchRow}>
          <Text style={styles.label}>Demo mode</Text>
          <Switch value={demoMode} onValueChange={(v) => { setDemoMode(v); persistSettings(endpoint, v, apiKey); }} />
        </View>
      </View>
      {!!health && <Text style={styles.status}>{health}</Text>}
      <Text style={styles.h2}>History</Text>
      {history.length === 0 && <Text style={styles.status}>No generations yet.</Text>}
      {history.map((h) => (
        <Pressable key={h.id + h.createdAt} style={styles.card} onPress={() => setResult(h)}>
          <Text style={styles.cardTitle}>{h.model} / {h.variant}{h.demo ? ' · DEMO' : ''}{h.onDevice ? ' · ON-DEVICE' : ''}</Text>
          <Text style={styles.cardBody}>{h.prompt}</Text>
          <Text style={styles.cardMeta}>{new Date(h.createdAt).toLocaleString()}</Text>
        </Pressable>
      ))}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#0b0e13' },
  content: { padding: 20, paddingTop: 56, paddingBottom: 48 },
  hero: { color: '#fff', fontSize: 40, fontWeight: '800' },
  sub: { color: '#a7adb8', fontSize: 14, marginVertical: 8, lineHeight: 20 },
  demoBanner: { color: '#fbbf24', fontWeight: '700', marginVertical: 6 },
  h2: { color: '#fff', fontSize: 18, fontWeight: '700', marginTop: 22, marginBottom: 8 },
  card: { backgroundColor: '#151a22', borderRadius: 14, padding: 14, marginVertical: 6, borderWidth: 1, borderColor: '#232a36' },
  cardActive: { borderColor: '#5eead4' },
  cardTitle: { color: '#fff', fontSize: 17, fontWeight: '700' },
  cardBody: { color: '#c3c9d4', marginTop: 4, lineHeight: 19 },
  cardMeta: { color: '#8a8f98', marginTop: 6, fontSize: 12 },
  row: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, alignItems: 'center' },
  chip: { backgroundColor: '#1c232f', borderRadius: 999, paddingHorizontal: 12, paddingVertical: 8 },
  chipActive: { backgroundColor: '#134e4a' },
  chipText: { color: '#c3c9d4', fontSize: 13 },
  chipTextActive: { color: '#5eead4', fontWeight: '700' },
  input: { backgroundColor: '#151a22', color: '#fff', borderRadius: 12, padding: 12, marginVertical: 6, borderWidth: 1, borderColor: '#232a36' },
  prompt: { minHeight: 84, textAlignVertical: 'top' },
  label: { color: '#8a8f98', fontSize: 12 },
  numField: { width: '18%' },
  numInput: { backgroundColor: '#151a22', color: '#fff', borderRadius: 10, padding: 10, marginTop: 4 },
  generate: { backgroundColor: '#0d9488', borderRadius: 14, padding: 16, alignItems: 'center', marginTop: 18 },
  generateBusy: { backgroundColor: '#7f1d1d' },
  generateText: { color: '#fff', fontSize: 17, fontWeight: '800' },
  progressTrack: { height: 6, backgroundColor: '#1c232f', borderRadius: 3, marginTop: 14, overflow: 'hidden' },
  progressFill: { height: 6, backgroundColor: '#5eead4' },
  status: { color: '#a7adb8', marginTop: 8, lineHeight: 19 },
  video: { width: '100%', aspectRatio: 16 / 9, backgroundColor: '#000', borderRadius: 14, marginVertical: 8 },
  switchRow: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  panel: { backgroundColor: '#10161f', borderRadius: 14, padding: 14, marginTop: 14, borderWidth: 1, borderColor: '#134e4a' },
  gateNote: { color: '#fbbf24', marginTop: 10, lineHeight: 19 },
});
