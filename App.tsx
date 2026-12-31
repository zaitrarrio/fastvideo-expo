import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator, Alert, Platform, Pressable, ScrollView, StyleSheet, Switch,
  Text, TextInput, View,
} from 'react-native';
import { requireOptionalNativeModule } from 'expo';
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
  AttentionMode, BridgeProgress, F16Mode, GalleryItem, OD_DEFAULT_SETTINGS,
  OdSettings, OnDeviceMode, PromptSource, VariantKey, WeightsState,
  attentionOptionState, cacheFramesFor, clampOdSettings,
  estimateOnDeviceMemoryBytes, f16OptionState, fetchCustomEmbeds, formatBytes,
  formatMemoryEstimate, framesOptionState, generateGate, halfKvOptionState,
  historyVariantLabel, isLongLikeMode, lengthsForMode, loadNativeBridge, nativeAvailable,
  onDeviceWarnings, outputDims, progressLabel, runOnDeviceGenerate,
  selectionForMode, sizeOptionState, sizesForMode, upscaleOptionState,
  variantInfo, variantOptionState, variantsForMode, weightsUiState,
} from './src/ondevice';

const fvd = Platform.OS === 'ios' ? requireOptionalNativeModule<{openComparison?: () => Promise<void>}>('FastwanEngine') : null;

interface HistoryItem {
  id: string; model: string; variant: string; prompt: string;
  videoUrl: string; demo: boolean; createdAt: number;
  onDevice?: boolean; // generated locally by fastwan-engine; demo is always false then
  odMode?: OnDeviceMode; odVariant?: VariantKey; odUpscale?: number;
  odWidth?: number; odHeight?: number; odFrames?: number; stopped?: boolean;
}
const OD_DEFAULTS = OD_DEFAULT_SETTINGS;
const HISTORY_KEY = 'fastvideo.history.v1';
const SETTINGS_KEY = 'fastvideo.settings.v2'; // v2: live Studio endpoint default, demo off
const DIAGNOSTICS_KEY = 'fastvideo.diagnostics.v1'; // last native diagnostics (survives a crash/relaunch)

function Chip({ label, active, disabled, onPress }: {
  label: string; active?: boolean; disabled?: boolean; onPress: () => void;
}) {
  return (
    <Pressable onPress={onPress} disabled={disabled}
      accessibilityState={{ disabled: !!disabled, selected: !!active }}
      style={[styles.chip, active && styles.chipActive, disabled && styles.chipDisabled]}>
      <Text style={[styles.chipText, active && styles.chipTextActive, disabled && styles.chipTextDisabled]}>
        {label}{disabled ? ' · unavailable' : ''}
      </Text>
    </Pressable>
  );
}
function DisabledReasons({ reasons }: { reasons: Array<string | undefined> }) {
  const unique = [...new Set(reasons.filter(Boolean))] as string[];
  if (unique.length === 0) return null;
  return <>{unique.map((r) => <Text key={r} style={styles.disabledReason}>{r}</Text>)}</>;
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
  // On-device FastWan clip + SFwan long (default for both; other models
  // stay remote). LongLive 1.0 is on-device only (remote catalog entries
  // are cli_only, not job-enabled).
  const [fastwanMode, setFastwanMode] = useState<'on-device' | 'remote'>('on-device');
  const [sfwanMode, setSfwanMode] = useState<'on-device' | 'remote'>('on-device');
  const [od, setOd] = useState<OdSettings>(OD_DEFAULTS);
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
  const onDevice = (model.id === 'fastwan' && fastwanMode === 'on-device')
    || (model.id === 'sfwan' && sfwanMode === 'on-device')
    || model.id === 'longlive';
  const odMode: OnDeviceMode =
    model.id === 'longlive' ? 'longlive' : model.id === 'sfwan' ? 'long' : 'clip';
  const odLongLike = isLongLikeMode(odMode);
  const odVariant: VariantKey = odMode === 'longlive' ? od.longliveVariant
    : odMode === 'long' ? od.longVariant : od.clipVariant;
  const odWidth = odMode === 'longlive' ? od.longliveWidth
    : odMode === 'long' ? od.longWidth : od.clipWidth;
  const odHeight = odMode === 'longlive' ? od.longliveHeight
    : odMode === 'long' ? od.longHeight : od.clipHeight;
  const odFrames = odMode === 'longlive' ? od.longliveFrames
    : odMode === 'long' ? od.longFrames : od.clipFrames;
  const odSelection = selectionForMode(od, odMode);
  const odWarnings = onDeviceWarnings(odSelection);
  // ll4 size comes from the manifest/weights state, never hardcoded.
  const odEstimate = estimateOnDeviceMemoryBytes(
    odSelection, undefined,
    weights && weights.variant === odVariant && weights.expectedDitBytes > 0
      ? weights.expectedDitBytes : undefined);
  const [diagnostics, setDiagnostics] = useState('');
  const odOut = outputDims(odSelection);
  const bridgeAvailable = nativeAvailable(bridge);
  const weightsUi = weightsUiState(bridgeAvailable, weights, odVariant);
  const gate = generateGate({
    available: bridgeAvailable, weights, promptSource, galleryId,
    customPrompt, encoderEndpoint,
    variant: odVariant, mode: odMode, upscale: od.upscale, selection: odSelection,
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
          setEncoderEndpoint(v.encoderEndpoint || ''); if (v.fastwanMode) setFastwanMode(v.fastwanMode);
          if (v.sfwanMode) setSfwanMode(v.sfwanMode);
          if (v.od) setOd(clampOdSettings(v.od)); // build-8 desktop ranges clamp into the iPhone matrix
          if (Number.isInteger(v.seed)) setSeed(v.seed); }
        const diag = await AsyncStorage.getItem(DIAGNOSTICS_KEY);
        if (diag) setDiagnostics(diag);
        const k = await SecureStore.getItemAsync('fastvideo.apiKey');
        if (k) setApiKey(k);
      } catch { /* first run */ }
    })();
  }, []);

  const persistSettings = useCallback(async (
    ep: string, demo: boolean, key: string, enc = encoderEndpoint,
    mode = fastwanMode, sfMode = sfwanMode, odSettings = od, seedVal = seed,
  ) => {
    await AsyncStorage.setItem(SETTINGS_KEY, JSON.stringify({
      endpoint: ep, demoMode: demo, encoderEndpoint: enc, fastwanMode: mode,
      sfwanMode: sfMode, od: odSettings, seed: seedVal,
    }));
    if (key) await SecureStore.setItemAsync('fastvideo.apiKey', key);
    else await SecureStore.deleteItemAsync('fastvideo.apiKey');
  }, [encoderEndpoint, fastwanMode, sfwanMode, od, seed]);
  const updateOd = (patch: Partial<OdSettings>) => {
    // Re-validate/clamp dependent controls (e.g. size 480x272 clamps 477f -> 321f).
    const next = clampOdSettings({ ...od, ...patch });
    setOd(next);
    persistSettings(endpoint, demoMode, apiKey, encoderEndpoint, fastwanMode, sfwanMode, next);
  };

  const refreshOnDevice = useCallback(async () => {
    if (!bridge) return;
    // listGallery works without the native module (manifest fetch); weights need it.
    // Weights state is per selected variant (+ upscaler when upscale is on).
    if (nativeAvailable(bridge)) {
      try { setWeights(await bridge.getWeightsState(odVariant, od.upscale > 0)); }
      catch { setWeights(null); }
    }
    try {
      const items = await bridge.listGallery();
      setGallery(items);
      setGalleryId((prev) => prev ?? items[0]?.id ?? null);
    } catch { setGallery([]); }
  }, [bridge, odVariant, od.upscale]);
  useEffect(() => { if (onDevice) refreshOnDevice(); }, [onDevice, refreshOnDevice]);
  const downloadWeights = async () => {
    if (!bridge || downloading) return;
    const info = variantInfo(odVariant);
    setDownloading(true); setDownloadProgress(null);
    setStatus(`Downloading on-device weights for ${odVariant}${info?.bytes ? ` (~${formatBytes(info.bytes)} DiT)` : ' (DiT file/size from the live manifest)'}${od.upscale > 0 ? ' + upscaler' : ''}…`);
    try {
      await bridge.prepareWeights(
        { variant: odVariant, includeUpscaler: od.upscale > 0 },
        (p) => {
          setDownloadProgress(p); setProgress(p.fraction); setStatus(progressLabel(p));
        },
      );
      setStatus(`Weights ready — ${model.name} (${odVariant}) can now generate on device.`);
    } catch (e: any) {
      setStatus(`Weights download failed: ${e?.message ?? e}`);
    } finally { setDownloading(false); refreshOnDevice(); }
  };

  const applyDefaults = (d: ModelCard['defaults']) => {
    setWidth(d.width); setHeight(d.height); setFrames(d.frames); setSteps(d.steps);
  };
  const selectModel = (m: ModelCard) => {
    setModel(m); setVariant(m.variants[0].id); setPrompt(m.examples[0]);
    applyDefaults(m.variants[0].defaults ?? m.defaults);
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
  const finishOnDevice = (
    videoUri: string, promptText: string, stopped: boolean, framesWritten?: number,
  ) => {
    const item: HistoryItem = {
      id: `ondevice-${Date.now()}`, model: model.name,
      variant: historyVariantLabel({ ...odSelection, stopped }),
      prompt: promptText, videoUrl: videoUri, demo: false, onDevice: true,
      odMode, odVariant, odUpscale: od.upscale,
      odWidth, odHeight, odFrames: framesWritten ?? odFrames, stopped,
      createdAt: Date.now(),
    };
    setResult(item);
    setHistory((prev) => {
      const next = [item, ...prev].slice(0, 50);
      AsyncStorage.setItem(HISTORY_KEY, JSON.stringify(next)).catch(() => {});
      return next;
    });
    setStatus(stopped
      ? `Stopped — partial video kept (${framesWritten ?? '?'} frames, generated on device)`
      : 'Generation complete — generated on device');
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
      // Only send options relevant to this mode: halfKv is long-only,
      // attention is clip-only (leaking either was a proven build-8 throw).
      let opts: Parameters<typeof runOnDeviceGenerate>[2] = {
        seed, width: odWidth, height: odHeight, frames: odFrames,
        steps: odLongLike ? 4 : 3,
        variant: odVariant, mode: odMode, upscale: od.upscale, f16Mode: 'off',
        ...(odLongLike ? { halfKv: true } : { attention: 'auto' as AttentionMode }),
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
      const generated = await runOnDeviceGenerate(
        bridge,
        {
          available: bridgeAvailable, weights, promptSource, galleryId,
          customPrompt, encoderEndpoint,
          variant: odVariant, mode: odMode, upscale: od.upscale, selection: odSelection,
        },
        opts,
        (p) => {
          if (p.diagnostics) {
            setDiagnostics(p.diagnostics);
            AsyncStorage.setItem(DIAGNOSTICS_KEY, p.diagnostics).catch(() => {});
          }
          setProgress(p.fraction);
          setStatus(p.phase === 'diagnostics'
            ? 'On device · preflight diagnostics received (see panel)'
            : `On device · ${progressLabel(p)}`);
        },
      );
      setProgress(1);
      finishOnDevice(generated.videoUri, promptText, generated.stopped === true, generated.framesWritten);
    } catch (e: any) {
      setStatus(cancelRef.current ? 'Cancelled' : `Failed: ${e?.message ?? e}`);
    } finally { clearInterval(tick); setBusy(false); }
  };
  const cancelCurrent = () => {
    cancelRef.current = true;
    if (onDevice && bridge) bridge.cancelGenerate().catch(() => {});
    setStatus(onDevice && odLongLike
      ? 'Stopping after the current block — partial video will be kept…'
      : 'Cancelling…');
  };
  const rollSeed = () => {
    const next = Math.floor(Math.random() * 1_000_000);
    setSeed(next);
    persistSettings(endpoint, demoMode, apiKey, encoderEndpoint, fastwanMode, sfwanMode, od, next);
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
      {fvd?.openComparison && <Chip label="Generate & compare · fvd desktop" disabled={busy || downloading}
        onPress={() => { void fvd.openComparison?.().catch((e: Error) => Alert.alert('Comparison', e.message)); }} />}
      <Text style={styles.sub}>Choose a model below to generate on iPhone or with Studio.</Text>
      {demoMode && !onDevice && <Text style={styles.demoBanner}>DEMO MODE — results are sample video, not model output (demo never applies to on-device generation)</Text>}
      {MODELS.map((m) => (
        <Pressable key={m.id} onPress={() => selectModel(m)} style={[styles.card, model.id === m.id && styles.cardActive]}>
          <Text style={styles.cardTitle}>{m.name}</Text>
          <Text style={styles.cardBody}>{m.tagline}</Text>
          <Text style={styles.cardMeta}>{m.ditSize} · {m.runtime}</Text>
        </Pressable>
      ))}
      {(model.id === 'fastwan' || model.id === 'sfwan' || model.id === 'longlive') && (
        <>
          <Text style={styles.h2}>{model.name} mode</Text>
          <View style={styles.row}>
            <Chip label="On device" active={onDevice}
              onPress={() => {
                if (model.id === 'sfwan') { setSfwanMode('on-device'); persistSettings(endpoint, demoMode, apiKey, encoderEndpoint, fastwanMode, 'on-device'); }
                else if (model.id === 'fastwan') { setFastwanMode('on-device'); persistSettings(endpoint, demoMode, apiKey, encoderEndpoint, 'on-device'); }
              }} />
            <Chip label="Remote (Studio)" active={!onDevice} disabled={model.id === 'longlive'}
              onPress={() => {
                if (model.id === 'sfwan') { setSfwanMode('remote'); persistSettings(endpoint, demoMode, apiKey, encoderEndpoint, fastwanMode, 'remote'); }
                else if (model.id === 'fastwan') { setFastwanMode('remote'); persistSettings(endpoint, demoMode, apiKey, encoderEndpoint, 'remote'); }
              }} />
          </View>
          {model.id === 'longlive' && (
            <Text style={styles.disabledReason}>
              Remote LongLive is not job-enabled (Studio catalog entries are
              cli_only); LongLive 1.0 runs on device here. SFwan weights are
              Self-Forcing and are never labelled LongLive.
            </Text>
          )}
          {onDevice && (
            <Text style={styles.status}>
              {odMode === 'longlive'
                ? 'LongLive 1.0 on device: 3 latent frames/block, 4 DMD steps/block, 12-frame KV window, 3-frame sink. Stop finishes the current block and keeps the partial video. No mid-stream prompt switch, Infinity-RoPE, or TriAttention on device.'
                : odMode === 'long'
                  ? 'Long causal Self-Forcing on device: 3 latent frames/block, 4 forwards/block, KV cache. Stop finishes the current block and keeps the partial video. No re-prompt/extend.'
                  : 'Clip on device: 3-step DMD. Cancel discards the clip.'}
            </Text>
          )}
        </>
      )}
      {onDevice && (
        <View style={styles.panel}>
          <Text style={styles.cardTitle}>{weightsUi.label}</Text>
          <Text style={styles.cardBody}>{weightsUi.detail}</Text>
          {weightsUi.canDownload && (
            <Pressable style={[styles.generate, downloading && styles.generateBusy]} onPress={downloadWeights} disabled={downloading}>
              <Text style={styles.generateText}>{downloading
                ? 'Downloading weights…'
                : variantInfo(odVariant)?.bytes == null && !(weights?.expectedDitBytes)
                  ? `Download ${odVariant} weights (DiT size from manifest + TAEHV${od.upscale > 0 ? ' + upscaler' : ''})`
                  : `Download ${odVariant} weights (~${formatBytes((variantInfo(odVariant)?.bytes ?? weights?.expectedDitBytes ?? 0) + 22_642_902 + (od.upscale > 0 ? 2_490_032 : 0))})`}</Text>
            </Pressable>
          )}
          {downloading && downloadProgress && (
            <>
              <View style={styles.progressTrack}><View style={[styles.progressFill, { width: `${Math.round(downloadProgress.fraction * 100)}%` }]} /></View>
              <Text style={styles.status}>{progressLabel(downloadProgress)}</Text>
            </>
          )}
          <Text style={styles.h2}>Variant</Text>
          <View style={styles.row}>
            {variantsForMode(odMode).map((v) => {
              const state = variantOptionState(odMode, v.key);
              return (
                <Chip key={v.key} disabled={!state.supported}
                  label={`${v.label} · ${v.bytes != null ? formatBytes(v.bytes) : 'size from manifest'}${v.mobile ? '' : ' · not phone-flagged'}`}
                  active={odVariant === v.key}
                  onPress={() => updateOd(odMode === 'longlive' ? { longliveVariant: v.key }
                    : odMode === 'long' ? { longVariant: v.key } : { clipVariant: v.key })} />
              );
            })}
          </View>
          <DisabledReasons reasons={variantsForMode(odMode).map((v) => variantOptionState(odMode, v.key).reason)} />
          <Text style={styles.h2}>Size</Text>
          <View style={styles.row}>
            {sizesForMode(odMode).map((size) => (
              <Chip key={size.label} label={size.label}
                disabled={!sizeOptionState(odMode, size.width, size.height).supported}
                active={odWidth === size.width && odHeight === size.height}
                onPress={() => updateOd(odMode === 'longlive'
                  ? { longliveWidth: size.width, longliveHeight: size.height }
                  : odMode === 'long'
                    ? { longWidth: size.width, longHeight: size.height }
                    : { clipWidth: size.width, clipHeight: size.height })} />
            ))}
          </View>
          <DisabledReasons reasons={sizesForMode(odMode).map((z) => sizeOptionState(odMode, z.width, z.height).reason)} />
          <Text style={styles.h2}>Length</Text>
          <View style={styles.row}>
            {lengthsForMode(odMode).map((f) => (
              <Chip key={f} label={`${f} frames · ${(f / 16).toFixed(2)}s`}
                disabled={!framesOptionState(odMode, odWidth, odHeight, f).supported}
                active={odFrames === f}
                onPress={() => updateOd(odMode === 'longlive' ? { longliveFrames: f }
                  : odMode === 'long' ? { longFrames: f } : { clipFrames: f })} />
            ))}
          </View>
          <DisabledReasons reasons={lengthsForMode(odMode).map((f) => framesOptionState(odMode, odWidth, odHeight, f).reason)} />
          <Text style={styles.h2}>Upscale (Real-ESRGAN)</Text>
          <View style={styles.row}>
            {[0, 2, 4].map((u) => (
              <Chip key={u} label={u === 0 ? 'Off' : `×${u}`}
                disabled={!upscaleOptionState(u).supported}
                active={od.upscale === u}
                onPress={() => updateOd({ upscale: u })} />
            ))}
          </View>
          <DisabledReasons reasons={[upscaleOptionState(4).reason]} />
          <Text style={styles.status}>
            Output {odOut.width}×{odOut.height} · {odFrames} frames at 16 fps
            {od.upscale > 0 ? ` (upscaled ×${od.upscale} from ${odWidth}×${odHeight}, streamed frame-by-frame to MP4)` : ''}
          </Text>
          {odWarnings.map((warning) => (
            <Text key={warning} style={styles.gateNote}>{warning}</Text>
          ))}
          <Text style={styles.diagnostics}>
            Diagnostics: {odMode} {odVariant} {odWidth}×{odHeight} {odFrames}f
            {odLongLike ? ` · K/V cache ${cacheFramesFor(odMode, odWidth, odHeight)} latent frames, sink 3, half-KV locked on` : ''}
            {' · '}{formatMemoryEstimate(odEstimate)}
          </Text>
          <Text style={styles.diagnostics}>
            {diagnostics
              ? `Native (last run): ${diagnostics}`
              : 'Native adapter limits / kv_caps are reported by the engine at generation start and shown here (kept across relaunch).'}
          </Text>
          <Text style={styles.h2}>Seed</Text>
          <View style={styles.row}>
            <NumField label="Seed" value={seed} onChange={(n) => {
              setSeed(n);
              persistSettings(endpoint, demoMode, apiKey, encoderEndpoint, fastwanMode, sfwanMode, od, n);
            }} />
            <Chip label="Dice / random" onPress={rollSeed} />
          </View>
          <Text style={styles.h2}>Advanced</Text>
          <Text style={styles.label}>Attention (auto = dense at these lengths on iPhone)</Text>
          <View style={styles.row}>
            {(['auto', 'dense', 'vsa'] as AttentionMode[]).map((a) => (
              <Chip key={a} label={a} active={odMode === 'clip' && a === 'auto'}
                disabled={!attentionOptionState(odMode, a).supported}
                onPress={() => updateOd({ attention: a })} />
            ))}
          </View>
          <DisabledReasons reasons={(['auto', 'dense', 'vsa'] as AttentionMode[]).map((a) => attentionOptionState(odMode, a).reason)} />
          <Text style={styles.label}>f16 kernels</Text>
          <View style={styles.row}>
            {(['off', 'on', 'attn-only'] as F16Mode[]).map((f) => (
              <Chip key={f} label={f} active={f === 'off'}
                disabled={!f16OptionState(f).supported}
                onPress={() => updateOd({ f16Mode: f })} />
            ))}
          </View>
          <DisabledReasons reasons={(['off', 'on', 'attn-only'] as F16Mode[]).map((f) => f16OptionState(f).reason)} />
          <Text style={styles.label}>Half-KV (16-bit K/V cache)</Text>
          <View style={styles.row}>
            <Chip label="On" active={odLongLike}
              disabled={!halfKvOptionState(odMode, true).supported}
              onPress={() => updateOd({ halfKv: true })} />
            <Chip label="Off" active={odMode === 'clip'}
              disabled={!halfKvOptionState(odMode, false).supported}
              onPress={() => updateOd({ halfKv: false })} />
          </View>
          <DisabledReasons reasons={[halfKvOptionState(odMode, true).reason, halfKvOptionState(odMode, false).reason]} />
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
      {!onDevice && model.id !== 'longlive' && (<>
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
      {!onDevice && model.id !== 'longlive' && (
        <View style={styles.row}>
          <NumField label="Width" value={width} onChange={setWidth} />
          <NumField label="Height" value={height} onChange={setHeight} />
          <NumField label="Frames" value={frames} onChange={setFrames} />
          <NumField label="Steps" value={steps} onChange={setSteps} />
          <NumField label="Seed" value={seed} onChange={setSeed} />
        </View>
      )}
      <Pressable style={[styles.generate, busy && styles.generateBusy]}
        onPress={busy ? cancelCurrent : generate}>
        <Text style={styles.generateText}>{busy
          ? (onDevice && odLongLike ? 'Stop (keep partial)' : 'Cancel')
          : onDevice
            ? (odMode === 'longlive' ? 'Generate LongLive video on device'
              : odMode === 'long' ? 'Generate long video on device' : 'Generate clip on device')
            : `Generate with ${model.name}`}</Text>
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
  chipDisabled: { opacity: 0.45 },
  chipTextDisabled: { color: '#6b7280', textDecorationLine: 'line-through' },
  disabledReason: { color: '#8a8f98', marginTop: 6, fontSize: 12, lineHeight: 16 },
  diagnostics: { color: '#7dd3fc', marginTop: 8, fontSize: 12, lineHeight: 17 },
  generateDisabled: { backgroundColor: '#374151', opacity: 0.7 },
});
