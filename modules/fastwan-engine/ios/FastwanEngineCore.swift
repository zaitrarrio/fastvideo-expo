import Foundation

enum FastwanError: Error, LocalizedError {
  case message(String)
  case cancelled

  var errorDescription: String? {
    switch self {
    case .message(let text):
      return text
    case .cancelled:
      return "FastWan generation was cancelled"
    }
  }
}

struct FastwanWeightsState {
  var status: String
  var variant: String
  var ditBytes: Int64
  var taeBytes: Int64
  var upscalerBytes: Int64
  var expectedDitBytes: Int64
  var expectedTaeBytes: Int64
  var expectedUpscalerBytes: Int64
  var includeUpscaler: Bool
}

struct FastwanGenerateResult {
  var videoUri: String
  var framesWritten: Int
  /// Long/LongLive mode: Stop ended the run early; videoUri is partial.
  var stopped: Bool
  /// Native diagnostics line (adapter limits, kv_caps, memory estimate).
  var diagnostics: String = ""
}

struct FastwanGalleryPrompt {
  var id: String
  var prompt: String
}

struct FastwanGenerateOptions {
  var galleryId: String?
  var embedsBase64: String?
  var seqLen: Int?
  var seed: Int64
  var width: Int
  var height: Int
  var frames: Int
  var steps: Int
  /// DiT variant key: clip f4/i8/f16, long sf4/si8/sf16, LongLive ll4.
  var variant: String
  /// "clip", "long" or "longlive" (must match the variant).
  var mode: String
  /// Real-ESRGAN upscale: 0 (off), 2, or 4.
  var upscale: Int
  /// Clip only: "auto", "dense", or "vsa".
  var attention: String
  /// f16 math kernels: "off", "on", or "attn-only".
  var f16Mode: String
  /// Long/LongLive only: 16-bit K/V cache.
  var halfKv: Bool
}

/// Weights/gallery storage, downloads, and generation orchestration.
/// All long work runs on a private serial queue so the Expo module queue
/// stays free for cancelGenerate() while a download or generation blocks.
final class FastwanEngineCore {
  // Verified live 2026-12-14 from https://weights.fastwan.dev/v1/manifest.json.
  // prepareWeights() re-reads the live manifest and verifies against the
  // sizes found there; these constants are the pre-fetch fallback.
  static let baseURL = URL(string: "https://weights.fastwan.dev/v1/")!
  static let defaultTaeFile = "taew2_1.safetensors"
  static let defaultExpectedTaeBytes: Int64 = 22_642_902
  static let defaultUpscalerFile = "realesr-animevideov3.safetensors"
  static let defaultExpectedUpscalerBytes: Int64 = 2_490_032
  static let embedDim = 4096

  /// DiT variants from the live manifest (verified 2026-12-14): clip
  /// f4/i8/f16, long causal sf4/si8/sf16. f4 and sf4 carry the
  /// manifest's `mobile: true` flag. prepareWeights() re-reads the live
  /// manifest and verifies against the sizes found there; these are the
  /// pre-fetch fallback. Variant files coexist in weights/.
  ///
  /// ll4 (LongLive 1.0, merged LoRA, f4, causal/mobile) is deliberately
  /// NOT in this table: its file name and byte size are read from the
  /// live manifest at runtime, never hardcoded. Until the manifest has
  /// been fetched (prepareWeights), ll4 weights state reports missing
  /// with expectedDiTBytes 0.
  static let variantFiles: [String: (file: String, bytes: Int64, causal: Bool, mobile: Bool)] = [
    "f4": ("fastwan-1.3b-f4.safetensors", 877_080_928, false, true),
    "i8": ("fastwan-1.3b-i8.safetensors", 1_562_717_184, false, false),
    "f16": ("fastwan-1.3b-f16.safetensors", 2_979_733_280, false, false),
    "sf4": ("self-forcing-1.3b-f4.safetensors", 837_162_584, true, true),
    "si8": ("self-forcing-1.3b-i8.safetensors", 1_489_624_408, true, false),
    "sf16": ("self-forcing-1.3b-f16.safetensors", 2_838_076_944, true, false),
  ]

  /// Variants whose file/bytes exist only in the live manifest.
  static let manifestOnlyVariants: Set<String> = ["ll4"]
  /// Every variant key this build knows about.
  static var knownVariants: Set<String> {
    Set(variantFiles.keys).union(manifestOnlyVariants)
  }
  /// Variants in the verified iPhone matrix (downloadable on device).
  static let matrixVariants: Set<String> = ["f4", "sf4", "ll4"]

  typealias EventSink = (_ eventName: String, _ payload: [String: Any?]) -> Void
  private let eventSink: EventSink

  private let workQueue = DispatchQueue(label: "ai.advancedai.fastwan-engine.work", qos: .userInitiated)
  private let stateLock = NSLock()
  private var prepareInFlight = false
  private var generateInFlight = false
  /// Points at the cancel flag of the in-flight generation, if any.
  /// Owned by the generation; cancelGenerate() only writes through it
  /// while holding stateLock, and generation clears it under the same lock
  /// before deallocating.
  private var cancelFlag: UnsafeMutablePointer<Int32>?

  init(eventSink: @escaping EventSink) {
    self.eventSink = eventSink
  }

  // MARK: - Storage layout

  private var rootDirectory: URL {
    let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
    return support.appendingPathComponent("fastwan", isDirectory: true)
  }

  var weightsDirectory: URL { rootDirectory.appendingPathComponent("weights", isDirectory: true) }
  var galleryDirectory: URL { rootDirectory.appendingPathComponent("gallery", isDirectory: true) }
  var videosDirectory: URL { rootDirectory.appendingPathComponent("videos", isDirectory: true) }
  private var cachedManifestURL: URL { rootDirectory.appendingPathComponent("manifest.json") }
  private var cachedGalleryURL: URL { rootDirectory.appendingPathComponent("gallery.json") }

  func ensureDirectories() throws {
    for directory in [rootDirectory, weightsDirectory, galleryDirectory, videosDirectory] {
      try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }
    // ~900 MB of re-downloadable weights must not bloat iCloud backups.
    var root = rootDirectory
    var values = URLResourceValues()
    values.isExcludedFromBackup = true
    try? root.setResourceValues(values)
  }

  private func fileSize(at url: URL) -> Int64 {
    let attributes = try? FileManager.default.attributesOfItem(atPath: url.path)
    return (attributes?[.size] as? NSNumber)?.int64Value ?? 0
  }

  // MARK: - Manifest / gallery models

  /// One downloadable file. Extra manifest keys (label/causal/mobile/
  /// name on variants, scale on the upscaler) are optional so Codable
  /// tolerates the live manifest shape.
  struct FileSpec: Codable {
    var file: String
    var bytes: Int64
    var label: String?
    var name: String?
    var causal: Bool?
    var mobile: Bool?
    var scale: Int?
  }

  struct Manifest: Codable {
    var variants: [String: FileSpec]
    var tae: FileSpec
    var upscaler: FileSpec?
    var gallery: String
  }

  struct GalleryEntry: Codable {
    var prompt: String
    var tokens: Int
    var file: String
  }

  struct Gallery: Codable {
    var prompts: [GalleryEntry]
  }

  private func loadCachedManifest() -> Manifest? {
    guard let data = try? Data(contentsOf: cachedManifestURL) else { return nil }
    return try? JSONDecoder().decode(Manifest.self, from: data)
  }

  func ditSpec(variant: String) -> FileSpec? {
    if let spec = loadCachedManifest()?.variants[variant] {
      return spec
    }
    guard let fallback = Self.variantFiles[variant] else { return nil }
    return FileSpec(
      file: fallback.file, bytes: fallback.bytes, label: nil, name: nil,
      causal: fallback.causal, mobile: fallback.mobile, scale: nil)
  }

  private func taeSpec() -> FileSpec {
    loadCachedManifest()?.tae
      ?? FileSpec(
        file: Self.defaultTaeFile, bytes: Self.defaultExpectedTaeBytes,
        label: nil, name: nil, causal: nil, mobile: nil, scale: nil)
  }

  func upscalerSpec() -> FileSpec {
    loadCachedManifest()?.upscaler
      ?? FileSpec(
        file: Self.defaultUpscalerFile, bytes: Self.defaultExpectedUpscalerBytes,
        label: nil, name: nil, causal: nil, mobile: nil, scale: 4)
  }

  func ditURL(variant: String) -> URL? {
    ditSpec(variant: variant).map { weightsDirectory.appendingPathComponent($0.file) }
  }
  var taeURL: URL { weightsDirectory.appendingPathComponent(taeSpec().file) }
  var upscalerURL: URL { weightsDirectory.appendingPathComponent(upscalerSpec().file) }

  private func fetchManifest() throws -> Manifest {
    let url = Self.baseURL.appendingPathComponent("manifest.json")
    let data = try FastwanDownloader.fetchData(from: url)
    let manifest: Manifest
    do {
      manifest = try JSONDecoder().decode(Manifest.self, from: data)
    } catch {
      throw FastwanError.message("FastWan manifest is malformed: \(error.localizedDescription)")
    }
    guard manifest.variants["f4"] != nil else {
      throw FastwanError.message("FastWan manifest has no variants.f4 (mobile) entry")
    }
    try ensureDirectories()
    try data.write(to: cachedManifestURL, options: .atomic)
    return manifest
  }

  private func fetchGallery(manifest: Manifest) throws -> Gallery {
    let url = Self.baseURL.appendingPathComponent(manifest.gallery)
    let data = try FastwanDownloader.fetchData(from: url)
    let gallery: Gallery
    do {
      gallery = try JSONDecoder().decode(Gallery.self, from: data)
    } catch {
      throw FastwanError.message("FastWan gallery is malformed: \(error.localizedDescription)")
    }
    try ensureDirectories()
    try data.write(to: cachedGalleryURL, options: .atomic)
    return gallery
  }

  private func loadGallery() throws -> Gallery {
    if let data = try? Data(contentsOf: cachedGalleryURL),
       let gallery = try? JSONDecoder().decode(Gallery.self, from: data) {
      return gallery
    }
    let manifest = try fetchManifest()
    return try fetchGallery(manifest: manifest)
  }

  // MARK: - Weights state

  /// On-disk state for one variant (+ TAE, + upscaler when included).
  /// Unknown variants report `missing` with zero expected DiT bytes;
  /// prepareWeights/generate reject them with a clear error.
  func weightsState(variant: String = "f4", includeUpscaler: Bool = false) -> FastwanWeightsState {
    let dit = ditSpec(variant: variant)
    let tae = taeSpec()
    let upscaler = upscalerSpec()
    let ditBytes = dit.map { fileSize(at: weightsDirectory.appendingPathComponent($0.file)) } ?? 0
    let taeBytes = fileSize(at: weightsDirectory.appendingPathComponent(tae.file))
    let upscalerBytes = fileSize(at: weightsDirectory.appendingPathComponent(upscaler.file))
    let expectedDitBytes = dit?.bytes ?? 0
    let ready = dit != nil && ditBytes == expectedDitBytes && taeBytes == tae.bytes
      && (!includeUpscaler || upscalerBytes == upscaler.bytes)
    let status: String
    if ready {
      status = "ready"
    } else if ditBytes > 0 || taeBytes > 0 || (includeUpscaler && upscalerBytes > 0) {
      status = "partial"
    } else {
      status = "missing"
    }
    return FastwanWeightsState(
      status: status,
      variant: variant,
      ditBytes: ditBytes,
      taeBytes: taeBytes,
      upscalerBytes: upscalerBytes,
      expectedDitBytes: expectedDitBytes,
      expectedTaeBytes: tae.bytes,
      expectedUpscalerBytes: upscaler.bytes,
      includeUpscaler: includeUpscaler)
  }

  // MARK: - Progress events (throttled)

  private var lastWeightsEventAt = Date.distantPast
  private var lastWeightsFraction = -1.0
  private var lastGenerateEventAt = Date.distantPast
  private var lastGenerateFraction = -1.0

  func emitWeightsProgress(phase: String, downloaded: Int64, total: Int64, force: Bool = false) {
    let fraction = total > 0 ? min(max(Double(downloaded) / Double(total), 0), 1) : 0
    let now = Date()
    stateLock.lock()
    let shouldEmit = force
      || fraction - lastWeightsFraction >= 0.005
      || now.timeIntervalSince(lastWeightsEventAt) >= 0.25
    if shouldEmit {
      lastWeightsFraction = fraction
      lastWeightsEventAt = now
    }
    stateLock.unlock()
    guard shouldEmit else { return }
    eventSink("onWeightsProgress", [
      "phase": phase,
      "fraction": fraction,
      "downloadedBytes": downloaded,
      "totalBytes": total,
    ])
  }

  func emitGenerateProgress(phase: String, fraction: Double, force: Bool = false) {
    let clamped = min(max(fraction, 0), 1)
    let now = Date()
    stateLock.lock()
    let shouldEmit = force
      || abs(clamped - lastGenerateFraction) >= 0.01
      || now.timeIntervalSince(lastGenerateEventAt) >= 0.25
    if shouldEmit {
      lastGenerateFraction = clamped
      lastGenerateEventAt = now
    }
    stateLock.unlock()
    guard shouldEmit else { return }
    eventSink("onGenerateProgress", [
      "phase": phase,
      "fraction": clamped,
    ])
  }

  /// Diagnostics are always emitted (never throttled away): they are the
  /// phone-test evidence for adapter limits / kv_caps / memory estimate.
  func emitDiagnostics(_ diagnostics: String) {
    eventSink("onGenerateProgress", [
      "phase": "diagnostics",
      "fraction": 0.0,
      "diagnostics": diagnostics,
    ])
  }

  // MARK: - prepareWeights

  func prepareWeights(
    variant: String = "f4",
    includeUpscaler: Bool = false,
    completion: @escaping (Result<Void, Error>) -> Void
  ) {
    stateLock.lock()
    if prepareInFlight {
      stateLock.unlock()
      completion(.failure(FastwanError.message("prepareWeights is already in progress")))
      return
    }
    prepareInFlight = true
    lastWeightsFraction = -1
    stateLock.unlock()

    workQueue.async { [weak self] in
      guard let self else {
        completion(.failure(FastwanError.message("FastWan engine was deallocated")))
        return
      }
      let result: Result<Void, Error>
      do {
        try self.prepareWeightsSync(variant: variant, includeUpscaler: includeUpscaler)
        result = .success(())
      } catch {
        result = .failure(error)
      }
      self.stateLock.lock()
      self.prepareInFlight = false
      self.stateLock.unlock()
      completion(result)
    }
  }

  private func prepareWeightsSync(variant: String, includeUpscaler: Bool) throws {
    guard Self.knownVariants.contains(variant) else {
      throw FastwanError.message(
        "Unknown FastWan variant '\(variant)' (expected f4/i8/f16/sf4/si8/sf16/ll4)")
    }
    guard Self.matrixVariants.contains(variant) else {
      throw FastwanError.message(
        "variant \(variant) is not in the verified iPhone matrix (only f4/sf4/ll4); "
          + "refusing to download it")
    }
    try ensureDirectories()
    emitWeightsProgress(phase: "manifest", downloaded: 0, total: 1, force: true)
    let manifest = try fetchManifest()
    guard let dit = manifest.variants[variant] else {
      throw FastwanError.message(
        variant == "ll4"
          ? "FastWan manifest has no variants.ll4 entry yet — LongLive 1.0 "
            + "weights are not published at weights.fastwan.dev/v1/ (the ll4 "
            + "file name and size are read from the manifest when they land)"
          : "FastWan manifest has no variants.\(variant) entry")
    }
    // The manifest entry must describe the checkpoint this mode runs:
    // f4 is the non-causal clip DiT; sf4/ll4 are causal + mobile. A
    // mismatch means the published file is not what the UI labelled.
    let expectedCausal = variant != "f4"
    guard (dit.causal ?? false) == expectedCausal, dit.mobile == true else {
      throw FastwanError.message(
        "FastWan manifest variants.\(variant) is causal=\(dit.causal ?? false) "
          + "mobile=\(dit.mobile ?? false), expected causal=\(expectedCausal) "
          + "mobile=true; refusing to download it as \(variant)")
    }
    if includeUpscaler && manifest.upscaler == nil {
      throw FastwanError.message("FastWan manifest has no upscaler entry")
    }
    let gallery = try fetchGallery(manifest: manifest)

    // Gallery embed files are tokens x 4096 f16 plus a small safetensors
    // header; the estimate is only for the progress denominator.
    let galleryEstimate = gallery.prompts.reduce(Int64(0)) {
      $0 + Int64($1.tokens) * Int64(Self.embedDim) * 2 + 512
    }
    let upscalerBytes = includeUpscaler ? (manifest.upscaler?.bytes ?? 0) : 0
    let totalBytes = dit.bytes + manifest.tae.bytes + upscalerBytes + galleryEstimate
    var completedBytes: Int64 = 0

    try downloadVerified(
      spec: dit, phase: "dit", totalBytes: totalBytes, completedBytes: &completedBytes)
    try downloadVerified(
      spec: manifest.tae, phase: "tae", totalBytes: totalBytes, completedBytes: &completedBytes)
    if includeUpscaler, let upscaler = manifest.upscaler {
      try downloadVerified(
        spec: upscaler, phase: "upscaler", totalBytes: totalBytes,
        completedBytes: &completedBytes)
    }

    for entry in gallery.prompts {
      let estimate = Int64(entry.tokens) * Int64(Self.embedDim) * 2 + 512
      let destination = galleryDirectory.appendingPathComponent(entry.file)
      if (try? parseSafetensorsEmbeds(at: destination)) != nil {
        completedBytes += estimate
        emitWeightsProgress(phase: "gallery", downloaded: completedBytes, total: totalBytes)
        continue
      }
      // Missing or corrupt embed: remove and re-download.
      try? FileManager.default.removeItem(at: destination)
      let base = completedBytes
      let url = Self.baseURL.appendingPathComponent("gallery").appendingPathComponent(entry.file)
      try FastwanDownloader.download(from: url, to: destination) { [weak self] written, _ in
        self?.emitWeightsProgress(
          phase: "gallery", downloaded: base + written, total: totalBytes)
      }
      do {
        let parsed = try parseSafetensorsEmbeds(at: destination)
        guard parsed.seqLen == entry.tokens else {
          throw FastwanError.message(
            "Gallery embed \(entry.file) has seqLen \(parsed.seqLen), expected \(entry.tokens)")
        }
      } catch {
        try? FileManager.default.removeItem(at: destination)
        throw error
      }
      completedBytes += estimate
      emitWeightsProgress(phase: "gallery", downloaded: completedBytes, total: totalBytes)
    }

    emitWeightsProgress(phase: "verify", downloaded: totalBytes, total: totalBytes, force: true)
    let state = weightsState(variant: variant, includeUpscaler: includeUpscaler)
    guard state.status == "ready" else {
      throw FastwanError.message(
        "Weights verification failed for variant \(variant): "
          + "DiT \(state.ditBytes)/\(state.expectedDitBytes) bytes, "
          + "TAE \(state.taeBytes)/\(state.expectedTaeBytes) bytes"
          + (includeUpscaler
            ? ", upscaler \(state.upscalerBytes)/\(state.expectedUpscalerBytes) bytes" : ""))
    }
    emitWeightsProgress(phase: "ready", downloaded: totalBytes, total: totalBytes, force: true)
  }

  private func downloadVerified(
    spec: FileSpec,
    phase: String,
    totalBytes: Int64,
    completedBytes: inout Int64
  ) throws {
    let destination = weightsDirectory.appendingPathComponent(spec.file)
    if fileSize(at: destination) == spec.bytes {
      completedBytes += spec.bytes
      emitWeightsProgress(phase: phase, downloaded: completedBytes, total: totalBytes, force: true)
      return
    }
    // Wrong-size file (interrupted or stale): delete, never resume onto it.
    try? FileManager.default.removeItem(at: destination)
    let base = completedBytes
    let url = Self.baseURL.appendingPathComponent(spec.file)
    try FastwanDownloader.download(from: url, to: destination) { [weak self] written, _ in
      self?.emitWeightsProgress(phase: phase, downloaded: base + written, total: totalBytes)
    }
    let actual = fileSize(at: destination)
    guard actual == spec.bytes else {
      try? FileManager.default.removeItem(at: destination)
      throw FastwanError.message(
        "Downloaded \(spec.file) is \(actual) bytes, expected \(spec.bytes); deleted the partial file")
    }
    completedBytes += spec.bytes
    emitWeightsProgress(phase: phase, downloaded: completedBytes, total: totalBytes, force: true)
  }

  // MARK: - Gallery listing

  func listGallery(completion: @escaping (Result<[FastwanGalleryPrompt], Error>) -> Void) {
    workQueue.async { [weak self] in
      guard let self else {
        completion(.failure(FastwanError.message("FastWan engine was deallocated")))
        return
      }
      do {
        let gallery = try self.loadGallery()
        completion(.success(gallery.prompts.map {
          FastwanGalleryPrompt(id: $0.file, prompt: $0.prompt)
        }))
      } catch {
        completion(.failure(error))
      }
    }
  }

  // MARK: - Safetensors embeds

  /// Parse a gallery embed file: 8-byte little-endian header length, JSON
  /// header, then the F16 `prompt_embeds` tensor of shape [seqLen, 4096].
  func parseSafetensorsEmbeds(at url: URL) throws -> (payload: Data, seqLen: Int) {
    let data: Data
    do {
      data = try Data(contentsOf: url, options: .mappedIfSafe)
    } catch {
      throw FastwanError.message("Cannot read embed file \(url.lastPathComponent): \(error.localizedDescription)")
    }
    guard data.count >= 8 else {
      throw FastwanError.message("Embed file \(url.lastPathComponent) is too small (\(data.count) bytes)")
    }
    // 8-byte little-endian header length, decoded byte by byte.
    var headerLength = 0
    for index in 0..<8 {
      headerLength |= Int(data[index]) << (index * 8)
    }
    guard headerLength > 0, 8 + headerLength <= data.count else {
      throw FastwanError.message("Embed file \(url.lastPathComponent) has a corrupt safetensors header")
    }
    let headerData = data.subdata(in: 8..<(8 + headerLength))
    guard let header = try? JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
      throw FastwanError.message("Embed file \(url.lastPathComponent) header is not valid JSON")
    }
    let tensor = (header["prompt_embeds"] as? [String: Any])
      ?? (header.first(where: { $0.key != "__metadata__" })?.value as? [String: Any])
    guard let tensor,
          let dtype = tensor["dtype"] as? String,
          let shape = tensor["shape"] as? [NSNumber],
          let offsets = tensor["data_offsets"] as? [NSNumber],
          shape.count == 2, offsets.count == 2 else {
      throw FastwanError.message("Embed file \(url.lastPathComponent) has no [seqLen, \(Self.embedDim)] tensor")
    }
    guard dtype == "F16" else {
      throw FastwanError.message("Embed file \(url.lastPathComponent) dtype is \(dtype), expected F16")
    }
    let seqLen = shape[0].intValue
    let dim = shape[1].intValue
    guard dim == Self.embedDim, seqLen > 0 else {
      throw FastwanError.message(
        "Embed file \(url.lastPathComponent) shape is [\(seqLen), \(dim)], expected [seqLen, \(Self.embedDim)]")
    }
    let start = 8 + headerLength + offsets[0].intValue
    let end = 8 + headerLength + offsets[1].intValue
    guard start >= 8 + headerLength, end <= data.count, end - start == seqLen * dim * 2 else {
      throw FastwanError.message("Embed file \(url.lastPathComponent) payload size does not match its shape")
    }
    return (data.subdata(in: start..<end), seqLen)
  }

  // MARK: - Cancellation

  func cancelGenerate() {
    stateLock.lock()
    cancelFlag?.pointee = 1
    stateLock.unlock()
  }

  /// Internal hooks for the generation implementation (FastwanGenerate.swift).
  func beginGenerate() -> UnsafeMutablePointer<Int32>? {
    stateLock.lock()
    defer { stateLock.unlock() }
    if generateInFlight {
      return nil
    }
    generateInFlight = true
    lastGenerateFraction = -1
    let flag = UnsafeMutablePointer<Int32>.allocate(capacity: 1)
    flag.initialize(to: 0)
    cancelFlag = flag
    return flag
  }

  func endGenerate(flag: UnsafeMutablePointer<Int32>) {
    stateLock.lock()
    if cancelFlag == flag {
      cancelFlag = nil
    }
    generateInFlight = false
    stateLock.unlock()
    flag.deinitialize(count: 1)
    flag.deallocate()
  }

  func enqueueGenerate(_ work: @escaping () -> Void) {
    workQueue.async(execute: work)
  }

  /// Resolve gallery embeds, downloading the single embed file on demand
  /// when prepareWeights() has not cached it yet.
  func resolveGalleryEmbeds(galleryId: String) throws -> (payload: Data, seqLen: Int) {
    let gallery = try loadGallery()
    guard let entry = gallery.prompts.first(where: { $0.file == galleryId }) else {
      throw FastwanError.message(
        "Unknown gallery id '\(galleryId)'. Call listGallery() for valid ids.")
    }
    try ensureDirectories()
    let destination = galleryDirectory.appendingPathComponent(entry.file)
    if let parsed = try? parseSafetensorsEmbeds(at: destination), parsed.seqLen == entry.tokens {
      return parsed
    }
    try? FileManager.default.removeItem(at: destination)
    emitGenerateProgress(phase: "downloading-embeds", fraction: 0, force: true)
    let url = Self.baseURL.appendingPathComponent("gallery").appendingPathComponent(entry.file)
    try FastwanDownloader.download(from: url, to: destination) { _, _ in }
    let parsed = try parseSafetensorsEmbeds(at: destination)
    guard parsed.seqLen == entry.tokens else {
      try? FileManager.default.removeItem(at: destination)
      throw FastwanError.message(
        "Gallery embed \(entry.file) has seqLen \(parsed.seqLen), expected \(entry.tokens)")
    }
    return parsed
  }
}
