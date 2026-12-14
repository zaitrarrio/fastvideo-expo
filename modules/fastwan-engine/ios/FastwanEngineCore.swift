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
  var ditBytes: Int64
  var taeBytes: Int64
  var expectedDitBytes: Int64
  var expectedTaeBytes: Int64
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
}

/// Weights/gallery storage, downloads, and generation orchestration.
/// All long work runs on a private serial queue so the Expo module queue
/// stays free for cancelGenerate() while a download or generation blocks.
final class FastwanEngineCore {
  // Verified live 2026-12-14 from https://weights.fastwan.dev/v1/manifest.json.
  // prepareWeights() re-reads the live manifest and verifies against the
  // sizes found there; these constants are the pre-fetch fallback.
  static let baseURL = URL(string: "https://weights.fastwan.dev/v1/")!
  static let defaultDitFile = "fastwan-1.3b-f4.safetensors"
  static let defaultTaeFile = "taew2_1.safetensors"
  static let defaultExpectedDitBytes: Int64 = 877_080_928
  static let defaultExpectedTaeBytes: Int64 = 22_642_902
  static let embedDim = 4096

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

  struct FileSpec: Codable {
    var file: String
    var bytes: Int64
  }

  struct Manifest: Codable {
    var variants: [String: FileSpec]
    var tae: FileSpec
    var gallery: String

    var dit: FileSpec? { variants["f4"] }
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

  private func ditSpec() -> FileSpec {
    loadCachedManifest()?.dit
      ?? FileSpec(file: Self.defaultDitFile, bytes: Self.defaultExpectedDitBytes)
  }

  private func taeSpec() -> FileSpec {
    loadCachedManifest()?.tae
      ?? FileSpec(file: Self.defaultTaeFile, bytes: Self.defaultExpectedTaeBytes)
  }

  var ditURL: URL { weightsDirectory.appendingPathComponent(ditSpec().file) }
  var taeURL: URL { weightsDirectory.appendingPathComponent(taeSpec().file) }

  private func fetchManifest() throws -> Manifest {
    let url = Self.baseURL.appendingPathComponent("manifest.json")
    let data = try FastwanDownloader.fetchData(from: url)
    let manifest: Manifest
    do {
      manifest = try JSONDecoder().decode(Manifest.self, from: data)
    } catch {
      throw FastwanError.message("FastWan manifest is malformed: \(error.localizedDescription)")
    }
    guard manifest.dit != nil else {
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

  func weightsState() -> FastwanWeightsState {
    let dit = ditSpec()
    let tae = taeSpec()
    let ditBytes = fileSize(at: weightsDirectory.appendingPathComponent(dit.file))
    let taeBytes = fileSize(at: weightsDirectory.appendingPathComponent(tae.file))
    let status: String
    if ditBytes == dit.bytes && taeBytes == tae.bytes {
      status = "ready"
    } else if ditBytes > 0 || taeBytes > 0 {
      status = "partial"
    } else {
      status = "missing"
    }
    return FastwanWeightsState(
      status: status,
      ditBytes: ditBytes,
      taeBytes: taeBytes,
      expectedDitBytes: dit.bytes,
      expectedTaeBytes: tae.bytes)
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

  // MARK: - prepareWeights

  func prepareWeights(completion: @escaping (Result<Void, Error>) -> Void) {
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
        try self.prepareWeightsSync()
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

  private func prepareWeightsSync() throws {
    try ensureDirectories()
    emitWeightsProgress(phase: "manifest", downloaded: 0, total: 1, force: true)
    let manifest = try fetchManifest()
    guard let dit = manifest.dit else {
      throw FastwanError.message("FastWan manifest has no variants.f4 (mobile) entry")
    }
    let gallery = try fetchGallery(manifest: manifest)

    // Gallery embed files are tokens x 4096 f16 plus a small safetensors
    // header; the estimate is only for the progress denominator.
    let galleryEstimate = gallery.prompts.reduce(Int64(0)) {
      $0 + Int64($1.tokens) * Int64(Self.embedDim) * 2 + 512
    }
    let totalBytes = dit.bytes + manifest.tae.bytes + galleryEstimate
    var completedBytes: Int64 = 0

    try downloadVerified(
      spec: dit, phase: "dit", totalBytes: totalBytes, completedBytes: &completedBytes)
    try downloadVerified(
      spec: manifest.tae, phase: "tae", totalBytes: totalBytes, completedBytes: &completedBytes)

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
    let state = weightsState()
    guard state.status == "ready" else {
      throw FastwanError.message(
        "Weights verification failed: DiT \(state.ditBytes)/\(state.expectedDitBytes) bytes, "
          + "TAE \(state.taeBytes)/\(state.expectedTaeBytes) bytes")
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
