import Foundation

/// Box passed through the Rust callbacks' `ctx` pointer. Retained by the
/// generation closure for the whole fw_engine_generate call; the callbacks
/// only borrow it via Unmanaged.passUnretained.
private final class GenerateContext {
  let core: FastwanEngineCore
  let encoder: FastwanVideoEncoder
  let cancelFlag: UnsafeMutablePointer<Int32>
  var encoderFailed = false

  init(core: FastwanEngineCore, encoder: FastwanVideoEncoder, cancelFlag: UnsafeMutablePointer<Int32>) {
    self.core = core
    self.encoder = encoder
    self.cancelFlag = cancelFlag
  }

  var isCancelled: Bool { cancelFlag.pointee != 0 }
}

// C callbacks matching the ABI in FastwanEngine.h / rust/include/fastwan_engine.h.
// They must not capture anything; all state arrives via `ctx`.
private func fastwanProgressCallback(
  ctx: UnsafeMutableRawPointer?,
  progress: Float,
  phase: UnsafePointer<CChar>?
) {
  guard let ctx else { return }
  let context = Unmanaged<GenerateContext>.fromOpaque(ctx).takeUnretainedValue()
  let phaseName = phase.map { String(cString: $0) } ?? "generating"
  context.core.emitGenerateProgress(phase: phaseName, fraction: Double(progress))
}

private func fastwanFrameCallback(
  ctx: UnsafeMutableRawPointer?,
  rgb: UnsafePointer<UInt8>?,
  width: UInt32,
  height: UInt32,
  frameIndex: UInt32
) {
  guard let ctx, let rgb else { return }
  let context = Unmanaged<GenerateContext>.fromOpaque(ctx).takeUnretainedValue()
  guard Int(width) == context.encoder.width, Int(height) == context.encoder.height else {
    // frame_cb returns void; abort generation via the cancel flag. The
    // encoderFailed flag lets generateSync report the real cause instead
    // of "cancelled".
    context.encoderFailed = true
    context.cancelFlag.pointee = 1
    return
  }
  let appended = context.encoder.append(
    rgb: rgb, frameIndex: Int(frameIndex), isCancelled: { context.isCancelled })
  if !appended && !context.isCancelled {
    context.encoderFailed = true
    context.cancelFlag.pointee = 1
  }
}

extension FastwanEngineCore {
  func generateOnDevice(
    options: FastwanGenerateOptions,
    completion: @escaping (Result<String, Error>) -> Void
  ) {
    guard let cancelFlag = beginGenerate() else {
      completion(.failure(FastwanError.message("A FastWan generation is already in progress")))
      return
    }
    enqueueGenerate { [weak self] in
      guard let self else {
        completion(.failure(FastwanError.message("FastWan engine was deallocated")))
        return
      }
      let result: Result<String, Error>
      do {
        let videoURI = try self.generateSync(options: options, cancelFlag: cancelFlag)
        result = .success(videoURI)
      } catch {
        result = .failure(error)
      }
      self.endGenerate(flag: cancelFlag)
      completion(result)
    }
  }

  private func generateSync(
    options: FastwanGenerateOptions,
    cancelFlag: UnsafeMutablePointer<Int32>
  ) throws -> String {
    // Validate (the TS bridge validates too; never trust the caller).
    let hasGallery = !(options.galleryId ?? "").isEmpty
    let hasEmbeds = !(options.embedsBase64 ?? "").isEmpty
    guard hasGallery != hasEmbeds else {
      throw FastwanError.message("generateOnDevice requires exactly one of galleryId or embedsBase64")
    }
    guard options.width > 0, options.height > 0, options.frames > 0, options.steps > 0 else {
      throw FastwanError.message("width, height, frames and steps must be positive")
    }
    // Engine geometry rules (rust/include/fastwan_engine.h): multiples of
    // 16, frames = 4n+1, steps fixed at 3 (the DMD schedule).
    guard options.width % 16 == 0, options.height % 16 == 0 else {
      throw FastwanError.message(
        "width and height must be multiples of 16, got \(options.width)x\(options.height)")
    }
    guard options.frames % 4 == 1 else {
      throw FastwanError.message("frames must be 4n+1 (e.g. 33, 49), got \(options.frames)")
    }
    guard options.steps == 3 else {
      throw FastwanError.message(
        "steps must be 3 (FastWan's fixed DMD schedule), got \(options.steps)")
    }
    guard options.seed >= 0 else {
      throw FastwanError.message("seed must be non-negative")
    }

    let state = weightsState()
    guard state.status == "ready" else {
      throw FastwanError.message(
        "FastWan weights are not downloaded (status: \(state.status), "
          + "DiT \(state.ditBytes)/\(state.expectedDitBytes) bytes, "
          + "TAE \(state.taeBytes)/\(state.expectedTaeBytes) bytes). "
          + "Call prepareWeights() first.")
    }
    try ensureDirectories()

    // Resolve f16 embeds + sequence length.
    let embeds: Data
    let seqLen: Int
    if hasGallery {
      let resolved = try resolveGalleryEmbeds(galleryId: options.galleryId!)
      embeds = resolved.payload
      seqLen = resolved.seqLen
    } else {
      guard let decoded = Data(base64Encoded: options.embedsBase64!) else {
        throw FastwanError.message("embedsBase64 is not valid base64")
      }
      let bytesPerToken = Self.embedDim * 2
      if let requested = options.seqLen {
        guard requested > 0, decoded.count == requested * bytesPerToken else {
          throw FastwanError.message(
            "embeds are \(decoded.count) bytes but seqLen \(requested) requires "
              + "\(requested * bytesPerToken) bytes (\(requested) x \(Self.embedDim) f16)")
        }
        seqLen = requested
      } else {
        guard decoded.count > 0, decoded.count % bytesPerToken == 0 else {
          throw FastwanError.message(
            "embeds are \(decoded.count) bytes, not a whole number of \(Self.embedDim)-wide f16 rows")
        }
        seqLen = decoded.count / bytesPerToken
      }
      embeds = decoded
    }

    guard seqLen >= 1, seqLen <= 512 else {
      throw FastwanError.message("seqLen must be between 1 and 512, got \(seqLen)")
    }

    let timestamp = Int(Date().timeIntervalSince1970)
    let outputURL = videosDirectory
      .appendingPathComponent("fastwan-\(timestamp)-\(options.seed).mp4")
    try? FileManager.default.removeItem(at: outputURL)

    emitGenerateProgress(phase: "loading", fraction: 0, force: true)

    let encoder = try FastwanVideoEncoder(
      outputURL: outputURL, width: options.width, height: options.height)
    let context = GenerateContext(core: self, encoder: encoder, cancelFlag: cancelFlag)

    // Create the Rust engine for this generation (loads/mmaps the weights).
    // Per-generation create/destroy keeps cancellation and failure states
    // isolated; caching the handle is a possible later optimization.
    let ditPath = ditURL.path
    let taePath = taeURL.path
    var errBuf = [CChar](repeating: 0, count: 1024)
    let engine: UnsafeMutableRawPointer? = errBuf.withUnsafeMutableBufferPointer { errPointer in
      ditPath.withCString { ditCString in
        taePath.withCString { taeCString in
          fw_engine_create(ditCString, taeCString, errPointer.baseAddress, errPointer.count)
        }
      }
    }
    guard let engine else {
      encoder.cancel()
      try? FileManager.default.removeItem(at: outputURL)
      let detail = errBuf[0] != 0 ? String(cString: errBuf) : "unknown error"
      throw FastwanError.message("FastWan engine failed to load weights: \(detail)")
    }
    defer { fw_engine_destroy(engine) }

    let ctx = Unmanaged.passUnretained(context).toOpaque()
    errBuf = [CChar](repeating: 0, count: 1024)
    let returnCode: Int32 = errBuf.withUnsafeMutableBufferPointer { errPointer in
      embeds.withUnsafeBytes { rawBuffer in
        let embedsPointer = rawBuffer.baseAddress?.assumingMemoryBound(to: UInt16.self)
        return fw_engine_generate(
        engine,
        embedsPointer,
        embeds.count / 2,
        UInt32(seqLen),
        UInt64(options.seed),
        UInt32(options.width),
        UInt32(options.height),
        UInt32(options.frames),
        UInt32(options.steps),
        ctx,
        fastwanProgressCallback,
        fastwanFrameCallback,
        cancelFlag,
        errPointer.baseAddress,
        errPointer.count)
      }
    }
    let engineError = errBuf[0] != 0 ? String(cString: errBuf) : nil

    if context.encoderFailed {
      encoder.cancel()
      try? FileManager.default.removeItem(at: outputURL)
      throw encoder.lastError ?? FastwanError.message("Video encoding failed")
    }
    if cancelFlag.pointee != 0 || returnCode == 1 /* FW_ERR_CANCELLED */ {
      encoder.cancel()
      try? FileManager.default.removeItem(at: outputURL)
      throw FastwanError.cancelled
    }
    guard returnCode == 0 else {
      encoder.cancel()
      try? FileManager.default.removeItem(at: outputURL)
      throw FastwanError.message(
        "FastWan engine generation failed (code \(returnCode)): \(engineError ?? "unknown error")")
    }
    guard encoder.framesWritten == options.frames else {
      encoder.cancel()
      try? FileManager.default.removeItem(at: outputURL)
      throw FastwanError.message(
        "FastWan engine produced \(encoder.framesWritten) frames, expected \(options.frames)")
    }

    emitGenerateProgress(phase: "encoding", fraction: 0.99, force: true)
    do {
      try encoder.finish()
    } catch {
      try? FileManager.default.removeItem(at: outputURL)
      throw error
    }
    emitGenerateProgress(phase: "ready", fraction: 1, force: true)
    return outputURL.absoluteString
  }
}
