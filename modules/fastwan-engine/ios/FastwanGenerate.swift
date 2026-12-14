import Foundation

/// Box passed through the Rust callbacks' `ctx` pointer. Retained by the
/// generation closure for the whole fw_engine_generate call; the callbacks
/// only borrow it via Unmanaged.passUnretained.
private final class GenerateContext {
  let core: FastwanEngineCore
  let encoder: FastwanVideoEncoder
  let cancelFlag: UnsafeMutablePointer<Int32>
  /// Long/LongLive mode: Stop finishes the current block and keeps the
  /// partial video, so frames of that block must still be encoded even
  /// after the cancel flag is set (the flag only stops the *next* block).
  let isLongLike: Bool
  var encoderFailed = false

  init(
    core: FastwanEngineCore,
    encoder: FastwanVideoEncoder,
    cancelFlag: UnsafeMutablePointer<Int32>,
    isLongLike: Bool
  ) {
    self.core = core
    self.encoder = encoder
    self.cancelFlag = cancelFlag
    self.isLongLike = isLongLike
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
  // Long/LongLive mode never aborts an append on the stop flag: the current
  // block's frames are part of the kept partial video. (The encoder's
  // own 60 s backpressure timeout still bounds the wait.)
  let appended = context.encoder.append(
    rgb: rgb, frameIndex: Int(frameIndex),
    isCancelled: { context.isLongLike ? false : context.isCancelled })
  if !appended && (context.isLongLike || !context.isCancelled) {
    context.encoderFailed = true
    context.cancelFlag.pointee = 1
  }
}

extension FastwanEngineCore {
  func generateOnDevice(
    options: FastwanGenerateOptions,
    completion: @escaping (Result<FastwanGenerateResult, Error>) -> Void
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
      let result: Result<FastwanGenerateResult, Error>
      do {
        let generated = try self.generateSync(options: options, cancelFlag: cancelFlag)
        result = .success(generated)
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
  ) throws -> FastwanGenerateResult {
    // Validate (the TS bridge validates too; never trust the caller).
    let hasGallery = !(options.galleryId ?? "").isEmpty
    let hasEmbeds = !(options.embedsBase64 ?? "").isEmpty
    guard hasGallery != hasEmbeds else {
      throw FastwanError.message("generateOnDevice requires exactly one of galleryId or embedsBase64")
    }
    guard options.width > 0, options.height > 0, options.frames > 0, options.steps > 0 else {
      throw FastwanError.message("width, height, frames and steps must be positive")
    }
    // Mode / variant / selectors (the TS bridge validates too).
    // ll4 is manifest-only: its causal/mobile flags come from the
    // cached manifest entry prepareWeights downloaded, never a table.
    let variantCausal: Bool
    if let variantInfo = Self.variantFiles[options.variant] {
      variantCausal = variantInfo.causal
    } else if options.variant == "ll4" {
      guard let spec = ditSpec(variant: "ll4") else {
        throw FastwanError.message(
          "LongLive ll4 weights are not downloaded and the manifest has no "
            + "variants.ll4 entry cached — call prepareWeights(variant: ll4) first")
      }
      variantCausal = spec.causal ?? false
    } else {
      throw FastwanError.message(
        "Unknown FastWan variant '\(options.variant)' (expected f4/i8/f16/sf4/si8/sf16/ll4)")
    }
    let isLongLive = options.mode == "longlive"
    let isLongLike = options.mode == "long" || isLongLive
    guard options.mode == "clip" || isLongLike else {
      throw FastwanError.message(
        "mode must be 'clip', 'long' or 'longlive', got '\(options.mode)'")
    }
    guard variantCausal == isLongLike else {
      throw FastwanError.message(
        "variant \(options.variant) is a \(variantCausal ? "causal" : "clip") checkpoint "
          + "and cannot run in \(options.mode) mode")
    }
    // iPhone support matrix (mirror of src/supportMatrix.ts; every layer
    // validates independently). Irrelevant cross-mode options are ignored,
    // never thrown on: halfKv in clip / attention in long leaking across
    // modes was a proven build-8 defect.
    let matrixVariant = isLongLive ? "ll4" : isLongLike ? "sf4" : "f4"
    guard options.variant == matrixVariant else {
      throw FastwanError.message(
        "variant \(options.variant) is not in the verified iPhone matrix "
          + "(only \(matrixVariant) for \(options.mode); other variants are "
          + "not phone-flagged and risk out-of-memory crashes)")
    }
    guard [0, 2].contains(options.upscale) else {
      throw FastwanError.message(
        "upscale must be 0 or 2 on iPhone (x4 is outside the verified matrix), "
          + "got \(options.upscale)")
    }
    let attentionCode: Int32 = 0 // auto; long ignores attention entirely
    if !isLongLike && options.attention != "auto" {
      throw FastwanError.message(
        "attention must be 'auto' on iPhone (auto resolves to dense at 17/33 frames), "
          + "got '\(options.attention)'")
    }
    let f16Code: Int32 = 0 // off
    guard options.f16Mode == "off" else {
      throw FastwanError.message(
        "f16Mode must be 'off' on iPhone, got '\(options.f16Mode)'")
    }
    if isLongLike && !options.halfKv {
      throw FastwanError.message(
        "halfKv is locked on for \(options.mode) mode on iPhone "
          + "(an f32 K/V cache would double cache memory)")
    }
    // iPhone matrix geometry. Clip: 480x272, 17/33f, steps fixed at 3.
    // Long/LongLive: 320x192 165/321/477f or 480x272 165/321f,
    // 4 DMD forwards/block.
    if isLongLike {
      let supportedFrames: [Int]
      switch (options.width, options.height) {
      case (320, 192): supportedFrames = [165, 321, 477]
      case (480, 272): supportedFrames = [165, 321]
      default:
        throw FastwanError.message(
          "\(options.width)x\(options.height) is not a supported iPhone \(options.mode) size "
            + "(supported: 320x192, 480x272)")
      }
      guard supportedFrames.contains(options.frames) else {
        throw FastwanError.message(
          "\(options.frames) frames is not supported at "
            + "\(options.width)x\(options.height) on iPhone "
            + "(supported: \(supportedFrames.map(String.init).joined(separator: "/")))")
      }
      guard options.steps == 4 else {
        throw FastwanError.message(
          "steps must be 4 in \(options.mode) mode (4 DMD forwards/block), got \(options.steps)")
      }
    } else {
      guard options.width == 480, options.height == 272 else {
        throw FastwanError.message(
          "\(options.width)x\(options.height) is not a supported iPhone clip size "
            + "(supported: 480x272)")
      }
      guard [17, 33].contains(options.frames) else {
        throw FastwanError.message(
          "\(options.frames) frames is not supported at 480x272 on iPhone (supported: 17/33)")
      }
      guard options.steps == 3 else {
        throw FastwanError.message(
          "steps must be 3 (FastWan's fixed DMD schedule), got \(options.steps)")
      }
    }
    guard options.seed >= 0 else {
      throw FastwanError.message("seed must be non-negative")
    }

    let state = weightsState(variant: options.variant, includeUpscaler: options.upscale > 0)
    guard state.status == "ready" else {
      throw FastwanError.message(
        "FastWan weights for variant \(options.variant) are not downloaded "
          + "(status: \(state.status), "
          + "DiT \(state.ditBytes)/\(state.expectedDitBytes) bytes, "
          + "TAE \(state.taeBytes)/\(state.expectedTaeBytes) bytes"
          + (options.upscale > 0
            ? ", upscaler \(state.upscalerBytes)/\(state.expectedUpscalerBytes) bytes" : "")
          + "). Call prepareWeights(variant: \(options.variant)"
          + (options.upscale > 0 ? ", includeUpscaler: true" : "") + ") first.")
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
    let upscaleSuffix = options.upscale > 0 ? "-x\(options.upscale)" : ""
    let outputURL = videosDirectory
      .appendingPathComponent(
        "fastwan-\(options.variant)-\(timestamp)-\(options.seed)\(upscaleSuffix).mp4")
    try? FileManager.default.removeItem(at: outputURL)

    emitGenerateProgress(phase: "loading", fraction: 0, force: true)

    // The encoder sees upscaled dims: frame_cb delivers width*upscale x
    // height*upscale when upscale is on.
    let scale = options.upscale > 0 ? options.upscale : 1
    let encoder = try FastwanVideoEncoder(
      outputURL: outputURL, width: options.width * scale, height: options.height * scale)
    let context = GenerateContext(
      core: self, encoder: encoder, cancelFlag: cancelFlag, isLongLike: isLongLike)

    // Create the Rust engine for this generation (loads/mmaps the weights).
    // Per-generation create/destroy keeps cancellation and failure states
    // isolated; caching the handle is a possible later optimization. The
    // upscaler weights load only when this run upscales.
    guard let ditFileURL = ditURL(variant: options.variant) else {
      encoder.cancel()
      try? FileManager.default.removeItem(at: outputURL)
      throw FastwanError.message("Unknown FastWan variant '\(options.variant)'")
    }
    let ditPath = ditFileURL.path
    let taePath = taeURL.path
    let upscalerPath: String? = options.upscale > 0 ? upscalerURL.path : nil
    var errBuf = [CChar](repeating: 0, count: 1024)
    let engine: UnsafeMutableRawPointer? = errBuf.withUnsafeMutableBufferPointer { errPointer in
      ditPath.withCString { ditCString in
        taePath.withCString { taeCString in
          if let upscalerPath {
            return upscalerPath.withCString { upscalerCString in
              fw_engine_create2(
                ditCString, taeCString, upscalerCString, f16Code,
                errPointer.baseAddress, errPointer.count)
            }
          }
          return fw_engine_create2(
            ditCString, taeCString, nil, f16Code,
            errPointer.baseAddress, errPointer.count)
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

    // Preflight diagnostics before any generation buffer is allocated:
    // adapter limits, kv_caps, fault state, memory estimate. Emitted as
    // its own event so the panel can show/persist it even if the run
    // then crashes (jetsam/GPU) -- that is the phone-test evidence.
    let cacheFramesForDiagnostics: UInt32 =
      isLongLike ? (options.width * options.height <= 320 * 192 ? 12 : 9) : 0
    var diagBuf = [CChar](repeating: 0, count: 2048)
    var diagErrBuf = [CChar](repeating: 0, count: 1024)
    let diagCode: Int32 = diagBuf.withUnsafeMutableBufferPointer { diagPointer in
      diagErrBuf.withUnsafeMutableBufferPointer { diagErrPointer in
        fw_engine_diagnostics(
          engine, isLongLive ? 2 : isLongLike ? 1 : 0,
          UInt32(options.width), UInt32(options.height), UInt32(options.frames),
          cacheFramesForDiagnostics,
          diagPointer.baseAddress, diagPointer.count,
          diagErrPointer.baseAddress, diagErrPointer.count)
      }
    }
    let diagnostics = diagCode == 0 && diagBuf[0] != 0
      ? String(cString: diagBuf)
      : "diagnostics unavailable (code \(diagCode))"
    emitDiagnostics(diagnostics)

    // Long/LongLive K/V cache (mobile, mirroring fastwan-web): half-KV
    // is locked on; cache 12 latent frames at 320x192 (the LongLive
    // 12-frame window), 9 at 480x272, sink 3.
    let cacheFrames: UInt32 = options.width * options.height <= 320 * 192 ? 12 : 9
    let ctx = Unmanaged.passUnretained(context).toOpaque()
    errBuf = [CChar](repeating: 0, count: 1024)
    let returnCode: Int32 = errBuf.withUnsafeMutableBufferPointer { errPointer in
      embeds.withUnsafeBytes { rawBuffer in
        let embedsPointer = rawBuffer.baseAddress?.assumingMemoryBound(to: UInt16.self)
        if isLongLike {
          // Same signature/contracts; LongLive selects its preset and
          // labels in Rust, SFwan the Self-Forcing preset.
          if isLongLive {
            return fw_engine_generate_longlive(
              engine,
              embedsPointer,
              embeds.count / 2,
              UInt32(seqLen),
              UInt64(options.seed),
              UInt32(options.width),
              UInt32(options.height),
              UInt32(options.frames),
              cacheFrames,
              3,
              options.halfKv ? 1 : 0,
              Int32(options.upscale),
              ctx,
              fastwanProgressCallback,
              fastwanFrameCallback,
              cancelFlag,
              errPointer.baseAddress,
              errPointer.count)
          }
          return fw_engine_generate_long(
            engine,
            embedsPointer,
            embeds.count / 2,
            UInt32(seqLen),
            UInt64(options.seed),
            UInt32(options.width),
            UInt32(options.height),
            UInt32(options.frames),
            cacheFrames,
            3,
            options.halfKv ? 1 : 0,
            Int32(options.upscale),
            ctx,
            fastwanProgressCallback,
            fastwanFrameCallback,
            cancelFlag,
            errPointer.baseAddress,
            errPointer.count)
        }
        return fw_engine_generate2(
          engine,
          embedsPointer,
          embeds.count / 2,
          UInt32(seqLen),
          UInt64(options.seed),
          UInt32(options.width),
          UInt32(options.height),
          UInt32(options.frames),
          attentionCode,
          Int32(options.upscale),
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
    // Long/LongLive Stop semantics: the engine finished the current block and
    // delivered its frames before returning FW_ERR_CANCELLED. Keep the
    // partial video when at least one frame was written; a stop before
    // the first block is a plain cancellation. Clip cancel discards.
    let stopped = isLongLike && returnCode == 1 /* FW_ERR_CANCELLED */
      && encoder.framesWritten >= 1
    if !stopped && (cancelFlag.pointee != 0 || returnCode == 1) {
      // A completed long run can also see the flag set during its final
      // block; returnCode 0 there means the full video was delivered.
      if !(isLongLike && returnCode == 0 && encoder.framesWritten == options.frames) {
        encoder.cancel()
        try? FileManager.default.removeItem(at: outputURL)
        throw FastwanError.cancelled
      }
    }
    guard returnCode == 0 || stopped else {
      encoder.cancel()
      try? FileManager.default.removeItem(at: outputURL)
      throw FastwanError.message(
        "FastWan engine generation failed (code \(returnCode)): \(engineError ?? "unknown error")")
    }
    if !stopped {
      // Exact count: clip decodes `frames`; long/LongLive decodes 9 + 12k ==
      // frames (9 first block, 12 per block after).
      guard encoder.framesWritten == options.frames else {
        encoder.cancel()
        try? FileManager.default.removeItem(at: outputURL)
        throw FastwanError.message(
          "FastWan engine produced \(encoder.framesWritten) frames, expected \(options.frames)")
      }
    }

    emitGenerateProgress(phase: "encoding", fraction: 0.99, force: true)
    do {
      try encoder.finish()
    } catch {
      try? FileManager.default.removeItem(at: outputURL)
      throw error
    }
    emitGenerateProgress(phase: "ready", fraction: 1, force: true)
    return FastwanGenerateResult(
      videoUri: outputURL.absoluteString,
      framesWritten: encoder.framesWritten,
      stopped: stopped,
      diagnostics: diagnostics)
  }
}
