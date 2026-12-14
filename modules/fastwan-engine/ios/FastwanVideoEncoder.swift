import AVFoundation
import CoreMedia
import CoreVideo
import Foundation

/// Encodes packed RGB8 frames (as delivered by the Rust frame callback)
/// into an H.264 MP4 with AVAssetWriter at a fixed frame rate.
final class FastwanVideoEncoder {
  static let framesPerSecond: Int32 = 16

  private let writer: AVAssetWriter
  private let input: AVAssetWriterInput
  private let adaptor: AVAssetWriterInputPixelBufferAdaptor
  let width: Int
  let height: Int
  private(set) var framesWritten = 0
  private(set) var lastError: Error?

  init(outputURL: URL, width: Int, height: Int) throws {
    self.width = width
    self.height = height
    writer = try AVAssetWriter(outputURL: outputURL, fileType: .mp4)

    // Roughly 0.5 bits per pixel per frame at 16 fps, clamped to sane bounds.
    let bitRate = min(max(width * height * 8, 1_000_000), 20_000_000)
    let compression: [String: Any] = [
      AVVideoAverageBitRateKey: bitRate,
      AVVideoMaxKeyFrameIntervalKey: Int(Self.framesPerSecond),
      AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
    ]
    let outputSettings: [String: Any] = [
      AVVideoCodecKey: AVVideoCodecType.h264,
      AVVideoWidthKey: width,
      AVVideoHeightKey: height,
      AVVideoCompressionPropertiesKey: compression,
    ]
    input = AVAssetWriterInput(mediaType: .video, outputSettings: outputSettings)
    input.expectsMediaDataInRealTime = false

    let pixelBufferAttributes: [String: Any] = [
      kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
      kCVPixelBufferWidthKey as String: width,
      kCVPixelBufferHeightKey as String: height,
      kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
    ]
    adaptor = AVAssetWriterInputPixelBufferAdaptor(
      assetWriterInput: input, sourcePixelBufferAttributes: pixelBufferAttributes)

    guard writer.canAdd(input) else {
      throw FastwanError.message("AVAssetWriter cannot add the video input")
    }
    writer.add(input)
    guard writer.startWriting() else {
      throw writer.error ?? FastwanError.message("AVAssetWriter failed to start writing")
    }
    writer.startSession(atSourceTime: .zero)
  }

  /// Append one packed RGB8 frame. Returns false on encoder failure or
  /// cancellation; `lastError` describes encoder failures.
  func append(rgb: UnsafePointer<UInt8>, frameIndex: Int, isCancelled: () -> Bool) -> Bool {
    // AVAssetWriterInput applies backpressure; generation runs on a
    // background thread, so waiting here is safe and keeps memory bounded
    // to a single frame.
    var waited: TimeInterval = 0
    while !input.isReadyForMoreMediaData {
      if writer.status == .failed || writer.status == .cancelled {
        lastError = writer.error ?? FastwanError.message("AVAssetWriter failed")
        return false
      }
      if isCancelled() {
        return false
      }
      if waited > 60 {
        lastError = FastwanError.message("AVAssetWriter was not ready for more data after 60s")
        return false
      }
      Thread.sleep(forTimeInterval: 0.005)
      waited += 0.005
    }

    var pixelBuffer: CVPixelBuffer?
    if let pool = adaptor.pixelBufferPool {
      let status = CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pixelBuffer)
      if status != kCVReturnSuccess {
        pixelBuffer = nil
      }
    }
    if pixelBuffer == nil {
      let attributes: [String: Any] = [
        kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()
      ]
      let status = CVPixelBufferCreate(
        nil, width, height, kCVPixelFormatType_32BGRA, attributes as CFDictionary, &pixelBuffer)
      guard status == kCVReturnSuccess, let buffer = pixelBuffer else {
        lastError = FastwanError.message("Failed to allocate a pixel buffer (status \(status))")
        return false
      }
      pixelBuffer = buffer
    }
    guard let buffer = pixelBuffer else {
      lastError = FastwanError.message("Failed to allocate a pixel buffer")
      return false
    }

    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    guard let baseAddress = CVPixelBufferGetBaseAddress(buffer) else {
      lastError = FastwanError.message("Pixel buffer has no base address")
      return false
    }
    let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
    let destination = baseAddress.assumingMemoryBound(to: UInt8.self)
    // Packed RGB8 -> BGRA, honoring the pixel buffer's row stride.
    for y in 0..<height {
      let srcRow = rgb.advanced(by: y * width * 3)
      let dstRow = destination.advanced(by: y * bytesPerRow)
      for x in 0..<width {
        let src = srcRow.advanced(by: x * 3)
        let dst = dstRow.advanced(by: x * 4)
        dst[0] = src[2] // B
        dst[1] = src[1] // G
        dst[2] = src[0] // R
        dst[3] = 255    // A
      }
    }

    let presentationTime = CMTime(value: Int64(frameIndex), timescale: Self.framesPerSecond)
    guard adaptor.append(buffer, withPresentationTime: presentationTime) else {
      lastError = writer.error ?? FastwanError.message("AVAssetWriter rejected frame \(frameIndex)")
      return false
    }
    framesWritten += 1
    return true
  }

  func finish() throws {
    input.markAsFinished()
    let semaphore = DispatchSemaphore(value: 0)
    writer.finishWriting {
      semaphore.signal()
    }
    semaphore.wait()
    guard writer.status == .completed else {
      throw writer.error
        ?? FastwanError.message("AVAssetWriter finished with status \(writer.status.rawValue)")
    }
  }

  func cancel() {
    if writer.status == .writing {
      writer.cancelWriting()
    }
  }
}
