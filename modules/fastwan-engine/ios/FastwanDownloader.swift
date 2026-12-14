import Foundation

/// Synchronous (blocking) file download with progress, for use on the
/// engine's background queue. The destination file only ever appears
/// complete: URLSession downloads to a temporary location and we move it
/// into place inside the delegate callback. On failure the temporary
/// partial file is deleted by the system and the destination is untouched,
/// so callers can simply retry. (No resume-data support in v1.)
enum FastwanDownloader {
  static func download(
    from url: URL,
    to destination: URL,
    progress: @escaping (Int64, Int64) -> Void
  ) throws {
    let delegate = DownloadDelegate(destination: destination, progress: progress)
    let configuration = URLSessionConfiguration.default
    // The DiT weights are ~877 MB; allow a long resource timeout but fail
    // reasonably fast when the connection stalls outright.
    configuration.timeoutIntervalForRequest = 60
    configuration.timeoutIntervalForResource = 3600
    configuration.waitsForConnectivity = false
    let session = URLSession(configuration: configuration, delegate: delegate, delegateQueue: nil)
    let task = session.downloadTask(with: url)
    task.resume()
    delegate.wait()
    session.finishTasksAndInvalidate()
    if let error = delegate.error {
      throw error
    }
    guard delegate.movedToDestination else {
      throw FastwanError.message("Download of \(url.lastPathComponent) finished without a file")
    }
  }

  /// Synchronous GET returning the body. Used for the small manifest and
  /// gallery JSON documents.
  static func fetchData(from url: URL) throws -> Data {
    let semaphore = DispatchSemaphore(value: 0)
    var result: Result<Data, Error> = .failure(FastwanError.message("No response from \(url)"))
    let configuration = URLSessionConfiguration.default
    configuration.timeoutIntervalForRequest = 60
    configuration.timeoutIntervalForResource = 120
    let session = URLSession(configuration: configuration)
    let task = session.dataTask(with: url) { data, response, error in
      defer { semaphore.signal() }
      if let error {
        result = .failure(error)
        return
      }
      if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
        result = .failure(FastwanError.message("GET \(url) failed with HTTP \(http.statusCode)"))
        return
      }
      guard let data else {
        result = .failure(FastwanError.message("GET \(url) returned no data"))
        return
      }
      result = .success(data)
    }
    task.resume()
    semaphore.wait()
    session.finishTasksAndInvalidate()
    return try result.get()
  }
}

private final class DownloadDelegate: NSObject, URLSessionDownloadDelegate {
  private let destination: URL
  private let progress: (Int64, Int64) -> Void
  private let semaphore = DispatchSemaphore(value: 0)
  private let lock = NSLock()
  private(set) var error: Error?
  private(set) var movedToDestination = false

  init(destination: URL, progress: @escaping (Int64, Int64) -> Void) {
    self.destination = destination
    self.progress = progress
  }

  func wait() {
    semaphore.wait()
  }

  func urlSession(
    _ session: URLSession,
    downloadTask: URLSessionDownloadTask,
    didWriteData bytesWritten: Int64,
    totalBytesWritten: Int64,
    totalBytesExpectedToWrite: Int64
  ) {
    progress(totalBytesWritten, totalBytesExpectedToWrite)
  }

  func urlSession(
    _ session: URLSession,
    downloadTask: URLSessionDownloadTask,
    didFinishDownloadingTo location: URL
  ) {
    // The temporary file at `location` is deleted when this method returns,
    // so the move must happen synchronously here.
    lock.lock()
    defer { lock.unlock() }
    if let http = downloadTask.response as? HTTPURLResponse,
       !(200...299).contains(http.statusCode) {
      error = FastwanError.message(
        "Download of \(destination.lastPathComponent) failed with HTTP \(http.statusCode)")
      return
    }
    do {
      let fileManager = FileManager.default
      try fileManager.createDirectory(
        at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
      if fileManager.fileExists(atPath: destination.path) {
        try fileManager.removeItem(at: destination)
      }
      try fileManager.moveItem(at: location, to: destination)
      movedToDestination = true
    } catch {
      self.error = error
    }
  }

  func urlSession(
    _ session: URLSession,
    task: URLSessionTask,
    didCompleteWithError error: Error?
  ) {
    lock.lock()
    if self.error == nil, let error {
      // A completed download also lands here with error == nil; only record
      // real failures (network error, cancellation, ...). The partial
      // temporary file is removed by URLSession.
      self.error = error
    }
    lock.unlock()
    semaphore.signal()
  }
}
