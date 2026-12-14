import ExpoModulesCore
import Foundation

struct WeightsStateRecord: Record {
  @Field var status: String = "missing"
  @Field var ditBytes: Int64 = 0
  @Field var taeBytes: Int64 = 0
  @Field var expectedDitBytes: Int64 = 0
  @Field var expectedTaeBytes: Int64 = 0
}

struct GenerateOptionsRecord: Record {
  @Field var galleryId: String?
  @Field var embedsBase64: String?
  @Field var seqLen: Int?
  @Field var seed: Int64 = 0
  @Field var width: Int = 0
  @Field var height: Int = 0
  @Field var frames: Int = 0
  @Field var steps: Int = 0
}

internal final class FastwanException: GenericException<String> {
  override var reason: String {
    param
  }
}

/// Expo module `FastwanEngine`: on-device FastWan video generation.
/// The TS bridge lives in ../src/index.ts; long work is dispatched to the
/// core's private queue and resolved through the Promise so that
/// cancelGenerate() (on the module queue) is never blocked behind it.
public class FastwanEngineModule: Module {
  private lazy var core = FastwanEngineCore { [weak self] eventName, payload in
    self?.sendEvent(eventName, payload)
  }

  public func definition() -> ModuleDefinition {
    Name("FastwanEngine")

    Events("onWeightsProgress", "onGenerateProgress")

    Constant("available") {
      true
    }

    AsyncFunction("getWeightsState") { () -> WeightsStateRecord in
      let state = self.core.weightsState()
      var record = WeightsStateRecord()
      record.status = state.status
      record.ditBytes = state.ditBytes
      record.taeBytes = state.taeBytes
      record.expectedDitBytes = state.expectedDitBytes
      record.expectedTaeBytes = state.expectedTaeBytes
      return record
    }

    AsyncFunction("prepareWeights") { (promise: Promise) in
      self.core.prepareWeights { result in
        switch result {
        case .success:
          promise.resolve()
        case .failure(let error):
          promise.reject(FastwanException(error.localizedDescription))
        }
      }
    }

    AsyncFunction("listGallery") { (promise: Promise) in
      self.core.listGallery { result in
        switch result {
        case .success(let prompts):
          promise.resolve(prompts.map { prompt -> [String: String] in
            ["id": prompt.id, "prompt": prompt.prompt]
          })
        case .failure(let error):
          promise.reject(FastwanException(error.localizedDescription))
        }
      }
    }

    AsyncFunction("generateOnDevice") { (options: GenerateOptionsRecord, promise: Promise) in
      let generateOptions = FastwanGenerateOptions(
        galleryId: options.galleryId,
        embedsBase64: options.embedsBase64,
        seqLen: options.seqLen,
        seed: options.seed,
        width: options.width,
        height: options.height,
        frames: options.frames,
        steps: options.steps)
      self.core.generateOnDevice(options: generateOptions) { result in
        switch result {
        case .success(let videoUri):
          promise.resolve(["videoUri": videoUri])
        case .failure(let error):
          promise.reject(FastwanException(error.localizedDescription))
        }
      }
    }

    AsyncFunction("cancelGenerate") { () in
      self.core.cancelGenerate()
    }
  }
}
