import ExpoModulesCore
import Foundation
import SwiftUI

struct WeightsStateRecord: Record {
  @Field var status: String = "missing"
  @Field var variant: String = "f4"
  @Field var ditBytes: Int64 = 0
  @Field var taeBytes: Int64 = 0
  @Field var upscalerBytes: Int64 = 0
  @Field var expectedDitBytes: Int64 = 0
  @Field var expectedTaeBytes: Int64 = 0
  @Field var expectedUpscalerBytes: Int64 = 0
  @Field var includeUpscaler: Bool = false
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
  @Field var variant: String = "f4"
  @Field var mode: String = "clip"
  @Field var upscale: Int = 0
  @Field var attention: String = "auto"
  @Field var f16Mode: String = "off"
  @Field var halfKv: Bool = true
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
    AsyncFunction("openComparison") { (promise: Promise) in
      DispatchQueue.main.async {
        guard let presenter = self.appContext?.utilities?.currentViewController() else {
          promise.reject("NO_VIEW", "Open FastVideo before starting a comparison.")
          return
        }
        let controller = UIHostingController(rootView: NavigationStack { FVDStudio() }.preferredColorScheme(.dark).tint(.mint))
        presenter.present(controller, animated: true) { promise.resolve(nil) }
      }
    }

    Events("onWeightsProgress", "onGenerateProgress")

    Constant("available") {
      true
    }

    AsyncFunction("getWeightsState") { (variant: String, includeUpscaler: Bool) -> WeightsStateRecord in
      let state = self.core.weightsState(variant: variant, includeUpscaler: includeUpscaler)
      var record = WeightsStateRecord()
      record.status = state.status
      record.variant = state.variant
      record.ditBytes = state.ditBytes
      record.taeBytes = state.taeBytes
      record.upscalerBytes = state.upscalerBytes
      record.expectedDitBytes = state.expectedDitBytes
      record.expectedTaeBytes = state.expectedTaeBytes
      record.expectedUpscalerBytes = state.expectedUpscalerBytes
      record.includeUpscaler = state.includeUpscaler
      return record
    }

    AsyncFunction("prepareWeights") { (variant: String, includeUpscaler: Bool, promise: Promise) in
      self.core.prepareWeights(variant: variant, includeUpscaler: includeUpscaler) { result in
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
        steps: options.steps,
        variant: options.variant,
        mode: options.mode,
        upscale: options.upscale,
        attention: options.attention,
        f16Mode: options.f16Mode,
        halfKv: options.halfKv)
      self.core.generateOnDevice(options: generateOptions) { result in
        switch result {
        case .success(let generated):
          promise.resolve([
            "videoUri": generated.videoUri,
            "framesWritten": generated.framesWritten,
            "stopped": generated.stopped,
            "diagnostics": generated.diagnostics,
          ] as [String: Any])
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
