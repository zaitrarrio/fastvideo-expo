package expo.modules.fastwanengine

import expo.modules.kotlin.exception.CodedException
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition

internal class FastwanUnavailableException :
  CodedException(
    "FastWan on-device generation is not available on Android in v1 " +
      "(iOS only). No weights were downloaded and no video was generated."
  )

/**
 * Android stub for the FastwanEngine module. v1 is iOS-only; this module
 * registers under the same name so the TS bridge can detect unavailability
 * via the `available` constant and every operation fails honestly instead
 * of pretending to succeed.
 */
class FastwanEngineModule : Module() {
  override fun definition() = ModuleDefinition {
    Name("FastwanEngine")

    Events("onWeightsProgress", "onGenerateProgress")

    Constant("available") {
      false
    }

    AsyncFunction("getWeightsState") { _: String, _: Boolean ->
      throw FastwanUnavailableException()
    }

    AsyncFunction("prepareWeights") { _: String, _: Boolean ->
      throw FastwanUnavailableException()
    }

    AsyncFunction("listGallery") {
      throw FastwanUnavailableException()
    }

    AsyncFunction("generateOnDevice") { _: Map<String, Any?> ->
      throw FastwanUnavailableException()
    }

    AsyncFunction("cancelGenerate") {
      // No generation can be in flight; cancelling is a no-op.
    }
  }
}
