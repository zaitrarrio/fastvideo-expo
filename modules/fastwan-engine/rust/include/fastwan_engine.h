/*
 * fastwan_engine.h — C ABI for on-device FastWan generation (FastVideo Expo).
 *
 * Engine: fastwan-rs rev e04cd1401560518b094777a0d05cc5ead7c56f05,
 * native wgpu backend (wgpu -> Metal on iOS; NOT a WebGPU webview).
 * Model: FastWan2.1-T2V-1.3B, f4 DiT weights + TAEHV (taew2_1) decoder.
 *
 * Threading: fw_engine_create / fw_engine_generate / fw_engine_destroy are
 * blocking and must be called from a background thread/queue, never the main
 * thread. One handle must not be used from two threads at once; create one
 * engine per concurrent generation (in practice: one engine, serial queue).
 * Callbacks fire on the thread that called fw_engine_generate.
 *
 * Prompt embeddings (exact shape, confirmed from fastwan-web/model source):
 *   - Gallery files hold one tensor (name contains "embed", e.g.
 *     "prompt_embeds") of shape [seq_len, 4096], dtype F16 (little-endian
 *     IEEE half bits), row-major. seq_len is the UMT5 token count and varies
 *     per prompt (e.g. 33 tokens -> 33*4096*2 = 270,336 payload bytes).
 *   - 1 <= seq_len <= 512. There is NO attention mask.
 *   - The Swift side parses the safetensors file and passes the raw f16
 *     payload plus seq_len. This library converts f16 -> f32 and zero-pads
 *     rows seq_len..512, giving the [512, 4096] f32 tensor the DiT consumes
 *     (WanConfig::fastwan_1_3b: text_dim = 4096, text_len = 512). Padding is
 *     zeros exactly as fastwan-web's read_embeds does; the DiT attends to
 *     the padded rows, so do NOT pre-pad with anything else and do NOT pass
 *     a seq_len larger than the real token count.
 *   - embeds_len is the number of uint16_t elements and must equal
 *     seq_len * 4096 exactly.
 *
 * Geometry: width/height must be positive multiples of 16 (VAE 8x * patch 2);
 * frames must be 4n+1. Pass 0 for width/height/frames/steps to get the
 * defaults 480 x 272 x 33 frames, 3 steps. steps must be 0 or 3: the DMD
 * schedule is the fixed 3-step ladder [1000, 757, 522]; other step counts
 * are rejected rather than silently producing a different sampler.
 *
 * Frames: delivered one at a time via frame_cb as packed RGB8, row-major,
 * top row first, width*height*3 bytes, frame_index 0..frames-1 in order.
 * The rgb pointer is valid only for the duration of the callback; copy it
 * (e.g. into a CVPixelBuffer) before returning. Swift encodes the MP4.
 *
 * Progress: progress_cb fires with phase "prepare", "denoise" (once per
 * completed step), "decode" (as frames are delivered) and "done";
 * progress is monotonic in [0, 1]. The phase string is valid only during
 * the callback.
 *
 * Cancellation: set *cancel_flag to non-zero from any thread; generation
 * stops at the next step/chunk boundary and fw_engine_generate returns
 * FW_ERR_CANCELLED. Frames already delivered stay delivered. A NULL
 * cancel_flag means "never cancel".
 *
 * Errors: on failure a NUL-terminated UTF-8 message is written to err_buf
 * (truncated to err_len-1 bytes) when err_buf != NULL and err_len > 0.
 */

#ifndef FASTWAN_ENGINE_H
#define FASTWAN_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Return codes for fw_engine_generate. */
#define FW_OK 0
#define FW_ERR_CANCELLED 1
#define FW_ERR_INVALID_ARGUMENT 2
#define FW_ERR_ENGINE 3

/* Prompt embedding constants (see header comment). */
#define FW_TEXT_DIM 4096
#define FW_TEXT_LEN 512

/* Defaults used when width/height/frames/steps are passed as 0. */
#define FW_DEFAULT_WIDTH 480
#define FW_DEFAULT_HEIGHT 272
#define FW_DEFAULT_FRAMES 33
#define FW_DEFAULT_STEPS 3

typedef void (*fw_progress_cb)(void *ctx, float progress, const char *phase);
typedef void (*fw_frame_cb)(void *ctx, const uint8_t *rgb, uint32_t width,
                            uint32_t height, uint32_t frame_index);

/*
 * Load the DiT and TAEHV weights from local safetensors file paths
 * (memory-mapped; the files must stay in place and unmodified while the
 * engine lives). dit_path is the f4 DiT file (e.g.
 * fastwan-1.3b-f4.safetensors); tae_path is taew2_1.safetensors.
 * Returns an opaque handle, or NULL with err_buf filled.
 */
void *fw_engine_create(const char *dit_path, const char *tae_path,
                       char *err_buf, size_t err_len);

/*
 * Generate one clip. See the header comment for the embedding shape,
 * geometry rules, callback and cancellation contracts. progress_cb and
 * frame_cb may be NULL. Returns FW_OK (0) on success.
 */
int fw_engine_generate(void *handle, const uint16_t *embeds_f16,
                       size_t embeds_len, uint32_t seq_len, uint64_t seed,
                       uint32_t width, uint32_t height, uint32_t frames,
                       uint32_t steps, void *ctx, fw_progress_cb progress_cb,
                       fw_frame_cb frame_cb, volatile int *cancel_flag,
                       char *err_buf, size_t err_len);

/* Free an engine from fw_engine_create. NULL is a no-op. Do not call while
 * a generation on the same handle is in flight. */
void fw_engine_destroy(void *handle);

#ifdef __cplusplus
}
#endif

#endif /* FASTWAN_ENGINE_H */
