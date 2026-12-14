/*
 * fastwan_engine.h — C ABI for on-device FastWan generation (FastVideo Expo).
 *
 * Engine: fastwan-rs rev e04cd1401560518b094777a0d05cc5ead7c56f05,
 * native wgpu backend (wgpu -> Metal on iOS; NOT a WebGPU webview);
 * LongLive 1.0 preset from longlive-rs rev
 * 6b2d342b1953d6a0a52339833a145721fd335096 (public repo).
 * Models: FastWan2.1-T2V-1.3B clip DiT (f4 on iPhone), the
 * Self-Forcing causal DiT (sf4) and the LongLive 1.0 causal DiT
 * (ll4: Wan2.1-T2V-1.3B + rank-256 LoRA merged into one f4
 * safetensors, file/bytes from the weights manifest) for long video,
 * TAEHV (taew2_1) decoder, optional Real-ESRGAN
 * realesr-animevideov3 upscaler (x2). iPhone support matrix only
 * (exactly the fastwan.dev mobile matrix): clip 480x272 17/33f
 * attention auto; long/LongLive 320x192 165/321/477f (cache 12) and
 * 480x272 165/321f (cache 9), sink 3, half-KV locked on; upscale
 * off/x2; f16 kernels off. Outside-matrix configs are rejected with
 * a clear error at every layer. LongLive exclusions on device:
 * mid-stream prompt switch (recache), Infinity-RoPE, TriAttention,
 * LongLive 2.0 5B, Plug, stories.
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
 * Geometry (clip): width/height must be positive multiples of 16
 * (VAE 8x * patch 2); frames must be 4n+1. Pass 0 for
 * width/height/frames/steps to get the defaults 480 x 272 x 33 frames,
 * 3 steps. steps must be 0 or 3: the DMD schedule is the fixed 3-step
 * ladder [1000, 757, 522]; other step counts are rejected rather than
 * silently producing a different sampler. fw_engine_generate2 fixes
 * steps at 3 internally and adds attention (0 = auto: VSA sparsity 0.8
 * only at >= 81 frames on a VSA checkpoint, dense otherwise; 1 = dense;
 * 2 = VSA 0.8) and upscale (0 = off, 2, 4).
 *
 * Geometry (long/LongLive): width/height positive multiples of 16; frames must
 * be 9 + 12k within 9..969 (the web UI offers 165/321/477/969): blocks
 * of 3 latent frames decode to 9 pixel frames for the first block and
 * 12 per block after. cache_frames is the K/V cache size in latent
 * frames (0 = default 12; mobile: 9 at 480x272, 12 at 320x192),
 * sink_frames the permanently-kept first frames (3), half_kv != 0
 * stores the cache as 16-bit values where the backend supports it.
 * The cache must hold sink + one 3-frame block. One prompt for the
 * whole rollout — there is no re-prompt/extend.
 *
 * Upscale: decoded RGB frames run through Real-ESRGAN one frame at a
 * time (the web engine's mobile batch) and frame_cb receives
 * width*upscale x height*upscale frames. x2 is the x4 network plus a
 * 2x2 box filter. Requesting upscale without upscaler weights loaded
 * (fw_engine_create2 with a NULL upscaler_path) is an error.
 *
 * Frames: delivered one at a time via frame_cb as packed RGB8, row-major,
 * top row first, width*height*3 bytes (dims already include any
 * upscale), frame_index 0..frames-1 in order. The rgb pointer is valid
 * only for the duration of the callback; copy it (e.g. into a
 * CVPixelBuffer) before returning. Swift encodes the MP4.
 *
 * Progress: progress_cb fires with phase "prepare", "denoise" (clip:
 * once per completed step), "decode" (clip: as frames are delivered),
 * "block" (long: once per completed causal block) and "done"; progress
 * is monotonic in [0, 1]. The phase string is valid only during the
 * callback.
 *
 * Cancellation: set *cancel_flag to non-zero from any thread. Clip
 * generation stops at the next step/chunk boundary and returns
 * FW_ERR_CANCELLED (the caller discards the partial clip). Long
 * generation checks the flag only between blocks: the current block
 * finishes, its frames are delivered, then FW_ERR_CANCELLED is
 * returned — the caller KEEPS the partial video (Stop semantics).
 * Frames already delivered stay delivered either way. A NULL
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

/* fw_engine_create2 f16_mode: f16 math kernels. */
#define FW_F16_OFF 0
#define FW_F16_ON 1
#define FW_F16_ATTN_ONLY 2

/* fw_engine_generate2 attention selector. */
#define FW_ATTENTION_AUTO 0
#define FW_ATTENTION_DENSE 1
#define FW_ATTENTION_VSA 2

/* Long/LongLive frame limits: frames = 9 + 12k within this range. */
#define FW_LONG_MIN_FRAMES 9
#define FW_LONG_MAX_FRAMES 969

/* fw_engine_diagnostics long_mode: 0 clip, 1 long, 2 longlive. */
#define FW_DIAG_CLIP 0
#define FW_DIAG_LONG 1
#define FW_DIAG_LONGLIVE 2

typedef void (*fw_progress_cb)(void *ctx, float progress, const char *phase);
typedef void (*fw_frame_cb)(void *ctx, const uint8_t *rgb, uint32_t width,
                            uint32_t height, uint32_t frame_index);

/*
 * Load the DiT and TAEHV weights from local safetensors file paths
 * (memory-mapped; the files must stay in place and unmodified while the
 * engine lives). dit_path is a DiT variant file (clip:
 * fastwan-1.3b-{f4,i8,f16}.safetensors; long:
 * self-forcing-1.3b-{f4,i8,f16}.safetensors; LongLive: the ll4 file
 * named by the weights manifest); tae_path is
 * taew2_1.safetensors. Returns an opaque handle, or NULL with err_buf
 * filled. This legacy entry point loads no upscaler and keeps f16
 * kernels off.
 */
void *fw_engine_create(const char *dit_path, const char *tae_path,
                       char *err_buf, size_t err_len);

/*
 * fw_engine_create plus: upscaler_path is the Real-ESRGAN
 * realesr-animevideov3.safetensors file, or NULL to load no upscaler
 * (upscale requests then error). f16_mode is FW_F16_OFF / FW_F16_ON /
 * FW_F16_ATTN_ONLY.
 */
void *fw_engine_create2(const char *dit_path, const char *tae_path,
                        const char *upscaler_path, int f16_mode,
                        char *err_buf, size_t err_len);

/*
 * Generate one clip. See the header comment for the embedding shape,
 * geometry rules, callback and cancellation contracts. progress_cb and
 * frame_cb may be NULL. Returns FW_OK (0) on success. This legacy entry
 * point is auto attention (dense at matrix lengths) with no upscale.
 */
int fw_engine_generate(void *handle, const uint16_t *embeds_f16,
                       size_t embeds_len, uint32_t seq_len, uint64_t seed,
                       uint32_t width, uint32_t height, uint32_t frames,
                       uint32_t steps, void *ctx, fw_progress_cb progress_cb,
                       fw_frame_cb frame_cb, volatile int *cancel_flag,
                       char *err_buf, size_t err_len);

/*
 * Generate one clip (3 DMD steps, fixed) with an attention selector
 * (FW_ATTENTION_*) and upscale (0, 2, or 4). Same contracts as
 * fw_engine_generate.
 */
int fw_engine_generate2(void *handle, const uint16_t *embeds_f16,
                        size_t embeds_len, uint32_t seq_len, uint64_t seed,
                        uint32_t width, uint32_t height, uint32_t frames,
                        int attention, int upscale, void *ctx,
                        fw_progress_cb progress_cb, fw_frame_cb frame_cb,
                        volatile int *cancel_flag, char *err_buf,
                        size_t err_len);

/*
 * Generate a long causal (Self-Forcing) video. frames = 9 + 12k
 * within 9..969; cache_frames 0 = default 12; half_kv != 0 halves the
 * K/V cache where supported; upscale 0, 2, or 4. Cancellation between
 * blocks returns FW_ERR_CANCELLED with the partial video's frames
 * already delivered (keep them). Requires a causal (sf4/si8/sf16)
 * DiT in the engine.
 */
int fw_engine_generate_long(void *handle, const uint16_t *embeds_f16,
                            size_t embeds_len, uint32_t seq_len,
                            uint64_t seed, uint32_t width, uint32_t height,
                            uint32_t frames, uint32_t cache_frames,
                            uint32_t sink_frames, int half_kv, int upscale,
                            void *ctx, fw_progress_cb progress_cb,
                            fw_frame_cb frame_cb, volatile int *cancel_flag,
                            char *err_buf, size_t err_len);

/* Free an engine from fw_engine_create. NULL is a no-op. Do not call while
 * a generation on the same handle is in flight. */
/*
 * One-line diagnostics for a config (adapter/backend, limits, kv_caps,
 * fault state, preflight memory estimate at the cache size the GPU
 * actually supports), written NUL-terminated into out_buf. Allocates
 * no generation buffers. long_mode: 0 = clip, 1 = long
 * (Self-Forcing), 2 = longlive (LongLive 1.0); the line labels the
 * mode so phone-test evidence is never ambiguous.
 */
/*
 * Generate a LongLive 1.0 video (ll4 merged weights in the engine).
 * Identical signature and contracts to fw_engine_generate_long: the
 * LongLive preset (3-frame blocks, 12-frame KV window, 3-frame sink,
 * 4 DMD steps) is the same causal rollout; only the weights and the
 * preset source differ. No prompt-switch recache on device.
 */
int fw_engine_generate_longlive(void *handle, const uint16_t *embeds_f16,
                                size_t embeds_len, uint32_t seq_len,
                                uint64_t seed, uint32_t width, uint32_t height,
                                uint32_t frames, uint32_t cache_frames,
                                uint32_t sink_frames, int half_kv, int upscale,
                                void *ctx, fw_progress_cb progress_cb,
                                fw_frame_cb frame_cb, volatile int *cancel_flag,
                                char *err_buf, size_t err_len);

int fw_engine_diagnostics(void *handle, int long_mode,
                          uint32_t width, uint32_t height, uint32_t frames,
                          uint32_t cache_frames,
                          char *out_buf, size_t out_len,
                          char *err_buf, size_t err_len);

void fw_engine_destroy(void *handle);

#ifdef __cplusplus
}
#endif

#endif /* FASTWAN_ENGINE_H */
