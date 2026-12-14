// Fallback declarations for the FastWan Rust C ABI.
//
// Used ONLY when ../rust/include/fastwan_engine.h is absent (see
// FastwanEngine.h). These prototypes mirror that header exactly (verified
// against the landed rust/ crate, 2026-12-14) so the Swift module still
// type-checks in a checkout without rust/; linking then fails honestly
// because libfastwan_engine.a is absent. The real header, when present,
// replaces this file wholesale and always wins — if it changes, update
// the Swift call sites to the header, then mirror the change here.

#ifndef FASTWAN_ENGINE_RUST_FALLBACK_H
#define FASTWAN_ENGINE_RUST_FALLBACK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FW_OK 0
#define FW_ERR_CANCELLED 1
#define FW_ERR_INVALID_ARGUMENT 2
#define FW_ERR_ENGINE 3

#define FW_TEXT_DIM 4096
#define FW_TEXT_LEN 512

#define FW_DEFAULT_WIDTH 480
#define FW_DEFAULT_HEIGHT 272
#define FW_DEFAULT_FRAMES 33
#define FW_DEFAULT_STEPS 3

#define FW_F16_OFF 0
#define FW_F16_ON 1
#define FW_F16_ATTN_ONLY 2

#define FW_ATTENTION_AUTO 0
#define FW_ATTENTION_DENSE 1
#define FW_ATTENTION_VSA 2

#define FW_LONG_MIN_FRAMES 9
#define FW_LONG_MAX_FRAMES 969

/* fw_engine_diagnostics long_mode: 0 clip, 1 long, 2 longlive. */
#define FW_DIAG_CLIP 0
#define FW_DIAG_LONG 1
#define FW_DIAG_LONGLIVE 2

typedef void (*fw_progress_cb)(void *ctx, float progress, const char *phase);
typedef void (*fw_frame_cb)(void *ctx, const uint8_t *rgb, uint32_t width,
                            uint32_t height, uint32_t frame_index);

void *fw_engine_create(const char *dit_path, const char *tae_path,
                       char *err_buf, size_t err_len);

void *fw_engine_create2(const char *dit_path, const char *tae_path,
                        const char *upscaler_path, int f16_mode,
                        char *err_buf, size_t err_len);

int fw_engine_generate(void *handle, const uint16_t *embeds_f16,
                       size_t embeds_len, uint32_t seq_len, uint64_t seed,
                       uint32_t width, uint32_t height, uint32_t frames,
                       uint32_t steps, void *ctx, fw_progress_cb progress_cb,
                       fw_frame_cb frame_cb, volatile int *cancel_flag,
                       char *err_buf, size_t err_len);

int fw_engine_generate2(void *handle, const uint16_t *embeds_f16,
                        size_t embeds_len, uint32_t seq_len, uint64_t seed,
                        uint32_t width, uint32_t height, uint32_t frames,
                        int attention, int upscale, void *ctx,
                        fw_progress_cb progress_cb, fw_frame_cb frame_cb,
                        volatile int *cancel_flag, char *err_buf,
                        size_t err_len);

int fw_engine_generate_long(void *handle, const uint16_t *embeds_f16,
                            size_t embeds_len, uint32_t seq_len,
                            uint64_t seed, uint32_t width, uint32_t height,
                            uint32_t frames, uint32_t cache_frames,
                            uint32_t sink_frames, int half_kv, int upscale,
                            void *ctx, fw_progress_cb progress_cb,
                            fw_frame_cb frame_cb, volatile int *cancel_flag,
                            char *err_buf, size_t err_len);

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

#endif /* FASTWAN_ENGINE_RUST_FALLBACK_H */
