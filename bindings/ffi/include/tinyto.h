#ifndef TINYTO_H
#define TINYTO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Owned output buffer returned by Tinyto FFI functions. Must be released with tinyto_buffer_free. */
typedef struct TinytoBuffer {
    uint8_t *data;
    size_t len;
    size_t cap;
} TinytoBuffer;

/** Effort levels for tinyto_optimize_lossless. */
enum TinytoEffort {
    TINYTO_EFFORT_FAST = 0,
    TINYTO_EFFORT_SMART = 1,
    TINYTO_EFFORT_ARCHIVE = 2
};

/** Status codes returned by tinyto_optimize_lossless. */
enum TinytoStatus {
    TINYTO_OK_OPTIMIZED = 0,       /* Strictly smaller output written to out_buf */
    TINYTO_OK_UNCHANGED = 1,       /* Input already optimal; out_buf left empty */
    TINYTO_ERR_INVALID_ARG = -1,   /* Null pointer or invalid parameter */
    TINYTO_ERR_UNSUPPORTED = -2,   /* Unrecognized or unsupported format */
    TINYTO_ERR_DISABLED = -3,      /* Format feature not compiled into this library */
    TINYTO_ERR_CODEC = -4,         /* Codec decode/encode error (details in err_buf) */
    TINYTO_ERR_PANIC = -5          /* Caught internal panic */
};

/**
 * Writes a NUL-terminated comma-separated list of format names compiled into this library
 * (e.g. "gif,png,jpeg,webp,brotli,zstd") into out_buf.
 * Returns the full byte length (excluding NUL) needed.
 */
size_t tinyto_enabled_formats(char *out_buf, size_t out_cap);

/**
 * Sniffs the format name from raw bytes (returns a static NUL-terminated string like "jpeg",
 * "png", "gif", "webp", "zstd", "xz", "7z", "bzip2", or NULL if unrecognized).
 */
const char *tinyto_detect_format(const uint8_t *input, size_t input_len);

/**
 * Losslessly optimizes raw bytes for format_or_null (NULL = auto-detect from magic header).
 * On TINYTO_OK_OPTIMIZED (0), out_buf holds a heap buffer that the caller must release via
 * tinyto_buffer_free. On error (< 0), writes a NUL-terminated diagnostic to err_buf if provided.
 */
int32_t tinyto_optimize_lossless(
    const uint8_t *input,
    size_t input_len,
    const char *format_or_null,
    uint8_t effort,
    TinytoBuffer *out_buf,
    char *err_buf,
    size_t err_cap
);

/**
 * Legacy ABI. The caller must provide width * height * 4 readable bytes at rgba.
 * New callers should use tinyto_encode_rgba_checked.
 * Encodes raw 8-bit straight-alpha RGBA pixels into target format
 * ("png", "jpeg", "webp", "avif", "jxl", "heic") at quality 0..=100 (100 = lossless where supported).
 * On TINYTO_OK_OPTIMIZED (0), out_buf holds a heap buffer to free with tinyto_buffer_free.
 */
int32_t tinyto_encode_rgba(
    const uint8_t *rgba,
    uint32_t width,
    uint32_t height,
    const char *format,
    uint8_t quality,
    TinytoBuffer *out_buf,
    char *err_buf,
    size_t err_cap
);

/**
 * Same encoding as tinyto_encode_rgba, with an explicit input length. rgba must point to
 * rgba_len readable bytes. A length other than width * height * 4 is rejected before use.
 */
int32_t tinyto_encode_rgba_checked(
    const uint8_t *rgba,
    size_t rgba_len,
    uint32_t width,
    uint32_t height,
    const char *format,
    uint8_t quality,
    TinytoBuffer *out_buf,
    char *err_buf,
    size_t err_cap
);

/** Frees a TinytoBuffer allocated by an encoding or optimization call. */
void tinyto_buffer_free(TinytoBuffer buf);

#ifdef __cplusplus
}
#endif

#endif /* TINYTO_H */
