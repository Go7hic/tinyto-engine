//! C-ABI bindings for `tinyto` usable from C/C++, Python (`ctypes`), Go (`cgo`), Swift, Node, etc.
//!
//! Compile with `--no-default-features --features webp,zstd` to ship a minimal single-format
//! shared or static library, or with default features for the full image + archive set.

use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

use tinyto::{
    detect_format, enabled_formats, encode_rgba, optimize_lossless, Effort, Format, OptimizeError,
};

pub const TINYTO_OK_OPTIMIZED: i32 = 0;
pub const TINYTO_OK_UNCHANGED: i32 = 1;
pub const TINYTO_ERR_INVALID_ARG: i32 = -1;
pub const TINYTO_ERR_UNSUPPORTED: i32 = -2;
pub const TINYTO_ERR_DISABLED: i32 = -3;
pub const TINYTO_ERR_CODEC: i32 = -4;
pub const TINYTO_ERR_PANIC: i32 = -5;

#[repr(C)]
pub struct TinytoBuffer {
    pub data: *mut u8,
    pub len: usize,
    pub cap: usize,
}

impl TinytoBuffer {
    const fn empty() -> Self {
        Self {
            data: ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }

    fn from_vec(mut v: Vec<u8>) -> Self {
        let buf = Self {
            data: v.as_mut_ptr(),
            len: v.len(),
            cap: v.capacity(),
        };
        std::mem::forget(v);
        buf
    }
}

fn write_c_string(msg: &str, out_buf: *mut c_char, out_cap: usize) -> usize {
    let bytes = msg.as_bytes();
    if !out_buf.is_null() && out_cap > 0 {
        let copy_len = bytes.len().min(out_cap - 1);
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, copy_len);
            *out_buf.add(copy_len) = 0;
        }
    }
    bytes.len()
}

/// Writes a NUL-terminated comma-separated list of compiled formats into `out_buf`.
///
/// # Safety
/// If `out_buf` is non-null, it must be valid for writes of `out_cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn tinyto_enabled_formats(out_buf: *mut c_char, out_cap: usize) -> usize {
    let joined = enabled_formats().join(",");
    write_c_string(&joined, out_buf, out_cap)
}

/// Sniffs a format from `input[..input_len]`, returning a static NUL-terminated ASCII string
/// or null if unrecognized.
///
/// # Safety
/// If `input_len > 0`, `input` must point to `input_len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn tinyto_detect_format(input: *const u8, input_len: usize) -> *const c_char {
    if input.is_null() || input_len == 0 || input_len > isize::MAX as usize {
        return ptr::null();
    }
    let slice = std::slice::from_raw_parts(input, input_len);
    let Some(fmt) = detect_format(slice) else {
        return ptr::null();
    };
    match fmt {
        Format::Gif => c"gif".as_ptr(),
        Format::Png => c"png".as_ptr(),
        Format::Jpeg => c"jpeg".as_ptr(),
        Format::Webp => c"webp".as_ptr(),
        Format::Avif => c"avif".as_ptr(),
        Format::Jxl => c"jxl".as_ptr(),
        Format::Tiff => c"tiff".as_ptr(),
        Format::Bmp => c"bmp".as_ptr(),
        Format::Heic => c"heic".as_ptr(),
        Format::Hevc => c"hevc".as_ptr(),
        Format::Brotli => c"brotli".as_ptr(),
        Format::Bzip2 => c"bzip2".as_ptr(),
        Format::Zstd => c"zstd".as_ptr(),
        Format::Xz => c"xz".as_ptr(),
        Format::SevenZip => c"7z".as_ptr(),
    }
}

/// Losslessly optimizes raw bytes for `format_or_null` (NULL = auto-detect).
///
/// # Safety
/// - `input` must point to `input_len` readable bytes.
/// - `out_buf` must be a valid non-null pointer to `TinytoBuffer`.
/// - `format_or_null`, if non-null, must be a valid NUL-terminated C string.
/// - `err_buf`, if non-null, must be writable for `err_cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn tinyto_optimize_lossless(
    input: *const u8,
    input_len: usize,
    format_or_null: *const c_char,
    effort: u8,
    out_buf: *mut TinytoBuffer,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    if out_buf.is_null() {
        write_c_string("out_buf must not be null", err_buf, err_cap);
        return TINYTO_ERR_INVALID_ARG;
    }
    *out_buf = TinytoBuffer::empty();
    if input.is_null() || input_len == 0 || input_len > isize::MAX as usize {
        write_c_string("input must have a valid non-zero length", err_buf, err_cap);
        return TINYTO_ERR_INVALID_ARG;
    }

    let slice = std::slice::from_raw_parts(input, input_len);
    let parsed_format = if format_or_null.is_null() {
        None
    } else {
        match CStr::from_ptr(format_or_null).to_str() {
            Ok(name) if !name.is_empty() => match Format::from_name(name) {
                Some(f) => Some(f),
                None => {
                    write_c_string("unknown format name", err_buf, err_cap);
                    return TINYTO_ERR_UNSUPPORTED;
                }
            },
            Ok(_) => None,
            Err(_) => {
                write_c_string("format name is not valid UTF-8", err_buf, err_cap);
                return TINYTO_ERR_INVALID_ARG;
            }
        }
    };
    let effort = match effort {
        0 => Effort::Fast,
        1 => Effort::Smart,
        2 => Effort::Archive,
        _ => {
            write_c_string("invalid effort (expected 0=Fast, 1=Smart, 2=Archive)", err_buf, err_cap);
            return TINYTO_ERR_INVALID_ARG;
        }
    };

    match catch_unwind(AssertUnwindSafe(|| optimize_lossless(slice, parsed_format, effort))) {
        Ok(Ok(Some(bytes))) => {
            *out_buf = TinytoBuffer::from_vec(bytes);
            TINYTO_OK_OPTIMIZED
        }
        Ok(Ok(None)) => TINYTO_OK_UNCHANGED,
        Ok(Err(OptimizeError::UnsupportedFormat)) => {
            write_c_string("unsupported or unrecognized input format", err_buf, err_cap);
            TINYTO_ERR_UNSUPPORTED
        }
        Ok(Err(OptimizeError::FeatureDisabled(fmt))) => {
            write_c_string(
                &format!("format '{}' is disabled in this build", fmt.as_str()),
                err_buf,
                err_cap,
            );
            TINYTO_ERR_DISABLED
        }
        Ok(Err(OptimizeError::Codec(msg))) => {
            write_c_string(&msg, err_buf, err_cap);
            TINYTO_ERR_CODEC
        }
        Err(_) => {
            write_c_string("internal panic caught at FFI boundary", err_buf, err_cap);
            TINYTO_ERR_PANIC
        }
    }
}

fn rgba_byte_len(width: u32, height: u32) -> Option<usize> {
    (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)
        .filter(|&len| len > 0 && len <= isize::MAX as usize)
}

/// Legacy ABI for callers that provide a buffer of exactly `width * height * 4` bytes.
/// New callers should use [tinyto_encode_rgba_checked].
///
/// # Safety
/// `rgba` must point to `width * height * 4` readable bytes. The pointer requirements
/// for `format`, `out_buf`, and `err_buf` are the same as for [tinyto_encode_rgba_checked].
#[no_mangle]
pub unsafe extern "C" fn tinyto_encode_rgba(
    rgba: *const u8,
    width: u32,
    height: u32,
    format: *const c_char,
    quality: u8,
    out_buf: *mut TinytoBuffer,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    tinyto_encode_rgba_checked(
        rgba,
        rgba_byte_len(width, height).unwrap_or(0),
        width,
        height,
        format,
        quality,
        out_buf,
        err_buf,
        err_cap,
    )
}

/// Encodes raw 8-bit straight-alpha RGBA pixels into `format`
/// at `quality` (`0..=100`, where `100` selects lossless coding where supported).
///
/// # Safety
/// - `rgba` must point to `rgba_len` readable bytes. The length must equal `width * height * 4`.
/// - `format` must be a valid non-null NUL-terminated C string.
/// - `out_buf` must be a valid non-null pointer to `TinytoBuffer`.
/// - `err_buf`, if non-null, must be writable for `err_cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn tinyto_encode_rgba_checked(
    rgba: *const u8,
    rgba_len: usize,
    width: u32,
    height: u32,
    format: *const c_char,
    quality: u8,
    out_buf: *mut TinytoBuffer,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    if out_buf.is_null() {
        write_c_string("out_buf must not be null", err_buf, err_cap);
        return TINYTO_ERR_INVALID_ARG;
    }
    *out_buf = TinytoBuffer::empty();
    if rgba.is_null() || format.is_null() {
        write_c_string("invalid rgba or format pointer", err_buf, err_cap);
        return TINYTO_ERR_INVALID_ARG;
    }
    let Some(byte_len) = rgba_byte_len(width, height) else {
        write_c_string("invalid RGBA dimensions", err_buf, err_cap);
        return TINYTO_ERR_INVALID_ARG;
    };
    if rgba_len != byte_len {
        write_c_string("RGBA length must equal width * height * 4", err_buf, err_cap);
        return TINYTO_ERR_INVALID_ARG;
    }
    let target = match CStr::from_ptr(format).to_str() {
        Ok(name) => match Format::from_name(name) {
            Some(f) => f,
            None => {
                write_c_string("unknown target format", err_buf, err_cap);
                return TINYTO_ERR_UNSUPPORTED;
            }
        },
        Err(_) => {
            write_c_string("format name is not valid UTF-8", err_buf, err_cap);
            return TINYTO_ERR_INVALID_ARG;
        }
    };
    let slice = std::slice::from_raw_parts(rgba, byte_len);
    match catch_unwind(AssertUnwindSafe(|| {
        encode_rgba(slice, width, height, target, quality)
    })) {
        Ok(Ok(bytes)) => {
            *out_buf = TinytoBuffer::from_vec(bytes);
            TINYTO_OK_OPTIMIZED
        }
        Ok(Err(OptimizeError::UnsupportedFormat)) => {
            write_c_string("unsupported target format", err_buf, err_cap);
            TINYTO_ERR_UNSUPPORTED
        }
        Ok(Err(OptimizeError::FeatureDisabled(fmt))) => {
            write_c_string(
                &format!("format '{}' is disabled in this build", fmt.as_str()),
                err_buf,
                err_cap,
            );
            TINYTO_ERR_DISABLED
        }
        Ok(Err(OptimizeError::Codec(msg))) => {
            write_c_string(&msg, err_buf, err_cap);
            TINYTO_ERR_CODEC
        }
        Err(_) => {
            write_c_string("internal panic caught at FFI boundary", err_buf, err_cap);
            TINYTO_ERR_PANIC
        }
    }
}

/// Frees a `TinytoBuffer` previously returned by an encoding or optimization call.
///
/// # Safety
/// `buf` must either be empty or have been produced by this library and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn tinyto_buffer_free(buf: TinytoBuffer) {
    if !buf.data.is_null() && buf.cap > 0 {
        drop(Vec::from_raw_parts(buf.data, buf.len, buf.cap));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_encode_rejects_mismatched_sizes() {
        let rgba = [0; 8];
        let mut out = TinytoBuffer::empty();
        let mut error = [0; 64];
        for (len, width, height) in [(8, 1, 1), (8, 0, 1), (8, u32::MAX, u32::MAX)] {
            let status = unsafe {
                tinyto_encode_rgba_checked(
                    rgba.as_ptr(), len, width, height, c"png".as_ptr(), 100,
                    &mut out, error.as_mut_ptr(), error.len(),
                )
            };
            assert_eq!(status, TINYTO_ERR_INVALID_ARG);
            assert!(out.data.is_null());
            assert_ne!(error[0], 0);
        }
    }

    #[test]
    fn ffi_lists_and_detects_formats() {
        let mut buf = [0 as c_char; 256];
        let len = unsafe { tinyto_enabled_formats(buf.as_mut_ptr(), buf.len()) };
        assert!(len > 0);
        let text = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
        assert!(text.contains("gif") || text.contains("brotli") || text.contains("png"));

        let detected = unsafe { tinyto_detect_format(b"GIF89a1234".as_ptr(), 10) };
        assert!(!detected.is_null());
        assert_eq!(unsafe { CStr::from_ptr(detected) }.to_str().unwrap(), "gif");
    }
}
