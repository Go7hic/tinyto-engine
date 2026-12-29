"""Zero-dependency Python ctypes binding for Tinyto (libtinyto_ffi)."""

from __future__ import annotations

import ctypes
import operator
import os
import pathlib
import platform
from typing import Optional

__all__ = [
    "TinytoError",
    "enabled_formats",
    "detect_format",
    "optimize_lossless",
    "encode_rgba",
]


class TinytoError(RuntimeError):
    """Raised when Tinyto returns an error status."""


class _TinytoBuffer(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_uint8)),
        ("len", ctypes.c_size_t),
        ("cap", ctypes.c_size_t),
    ]


_EFFORT_MAP = {"fast": 0, "smart": 1, "archive": 2}
_LIB: Optional[ctypes.CDLL] = None


def _default_lib_name() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return "libtinyto_ffi.dylib"
    if sys_name == "Windows":
        return "tinyto_ffi.dll"
    return "libtinyto_ffi.so"


def _load_lib(path: Optional[str] = None) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None and path is None:
        return _LIB
    candidate = path or os.environ.get("TINYTO_FFI_LIB")
    if not candidate:
        here = pathlib.Path(__file__).resolve()
        repo_target = here.parents[3] / "target" / "release" / _default_lib_name()
        candidate = str(repo_target) if repo_target.exists() else _default_lib_name()
    lib = ctypes.CDLL(candidate)
    lib.tinyto_enabled_formats.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.tinyto_enabled_formats.restype = ctypes.c_size_t
    lib.tinyto_detect_format.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.tinyto_detect_format.restype = ctypes.c_char_p
    lib.tinyto_optimize_lossless.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_uint8,
        ctypes.POINTER(_TinytoBuffer),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tinyto_optimize_lossless.restype = ctypes.c_int32
    lib.tinyto_encode_rgba.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint8,
        ctypes.POINTER(_TinytoBuffer),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tinyto_encode_rgba.restype = ctypes.c_int32
    checked_encode = getattr(lib, "tinyto_encode_rgba_checked", None)
    if checked_encode is not None:
        checked_encode.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            *lib.tinyto_encode_rgba.argtypes[1:],
        ]
        checked_encode.restype = ctypes.c_int32
    lib.tinyto_buffer_free.argtypes = [_TinytoBuffer]
    lib.tinyto_buffer_free.restype = None
    if path is None:
        _LIB = lib
    return lib


def enabled_formats(lib_path: Optional[str] = None) -> list[str]:
    lib = _load_lib(lib_path)
    buf = ctypes.create_string_buffer(1024)
    lib.tinyto_enabled_formats(buf, len(buf))
    raw = buf.value.decode("utf-8")
    return [item for item in raw.split(",") if item]


def detect_format(data: bytes, lib_path: Optional[str] = None) -> Optional[str]:
    lib = _load_lib(lib_path)
    res = lib.tinyto_detect_format(data, len(data))
    return res.decode("utf-8") if res else None


def optimize_lossless(
    data: bytes,
    format: Optional[str] = None,
    effort: str = "smart",
    lib_path: Optional[str] = None,
) -> Optional[bytes]:
    """Losslessly optimize `data`. Returns smaller bytes or `None` if already optimal."""
    if effort not in _EFFORT_MAP:
        raise ValueError(f"effort must be one of {list(_EFFORT_MAP)}, got {effort!r}")
    lib = _load_lib(lib_path)
    out = _TinytoBuffer()
    err = ctypes.create_string_buffer(512)
    fmt_c = format.encode("utf-8") if format else None
    rc = lib.tinyto_optimize_lossless(
        data, len(data), fmt_c, _EFFORT_MAP[effort], ctypes.byref(out), err, len(err)
    )
    if rc == 0:
        try:
            return ctypes.string_at(out.data, out.len)
        finally:
            lib.tinyto_buffer_free(out)
    if rc == 1:
        return None
    raise TinytoError(err.value.decode("utf-8", errors="replace") or f"tinyto error code {rc}")


def encode_rgba(
    rgba: bytes,
    width: int,
    height: int,
    format: str,
    quality: int = 80,
    lib_path: Optional[str] = None,
) -> bytes:
    """Encode raw 8-bit straight-alpha RGBA pixels into `format` (`png`, `jpeg`, `webp`, `avif`, `jxl`, `heic`)."""
    width, height = operator.index(width), operator.index(height)
    if not (0 < width <= 0xFFFFFFFF and 0 < height <= 0xFFFFFFFF):
        raise ValueError("width and height must be positive 32-bit unsigned integers")
    rgba_len = bytes.__len__(rgba)
    if rgba_len != width * height * 4:
        raise ValueError("RGBA length must equal width * height * 4")
    lib = _load_lib(lib_path)
    out = _TinytoBuffer()
    err = ctypes.create_string_buffer(512)
    args = (
        width,
        height,
        format.encode("utf-8"),
        max(0, min(100, int(quality))),
        ctypes.byref(out),
        err,
        len(err),
    )
    checked_encode = getattr(lib, "tinyto_encode_rgba_checked", None)
    if checked_encode is None:
        # Older libraries can still be used with the length validated above.
        rc = lib.tinyto_encode_rgba(rgba, *args)
    else:
        rc = checked_encode(rgba, rgba_len, *args)
    if rc == 0:
        try:
            return ctypes.string_at(out.data, out.len)
        finally:
            lib.tinyto_buffer_free(out)
    raise TinytoError(err.value.decode("utf-8", errors="replace") or f"tinyto error code {rc}")
