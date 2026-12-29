// Package tinyto provides cgo bindings for libtinyto_ffi.
//
// Build libtinyto_ffi first (full or single-format):
//
//	cargo build --release -p tinyto-ffi
//	# or single-format:
//	cargo build --release -p tinyto-ffi --no-default-features --features webp,zstd
package tinyto

/*
#cgo CFLAGS: -I${SRCDIR}/../ffi/include
#cgo LDFLAGS: -L${SRCDIR}/../../target/release -ltinyto_ffi
#include <stdlib.h>
#include "tinyto.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"strings"
	"unsafe"
)

// Effort selects optimization search depth.
type Effort uint8

const (
	EffortFast    Effort = 0
	EffortSmart   Effort = 1
	EffortArchive Effort = 2
)

// EnabledFormats returns the format names compiled into libtinyto_ffi.
func EnabledFormats() []string {
	var buf [1024]C.char
	n := C.tinyto_enabled_formats(&buf[0], C.size_t(len(buf)))
	if n == 0 {
		return nil
	}
	raw := C.GoString(&buf[0])
	return strings.Split(raw, ",")
}

// DetectFormat sniffs the format name from magic headers, or "" if unrecognized.
func DetectFormat(input []byte) string {
	if len(input) == 0 {
		return ""
	}
	ptr := C.tinyto_detect_format((*C.uint8_t)(unsafe.Pointer(&input[0])), C.size_t(len(input)))
	if ptr == nil {
		return ""
	}
	return C.GoString(ptr)
}

// OptimizeLossless losslessly optimizes input. Returns (bytes, true, nil) when strictly smaller,
// or (nil, false, nil) when input is already optimal. Pass format="" to auto-detect.
func OptimizeLossless(input []byte, format string, effort Effort) ([]byte, bool, error) {
	if len(input) == 0 {
		return nil, false, errors.New("input is empty")
	}
	var cFmt *C.char
	if format != "" {
		cFmt = C.CString(format)
		defer C.free(unsafe.Pointer(cFmt))
	}
	var out C.TinytoBuffer
	var errBuf [512]C.char
	rc := C.tinyto_optimize_lossless(
		(*C.uint8_t)(unsafe.Pointer(&input[0])),
		C.size_t(len(input)),
		cFmt,
		C.uint8_t(effort),
		&out,
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	switch rc {
	case C.TINYTO_OK_OPTIMIZED:
		defer C.tinyto_buffer_free(out)
		return C.GoBytes(unsafe.Pointer(out.data), C.int(out.len)), true, nil
	case C.TINYTO_OK_UNCHANGED:
		return nil, false, nil
	default:
		msg := C.GoString(&errBuf[0])
		if msg == "" {
			msg = fmt.Sprintf("tinyto error code %d", int(rc))
		}
		return nil, false, errors.New(msg)
	}
}

// EncodeRGBA encodes straight-alpha RGBA8 pixels into target format ("png", "jpeg", "webp",
// "avif", "jxl", "heic") at quality 0..=100 (100 = lossless where supported).
func EncodeRGBA(rgba []byte, width, height uint32, format string, quality uint8) ([]byte, error) {
	if width == 0 || height == 0 || len(rgba)%4 != 0 ||
		uint64(len(rgba)/4) != uint64(width)*uint64(height) {
		return nil, errors.New("RGBA length must equal width * height * 4 with positive dimensions")
	}
	cFmt := C.CString(format)
	defer C.free(unsafe.Pointer(cFmt))
	var out C.TinytoBuffer
	var errBuf [512]C.char
	rc := C.tinyto_encode_rgba_checked(
		(*C.uint8_t)(unsafe.Pointer(&rgba[0])),
		C.size_t(len(rgba)),
		C.uint32_t(width),
		C.uint32_t(height),
		cFmt,
		C.uint8_t(quality),
		&out,
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	if rc == C.TINYTO_OK_OPTIMIZED {
		defer C.tinyto_buffer_free(out)
		return C.GoBytes(unsafe.Pointer(out.data), C.int(out.len)), nil
	}
	msg := C.GoString(&errBuf[0])
	if msg == "" {
		msg = fmt.Sprintf("tinyto error code %d", int(rc))
	}
	return nil, errors.New(msg)
}
