//! Modular WebAssembly bindings for Tinyto.
//!
//! Build with only the formats you need for minimal browser bundle size:
//! ```sh
//! wasm-pack build --release --target web -- --no-default-features --features webp,jpeg
//! ```

use tinyto::{
    convert_lossless, detect_format, enabled_formats, encode_rgba, optimize_lossless, Effort,
    Format,
};
use wasm_bindgen::prelude::*;

/// Returns comma-separated format names compiled into this WASM module.
#[wasm_bindgen(js_name = enabledFormats)]
pub fn wasm_enabled_formats() -> String {
    enabled_formats().join(",")
}

/// Detects the input format name from raw bytes (returns `undefined` if unrecognized).
#[wasm_bindgen(js_name = detectFormat)]
pub fn wasm_detect_format(input: &[u8]) -> Option<String> {
    detect_format(input).map(|f| f.as_str().to_string())
}

/// Losslessly optimizes raw bytes. Returns a `Uint8Array` of the smaller result, or
/// `undefined` when the input is already optimal for the selected effort (`"fast"`,
/// `"smart"`, or `"archive"`).
#[wasm_bindgen(js_name = optimizeLossless)]
pub fn wasm_optimize_lossless(
    input: &[u8],
    format: Option<String>,
    effort: Option<String>,
) -> Result<Option<Vec<u8>>, JsValue> {
    let parsed_format = match format.as_deref() {
        None | Some("") | Some("auto") => None,
        Some(name) => Some(
            Format::from_name(name)
                .ok_or_else(|| JsValue::from_str(&format!("unsupported format: {name}")))?,
        ),
    };
    let parsed_effort = match effort.as_deref() {
        Some("fast") => Effort::Fast,
        None | Some("") | Some("smart") => Effort::Smart,
        Some("archive") => Effort::Archive,
        Some(other) => {
            return Err(JsValue::from_str(&format!(
                "invalid effort '{other}' (expected fast|smart|archive)"
            )));
        }
    };
    optimize_lossless(input, parsed_format, parsed_effort)
        .map_err(|err| JsValue::from_str(&err.to_string()))
}

/// Converts from the file's stored samples to a supported lossless format.
#[wasm_bindgen(js_name = convertLossless)]
pub fn wasm_convert_lossless(input: &[u8], format: &str) -> Result<Vec<u8>, JsValue> {
    let target = Format::from_name(format)
        .ok_or_else(|| JsValue::from_str(&format!("unsupported format: {format}")))?;
    convert_lossless(input, target).map_err(|err| JsValue::from_str(&err.to_string()))
}

/// Encodes raw 8-bit straight-alpha RGBA pixels (`width * height * 4` bytes) into `format`
/// (`"png"`, `"jpeg"`, `"webp"`, `"avif"`, `"jxl"`) at `quality` (`0..=100`, `100` = lossless).
#[wasm_bindgen(js_name = encodeRgba)]
pub fn wasm_encode_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    format: &str,
    quality: u8,
) -> Result<Vec<u8>, JsValue> {
    let target = Format::from_name(format)
        .ok_or_else(|| JsValue::from_str(&format!("unsupported format: {format}")))?;
    encode_rgba(rgba, width, height, target, quality)
        .map_err(|err| JsValue::from_str(&err.to_string()))
}
