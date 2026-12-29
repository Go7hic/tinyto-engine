//! Synchronous byte-in/byte-out bindings intended to run inside one Web Worker.
use js_sys::{Object, Reflect, Uint8Array};
use tinygif::{
    Animation, DecodeLimits, Error as EngineError, Fidelity, ModeUsed, Options, Shape, Verdict,
};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

const MAX_INPUT_BYTES: usize = 20 << 20;
const MAX_DECODED_BYTES: u64 = 64 << 20;
const MAX_FRAMES: u32 = 500;
const MAX_WORKING_BYTES: u64 = 384 << 20;

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &str = r#"
export interface CompressionResult {
  bytes: Uint8Array;
  inputBytes: number;
  outputBytes: number;
  width: number;
  height: number;
  frames: number;
  mode: "exact" | "lossy" | "original";
  target: number | null;
  meanScore: number | null;
  worstScore: number | null;
}
export interface CompressionLimits {
  maxInputBytes: number;
  maxDecodedBytes: number;
  maxFrames: number;
  maxWorkingBytes: number;
}
"#;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(typescript_type = "CompressionResult")]
    pub type BrowserResult;
    #[wasm_bindgen(typescript_type = "CompressionLimits")]
    pub type BrowserLimits;
}

struct Failure {
    code: &'static str,
    message: String,
}

impl Failure {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    fn into_js(self) -> JsValue {
        let error = js_sys::Error::new(&self.message);
        error.set_name("TinygifError");
        let _ = Reflect::set(&error, &"code".into(), &self.code.into());
        error.into()
    }
}

struct Encoded {
    bytes: Vec<u8>,
    width: u16,
    height: u16,
    frames: usize,
    mode: &'static str,
    target: Option<f64>,
    scores: Option<(f64, f64)>,
}

fn perform(input: &[u8], target: Option<f64>) -> Result<Encoded, Failure> {
    if input.len() > MAX_INPUT_BYTES {
        return Err(Failure::new(
            "INPUT_TOO_LARGE",
            "GIF input exceeds the 20 MiB limit",
        ));
    }
    if target.is_some_and(|value| !value.is_finite() || !(0.0..=100.0).contains(&value)) {
        return Err(Failure::new(
            "INVALID_TARGET",
            "Quality target must be a finite number from 0 to 100",
        ));
    }
    let source = Animation::decode(
        input,
        DecodeLimits::default()
            .max_bytes(MAX_DECODED_BYTES)
            .max_frames(MAX_FRAMES),
    )
    .map_err(|error| Failure::new("DECODE_FAILED", error.to_string()))?;
    let (width, height) = source.canvas();
    let frames = source.frame_count();
    // SSIMULACRA2 requires an 8x8 canvas; small GIFs use the exact path.
    let fidelity = match target {
        Some(target) if width >= 8 && height >= 8 => Fidelity::perceptual(target),
        _ => Fidelity::Exact,
    };
    let options = Options::new(fidelity)
        .max_bytes(input.len())
        .memory_limit(MAX_WORKING_BYTES);
    let estimate = tinygif::memory_estimate(
        &Shape {
            width,
            height,
            frames: frames as u32,
            input_bytes: input.len() as u64,
        },
        &options,
    );
    if estimate > MAX_WORKING_BYTES {
        return Err(Failure::new(
            "MEMORY_LIMIT",
            "Estimated compression memory exceeds the 384 MiB budget; use a smaller animation",
        ));
    }
    let outcome = match tinygif::encode(&source, &options) {
        Ok(outcome) => Some(outcome),
        Err(EngineError::NotReached { .. }) => None,
        Err(error) => return Err(Failure::new("ENCODE_FAILED", error.to_string())),
    };
    let (bytes, mode, scores) = match outcome {
        Some(outcome) if outcome.bytes.len() < input.len() => {
            let mode = match outcome.mode {
                ModeUsed::Exact => "exact",
                ModeUsed::Rd => "lossy",
                _ => {
                    return Err(Failure::new(
                        "UNSUPPORTED_MODE",
                        "Unknown encoder output mode",
                    ))
                }
            };
            let scores = match outcome.verdict {
                Some(Verdict::Scored { mean, worst, .. }) => Some((mean, worst)),
                _ => None,
            };
            (outcome.bytes, mode, scores)
        }
        _ => (input.to_vec(), "original", None),
    };
    Ok(Encoded {
        bytes,
        width,
        height,
        frames,
        mode,
        target,
        scores,
    })
}

fn property(object: &Object, key: &str, value: JsValue) -> Result<(), JsValue> {
    Reflect::set(object, &key.into(), &value)?;
    Ok(())
}

fn into_browser(encoded: Encoded, input_len: usize) -> Result<BrowserResult, JsValue> {
    let object = Object::new();
    let bytes = Uint8Array::from(encoded.bytes.as_slice());
    property(&object, "inputBytes", (input_len as f64).into())?;
    property(&object, "outputBytes", (encoded.bytes.len() as f64).into())?;
    property(&object, "bytes", bytes.into())?;
    property(&object, "width", encoded.width.into())?;
    property(&object, "height", encoded.height.into())?;
    property(&object, "frames", (encoded.frames as f64).into())?;
    property(&object, "mode", encoded.mode.into())?;
    property(
        &object,
        "target",
        encoded.target.map_or(JsValue::NULL, JsValue::from_f64),
    )?;
    property(
        &object,
        "meanScore",
        encoded.scores.map_or(JsValue::NULL, |s| s.0.into()),
    )?;
    property(
        &object,
        "worstScore",
        encoded.scores.map_or(JsValue::NULL, |s| s.1.into()),
    )?;
    Ok(object.unchecked_into())
}

/// Pixel-exact compression. If no smaller output is found, returns the original bytes.
#[wasm_bindgen(js_name = compressExact)]
pub fn compress_exact(input: &[u8]) -> Result<BrowserResult, JsValue> {
    into_browser(perform(input, None).map_err(Failure::into_js)?, input.len())
}

/// Quality-targeted compression; may select Exact or the original when they win.
#[wasm_bindgen(js_name = compressLossy)]
pub fn compress_lossy(input: &[u8], target: f64) -> Result<BrowserResult, JsValue> {
    into_browser(
        perform(input, Some(target)).map_err(Failure::into_js)?,
        input.len(),
    )
}

/// Caller-visible limits, to check input length before copying it into WebAssembly.
#[wasm_bindgen(js_name = getLimits)]
pub fn get_limits() -> Result<BrowserLimits, JsValue> {
    let object = Object::new();
    for (key, value) in [
        ("maxInputBytes", MAX_INPUT_BYTES as f64),
        ("maxDecodedBytes", MAX_DECODED_BYTES as f64),
        ("maxFrames", MAX_FRAMES as f64),
        ("maxWorkingBytes", MAX_WORKING_BYTES as f64),
    ] {
        property(&object, key, value.into())?;
    }
    Ok(object.unchecked_into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_input_and_targets_return_typed_failures() {
        assert_eq!(
            perform(b"not a GIF", None).err().unwrap().code,
            "DECODE_FAILED"
        );
        for target in [f64::NAN, f64::INFINITY, -1.0, 101.0] {
            assert_eq!(
                perform(b"", Some(target)).err().unwrap().code,
                "INVALID_TARGET"
            );
        }
        assert_eq!(
            perform(&vec![0; MAX_INPUT_BYTES + 1], None)
                .err()
                .unwrap()
                .code,
            "INPUT_TOO_LARGE"
        );
    }

    #[test]
    fn small_lossy_requests_remain_exact_and_no_output_grows() {
        let mut builder = Animation::builder(2, 2);
        builder
            .push_pixels(
                vec![tinygif::Px::opaque(12, 34, 56); 4],
                tinygif::PlayedDelay::from_centiseconds(5),
            )
            .unwrap();
        let source = builder.finish().unwrap();
        let input = tinygif::encode(&source, &Options::new(Fidelity::Exact))
            .unwrap()
            .bytes;
        for target in [None, Some(75.0)] {
            let result = perform(&input, target).ok().unwrap();
            assert!(result.bytes.len() <= input.len());
            assert_ne!(result.mode, "lossy");
            assert!(result.scores.is_none());
            let decoded = Animation::decode(&result.bytes, DecodeLimits::default()).unwrap();
            assert_eq!(decoded.canvas(), (2, 2));
            assert_eq!(decoded.frame(0), source.frame(0));
            assert_eq!(decoded.repeat(), source.repeat());
        }
    }
}
