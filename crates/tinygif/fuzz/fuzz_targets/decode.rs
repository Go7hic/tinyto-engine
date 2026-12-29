#![no_main]
use libfuzzer_sys::fuzz_target;
use tinygif::{Animation, DecodeLimits};

fuzz_target!(|data: &[u8]| {
    let limits = DecodeLimits::default().max_bytes(4 << 20).max_frames(32);
    if let Ok(source) = Animation::decode(data, limits) {
        let (w, h) = source.canvas();
        assert!(w > 0 && h > 0);
        assert!(source.frame_count() > 0 && source.frame_count() <= 32);
        for index in 0..source.frame_count() {
            let (pixels, delay) = source.frame(index).unwrap();
            assert_eq!(pixels.len(), usize::from(w) * usize::from(h));
            assert!(delay.centiseconds() >= 2);
        }
    }
});
