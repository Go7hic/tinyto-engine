#![no_main]
use libfuzzer_sys::fuzz_target;
use tinygif::{Animation, Compat, DecodeLimits, Error, Fidelity, Options};

fuzz_target!(|data: &[u8]| {
    let Ok(source) = Animation::decode(
        data,
        DecodeLimits::default().max_bytes(1 << 20).max_frames(8),
    ) else {
        return;
    };
    let (w, h) = source.canvas();
    if usize::from(w) * usize::from(h) > 4096 {
        return;
    }
    for compat in [Compat::Default, Compat::Conservative] {
        match tinygif::encode(
            &source,
            &Options::new(Fidelity::Exact)
                .compat(compat)
                .memory_limit(64 << 20),
        ) {
            Ok(output) => {
                let decoded = Animation::decode(
                    &output.bytes,
                    DecodeLimits::default().max_bytes(4 << 20).max_frames(16),
                )
                .unwrap();
                assert_eq!(decoded.canvas(), source.canvas());
                assert_eq!(decoded.repeat(), source.repeat());
                let duration = |a: &Animation| {
                    (0..a.frame_count())
                        .map(|i| u64::from(a.frame(i).unwrap().1.centiseconds()))
                        .sum::<u64>()
                };
                assert_eq!(duration(&decoded), duration(&source));
            }
            Err(Error::Internal(why)) => panic!("encoder invariant: {why}"),
            Err(_) => {}
        }
    }
});
