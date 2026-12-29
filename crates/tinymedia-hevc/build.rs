use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo::rerun-if-changed=encoder-cfg.txt");
    for configuration in include_str!("encoder-cfg.txt").lines() {
        println!("cargo::rustc-cfg={configuration}");
    }

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo::rerun-if-changed=src/heic/metal_bridge.m");
        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
        let obj = out_dir.join("metal_bridge.o");
        let lib = out_dir.join("libtinymedia_metal.a");
        let arch = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
            Ok("aarch64") => "arm64",
            Ok("x86_64") => "x86_64",
            other => panic!("unsupported macOS arch: {other:?}"),
        };
        let status = Command::new("/usr/bin/clang")
            .args([
                "-c",
                "-O2",
                "-fobjc-arc",
                "-arch",
                arch,
                "-mmacosx-version-min=14.0",
                "src/heic/metal_bridge.m",
                "-o",
            ])
            .arg(&obj)
            .status()
            .expect("failed to invoke /usr/bin/clang for metal_bridge.m");
        assert!(status.success(), "clang failed compiling metal_bridge.m");

        let status = Command::new("/usr/bin/ar")
            .args(["rcs"])
            .arg(&lib)
            .arg(&obj)
            .status()
            .expect("failed to invoke /usr/bin/ar for libtinymedia_metal.a");
        assert!(status.success(), "ar failed archiving libtinymedia_metal.a");

        println!("cargo::rustc-link-search=native={}", out_dir.display());
        println!("cargo::rustc-link-lib=static=tinymedia_metal");
        println!("cargo::rustc-link-lib=framework=Metal");
        println!("cargo::rustc-link-lib=framework=Foundation");
    }
}
