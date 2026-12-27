//! Fingerprint of the whole translator -- `victory-shader`, `victory-spirv`
//! and `victory-spirv-emit` -- for the SPIR-V cache's folder name
//! (`fast_cache`). The cache was keyed by the container alone, so a module an
//! older emitter wrote was loaded forever: a fix to the emitter reached only
//! the shaders that had never translated. Writes nothing but cargo
//! directives.

use std::path::{Path, PathBuf};

/// A file that only exists under `#[cfg(test)]` (`tests*.rs`, `*_tests.rs`): editing a
/// test must not retranslate the archive (every hot pipeline cold again).
fn test_file(p: &Path) -> bool {
    let name = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    name.starts_with("tests") || name.ends_with("_tests") || name.ends_with("_test")
}

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") && !test_file(&p) {
            out.push(p);
        }
    }
}

// `test_only(path, out)`: modules declared `#[cfg(test)]`, shared with victory-gpu.
include!("build_test_only.rs");

/// FNV-1a, 64 bits: a collision only costs a stale cache, never memory
/// safety, and a fix that changes source changes the hash.
fn fnv(state: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *state ^= u64::from(b);
        *state = state.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // At run time, never `env!`: cargo and sccache reuse a build script another checkout compiled, and `env!` then names that
    // checkout. On 2026-12-26 the fingerprint stood still from 11:11 to 15:00 that way and loads replayed old translations.
    let here = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    println!("cargo:rustc-env=VICTORY_TRANSLATOR_FROM={}", here.display());
    let crates = here.join("..");
    let mut state = 0xcbf2_9ce4_8422_2325u64;
    for name in ["victory-shader", "victory-spirv", "victory-spirv-emit"] {
        let crate_dir = crates.join(name);
        let manifest = crate_dir.join("Cargo.toml");
        let src = crate_dir.join("src");
        println!("cargo:rerun-if-changed={}", src.display());
        let mut list = vec![manifest];
        files(&src, &mut list);
        let mut skip = Vec::new();
        for p in &list {
            if p.extension().is_some_and(|x| x == "rs") {
                test_only(p, &mut skip);
            }
        }
        list.retain(|p| !skip.iter().any(|s| p.starts_with(s)));
        list.sort();
        for p in &list {
            println!("cargo:rerun-if-changed={}", p.display());
            let rel = p
                .strip_prefix(&crates)
                .unwrap_or(p)
                .to_string_lossy()
                .replace('\\', "/");
            fnv(&mut state, rel.as_bytes());
            fnv(&mut state, &std::fs::read(p).unwrap_or_default());
        }
    }
    // The one file of another crate the emitter's output depends on: the device-memory bitmap's
    // layout constants (`emitter/devmem_mark.rs` uses `HEADER_BITMAP_AT`, `BITS_LOG2`,
    // `GRANULE_SHIFT`). The rest of `victory-devmem` changes daily and emits nothing, so it stays out.
    for rel in ["victory-devmem/src/bitmap.rs"] {
        let p = crates.join(rel);
        println!("cargo:rerun-if-changed={}", p.display());
        fnv(&mut state, rel.as_bytes());
        fnv(&mut state, &std::fs::read(&p).unwrap_or_default());
    }
    // `pure_dce` runs in Blood (`emitter/pure_dce_blood.rs`).
    for rel in [
        "victory-blood/src/spirv_dce.rs",
        "../blood/kernels/spirv_dce.blood",
        "victory-blood/src/spirv_scan.rs",
        "../blood/kernels/spirv_scan.blood",
    ] {
        let p = crates.join(rel);
        println!("cargo:rerun-if-changed={}", p.display());
        fnv(&mut state, rel.as_bytes());
        fnv(&mut state, &std::fs::read(&p).unwrap_or_default());
    }
    println!("cargo:rustc-env=VICTORY_TRANSLATOR_HASH={state:016x}");
}
