//! The in-process validator against the `spirv-val` subprocess: same verdicts,
//! and what each costs. (Every module the emitter suite builds is compared
//! too: `emitter::tests::validate` runs both and asserts they agree.)

use std::time::Instant;

use super::{Validity, validate_subprocess, version_of};
use crate::module::{Module, Stage};
use crate::validate_ffi;

fn small_module(stage: Stage) -> Vec<u8> {
    let words = Module::new(stage).finish("main", |b, function| {
        b.return_void();
        b.end_function(function);
    });
    words
}

fn both(spirv: &[u8]) -> Option<(Validity, Validity)> {
    let sub = validate_subprocess(spirv);
    if sub == Validity::Unavailable || !validate_ffi::available() {
        return None; // one side is missing on this machine
    }
    let inproc = validate_ffi::validate(spirv, version_of(spirv)).expect("the library loaded");
    Some((inproc, sub))
}

fn agree(spirv: &[u8], what: &str) -> bool {
    let Some((inproc, sub)) = both(spirv) else {
        return false;
    };
    assert_eq!(
        inproc.reason().is_some(),
        sub.reason().is_some(),
        "{what}: in-process {inproc:?} vs subprocess {sub:?}"
    );
    sub.reason().is_some()
}

fn word_edit(spirv: &[u8], index: usize, new: u32) -> Vec<u8> {
    let mut out = spirv.to_vec();
    out[index * 4..index * 4 + 4].copy_from_slice(&new.to_le_bytes());
    out
}

#[test]
fn valid_modules_agree() {
    for stage in [Stage::Pixel, Stage::Vertex, Stage::Compute] {
        let spirv = small_module(stage);
        if both(&spirv).is_some() {
            assert!(!agree(&spirv, &format!("{stage:?}")), "{stage:?} is valid");
        }
    }
}

#[test]
fn invalid_modules_agree() {
    let valid = small_module(Stage::Pixel);
    if both(&valid).is_none() {
        return;
    }
    let mut invalid = 0;
    let mut total = 0;
    let mut check = |bytes: &[u8], what: String| {
        total += 1;
        if agree(bytes, &what) {
            invalid += 1;
        }
    };
    // Bad magic, truncations (whole words), a version that Vulkan has no env for.
    check(&word_edit(&valid, 0, 0xdead_beef), "bad magic".into());
    for keep in [0usize, 1, 2, 4, 5, valid.len() / 8, valid.len() / 4] {
        check(&valid[..keep * 4], format!("truncated to {keep} words"));
    }
    check(&word_edit(&valid, 1, 0x0001_0000), "SPIR-V 1.0".into());
    check(&word_edit(&valid, 1, 0x0001_0600), "SPIR-V 1.6".into());
    check(&word_edit(&valid, 1, 0x0001_0500), "SPIR-V 1.5".into());
    // Every header and body word replaced by a few hostile values.
    for index in 0..valid.len() / 4 {
        for new in [0, 1, 0xffff_ffff, 0x0004_0000] {
            check(&word_edit(&valid, index, new), format!("word {index} = {new:#x}"));
        }
    }
    println!("{invalid} of {total} mutated modules are invalid; every verdict agrees");
    assert!(invalid > 20, "the mutations must produce invalid modules");
}

/// Every `.spv` in `VICTORY_VALIDATE_CORPUS` (a `VICTORY_EMIT_DUMP` directory)
/// gets the same verdict from both.
#[test]
fn a_dumped_corpus_agrees() {
    let Some(dir) = std::env::var_os("VICTORY_VALIDATE_CORPUS") else {
        return;
    };
    for entry in std::fs::read_dir(dir).expect("the corpus directory") {
        let path = entry.expect("an entry").path();
        if path.extension().is_some_and(|e| e == "spv") {
            let bytes = std::fs::read(&path).expect("a module");
            agree(&bytes, &path.display().to_string());
        }
    }
}

/// Cost per module, both ways: a small one and `VICTORY_VALIDATE_BIG` (a ~1 MB
/// module dumped with `VICTORY_EMIT_DUMP`), when set. Run with `--no-capture`.
#[test]
fn validation_cost_per_module() {
    if both(&small_module(Stage::Pixel)).is_none() {
        return;
    }
    let mut cases = vec![("small".to_owned(), small_module(Stage::Pixel), 200)];
    if let Some(path) = std::env::var_os("VICTORY_VALIDATE_BIG") {
        cases.push(("big".to_owned(), std::fs::read(path).expect("the big module"), 10));
    }
    for (name, spirv, n) in cases {
        let sub = Instant::now();
        for _ in 0..n {
            std::hint::black_box(validate_subprocess(&spirv));
        }
        let sub = sub.elapsed() / n;
        // The first call opens the library and makes this thread's contexts.
        let _ = validate_ffi::validate(&spirv, version_of(&spirv));
        let inproc = Instant::now();
        for _ in 0..n {
            std::hint::black_box(validate_ffi::validate(&spirv, version_of(&spirv)));
        }
        let inproc = inproc.elapsed() / n;
        println!(
            "validate {name} ({} bytes): subprocess {sub:?}, in-process {inproc:?} per module ({:.1}x)",
            spirv.len(),
            sub.as_secs_f64() / inproc.as_secs_f64().max(1e-9)
        );
        agree(&spirv, &name);
    }
}

/// Many threads at once, each with its own contexts.
#[test]
fn threads_validate_independently() {
    if both(&small_module(Stage::Pixel)).is_none() {
        return;
    }
    let valid = small_module(Stage::Pixel);
    let bad = word_edit(&valid, 0, 0);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                for _ in 0..200 {
                    let v = validate_ffi::validate(&valid, version_of(&valid)).unwrap();
                    assert_eq!(v, Validity::Valid);
                    assert!(validate_ffi::validate(&bad, version_of(&bad)).unwrap().reason().is_some());
                }
            });
        }
    });
}
