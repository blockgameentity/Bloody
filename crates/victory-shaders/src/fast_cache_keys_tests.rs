//! Every switch the translator reads must key the SPIR-V cache folder (or be named here as one
//! that cannot change a module). An unkeyed switch let one process write its modules into the
//! plain folder, which every later run and warm then loaded as if a plain translator had made
//! them; 18 such switches were found unkeyed on 2026-12-12.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

// `test_only(path, out)`: the modules declared `#[cfg(test)]` (shared with `build.rs`).
include!("../build_test_only.rs");

/// Read by the translator, and not a cause of different SPIR-V for the same container.
const NOT_OUTPUT: &[&str] = &[
    // Dumps and traces: files and log lines beside the module.
    // An ignored test reads modules from it.
    "VICTORY_CHECK_SPV_DIR",
    // The same decoded GFX10 instruction stream from Blood and from Rust (`victory_shader::gfx10`).
    "VICTORY_BLOOD_GFX10_DECODE",
    // The same words from Blood and from Rust (`emitter/tests_pure_dce_blood.rs`).
    "VICTORY_BLOOD_SPIRV_DCE",
    "VICTORY_BLOOD_SPIRV_OPT",
    "VICTORY_BLOOD_SPIRV_OPT_V2",
    "VICTORY_BLOOD_SPIRV_OPT_V3",
    "VICTORY_BLOOD_SPIRV_OPT_V4",
    "VICTORY_BLOOD_SPIRV_OPT_V5",
    "VICTORY_BLOOD_SPIRV_OPT_V6",
    "VICTORY_BLOOD_SPIRV_OPT_V7",
    "VICTORY_BLOOD_SPIRV_OPT_V8",
    "VICTORY_BLOOD_SPIRV_OPT_V9",
    "VICTORY_BLOOD_SPIRV_OPT_V10",
    // The same instruction list from Blood and from Rust (`victory_spirv::parse`).
    "VICTORY_BLOOD_SPIRV_SCAN",
    "VICTORY_LICM_TRACE",
    "VICTORY_EMIT_CENSUS",
    "VICTORY_PROLOGUE_STATS",
    "VICTORY_LANE_EXACT_TRACE",
    "VICTORY_LDS_BARRIER_TRACE",
    "VICTORY_TRANSLATE_PHASES",
    "VICTORY_TYPED_UNSWITCH_TRACE",
    "VICTORY_NORM_DUMP",
    "VICTORY_SPIRV_DUMP",
    "VICTORY_STRUCTURED_DUMP",
    "VICTORY_UDIV_WHY",
    // Where `spirv-val` comes from (the validator, not the emitter).
    "VICTORY_SPIRV_INPROCESS",
    "VICTORY_SPIRV_TOOLS_LIB",
    "VICTORY_SPIRV_TOOLS_LIBDIR",
    "VICTORY_SPIRV_VAL",
    // Keyed by `form_suffix` (`-mf`, `-f16`), with the device's own answer.
    "VICTORY_F16",
    "VICTORY_MESH_FALLBACK",
    // Keyed by the `-w<lanes>` suffix.
    "VICTORY_HOST_MAX_WAVE",
    "VICTORY_HOST_WAVE",
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// `"VICTORY_..."` string literals in `text`.
fn switches(text: &str, out: &mut BTreeSet<String>) {
    let mut rest = text;
    while let Some(at) = rest.find("\"VICTORY_") {
        let tail = &rest[at + 1..];
        let end = tail.find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')).unwrap_or(tail.len());
        // A bare `"VICTORY_"` is a prefix (a scan of the environment), not a switch.
        if tail[end..].starts_with('"') && end > "VICTORY_".len() {
            out.insert(tail[..end].to_owned());
        }
        rest = &tail[end..];
    }
}

/// The switches the shipped translator (the three crates `build.rs` fingerprints, without their
/// test-only files and modules) reads.
fn translator_switches() -> BTreeSet<String> {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut found = BTreeSet::new();
    for name in ["victory-shader", "victory-spirv", "victory-spirv-emit"] {
        let mut list = Vec::new();
        rust_files(&crates.join(name).join("src"), &mut list);
        let mut skip = Vec::new();
        for p in &list {
            test_only(p, &mut skip);
        }
        for p in list.iter().filter(|p| !skip.iter().any(|s| p.starts_with(s))) {
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if stem.starts_with("tests") || stem.ends_with("_tests") || stem.ends_with("_test") {
                continue;
            }
            switches(&std::fs::read_to_string(p).unwrap_or_default(), &mut found);
        }
    }
    found
}

#[test]
fn literals_are_found_whole() {
    let mut s = BTreeSet::new();
    switches(r#"flag("VICTORY_A_1") + "VICTORY_B" "VICTORY_c" "VICTORY_D,VICTORY_E" "VICTORY_""#, &mut s);
    assert_eq!(s.into_iter().collect::<Vec<_>>(), ["VICTORY_A_1", "VICTORY_B"]);
}

#[test]
fn every_switch_the_translator_reads_keys_the_folder() {
    let found = translator_switches();
    assert!(found.len() > 20, "the scan found the translator's switches: {found:?}");
    let keyed: BTreeSet<&str> = super::key_vars().iter().chain(super::DEBUG_PROBES).copied().collect();
    let unkeyed: Vec<&String> =
        found.iter().filter(|v| !keyed.contains(v.as_str()) && !NOT_OUTPUT.contains(&v.as_str())).collect();
    assert!(
        unkeyed.is_empty(),
        "read by the translator but not in fast_cache's PROBE_VARS (or NOT_OUTPUT with a reason): {unkeyed:?}"
    );
}

/// A device with `fragmentShaderPixelInterlock` makes POPS programs with it: its modules are a
/// different folder from a device without (`victory_shader::interlock`, `-il`).
#[test]
fn the_interlock_device_bit_keys_the_folder() {
    if !victory_shader::interlock::switch_on() {
        return;
    }
    let with = victory_shader::interlock::with_supported(true, super::form_suffix);
    let without = victory_shader::interlock::with_supported(false, super::form_suffix);
    assert!(with.ends_with("-il"), "{with}");
    assert!(!without.contains("-il"), "{without}");
}
