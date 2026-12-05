//! What the emitter must never do: answer `Ok(empty)` for a failure.

use std::collections::HashMap;

use super::*;

/// A minimal DXBC header, so `split` and `Container::parse` have something real
/// to agree about.
fn container(total: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; total];
    bytes[0..4].copy_from_slice(b"DXBC");
    bytes[0x18..0x1C].copy_from_slice(&(total as u32).to_le_bytes());
    bytes[0x1C..0x20].copy_from_slice(&0u32.to_le_bytes());
    bytes
}

#[test]
fn a_switch_value_changes_the_key_and_its_absence_is_its_own_value() {
    let unset: HashMap<String, String> = HashMap::new();
    let mut on: HashMap<String, String> = HashMap::new();
    on.insert("VICTORY_WAVE_WIDE".into(), "1".into());
    let mut off: HashMap<String, String> = HashMap::new();
    off.insert("VICTORY_WAVE_WIDE".into(), "0".into());

    let base = key_of(&unset, None);
    assert_ne!(
        base,
        key_of(&on, None),
        "an unset switch is not the same as 1"
    );
    assert_ne!(
        base,
        key_of(&off, None),
        "an unset switch is not the same as 0"
    );
    assert_ne!(key_of(&on, None), key_of(&off, None), "1 and 0 differ");
    assert_eq!(base, key_of(&unset, None));
}

#[test]
fn the_adapter_is_part_of_the_key() {
    let vars = HashMap::new();
    assert_ne!(
        key_of(&vars, Some("NVIDIA GeForce RTX 4090")),
        key_of(&vars, Some("AMD Radeon RX 7900 XTX")),
        "a translation for one adapter is not another's"
    );
    assert_ne!(key_of(&vars, None), key_of(&vars, Some("llvmpipe")));
}

#[test]
fn an_unrelated_variable_does_not_move_the_key() {
    let mut unrelated: HashMap<String, String> = HashMap::new();
    unrelated.insert("PATH".into(), "/usr/bin".into());
    unrelated.insert("VICTORY_UNRELATED".into(), "1".into());
    assert_eq!(key_of(&HashMap::new(), None), key_of(&unrelated, None));
}

#[test]
fn every_keyed_switch_is_named_once() {
    let mut seen = std::collections::BTreeSet::new();
    for name in KEYED {
        assert!(
            name.starts_with("VICTORY_"),
            "{name} is not a VICTORY_ switch"
        );
        assert!(seen.insert(*name), "{name} is listed twice");
    }
    assert!(
        seen.len() >= 30,
        "the list covers the translator's switches"
    );
}

#[test]
fn the_cache_id_is_the_one_the_runtime_uses() {
    let emitter = Emitter::new();
    // The runtime's shader cache names its converter `shader.spirv`; a
    // different id here would write entries nothing ever reads.
    assert_eq!(emitter.id(), "shader.spirv");
    assert!(emitter.version() >= 1);
    assert_eq!(
        emitter.key(),
        Emitter::new().key(),
        "stable within a process"
    );
}

#[test]
fn a_file_with_no_container_has_no_modules_and_is_not_a_refusal() {
    let emitter = Emitter::new();
    let modules = emitter
        .translate(std::path::Path::new("/data/pak"), b"not a shader container")
        .expect("no shader here, not a refusal");
    assert!(modules.is_empty());
    assert!(
        emitter
            .translate(std::path::Path::new("/data/empty"), b"")
            .unwrap()
            .is_empty()
    );
    // And it splits to nothing, so the walk records `Empty` for it.
    assert!(emitter.split(b"not a shader container").unwrap().is_empty());
    assert!(emitter.split(b"").unwrap().is_empty());
}

#[test]
fn a_malformed_container_is_a_refusal_not_an_empty_answer() {
    let emitter = Emitter::new();
    // `DXBC` but a total size that cannot be right: a container we could not
    // read, which is exactly what a refusal is for.
    let mut bad = container(0x40);
    bad[0x18..0x1C].copy_from_slice(&0u32.to_le_bytes());
    let error = emitter
        .translate(std::path::Path::new("/data/bad"), &bad)
        .expect_err("a container we cannot parse is a refusal");
    assert!(
        error.contains("malformed container"),
        "the reason names what went wrong: {error}"
    );
    // A container with no DXIL part is the same: a container we could not
    // translate, not a file with no shader in it.
    let empty = container(0x40);
    let error = emitter
        .translate(std::path::Path::new("/data/nodxil"), &empty)
        .expect_err("no DXIL part is a refusal");
    assert!(error.contains("DXIL"), "{error}");
}

#[test]
fn split_walks_a_concatenation_and_stops_at_a_bad_size() {
    let first = container(0x40);
    let second = container(0x80);
    let mut bytes = first.clone();
    bytes.extend_from_slice(&second);
    let parts = split(&bytes).expect("two containers");
    assert_eq!(parts.len(), 2, "two containers back to back");
    assert_eq!(parts[0].len(), 0x40);
    assert_eq!(parts[1].len(), 0x80);
    // A zero total size must not loop, and must not pass: a container that
    // states an impossible size is one we could not read.
    let mut bad = container(0x40);
    bad[0x18..0x1C].copy_from_slice(&0u32.to_le_bytes());
    assert!(split(&bad).is_err(), "an impossible size is a refusal");
    // A container that claims more bytes than the file holds is the same kind
    // of failure, and names the number.
    let mut short = container(0x40);
    short[0x18..0x1C].copy_from_slice(&0x1000u32.to_le_bytes());
    let error = split(&short).expect_err("a size past the end is a refusal");
    assert!(error.contains("4096"), "{error}");
    // A file cut off inside a header is a refusal too, not an empty answer.
    let mut cut = container(0x40);
    cut.truncate(0x10);
    assert!(split(&cut).is_err(), "a truncated header is a refusal");
    // Trailing bytes that are not a container are left alone: a package may
    // hold an index after its shaders.
    let mut trailing = container(0x40);
    trailing.extend_from_slice(b"junk");
    assert_eq!(split(&trailing).expect("one container").len(), 1);
    // A file that never claimed to be one holds nothing.
    assert!(split(b"not a shader container").unwrap().is_empty());
}
