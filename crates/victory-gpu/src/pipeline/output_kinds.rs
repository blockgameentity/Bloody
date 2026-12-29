//! A pixel module's colour outputs against the numeric class of the attachments a
//! pipeline is made for: a float output into a `*_UINT`/`*_SINT` attachment (or an
//! integer output into a float one) is undefined in Vulkan.
//!
//! The emitter types each output from the container's `PSV0` part
//! (`victory_spirv_emit::psv_rows::color_kind`): every one of the archive's 12,101
//! pixel programs has one, and the 960 with an integer `SV_Target` get a
//! `uvec4`/`ivec4` (`victory-shaders/examples/color_kind_census.rs`, which also
//! checks the passes of a `frame-dump.txt`). What it cannot see is the pass the
//! title draws into. This is the check of that pairing on every pipeline a run
//! makes: counted (`output_kinds.checked`, `output_kinds.mismatch` in
//! `counters-*.json`) and each mismatching (shader, location, format) warned once.
//! It reads the module only; nothing it does changes a module or a key.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

const MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u32 = 15;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_POINTER: u32 = 32;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const DECORATION_LOCATION: u32 = 30;
const EXECUTION_MODEL_FRAGMENT: u32 = 4;
const STORAGE_OUTPUT: u32 = 3;

/// The numeric class of an output or an attachment format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Float,
    Uint,
    Sint,
}

/// The class of Vulkan colour format number `format`: UNORM, SNORM, scaled,
/// SRGB and float formats all take a float output.
pub(crate) fn class(format: i32) -> Kind {
    // `*_UINT` of every colour layout with integer variants; `*_SINT` is the next number.
    const UINT: [i32; 21] =
        [13, 20, 27, 34, 41, 48, 55, 62, 68, 74, 81, 88, 95, 98, 101, 104, 107, 110, 113, 116, 119];
    if UINT.contains(&format) {
        Kind::Uint
    } else if UINT.iter().any(|u| u + 1 == format) {
        Kind::Sint
    } else {
        Kind::Float
    }
}

#[inline]
fn word_at(spirv: &[u8], idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_le_bytes([spirv[off], spirv[off + 1], spirv[off + 2], spirv[off + 3]])
}

/// `(Location, class)` of every `Output` variable of a fragment module that has a
/// `Location` (built-ins such as `FragDepth` have none). A second output at one
/// location (dual-source `Index 1`) is listed too: it blends into the same attachment.
/// Empty for any other module.
pub(crate) fn outputs(spirv: &[u8]) -> Vec<(u32, Kind)> {
    let word_len = spirv.len() / 4;
    if word_len < 5 || word_at(spirv, 0) != MAGIC {
        return Vec::new();
    }
    let mut fragment = false;
    let mut location: FxHashMap<u32, u32> = FxHashMap::default();
    let mut scalar: FxHashMap<u32, Kind> = FxHashMap::default();
    let mut vector: FxHashMap<u32, u32> = FxHashMap::default();
    let mut pointer: FxHashMap<u32, u32> = FxHashMap::default();
    let mut variables: Vec<(u32, u32)> = Vec::new();
    let mut at = 5;
    while at < word_len {
        let header = word_at(spirv, at);
        let len = (header >> 16) as usize;
        if len == 0 || at + len > word_len {
            break;
        }
        match (header & 0xffff, len) {
            (OP_ENTRY_POINT, 3..) => fragment |= word_at(spirv, at + 1) == EXECUTION_MODEL_FRAGMENT,
            (OP_DECORATE, 4..) if word_at(spirv, at + 2) == DECORATION_LOCATION => {
                location.insert(word_at(spirv, at + 1), word_at(spirv, at + 3));
            }
            (OP_TYPE_INT, 4) => {
                scalar.insert(word_at(spirv, at + 1), if word_at(spirv, at + 3) == 0 { Kind::Uint } else { Kind::Sint });
            }
            (OP_TYPE_FLOAT, 3..) => {
                scalar.insert(word_at(spirv, at + 1), Kind::Float);
            }
            (OP_TYPE_VECTOR, 4) => {
                vector.insert(word_at(spirv, at + 1), word_at(spirv, at + 2));
            }
            (OP_TYPE_POINTER, 4) if word_at(spirv, at + 2) == STORAGE_OUTPUT => {
                pointer.insert(word_at(spirv, at + 1), word_at(spirv, at + 3));
            }
            (OP_VARIABLE, 4..) if word_at(spirv, at + 3) == STORAGE_OUTPUT => {
                variables.push((word_at(spirv, at + 1), word_at(spirv, at + 2)));
            }
            _ => {}
        }
        at += len;
    }
    if !fragment {
        return Vec::new();
    }
    let mut out: Vec<(u32, Kind)> = variables
        .iter()
        .filter_map(|&(ty, id)| {
            let at = *location.get(&id)?;
            let pointee = *pointer.get(&ty)?;
            let element = vector.get(&pointee).copied().unwrap_or(pointee);
            Some((at, *scalar.get(&element)?))
        })
        .collect();
    out.sort_unstable_by_key(|o| o.0);
    out
}

/// `(Location, output class, attachment format)` of every output whose class is not
/// its attachment's. A location with no attachment writes nothing and is not listed.
pub(crate) fn mismatches(outputs: &[(u32, Kind)], color: &[i32]) -> Vec<(u32, Kind, i32)> {
    outputs
        .iter()
        .filter_map(|&(at, kind)| {
            let format = *color.get(at as usize)?;
            (class(format) != kind).then_some((at, kind, format))
        })
        .collect()
}

static CHECKED: AtomicU64 = AtomicU64::new(0);
static MISMATCH: AtomicU64 = AtomicU64::new(0);
static REWRITTEN: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("output_kinds.checked".to_owned(), CHECKED.load(Ordering::Relaxed)));
    out.push(("output_kinds.mismatch".to_owned(), MISMATCH.load(Ordering::Relaxed)));
    out.push(("output_kinds.rewritten".to_owned(), REWRITTEN.load(Ordering::Relaxed)));
    out.push(("output_kinds.refused".to_owned(), REFUSED.load(Ordering::Relaxed)));
}

fn rewrite_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_OUTPUT_KINDS_REWRITE").is_none_or(|v| v != "0"))
}

/// Rewrites `spirv` so every attached fragment output matches its attachment's
/// numeric class in `color` via `OpBitcast` (`VICTORY_OUTPUT_KINDS_REWRITE=0`
/// disables). Returns `None` when disabled, when nothing mismatches, or when
/// the rewrite refuses the module (counted in `output_kinds.refused` and warned).
pub(crate) fn rewrite_module(hash: &str, spirv: &[u8], color: &[i32]) -> Option<Vec<u8>> {
    if !rewrite_enabled() {
        return None;
    }
    rewrite_module_with(hash, spirv, color, true)
}

fn rewrite_module_with(hash: &str, spirv: &[u8], color: &[i32], enabled: bool) -> Option<Vec<u8>> {
    if !enabled {
        return None;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    match rewrite::match_attachments(spirv, color) {
        Ok(Some(out)) => {
            let n = REWRITTEN.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                tracing::info!(
                    hash,
                    n,
                    ?color,
                    "output_kinds: rewrote mismatching fragment output(s) via OpBitcast to match attachment class"
                );
            }
            Some(out)
        }
        Ok(None) => None,
        Err(why) => {
            let n = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                tracing::warn!(
                    hash,
                    n,
                    ?color,
                    %why,
                    "output_kinds: refused to rewrite mismatching fragment output(s)"
                );
            }
            None
        }
    }
}

/// Pixel shader hash -> its outputs, read once ([`note`]).
static KINDS: OnceLock<Mutex<FxHashMap<String, Vec<(u32, Kind)>>>> = OnceLock::new();

/// Reads pixel shader `hash`'s outputs from its module, once per hash.
pub(crate) fn note(hash: &str, spirv: &[u8]) {
    let map = KINDS.get_or_init(|| Mutex::new(FxHashMap::default()));
    if map.lock().contains_key(hash) {
        return;
    }
    let kinds = outputs(spirv);
    map.lock().insert(hash.to_owned(), kinds);
}

/// Returns a distinct fragment-part key (`<hash>|ok:<classes>`) when `hash`
/// (noted via [`note`]) has outputs mismatching `color` and rewriting is on.
pub(crate) fn mismatch_part_key(hash: &str, color: &[i32]) -> Option<String> {
    if !rewrite_enabled() {
        return None;
    }
    let kinds = KINDS.get().and_then(|m| m.lock().get(hash).cloned())?;
    if mismatches(&kinds, color).is_empty() {
        return None;
    }
    let mut key = format!("{hash}|ok:");
    for (i, &fmt) in color.iter().enumerate() {
        if i > 0 { key.push(','); }
        key.push(match class(fmt) { Kind::Float => 'F', Kind::Uint => 'U', Kind::Sint => 'S' });
    }
    Some(key)
}

/// Counts a GPL pipeline whose fragment part was rewritten to match `color`.
pub(crate) fn note_rewritten_checked() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    CHECKED.fetch_add(1, Ordering::Relaxed);
}

/// Checks pixel shader `hash` (read by [`note`] before) against a pipeline's
/// attachment formats: counted, and each mismatching (shader, location, format) warned once.
pub(crate) fn check(hash: &str, color: &[i32]) {
    let Some(kinds) = KINDS.get().and_then(|m| m.lock().get(hash).cloned()) else { return };
    check_kinds(hash, &kinds, color);
}

/// [`check`] of the module a whole pipeline is made with (`spirv`, after any
/// per-pipeline rewrite: a dual-source variant has both outputs at `Location 0`).
pub(crate) fn check_module(hash: &str, spirv: &[u8], color: &[i32]) {
    check_kinds(hash, &outputs(spirv), color);
}

fn check_kinds(hash: &str, kinds: &[(u32, Kind)], color: &[i32]) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    CHECKED.fetch_add(1, Ordering::Relaxed);
    let bad = mismatches(kinds, color);
    if bad.is_empty() {
        return;
    }
    MISMATCH.fetch_add(1, Ordering::Relaxed);
    static SAID: OnceLock<Mutex<FxHashSet<(String, u32, i32)>>> = OnceLock::new();
    let said = SAID.get_or_init(|| Mutex::new(FxHashSet::default()));
    for (at, kind, format) in bad {
        if said.lock().insert((hash.to_owned(), at, format)) {
            tracing::warn!(
                hash,
                location = at,
                output = ?kind,
                format,
                attachment = ?class(format),
                "pixel output kind differs from its attachment's (undefined in Vulkan); counted in output_kinds.mismatch"
            );
        }
    }
}

#[path = "output_kinds_rewrite.rs"]
pub(crate) mod rewrite;

#[cfg(test)]
#[path = "output_kinds_tests.rs"]
mod tests;
