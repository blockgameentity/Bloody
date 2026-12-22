//! Which ranges of [`super::IMPORTS`] still name the memory of an import that is being retired.
//!
//! An import's memory (`IMPORT_HELD`) is keyed by the start of its range, and a retire frees what it finds under the
//! start of each range it removes. A window cut into an import (a VRAM shadow, a device-local placement) splits it:
//! the head and the tail stay in the table, both naming the one `VkBuffer`, and only the head's start is a key. A remap
//! of the head then freed the buffer while the tail was still bound by it, and the next vertex/index fetch (the
//! primitive distributor, which the pointer guard does not cover) read unmapped device memory:
//! `h3-hair`, Xid 31 `HUBCLIENT_PD` at `0xfff1f000`, the last page of the 3.2 MB import at `0xffc00000`.
//!
//! [`rekey_survivors`] gives the owner a key at every range that still names its buffer, so the memory is freed with
//! the last of them (the owner is an `Arc`: a retire of one key only drops one count). `VICTORY_IMPORT_HEAL=0` = the
//! old retire (counted, not healed).

use std::collections::hash_map::Entry;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::overlay::{Keyed, Map};

/// Retires of a memory some other range still named, and the keys that gave it.
static SURVIVED: AtomicU64 = AtomicU64::new(0);
static KEYS_ADDED: AtomicU64 = AtomicU64::new(0);
/// Retires of a memory some other range still named that were left as they were (`VICTORY_IMPORT_HEAL=0`).
static UNHEALED: AtomicU64 = AtomicU64::new(0);

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_IMPORT_HEAL").is_some_and(|v| v == "0"))
}

/// What a retire of the range `retired` (title `start..end`, device address `device`) found: the ranges left naming
/// its buffer, and how many keys were missing for them (`added`, now present when healing).
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) struct Found {
    pub survivors: usize,
    pub added: usize,
}

/// Every range of `all` that names `buffer` gets a key in `held` for `owner` (a clone), unless it has one.
pub(super) fn rekey_survivors<H: Clone>(all: &Map, held: &mut Keyed<H>, buffer: u64, owner: &H, heal: bool) -> Found {
    let mut found = Found { survivors: 0, added: 0 };
    for (r, &(b, _, _)) in all.iter() {
        if b != buffer {
            continue;
        }
        found.survivors += 1;
        if let Entry::Vacant(slot) = held.entry(r.start) {
            found.added += 1;
            if heal {
                slot.insert(owner.clone());
            }
        }
    }
    found
}

/// One retired import: its owner (freed once nothing names it), the title range removed, its device address and buffer.
pub(super) struct Retired<H> {
    pub owner: H,
    pub range: std::ops::Range<u64>,
    pub device: u64,
    pub buffer: u64,
    pub found: Found,
}

/// Removes every range of `all` over `lo..hi` (a retire takes the whole range, not the part asked for) and answers the
/// ranges and what was keyed under their starts; every owner removed is given a key at each range still naming its buffer
/// (`heal`), so a range cut by a window cannot outlive its memory.
pub(super) fn retire_range<H: Clone>(
    all: &mut Map,
    held: &mut Keyed<H>,
    lo: u64,
    hi: u64,
    buffer_of: impl Fn(&H) -> u64,
    heal: bool,
) -> (Vec<std::ops::Range<u64>>, Vec<Retired<H>>) {
    let ranges: Vec<(std::ops::Range<u64>, u64)> = all.overlapping(&(lo..hi)).map(|(r, &(_, device, _))| (r.clone(), device)).collect();
    for (r, _) in &ranges {
        super::title_stamp::changing(r.clone());
        all.remove(r.clone());
    }
    let mut gone = Vec::new();
    for (r, device) in &ranges {
        if let Some(owner) = held.remove(&r.start) {
            let buffer = buffer_of(&owner);
            let found = rekey_survivors(all, held, buffer, &owner, heal);
            gone.push(Retired { owner, range: r.clone(), device: *device, buffer, found });
        }
    }
    (ranges.into_iter().map(|(r, _)| r).collect(), gone)
}

/// `VICTORY_IMPORT_TRACE=1`: one log line per retired import with its title and device range.
fn trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_IMPORT_TRACE").is_some_and(|v| v == "1"))
}

/// `VICTORY_IMPORT_TRACE=1`: an import made (title range -> device range), to read beside the retire lines.
pub(super) fn made(base: u64, span: u64, device: u64) {
    if trace() {
        tracing::info!(
            title = format_args!("{base:#x}..{:#x}", base + span),
            device = format_args!("{device:#x}..{:#x}", device + span),
            "import-make|a title import is made"
        );
    }
}

/// Counts and says what a retire found (the first few, then at powers of two). `range` is the title range removed.
pub(super) fn note(range: (u64, u64), device: u64, buffer: u64, found: Found, heal: bool) {
    if trace() {
        // Every retire with its device range: a GPU fault address (`Xid 31 @ 0x...`) is matched to the import it was in.
        tracing::info!(
            title = format_args!("{:#x}..{:#x}", range.0, range.1),
            device = format_args!("{device:#x}..{:#x}", device + (range.1 - range.0)),
            buffer = format_args!("{buffer:#x}"),
            survivors = found.survivors,
            "import-retire|a title import is retired (freed once the GPU is past the margin)"
        );
    }
    if found.survivors == 0 {
        return;
    }
    let n = SURVIVED.fetch_add(1, Relaxed) + 1;
    if found.added == 0 {
        return;
    }
    KEYS_ADDED.fetch_add(found.added as u64, Relaxed);
    if !heal {
        UNHEALED.fetch_add(1, Relaxed);
    }
    if n <= 16 || n.is_power_of_two() {
        tracing::warn!(
            retired = format_args!("{:#x}..{:#x}", range.0, range.1),
            device = format_args!("{device:#x}"),
            buffer = format_args!("{buffer:#x}"),
            survivors = found.survivors,
            unkeyed = found.added,
            healed = heal,
            n,
            "a retired import's memory is still named by other ranges (a window cut it): {}",
            if heal { "kept alive for them" } else { "freed under them (VICTORY_IMPORT_HEAL=0)" }
        );
    }
}

/// Fields of the counters dump.
pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("import_heal.retires_with_survivors".into(), SURVIVED.load(Relaxed)));
    out.push(("import_heal.keys_added".into(), KEYS_ADDED.load(Relaxed)));
    out.push(("import_heal.unhealed".into(), UNHEALED.load(Relaxed)));
}

pub(super) fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(counts));
}

#[cfg(test)]
#[path = "import_heal_tests.rs"]
mod tests;
