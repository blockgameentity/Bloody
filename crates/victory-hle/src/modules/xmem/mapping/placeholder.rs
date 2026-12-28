//! Windows placeholders over `mmap`: `MEM_RESERVE_PLACEHOLDER`, its split and coalesce
//! (`VirtualFree` with `MEM_PRESERVE_PLACEHOLDER` / `MEM_COALESCE_PLACEHOLDERS`) and
//! `MEM_REPLACE_PLACEHOLDER`.
//!
//! The title carves its GPU arenas this way (`game_scarlett_master.exe+0x1e86440`): one
//! `XMemVirtualAlloc(NULL, total, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, 7, PAGE_NOACCESS)`, four
//! `VirtualFree(piece, size, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)` splits, then
//! `XMemVirtualAlloc(piece, size, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | 64 KiB pages, ..)` per
//! piece. The split used to `munmap` the whole reservation and the replace re-reserved each piece
//! with `MAP_FIXED_NOREPLACE`: between the two any other `mmap` of the process (driver, mimalloc,
//! imports, thread stacks, other guest threads) could land in the gap, and the replace failed or a
//! piece lost its place.
//!
//! Here a placeholder is a `PROT_NONE` (`MAP_NORESERVE`) mapping that is **never unmapped while it
//! is one**: a split or a coalesce only changes [`MAPPINGS`]; a replace maps the piece `MAP_FIXED`
//! over our own `PROT_NONE` pages (one atomic host call, no gap); a preserve-release of a replaced
//! piece maps `PROT_NONE` back over it the same way. Only a plain `MEM_RELEASE` gives the address
//! space back. `VICTORY_PLACEHOLDER=0` is the old behaviour.

use std::ffi::c_void;

use super::super::{MAPPINGS, Mapping, PAGE_NOACCESS, State, alias, maps_write, readable};

/// `VirtualFree`: merge adjacent placeholders.
pub(super) const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
/// `VirtualFree`: split a placeholder, or turn a replaced reservation back into one.
pub(super) const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;
/// `VirtualAlloc`: a reservation in place of a placeholder.
pub(super) const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
/// `VirtualAlloc`: make a placeholder.
pub(super) const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;

/// Pieces are whole host pages.
const HOST_PAGE: usize = 4096;

/// On unless `VICTORY_PLACEHOLDER=0`.
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_PLACEHOLDER").is_some_and(|v| v == "0"))
}

/// What a placeholder `VirtualFree` did.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Freed {
    /// Done, as Windows would.
    Done,
    /// Refused, as Windows would (not a placeholder, a range across pieces, ...).
    Refused(&'static str),
    /// No mapping of this module holds the address.
    NotMine,
}

/// The mapping holding `address`: its base and record.
fn holding(maps: &std::collections::BTreeMap<usize, Mapping>, address: usize) -> Option<(usize, Mapping)> {
    let (&base, &mapping) = maps.range(..=address).next_back()?;
    (address < base + mapping.size).then_some((base, mapping))
}

/// `[address, address + size)` cut out of the placeholder `(base, mapping)` holding it: the head
/// and tail stay placeholders, the middle is entered as `middle`. Books only.
fn cut(
    maps: &mut std::collections::BTreeMap<usize, Mapping>,
    base: usize,
    mapping: Mapping,
    address: usize,
    size: usize,
    middle: Mapping,
) {
    let end = address + size;
    let limit = base + mapping.size;
    if address > base {
        maps.insert(base, Mapping { size: address - base, ..mapping });
    }
    maps.insert(address, middle);
    if end < limit {
        maps.insert(end, Mapping { size: limit - end, ..mapping });
    }
}

/// `VirtualFree(address, size, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)`: inside a placeholder,
/// `[address, address + size)` becomes a placeholder of its own (the host mapping is untouched);
/// the whole of a replaced reservation (size 0 or its size) becomes a placeholder again.
pub(super) fn preserve(address: usize, size: usize) -> Freed {
    let mut maps = maps_write();
    let Some((base, mapping)) = holding(&maps, address) else {
        return Freed::NotMine;
    };
    match mapping.state {
        State::Placeholder => {
            if size == 0 || !address.is_multiple_of(HOST_PAGE) || !size.is_multiple_of(HOST_PAGE) {
                return Freed::Refused("a split needs a non-zero, page-aligned range");
            }
            if address.checked_add(size).is_none_or(|end| end > base + mapping.size) {
                return Freed::Refused("a split range runs past its placeholder");
            }
            cut(&mut maps, base, mapping, address, size, Mapping { size, ..mapping });
            Freed::Done
        }
        State::Replaced if address == base && (size == 0 || size == mapping.size) => {
            let len = mapping.size;
            // Physical pages shown there leave the page books first (their backing keeps the
            // bytes; the pages stay mapped and readable until the swap). Outside our lock: the
            // books tell the GPU side, which may ask the readable probe (it reads `MAPPINGS`).
            drop(maps);
            alias::forget(base, len);
            let mut maps = maps_write();
            if maps.get(&base) != Some(&mapping) {
                return Freed::Refused("the reservation changed during its release");
            }
            // The books, then the hole, then the pages swapped for `PROT_NONE` in one host call
            // under the lock: the range is never unmapped, so no other mapping lands in it.
            maps.insert(base, Mapping { size: len, protection: PAGE_NOACCESS, state: State::Placeholder });
            readable::none(base, len);
            let swapped = map_placeholder(base, len);
            drop(maps);
            // After the swap: an import made over the old pages meanwhile is retired.
            victory_gpu::remap::memory_remapped(base as u64, len as u64);
            victory_gpu::counters::memory::released(base as u64);
            if !swapped {
                tracing::warn!(
                    at = format_args!("{base:#x}"),
                    len,
                    errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0),
                    "MEM_PRESERVE_PLACEHOLDER: PROT_NONE remap failed (the pages stay as they were)"
                );
            }
            Freed::Done
        }
        State::Replaced => Freed::Refused("only a whole replaced reservation turns back into a placeholder"),
        State::Plain => Freed::Refused("not a placeholder"),
    }
}

/// `VirtualFree(address, size, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS)`: the placeholders that
/// exactly tile `[address, address + size)` become one. Books only.
pub(super) fn coalesce(address: usize, size: usize) -> Freed {
    let mut maps = maps_write();
    let Some(&first) = maps.get(&address) else {
        return match holding(&maps, address) {
            Some(_) => Freed::Refused("a coalesce starts inside a placeholder"),
            None => Freed::NotMine,
        };
    };
    let Some(end) = address.checked_add(size).filter(|_| size != 0) else {
        return Freed::Refused("a coalesce needs a non-zero range");
    };
    let mut at = address;
    while at < end {
        match maps.get(&at) {
            Some(m) if m.state == State::Placeholder => at += m.size,
            _ => return Freed::Refused("a coalesce range is not placeholders end to end"),
        }
    }
    if at != end {
        return Freed::Refused("a coalesce range ends inside a placeholder");
    }
    let pieces: Vec<usize> = maps.range(address + 1..end).map(|(&b, _)| b).collect();
    for b in pieces {
        maps.remove(&b);
    }
    maps.insert(address, Mapping { size, ..first });
    Freed::Done
}

/// What [`replace`] did.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Replaced {
    /// No placeholder holds the address: the caller maps as for any address.
    NotPlaceholder,
    /// Refused (the range runs past its placeholder, or the host refused the mapping).
    Refused,
    /// Mapped at the address; the caller records it as [`State::Replaced`].
    Mapped,
}

/// `XMemVirtualAlloc(address, size, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER, ..)`: maps
/// `[address, address + size)` with `protection` and `flags` (anonymous, private) `MAP_FIXED`
/// over the placeholder's own `PROT_NONE` pages, so the range is never unmapped. Windows wants the
/// range to be one whole placeholder; a range inside a bigger one is cut out of it first. The
/// caller's [`record`](super::record) enters the result (it replaces the entry made here).
pub(super) fn replace(address: usize, size: usize, protection: libc::c_int, flags: libc::c_int) -> Replaced {
    let mut maps = maps_write();
    let Some((base, mapping)) = holding(&maps, address) else {
        return Replaced::NotPlaceholder;
    };
    if mapping.state != State::Placeholder {
        return Replaced::NotPlaceholder;
    }
    if !address.is_multiple_of(HOST_PAGE) || address.checked_add(size).is_none_or(|end| end > base + mapping.size) {
        return Replaced::Refused;
    }
    let flags = (flags & !libc::MAP_FIXED_NOREPLACE) | libc::MAP_FIXED;
    // SAFETY: pages of our own placeholder (checked above, under the lock that guards it), which
    // nothing reads: the mapping replaces them atomically.
    let mapped = unsafe { libc::mmap(address as *mut c_void, size, protection, flags, -1, 0) };
    if mapped == libc::MAP_FAILED {
        tracing::warn!(
            at = format_args!("{address:#x}"),
            size,
            errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0),
            "MEM_REPLACE_PLACEHOLDER: mmap failed"
        );
        return Replaced::Refused;
    }
    let middle = Mapping { size, protection: mapping.protection, state: State::Replaced };
    cut(&mut maps, base, mapping, address, size, middle);
    Replaced::Mapped
}

/// `[at, at + len)` as placeholder pages: `PROT_NONE`, no commit charge, in place of whatever
/// is there (one host call).
fn map_placeholder(at: usize, len: usize) -> bool {
    // SAFETY: a fixed anonymous mapping over a range of our own books.
    let p = unsafe {
        libc::mmap(
            at as *mut c_void,
            len,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    p != libc::MAP_FAILED
}

/// Whether a commit or decommit may touch the mapping holding `address`: not a placeholder (Windows
/// refuses both there).
pub(super) fn is_placeholder(address: usize) -> bool {
    holding(&MAPPINGS.read(), address).is_some_and(|(_, m)| m.state == State::Placeholder)
}

/// Says (first 16, then powers of two) what a placeholder call did, so a run shows the title's
/// carving and any refusal.
pub(super) fn note(what: &'static str, address: usize, size: usize, result: &impl std::fmt::Debug) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let n = CALLS.fetch_add(1, Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        tracing::info!(
            what,
            calls = n,
            at = format_args!("{address:#x}"),
            size,
            result = format_args!("{result:?}"),
            "placeholder"
        );
    }
}

#[cfg(test)]
#[path = "placeholder_tests.rs"]
mod tests;
