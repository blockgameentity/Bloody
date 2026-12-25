//! Who uses the imported pages (`VICTORY_PHYS_ZERO_CENSUS=1` only, a diagnostic).
//!
//! `census` says how many of the pinned pages are all zero (3.7 GB of 11 GB), not whether anything needs them. A page is
//! needed in an import when a shader, an indirect draw or a texture build reads it *as memory*; a render target's page is not,
//! its texels are in the image. Every use marks the 64 KiB granules of the *backing* it covers; at the smaps sample the marks
//! are put beside the zero scan: `chunks.use.<uses>.{all,zero}` in bytes for every combination seen, and
//! `chunks.idle_<N>m.{all,zero}` = bytes of the N MiB blocks no memory use ever touched: what importing N MiB at a time on demand
//! would not have pinned (`all`), and of those what holds only zeros, so would not be resident at all (`zero`).

use std::sync::OnceLock;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

const GRANULE: u64 = 64 << 10;

/// A view a sampled dispatch or draw names, with a size.
pub(crate) const VIEW: u8 = 1;
/// A raw pointer of a sampled dispatch or draw: 16 MiB are assumed, so this overstates.
pub(crate) const RAW: u8 = 2;
/// An import was asked for these bytes.
pub(crate) const ASKED: u8 = 4;
/// Source bytes of a texture that was uploaded.
pub(crate) const TEXTURE: u8 = 8;
/// Backing of an image the GPU writes.
pub(crate) const TARGET: u8 = 16;
/// Set at the sample: the bytes live in a VRAM tile now, the host page is a stale copy.
const TILE: u8 = 32;

const NAMES: [(u8, &str); 6] = [(VIEW, "view"), (RAW, "raw"), (ASKED, "asked"), (TEXTURE, "texture"), (TARGET, "target"), (TILE, "tile")];
/// The uses that read the pages as memory.
const MEMORY: u8 = VIEW | RAW | ASKED | TEXTURE;
const BLOCKS_MIB: [u64; 5] = [2, 8, 16, 32, 64];

static USES: OnceLock<Mutex<FxHashMap<(u64, u64), u8>>> = OnceLock::new();

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(super::census::zero_scan_requested)
}

/// Marks title memory `[address, address + len)` as used for `kind`.
#[inline]
pub(crate) fn note(address: u64, len: u64, kind: u8) {
    if on() {
        mark(address, len, kind);
    }
}

/// The views of one sampled dispatch or draw.
pub(crate) fn note_views(lists: [&[(u64, u64)]; 2]) {
    if !on() {
        return;
    }
    for &(a, n) in lists.into_iter().flatten().filter(|v| v.1 != 0 && v.0 >= 0x10000) {
        mark(a, n, if n == crate::taint::RAW_SPAN { RAW } else { VIEW });
    }
}

#[cold]
fn mark(address: u64, len: u64, kind: u8) {
    let (mut va, end) = (address, address.saturating_add(len.max(1)));
    while va < end {
        let Some(run) = super::run_at(va) else { return };
        let n = (run.va + run.len).min(end) - va;
        let at = run.offset + (va - run.va);
        let mut uses = USES.get_or_init(Default::default).lock();
        for g in at / GRANULE..(at + n).div_ceil(GRANULE) {
            *uses.entry((run.backing, g)).or_insert(0) |= kind;
        }
        va += n.max(1);
    }
}

/// Granule totals of the chunks seen so far.
#[derive(Default)]
pub(crate) struct Table {
    by_use: FxHashMap<u8, (u64, u64)>,
    idle: [(u64, u64); BLOCKS_MIB.len()],
}

impl Table {
    /// Adds a chunk: `zero[i]` = granule `i` holds only zeros, `uses(i)` = its marks.
    pub(crate) fn add(&mut self, zero: &[bool], uses: impl Fn(usize) -> u8) {
        let marks: Vec<u8> = (0..zero.len()).map(uses).collect();
        for (&z, &m) in zero.iter().zip(&marks) {
            let e = self.by_use.entry(m).or_default();
            e.0 += GRANULE;
            e.1 += if z { GRANULE } else { 0 };
        }
        for (slot, mib) in self.idle.iter_mut().zip(BLOCKS_MIB) {
            let n = ((mib << 20) / GRANULE) as usize;
            for (z, m) in zero.chunks(n).zip(marks.chunks(n)) {
                if m.iter().all(|m| m & MEMORY == 0) {
                    slot.0 += z.len() as u64 * GRANULE;
                    slot.1 += z.iter().filter(|z| **z).count() as u64 * GRANULE;
                }
            }
        }
    }

    /// Adds the live chunk `start..` of `backing`.
    pub(crate) fn add_chunk(&mut self, backing: u64, start: u64, zero: &[bool]) {
        let uses = USES.get_or_init(Default::default).lock();
        let first = start / GRANULE;
        let tiles = super::vram_tiles::tiles_among(backing, first, zero.len());
        self.add(zero, |i| uses.get(&(backing, first + i as u64)).copied().unwrap_or(0) | if tiles[i] { TILE } else { 0 });
    }

    pub(crate) fn fields(&self) -> Vec<(String, u64)> {
        let mut out = Vec::new();
        for (&m, &(all, zero)) in &self.by_use {
            let name: Vec<&str> = NAMES.iter().filter(|n| m & n.0 != 0).map(|n| n.1).collect();
            let name = if name.is_empty() { "none".to_owned() } else { name.join("+") };
            out.push((format!("use.{name}.all"), all));
            out.push((format!("use.{name}.zero"), zero));
        }
        for (&(all, zero), mib) in self.idle.iter().zip(BLOCKS_MIB) {
            out.push((format!("idle_{mib}m.all"), all));
            out.push((format!("idle_{mib}m.zero"), zero));
        }
        out.sort();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn get(t: &Table, k: &str) -> u64 {
        t.fields().into_iter().find(|f| f.0 == k).map_or(0, |f| f.1)
    }

    #[test]
    fn a_block_is_idle_only_when_no_memory_use_touched_it() {
        // Two 2 MiB blocks (32 granules each): the first is a render target, the second has one view.
        let mut t = Table::default();
        let zero: Vec<bool> = (0..64).map(|i| i != 5).collect();
        t.add(&zero, |i| if i < 32 { TARGET } else if i == 40 { VIEW } else { 0 });
        assert_eq!(get(&t, "idle_2m.all"), 32 * GRANULE, "a target is no memory use, a view is");
        assert_eq!(get(&t, "idle_2m.zero"), 31 * GRANULE, "granule 5 holds data");
        assert_eq!(get(&t, "idle_8m.all"), 0);
        assert_eq!(get(&t, "use.target.all"), 32 * GRANULE);
        assert_eq!(get(&t, "use.view.zero"), GRANULE);
        assert_eq!(get(&t, "use.none.all"), 31 * GRANULE);
    }
}
