//! The title's low arena (console addresses under 4 GiB) as the import table has it now, for `list::stamp_cbv::low`.
//!
//! w361: `0xf4700000..0x1_0000_0000` is one mapping made at boot, imported as one buffer from the first second on, so a
//! device address there is the title address plus one constant. The pieces answered here are the ranges for which that
//! is true: the parts of the import table that share the constant of its largest low piece, less what a mirrored heap or
//! a promoted tile covers. A shadow window is a cut in the import table with another constant, so it is left out by itself,
//! and so are the bytes of a view that reaches over an edge of two pieces.

/// The most pieces kept: past it the smallest are left out (their views go the old way).
pub(crate) const PIECES: usize = 8;
const FROM: u64 = 0x1_0000;
const TO: u64 = 1 << 32;

/// Title `lo..hi` is at device `lo + delta .. hi + delta` for every piece (largest first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pieces {
    pub(crate) delta: u64,
    pub(crate) spans: [(u64, u64); PIECES],
    pub(crate) len: usize,
}

impl Pieces {
    pub(crate) const NONE: Self = Self { delta: 0, spans: [(0, 0); PIECES], len: 0 };

    /// The device address of `buf..buf + size` when one piece holds all of it (`None` for no bytes).
    #[inline(always)]
    pub(crate) fn device(&self, buf: u64, size: u32) -> Option<u64> {
        // A `buf` near the top cannot wrap: it is compared with `hi` first.
        let holds = |&(lo, hi): &(u64, u64)| buf >= lo && buf < hi && u64::from(size) <= hi - buf;
        (size != 0 && (holds(&self.spans[0]) || self.spans[1..self.len.max(1)].iter().any(holds)))
            .then(|| buf.wrapping_add(self.delta))
    }
}

/// The pieces as the tables stand. The caller reads the tables' generations before and after (an answer is good only
/// while they are equal), and does not ask while a tile map is being published.
pub(crate) fn pieces() -> Pieces {
    // One table at a time, as `import_cache::lookup_import`.
    let mut found: smallvec::SmallVec<[(u64, u64, u64); 16]> = {
        let imports = super::IMPORTS.read();
        imports.overlapping(&(FROM..TO)).map(|(r, &(_, device, _))| (r.start, r.end, device.wrapping_sub(r.start))).collect()
    };
    if found.is_empty() {
        return Pieces::NONE;
    }
    {
        let mirrors = super::MIRRORS.read();
        found.retain(|&mut (lo, hi, _)| !mirrors.overlaps(&(lo..hi)));
    }
    // `delta == 0`: a device address that is the title's own pointer, which the whole stamp treats as missing.
    found.retain(|&mut (lo, _, delta)| delta != 0 && !crate::phys::vram_tiles::is_window_bda(lo.wrapping_add(delta)));
    if crate::phys::vram_tiles::enabled() {
        // The tile-free part at the start of a piece; one that starts under a tile is left out whole.
        found.retain(|(lo, hi, _)| match crate::phys::vram_tiles::host_gap_for(*lo, *lo, *hi) {
            Some((a, b)) if a == *lo && b > a => {
                *hi = b;
                true
            }
            _ => false,
        });
    }
    found.sort_unstable_by_key(|&(lo, hi, _)| std::cmp::Reverse(hi - lo));
    let Some(&(_, _, delta)) = found.first() else { return Pieces::NONE };
    let mut out = Pieces { delta, ..Pieces::NONE };
    for &(lo, hi, _) in found.iter().filter(|p| p.2 == delta).take(PIECES) {
        out.spans[out.len] = (lo, hi);
        out.len += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::{devmem_publish, devmem_retract, hold_import, mirrors_write, retire_imports};

    const LO: u64 = 0xf470_0000;
    const MIB: u64 = 1 << 20;

    #[test]
    fn the_pieces_leave_out_shadows_mirrors_and_tiles_and_hold_whole_views_only() {
        let _serial = crate::test_serial::lock();
        retire_imports(LO, TO);
        hold_import(LO, TO - LO, 9, 0x7b40_0000);
        let p = pieces();
        assert_eq!((p.len, p.spans[0]), (1, (LO, TO)));
        assert_eq!(p.device(LO, 1), Some(0x7b40_0000));
        assert_eq!(p.device(LO, (TO - LO) as u32), Some(0x7b40_0000));
        assert_eq!(p.device(TO - 16, 16), Some(TO - 16 - LO + 0x7b40_0000));
        for (buf, size) in [(TO - 16, 17), (TO, 1), (LO - 1, 16), (LO, 0), (u64::MAX, 1), (u64::MAX, u32::MAX), (0, 16)] {
            assert_eq!(p.device(buf, size), None, "{buf:#x}+{size:#x}");
        }
        // A shadow of 52 bytes: a view that touches it is left out, its neighbours are not.
        devmem_publish(LO + MIB, 52, 10, 0xe000_0000_0000, 0);
        let p = pieces();
        assert_eq!(p.device(LO + MIB - 16, 16), Some(0x7b40_0000 + MIB - 16));
        assert_eq!(p.device(LO + MIB + 52, 16), Some(0x7b40_0000 + MIB + 52));
        for (at, size) in [(MIB, 16), (MIB - 16, 17), (MIB + 51, 16), (0, 2 * MIB as u32)] {
            assert_eq!(p.device(LO + at, size), None);
        }
        devmem_retract(LO + MIB, 52, true);
        // A mirrored heap answers before the import table: the piece it touches is out.
        hold_import(LO, TO - LO, 9, 0x7b40_0000);
        mirrors_write(LO + MIB, LO + 2 * MIB).insert(LO + MIB..LO + 2 * MIB, (999, 0xec00_0000_0000));
        assert_eq!(pieces().len, 0);
        mirrors_write(LO + MIB, LO + 2 * MIB).remove(LO + MIB..LO + 2 * MIB);
        // A tile: the part before it stays.
        let was = crate::phys::vram_tiles::enabled();
        crate::phys::vram_tiles::test_set_enabled(true);
        crate::phys::vram_tiles::test_protect(&[LO + 4 * MIB]);
        crate::phys::vram_tiles::test_set_live(1);
        let p = pieces();
        assert_eq!(p.device(LO + 4 * MIB - 16, 16), Some(0x7b40_0000 + 4 * MIB - 16));
        for (at, size) in [(4 * MIB, 16), (4 * MIB - 16, 17)] {
            assert_eq!(p.device(LO + at, size), None, "under a tile");
        }
        crate::phys::vram_tiles::test_protect(&[LO]);
        assert_eq!(pieces().len, 0, "a piece that starts under a tile");
        crate::phys::vram_tiles::test_protect(&[]);
        crate::phys::vram_tiles::test_set_live(0);
        crate::phys::vram_tiles::test_set_enabled(was);
        retire_imports(LO, TO);
        assert_eq!(pieces().len, 0);
    }
}
