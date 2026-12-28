//! The pure half of `VICTORY_VRAM_SPARSE`: mirroring the title's VA -> backing page map onto
//! device memory. A title page (64 KiB) of the VRAM pool is bound, in the sparse window, to the
//! `(memory, offset)` of the VRAM chunk that holds its backing page, so a view contiguous in title
//! VA is device-contiguous whatever order its backing pages have (a chunk is keyed by backing
//! offset: without this a view is cut at the first device-address jump).
//!
//! No device here: [`Piece`] is what one placement (a run's part inside one chunk) asks to bind,
//! [`merge`] is the bind list handed to `vkQueueBindSparse`, [`resolve`] is the model of what the
//! hardware does with it (the tests compare it with the title's own map).

use super::Geometry;

/// One placement: title `va .. va + len` is at `memory_offset` of `memory` (a raw handle).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub va: u64,
    pub len: u64,
    pub memory: u64,
    pub memory_offset: u64,
}

/// A `VkSparseMemoryBind` as plain numbers: window offset, length, memory, memory offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bind {
    pub off: u64,
    pub len: u64,
    pub memory: u64,
    pub memory_offset: u64,
}

/// Why a piece is not bound (the caller keeps the chunk's own device address for it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refuse {
    /// Not wholly inside the window, or `va`/`len` not on a bind page.
    Window,
    /// The memory offset is not on a bind page: the page pairing would be shifted.
    MemoryOffset,
    /// The memory's type is not one the sparse buffer accepts (`memoryTypeBits`).
    Type,
}

/// Whether memory type `memory_type` is in a sparse buffer's `memoryTypeBits`.
/// `None` (such as a `VK_EXT_external_memory_host` import whose memory type is not provided
/// or does not satisfy the sparse buffer's `DEVICE_LOCAL` requirement) is unconditionally refused.
pub fn type_ok(bits: u32, memory_type: Option<u32>) -> bool {
    matches!(memory_type, Some(t) if t < 32 && bits & (1 << t) != 0)
}

/// The bind for `piece`, or why not.
pub fn bind_of(g: &Geometry, piece: &Piece, type_bits: u32, memory_type: Option<u32>) -> Result<Bind, Refuse> {
    let off = g.offset(piece.va, piece.len).ok_or(Refuse::Window)?;
    if !piece.memory_offset.is_multiple_of(g.page) {
        return Err(Refuse::MemoryOffset);
    }
    if !type_ok(type_bits, memory_type) {
        return Err(Refuse::Type);
    }
    Ok(Bind { off, len: piece.len, memory: piece.memory, memory_offset: piece.memory_offset })
}

/// One partial 64 KiB boundary page of a host import shadowed into an edge VRAM tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdgeTile {
    pub off: u64,
    pub in_tile_off: u64,
    pub host_offset: u64,
    pub copy_len: u64,
}

/// Decomposition of `[va, va + len)` into an interior 64 KiB-aligned direct `VkDeviceMemory`
/// bind and up to two partial 64 KiB edge tiles (`Head` / `Tail`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostBindPlan {
    pub core: Option<Bind>,
    pub edges: Vec<EdgeTile>,
}

/// Plans binding host-imported `[va, va + len)` (e.g. `len = 67_166_208`) into the sparse window.
pub fn host_bind_plan(
    g: &Geometry,
    va: u64,
    len: u64,
    memory: u64,
    memory_type: Option<u32>,
    type_bits: u32,
    memory_offset: u64,
) -> Result<HostBindPlan, Refuse> {
    if !type_ok(type_bits, memory_type) {
        return Err(Refuse::Type);
    }
    let (cover_lo, cover_len) = g.page_covering(va, len).ok_or(Refuse::Window)?;
    let va_off = va - g.origin;
    let va_end = va_off + len;
    let core = g
        .inward_aligned(va, len, memory_offset)
        .map(|(off, clen, mem_off)| Bind { off, len: clen, memory, memory_offset: mem_off });
    if core.is_none() && va_off % g.page != memory_offset % g.page && cover_len > 2 * g.page {
        return Err(Refuse::MemoryOffset);
    }
    let mut edges = Vec::new();
    if let Some(c) = core {
        if va_off < c.off {
            edges.push(EdgeTile {
                off: cover_lo,
                in_tile_off: va_off - cover_lo,
                host_offset: 0,
                copy_len: c.off - va_off,
            });
        }
        let core_end = c.off + c.len;
        if va_end > core_end {
            edges.push(EdgeTile {
                off: core_end,
                in_tile_off: 0,
                host_offset: core_end - va_off,
                copy_len: va_end - core_end,
            });
        }
    } else {
        let mut p = cover_lo;
        let cover_end = cover_lo + cover_len;
        while p < cover_end {
            let seg_lo = p.max(va_off);
            let seg_hi = (p + g.page).min(va_end);
            if seg_hi > seg_lo {
                edges.push(EdgeTile {
                    off: p,
                    in_tile_off: seg_lo - p,
                    host_offset: seg_lo - va_off,
                    copy_len: seg_hi - seg_lo,
                });
            }
            p += g.page;
        }
    }
    Ok(HostBindPlan { core, edges })
}

/// `binds` with neighbours that continue each other (same memory, window offset and memory offset
/// both contiguous) joined, sorted by window offset: fewer entries per queue call.
pub fn merge(binds: &[Bind]) -> Vec<Bind> {
    let mut sorted = binds.to_vec();
    sorted.sort_by_key(|b| b.off);
    let mut out: Vec<Bind> = Vec::with_capacity(sorted.len());
    for b in sorted {
        match out.last_mut() {
            Some(l) if l.memory == b.memory && l.off + l.len == b.off && l.memory_offset + l.len == b.memory_offset => l.len += b.len,
            _ => out.push(b),
        }
    }
    out
}

/// Like [`merge`] but keeps the order given (only list neighbours that continue each other join),
/// for a batch whose binds are applied in sequence.
pub fn merge_in_order(binds: &[Bind]) -> Vec<Bind> {
    let mut out: Vec<Bind> = Vec::with_capacity(binds.len());
    for &b in binds {
        match out.last_mut() {
            Some(l) if l.memory == b.memory && l.off + l.len == b.off && l.memory_offset + l.len == b.memory_offset => l.len += b.len,
            _ => out.push(b),
        }
    }
    out
}

/// Whether no two binds overlap in window offsets.
pub fn disjoint(binds: &[Bind]) -> bool {
    let mut v: Vec<(u64, u64)> = binds.iter().map(|b| (b.off, b.off + b.len)).collect();
    v.sort_unstable();
    v.windows(2).all(|w| w[0].1 <= w[1].0)
}

/// What the hardware answers for the title address `va`: the memory and offset bound there, the
/// later bind of two overlapping ones winning (a rebind replaces).
pub fn resolve(g: &Geometry, binds: &[Bind], va: u64) -> Option<(u64, u64)> {
    let off = va.checked_sub(g.origin)?;
    binds.iter().rev().find(|b| off >= b.off && off < b.off + b.len).map(|b| (b.memory, b.memory_offset + (off - b.off)))
}

/// How much of `at .. at + len` (a title range, e.g. the alias pool) the window covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coverage {
    Inside,
    /// Only the part `[from, to)` of it is inside.
    Partial { from: u64, to: u64 },
    Outside,
}

/// Where `at .. at + len` sits against the window `[origin, origin + size)`.
pub fn coverage(g: &Geometry, at: u64, len: u64) -> Coverage {
    let end = at.saturating_add(len);
    let (lo, hi) = (at.max(g.origin), end.min(g.origin.saturating_add(g.size)));
    if len == 0 || lo >= hi {
        Coverage::Outside
    } else if lo == at && hi == end {
        Coverage::Inside
    } else {
        Coverage::Partial { from: lo, to: hi }
    }
}

#[cfg(test)]
mod coverage_tests {
    use super::*;

    const G: Geometry = Geometry { origin: 0, size: 0x80_0000_0000, page: 0x1_0000 };

    #[test]
    fn a_pool_is_inside_straddling_or_outside_the_window() {
        assert_eq!(coverage(&G, 0x40_0000_0000, 0x1000_0000), Coverage::Inside);
        assert_eq!(coverage(&G, 0x7f_f000_0000, 0x2000_0000), Coverage::Partial { from: 0x7f_f000_0000, to: 0x80_0000_0000 });
        assert_eq!(coverage(&G, 0x80_0000_0000, 0x1000), Coverage::Outside);
        assert_eq!(coverage(&G, 0x1000, 0), Coverage::Outside);
        assert_eq!(coverage(&G, u64::MAX - 5, 100), Coverage::Outside, "no wrap");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = 0x1_0000;
    const G: Geometry = Geometry { origin: 0x80_0000_0000, size: 0x80_0000_0000, page: PAGE };
    const POOL: u64 = 0x80_0000_0000 + 0x4000_0000;

    fn piece(va_pages: u64, pages: u64, memory: u64, mem_page: u64) -> Piece {
        Piece { va: POOL + va_pages * PAGE, len: pages * PAGE, memory, memory_offset: mem_page * PAGE }
    }

    /// A view contiguous in title VA over scattered backing pages (the b15 case: pages 0..2 of
    /// the view sit at chunk page 9, page 2 at page 1 of the same chunk, 3..5 in another chunk)
    /// is bound page for page, and the window offset of every view byte is `va - origin`.
    #[test]
    fn a_scattered_view_reads_contiguously_through_the_window() {
        let pieces = [piece(0, 2, 7, 9), piece(2, 1, 7, 1), piece(3, 2, 8, 0)];
        let binds: Vec<Bind> = pieces.iter().map(|p| bind_of(&G, p, u32::MAX, Some(3)).unwrap()).collect();
        let merged = merge(&binds);
        assert_eq!(merged.len(), 3, "three jumps, three binds");
        for page in 0..5u64 {
            let want = match page {
                0 | 1 => (7, (9 + page) * PAGE),
                2 => (7, PAGE),
                _ => (8, (page - 3) * PAGE),
            };
            for inner in [0, 0x1234, PAGE - 1] {
                assert_eq!(resolve(&G, &merged, POOL + page * PAGE + inner), Some((want.0, want.1 + inner)));
            }
        }
        // The device address is one constant offset from the title address: base + va - origin.
        assert_eq!(G.address(0x5e_0000_0000, POOL + 3 * PAGE) - G.address(0x5e_0000_0000, POOL), 3 * PAGE);
        assert_eq!(resolve(&G, &merged, POOL + 5 * PAGE), None, "past the view: unbound reads zero");
    }

    #[test]
    fn neighbours_that_continue_join_and_jumps_do_not() {
        let a = bind_of(&G, &piece(0, 1, 7, 4), u32::MAX, Some(0)).unwrap();
        let b = bind_of(&G, &piece(1, 1, 7, 5), u32::MAX, Some(0)).unwrap();
        let c = bind_of(&G, &piece(2, 1, 7, 9), u32::MAX, Some(0)).unwrap();
        let d = bind_of(&G, &piece(3, 1, 8, 10), u32::MAX, Some(0)).unwrap();
        let m = merge(&[d, c, b, a]);
        assert_eq!(m.len(), 3);
        assert_eq!((m[0].len, m[0].memory_offset), (2 * PAGE, 4 * PAGE));
        assert_eq!(m[1].memory_offset, 9 * PAGE);
        assert_eq!(m[2].memory, 8);
    }

    #[test]
    fn a_batch_keeps_its_order_and_overlaps_are_found() {
        let a = bind_of(&G, &piece(0, 1, 7, 4), u32::MAX, Some(0)).unwrap();
        let b = bind_of(&G, &piece(1, 1, 7, 5), u32::MAX, Some(0)).unwrap();
        let c = bind_of(&G, &piece(1, 1, 8, 0), u32::MAX, Some(0)).unwrap();
        assert_eq!(merge_in_order(&[a, b]).len(), 1);
        assert_eq!(merge_in_order(&[b, a]).len(), 2, "not sorted: only neighbours in list order join");
        assert!(disjoint(&[a, b]));
        assert!(!disjoint(&[a, b, c]), "page 1 twice");
    }

    #[test]
    fn a_rebind_replaces_what_the_page_showed() {
        // A remap moved title page 1 to chunk page 3: the later bind wins.
        let first = bind_of(&G, &piece(0, 2, 7, 0), u32::MAX, Some(0)).unwrap();
        let moved = bind_of(&G, &piece(1, 1, 7, 3), u32::MAX, Some(0)).unwrap();
        assert_eq!(resolve(&G, &[first, moved], POOL + PAGE + 5), Some((7, 3 * PAGE + 5)));
        assert_eq!(resolve(&G, &[first, moved], POOL + 5), Some((7, 5)));
    }

    #[test]
    fn pieces_that_cannot_pair_their_pages_are_refused() {
        let p = |va, len, mo| Piece { va, len, memory: 1, memory_offset: mo };
        assert_eq!(bind_of(&G, &p(POOL + 0x1000, PAGE, 0), u32::MAX, Some(0)), Err(Refuse::Window), "va off a page");
        assert_eq!(bind_of(&G, &p(POOL, 0x1000, 0), u32::MAX, Some(0)), Err(Refuse::Window), "len off a page");
        assert_eq!(bind_of(&G, &p(POOL, PAGE, 0x1000), u32::MAX, Some(0)), Err(Refuse::MemoryOffset));
        assert_eq!(bind_of(&G, &p(G.origin - PAGE, PAGE, 0), u32::MAX, Some(0)), Err(Refuse::Window), "below the window");
    }

    #[test]
    fn a_memory_type_the_sparse_buffer_does_not_accept_is_refused() {
        let p = piece(0, 1, 7, 0);
        assert_eq!(bind_of(&G, &p, 0b0100, Some(2)).map(|b| b.len), Ok(PAGE));
        assert_eq!(bind_of(&G, &p, 0b0100, Some(1)), Err(Refuse::Type));
        assert_eq!(bind_of(&G, &p, 0b0100, Some(40)), Err(Refuse::Type));
        assert_eq!(bind_of(&G, &p, u32::MAX, None), Err(Refuse::Type));
        assert!(!type_ok(u32::MAX, None), "host import / unknown memory type must never be bound into a DEVICE_LOCAL sparse buffer");
    }

    #[test]
    fn host_bind_plan_covers_unaligned_range_and_mixes_with_device_local_tiles() {
        let win = Geometry { origin: 0, size: 512 << 30, page: PAGE };
        // Live bug range: va=0x7397a00000 len=67166208 (0x400e000).
        let va = 0x73_97a0_0000u64;
        let len = 67_166_208u64;
        let p = host_bind_plan(&win, va, len, 0x100, Some(1), 0b1111, 0).unwrap();
        assert_eq!(p.core, Some(Bind { off: va, len: 0x400_0000, memory: 0x100, memory_offset: 0 }));
        assert_eq!(p.edges, vec![EdgeTile { off: 0x73_9ba0_0000, in_tile_off: 0, host_offset: 0x400_0000, copy_len: 0xe000 }]);

        // Mixed bindings in the same sparse window: DEVICE_LOCAL slab tiles + HOST_VISIBLE host chunk core + edge tile.
        let dev_tile = bind_of(&win, &Piece { va: 0x73_979f_0000, len: PAGE, memory: 0x200, memory_offset: 3 * PAGE }, 0b1111, Some(0)).unwrap();
        let edge_bind = Bind { off: p.edges[0].off, len: PAGE, memory: 0x200, memory_offset: 4 * PAGE };
        let binds = merge(&[dev_tile, p.core.unwrap(), edge_bind]);
        assert!(disjoint(&binds));
        assert_eq!(resolve(&win, &binds, 0x73_979f_0000 + 0x10), Some((0x200, 3 * PAGE + 0x10)));
        assert_eq!(resolve(&win, &binds, va + 0x1234), Some((0x100, 0x1234)));
        assert_eq!(resolve(&win, &binds, va + len - 4), Some((0x200, 4 * PAGE + 0xe000 - 4)));

        // Small unaligned single-page range with phase offset fits in 1-2 edge tiles.
        let small = host_bind_plan(&win, 0x1000_1000, 0x2000, 0x300, Some(1), 0b1111, 0).unwrap();
        assert_eq!(small.core, None);
        assert_eq!(small.edges, vec![EdgeTile { off: 0x1000_0000, in_tile_off: 0x1000, host_offset: 0, copy_len: 0x2000 }]);
    }
}

