//! Contiguous GPU room across imports and sparse tiles, from one ownership snapshot.

use rangemap::RangeMap;
use victory_devmem::vram_tiles::TileMap;

pub(super) fn contiguous(
    address: u64,
    all: &RangeMap<u64, (u64, u64, u64)>,
    tiles: Option<&TileMap>,
) -> Option<u64> {
    contiguous_capped(address, all, tiles).0
}

/// [`contiguous`], and whether the walk used all of its segments (a run that may go on: its answer says nothing of
/// the room from a later address).
pub(super) fn contiguous_capped(
    address: u64,
    all: &RangeMap<u64, (u64, u64, u64)>,
    tiles: Option<&TileMap>,
) -> (Option<u64>, bool) {
    let mut at = address;
    let mut steps = 0;
    let mut dev_at: Option<u64> = None;
    let mut prev_buf: Option<u64> = None;
    let mut seen_any = false;
    for _ in 0..256 {
        steps += 1;
        if let Some(map) = tiles
            && let Some((lo, end, base_dev)) = map.device_span(at, 1)
        {
            let tile_room = end - at;
            let tile_dev = base_dev.wrapping_add(at - lo);
            if tile_room == 0 {
                break;
            }
            if let Some(d) = dev_at
                && d != tile_dev
            {
                break;
            }
            seen_any = true;
            dev_at = Some(tile_dev.wrapping_add(tile_room));
            prev_buf = None;
            at = end;
            continue;
        }
        if let Some((next, &(b, d, _))) = all.get_key_value(&at) {
            let seg_dev = d + (at - next.start);
            // A promoted island can start in the middle of a cached import.
            // Re-evaluate the device address at its first byte.
            let end = match tiles {
                Some(map) => map.gap_for(at, at, next.end).map_or(at, |(_, hi)| hi),
                None => next.end,
            };
            let seg_len = end - at;
            if seg_len == 0 {
                break;
            }
            if let Some(exp) = dev_at {
                let buf_ok = prev_buf.is_none_or(|pb| pb == b) || room_join_buffers();
                if seg_dev != exp || !buf_ok {
                    break;
                }
            }
            seen_any = true;
            dev_at = Some(seg_dev.wrapping_add(seg_len));
            prev_buf = Some(b);
            at = end;
            continue;
        }
        break;
    }
    (seen_any.then(|| at - address), steps == 256)
}

/// [`contiguous`] of the *host* copy, from a host address: import windows only, on over the tiles whose host page may be read
/// (`VICTORY_MIXED_HOST_VIEW`). `refused(lo, hi)` is the first byte of `[lo, hi)` in a tile it may not be read of, `hi` when there is none.
/// With no such grant this is [`contiguous_capped`] of an address outside the tiles, which ends at the first one too.
pub(super) fn contiguous_host(
    address: u64,
    all: &RangeMap<u64, (u64, u64, u64)>,
    refused: impl Fn(u64, u64) -> u64,
) -> (Option<u64>, bool) {
    let mut at = address;
    let mut prev: Option<(u64, u64)> = None;
    for _ in 0..256 {
        let Some((seg, &(buffer, d, _))) = all.get_key_value(&at) else { return ((at > address).then(|| at - address), false) };
        let dev = d + (at - seg.start);
        let joins = prev.is_none_or(|(b, end)| end == dev && (b == buffer || room_join_buffers()));
        let end = if joins { refused(at, seg.end) } else { at };
        if end <= at {
            return ((at > address).then(|| at - address), false);
        }
        prev = Some((buffer, dev + (end - at)));
        let cut = end < seg.end;
        at = end;
        if cut {
            return (Some(at - address), false);
        }
    }
    (Some(at - address), true)
}

/// The room of `address` in the copy `dev_addr` names, whether the walk hit its segment cap, and whether the answer holds for the later
/// addresses of its run too. `host`: `dev_addr` is a host address and tiles were granted host views (`hostview::walks_host`).
pub(super) fn walk(
    address: u64,
    all: &RangeMap<u64, (u64, u64, u64)>,
    tiles: Option<&TileMap>,
    host: bool,
) -> (Option<u64>, bool, bool) {
    use crate::phys::vram_tiles::hostview::first_refused;
    if host && let Some(map) = tiles {
        let (room, capped) = contiguous_host(address, all, |lo, hi| first_refused(map, lo, hi));
        if room.is_some() {
            return (room, capped, true);
        }
        // A tile without a grant (or no import): what the walk over the tiles says, of this address only.
        let (room, capped) = contiguous_capped(address, all, tiles);
        return (room, capped, false);
    }
    let (room, capped) = contiguous_capped(address, all, tiles);
    (room, capped, true)
}

#[cold]
fn init_room_join_buffers(cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_ROOM_JOIN").is_some_and(|v| v == "0");
    cell.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// `VICTORY_ROOM_JOIN=0`: only windows of one buffer join (the old rule). Default: windows of
/// *different* buffers whose device addresses continue join too. The guard table merges device
/// ranges whatever buffer they name (`sanitize::ImportTable`) and the device address space is
/// flat, so such a seam is no seam: under `VICTORY_SPARSE_WINDOW` every window is `K + va - origin`
/// and consecutive title ranges are device-contiguous across chunk buffers too.
#[inline]
fn room_join_buffers() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_room_join_buffers(&ON),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_devmem::GRANULE as P;

    /// The host walk goes over tiles whose host page may be read, stops at the first that may not, and is the old walk when none may.
    #[test]
    fn the_host_walk_crosses_granted_tiles_only() {
        let map = TileMap::build([(2 * P, false), (3 * P, false), (6 * P, false)].into_iter(), 1000 * P, 0, 64 * P);
        let mut host = RangeMap::new();
        host.insert(P..5 * P, (1, 21 * P, 0));
        host.insert(5 * P..8 * P, (2, 25 * P, 0)); // the next chunk, going on on the device
        host.insert(8 * P..9 * P, (3, 90 * P, 0)); // elsewhere on the device
        let tile = |va: u64| map.owns_any(va, 1);
        let refused = |granted: &'static [u64]| {
            move |lo: u64, hi: u64| (lo / P..hi.div_ceil(P)).find(|p| tile(p * P) && !granted.contains(p)).map_or(hi, |p| (p * P).max(lo))
        };
        let room = |at: u64, granted: &'static [u64]| contiguous_host(at, &host, refused(granted));
        assert_eq!(room(P + 4, &[2, 3, 6]), (Some(7 * P - 4), false), "to the end of the device range");
        assert_eq!(room(P + 4, &[2, 3]), (Some(5 * P - 4), false), "to the tile that is not granted");
        assert_eq!(room(P + 4, &[2, 6]), (Some(2 * P - 4), false));
        assert_eq!(room(2 * P + 8, &[2, 3]), (Some(4 * P - 8), false), "from inside a granted tile");
        assert_eq!(room(3 * P, &[2]), (None, false), "from inside another");
        assert_eq!(room(9 * P, &[]), (None, false), "not imported");
        for at in [P, P + 4, 4 * P, 5 * P + 9, 7 * P, 8 * P] {
            assert_eq!(room(at, &[]), contiguous_capped(at, &host, Some(&map)), "no grant: the old walk, {at:#x}");
        }
    }

    #[test]
    fn a_promoted_island_can_split_a_previously_contiguous_host_import() {
        let map = TileMap::build([(2 * P, false)].into_iter(), 100 * P, 0, 8 * P);
        let mut host = RangeMap::new();
        host.insert(P..5 * P, (1, 21 * P, 0));
        assert_eq!(contiguous(P + 4, &host, None), Some(4 * P - 4));
        assert_eq!(contiguous(P + 4, &host, Some(&map)), Some(P - 4));
        assert_eq!(contiguous(2 * P, &host, Some(&map)), Some(P));
        assert_eq!(contiguous(3 * P, &host, Some(&map)), Some(2 * P));
        host.insert(P..5 * P, (1, 101 * P, 0));
        assert_eq!(contiguous(P + 4, &host, Some(&map)), Some(4 * P - 4));
    }
}
