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
