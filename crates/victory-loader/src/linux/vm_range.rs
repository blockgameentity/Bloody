//! `VICTORY_TITLE_HEAP_BELOW_GIB=<n>` (and `VICTORY_SPARSE_DIRECT`, which implies 512): the
//! title's own `VirtualAlloc` reservations are placed below `n` GiB instead of wherever
//! `mmap` likes (near 2^47). The sparse window covers `[0, 512 GiB)`
//! (`docs/design/sparsewin.md`); XMem arenas already follow the same rule
//! (`victory-hle`'s `xmem/mapping/range.rs`), this does it for the rest, so every
//! range a shader can read is inside the window. Falls back to anywhere when no gap fits.

/// First address the title may be given (the low 4 GiB hold the images and 32-bit XMem).
const LOWEST: usize = 1 << 32;

/// The limit in bytes, when asked for.
pub fn limit() -> Option<usize> {
    if let Some(n) = std::env::var("VICTORY_TITLE_HEAP_BELOW_GIB").ok().and_then(|v| v.parse::<usize>().ok()) {
        return (n > 4).then_some(n << 30);
    }
    std::env::var_os("VICTORY_SPARSE_DIRECT")
        .is_some_and(|v| !v.is_empty() && v != "0")
        .then_some(512 << 30)
}

/// Free gaps of `maps` (the text of `/proc/self/maps`) inside `lowest..highest`, highest first.
pub fn gaps(maps: &str, lowest: usize, highest: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = lowest;
    for line in maps.lines() {
        let Some((range, _)) = line.split_once(' ') else { continue };
        let Some((a, b)) = range.split_once('-') else { continue };
        let (Ok(a), Ok(b)) = (usize::from_str_radix(a, 16), usize::from_str_radix(b, 16)) else { continue };
        if b <= at {
            continue;
        }
        if a >= highest {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < highest {
        out.push((at, highest));
    }
    out.reverse();
    out
}

/// The top-most `len` bytes on a multiple of `align` that fit one of `gaps` (highest first).
pub fn pick(gaps: &[(usize, usize)], len: usize, align: usize) -> Option<usize> {
    gaps.iter().find_map(|&(start, end)| {
        let at = end.checked_sub(len)? & !(align - 1);
        (at >= start.next_multiple_of(align)).then_some(at)
    })
}

/// Reserves `len` bytes with `flags` (+ `MAP_FIXED_NOREPLACE`, `PROT_NONE`) below the limit.
pub fn reserve_below(len: usize, align: usize, flags: libc::c_int) -> Option<usize> {
    let limit = limit()?;
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    for (start, end) in gaps(&maps, LOWEST, limit) {
        let Some(at) = pick(&[(start, end)], len, align) else { continue };
        // SAFETY: an anonymous reservation at a free address; the flag refuses to replace
        // anything mapped meanwhile.
        let p = unsafe {
            libc::mmap(at as *mut _, len, libc::PROT_NONE, flags | libc::MAP_FIXED_NOREPLACE, -1, 0)
        };
        if p != libc::MAP_FAILED {
            return Some(p as usize);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAPS: &str = "100000000-180000000 r-xp 0 00:00 0 x\n200000000-300000000 rw-p 0 00:00 0 y\n7f0000000000-7f0000010000 rw-p 0 00:00 0 z\n";

    #[test]
    fn gaps_are_highest_first_and_stay_below_the_limit() {
        let g = gaps(MAPS, 1 << 32, 1 << 39);
        assert_eq!(g[0], (0x300000000, 1 << 39));
        assert_eq!(g[1], (0x180000000, 0x200000000));
        assert_eq!(g.last().unwrap().0, 0x180000000);
        assert_eq!(g.len(), 2);
    }

    #[test]
    fn pick_takes_the_top_of_the_highest_gap_that_fits() {
        let g = gaps(MAPS, 1 << 32, 1 << 39);
        let at = pick(&g, 1 << 30, 1 << 16).unwrap();
        assert_eq!(at, (1 << 39) - (1 << 30));
        // Too big for the top gap's room below a tiny limit: falls to a lower gap.
        let small = [(0x300000000usize, 0x300010000usize), (0x180000000, 0x200000000)];
        assert_eq!(pick(&small, 1 << 20, 1 << 16), Some(0x200000000 - (1 << 20)));
        assert_eq!(pick(&small, 1 << 40, 1 << 16), None);
    }

    #[test]
    fn a_real_reservation_lands_below_the_limit() {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_TITLE_HEAP_BELOW_GIB", "512") };
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
        let at = reserve_below(1 << 24, 1 << 16, flags).expect("a gap below 512 GiB");
        assert!(at >= 1 << 32 && at + (1 << 24) <= 512 << 30 && at.is_multiple_of(1 << 16));
        // SAFETY: the mapping just made.
        unsafe { libc::munmap(at as *mut _, 1 << 24) };
    }
}
