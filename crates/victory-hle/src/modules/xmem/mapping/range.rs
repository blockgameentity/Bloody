//! Where a reservation may lie: the console keeps title memory below 2^40
//! (or the range the attributes name), and the title's ray-tracing builder
//! (`XboxBvhBuilder.dll`) refuses a destination, source or scratch address
//! above it ("DestAccelerationStructureData can not have more than 40b of
//! address set", E_INVALIDARG). The host's `mmap` hands out addresses near
//! 2^47, so a request with no address of its own is placed by hand.
//! `VICTORY_XMEM_RANGE=0` maps anywhere again.

use super::*;

/// XMem attribute bit of 32-bit memory: the low 4 GiB.
const ADDRESS_32BIT: u64 = 4;

/// The addresses `attributes` allow, first and last: the low 4 GiB for 32-bit
/// memory; else from 4 GiB up to 46 down to 40 bits from the field at bit 12,
/// or 40 bits without one (the title asks for its GPU heap with no field).
pub(super) fn address_range(attributes: u64) -> (usize, usize) {
    let bits = match (attributes & ADDRESS_32BIT, attributes >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (GRANULARITY, u32::MAX as usize),
    };
    let top = (1usize << bits.min(window_bits())) - 1;
    (1 << 32, top.min(heap_limit().map_or(usize::MAX, |l| l - 1)))
}

/// 39 when any sparse-window mode is active (`VICTORY_SPARSE_DIRECT`, `VICTORY_SPARSE_WINDOW`,
/// `VICTORY_VRAM_SPARSE`, `VICTORY_VRAM_TILES`: the sparse window covers `[0, 2^39)`, so all
/// title GPU reservations must lie below 512 GiB), else 47 (no cap).
fn window_bits() -> u64 {
    let active = [
        "VICTORY_SPARSE_DIRECT",
        "VICTORY_SPARSE_WINDOW",
        "VICTORY_VRAM_SPARSE",
        "VICTORY_VRAM_TILES",
        "VICTORY_VRAM_TILES_FAST",
    ]
    .iter()
    .any(|k| std::env::var_os(k).is_some_and(|v| !v.is_empty() && v != "0"));
    if active { 39 } else { 47 }
}

/// The title-heap ceiling of `vm_range::limit` (`VICTORY_TITLE_HEAP_BELOW_GIB`, or direct
/// mode), so XMem arenas obey the same top as `VirtualAlloc`. Without it the sparse coverage
/// load (window + `TITLE_HEAP_BELOW_GIB=512`, no direct mode) placed XMem at 973-993 GiB,
/// outside the window: `sparse.outside` 11,917.
fn heap_limit() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        victory_loader::linux::vm_range::limit()
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// The free gaps of the address space within `lowest..=highest`, highest
/// first, from `/proc/self/maps` (sorted by address).
fn gaps(lowest: usize, highest: usize) -> Vec<(usize, usize)> {
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return Vec::new();
    };
    let end = highest.saturating_add(1);
    let mut out = Vec::new();
    let mut at = lowest;
    for line in maps.lines() {
        let Some((range, _)) = line.split_once(' ') else {
            continue;
        };
        let Some((a, b)) = range.split_once('-') else {
            continue;
        };
        let (Ok(a), Ok(b)) = (usize::from_str_radix(a, 16), usize::from_str_radix(b, 16)) else {
            continue;
        };
        if b <= at {
            continue;
        }
        if a >= end {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < end {
        out.push((at, end));
    }
    out.reverse();
    out
}

/// `size` bytes of anonymous memory within `attributes`' range, on a
/// [`GRANULARITY`] boundary, from the highest gap that holds it; `None` if
/// none does (the caller maps anywhere).
pub(super) unsafe fn mmap_in_range(
    size: usize,
    attributes: u64,
    protection: libc::c_int,
    flags: libc::c_int,
) -> Option<*mut c_void> {
    if std::env::var_os("VICTORY_XMEM_RANGE").is_some_and(|v| v == "0") {
        return None;
    }
    let (lowest, highest) = address_range(attributes);
    for (start, end) in gaps(lowest, highest) {
        let Some(at) = end.checked_sub(size).map(|at| at & !(GRANULARITY - 1)) else {
            continue;
        };
        if at < start.next_multiple_of(GRANULARITY) {
            continue;
        }
        // SAFETY: an anonymous mapping at a free address; the flag refuses
        // to replace anything another thread mapped meanwhile.
        let mapped = unsafe {
            libc::mmap(
                at as *mut c_void,
                size,
                protection,
                flags | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if mapped != libc::MAP_FAILED {
            return Some(mapped);
        }
    }
    if window_bits() == 39 {
        use std::sync::atomic::{AtomicU64, Ordering};
        static FALLBACKS: AtomicU64 = AtomicU64::new(0);
        if FALLBACKS.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                size = format_args!("{size:#x}"),
                attributes = format_args!("{attributes:#x}"),
                lowest = format_args!("{lowest:#x}"),
                highest = format_args!("{highest:#x}"),
                "xmem mmap_in_range: no gap < 512 GiB; falling back to OS mmap"
            );
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_window_and_tiles_keep_xmem_below_512_gib() {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_VRAM_TILES", "1") };
        assert_eq!(address_range(0x3), (1 << 32, (1 << 39) - 1));
        assert_eq!(address_range(0x3 | 2 << 12), (1 << 32, (1 << 39) - 1));
        unsafe { std::env::remove_var("VICTORY_VRAM_TILES") };
        unsafe { std::env::set_var("VICTORY_SPARSE_WINDOW", "1") };
        assert_eq!(address_range(0x3), (1 << 32, (1 << 39) - 1));
        assert_eq!(address_range(0x4), (GRANULARITY, u32::MAX as usize), "32-bit memory stays below 4 GiB");
    }

    #[test]
    fn direct_mode_keeps_xmem_inside_the_512_gib_window() {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_SPARSE_DIRECT", "1") };
        assert_eq!(address_range(0x3), (1 << 32, (1 << 39) - 1));
        assert_eq!(address_range(0x3 | 2 << 12), (1 << 32, (1 << 39) - 1));
        assert_eq!(address_range(0x4), (GRANULARITY, u32::MAX as usize), "32-bit memory is below 4 GiB");
    }

    #[test]
    fn the_title_heap_ceiling_caps_xmem_without_direct_mode() {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_TITLE_HEAP_BELOW_GIB", "512") };
        assert_eq!(address_range(0x3), (1 << 32, (512usize << 30) - 1));
        assert_eq!(address_range(0x3 | 2 << 12), (1 << 32, (512usize << 30) - 1));
        assert_eq!(address_range(0x4), (GRANULARITY, u32::MAX as usize), "32-bit memory is below 4 GiB");
    }

    #[test]
    fn ranges() {
        assert_eq!(address_range(0x3), (1 << 32, (1 << 40) - 1));
        assert_eq!(address_range(0x1000 | 0x3), (1 << 32, (1 << 46) - 1));
        assert_eq!(address_range(0x7), (GRANULARITY, u32::MAX as usize));
    }

    #[test]
    fn maps_below_two_to_the_forty() {
        // SAFETY: an anonymous mapping, released below.
        let p = unsafe {
            mmap_in_range(
                1 << 24,
                0x3,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            )
        }
        .expect("a gap below 2^40");
        assert!((p as usize) + (1 << 24) <= 1 << 40 && (p as usize) >= 1 << 32);
        assert_eq!(p as usize % GRANULARITY, 0);
        // SAFETY: the mapping made above.
        unsafe { libc::munmap(p, 1 << 24) };
    }
}
