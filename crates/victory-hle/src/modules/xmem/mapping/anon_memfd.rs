//! Sparse `memfd` backing for eligible anonymous `XMemVirtualAlloc` arenas.
//!
//! When `VICTORY_VRAM_TILES` / `VICTORY_SPARSE_DIRECT` is active, anonymous
//! `MAP_PRIVATE | MAP_ANONYMOUS` arenas have `fd = -1` and would otherwise be
//! bypassed by `vram_tiles`, stranding the title's hottest compute buffers in
//! Host RAM over PCIe. Overlaying eligible `[64 KiB ..= 1 GiB]` reservations
//! with a sparse `Backing` (`memfd_create` + `MAP_SHARED | MAP_FIXED`) and
//! recording them in `alias` + `victory_gpu::note_anon_memfd` lets `vram_tiles`
//! promote them into strictly `DEVICE_LOCAL` VRAM with full `PROT_NONE`
//! readback coherence, DirectStorage compatibility, and `MEM_DECOMMIT` /
//! `MEM_RELEASE` cleanup.

use std::ffi::c_void;
use std::sync::OnceLock;

use super::GRANULARITY;
use super::super::alias;
use super::super::host::Backing;
use super::super::pages::{PAGE, PageSlice};

/// Sparse-window ceiling (`512 GiB`): arenas above this cannot be bound into
/// the `[0, 2^39)` sparse window.
const SPARSE_WINDOW_TOP: u64 = 1u64 << 39;

/// Upper bound for uncommitted reservations so multi-GiB placeholder/tiled
/// arenas (`3.3 GiB`, `6.09 GiB`, `24 GiB`) do not bloat `Books::shown`.
const MAX_RESERVE_BYTES: usize = 3usize << 30;

/// Upper bound for explicitly committed arenas (covers the 2.15 GiB WC GPU heap).
const MAX_COMMIT_BYTES: usize = 4usize << 30;

fn env_on(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| {
        !v.is_empty()
            && v != "0"
            && !v.eq_ignore_ascii_case("false")
            && !v.eq_ignore_ascii_case("off")
    })
}

/// Active when `VICTORY_ANON_MEMFD=1`, or by default whenever any VRAM tile /
/// sparse-direct mode is requested unless `VICTORY_ANON_MEMFD=0`.
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_from_env(|k| std::env::var_os(k).map(|v| v.to_string_lossy().into_owned())))
}

fn is_on(v: &str) -> bool {
    !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false") && !v.eq_ignore_ascii_case("off")
}

fn enabled_from_env(get: impl Fn(&str) -> Option<String>) -> bool {
    if let Some(v) = get("VICTORY_ANON_MEMFD") {
        return is_on(&v);
    }
    if get("VICTORY_SPARSE_DIRECT").is_some_and(|v| is_on(&v)) {
        return true;
    }
    let tiles = ["VICTORY_VRAM_TILES", "VICTORY_VRAM_TILES_FAST"]
        .iter()
        .any(|k| get(k).is_some_and(|v| is_on(&v)));
    tiles && get("VICTORY_VRAM_TILES_GPU_WRITTEN").is_some_and(|v| v == "1")
}

/// Whether a fresh `XMemVirtualAlloc` request qualifies for sparse `memfd` backing.
pub(super) fn eligible(
    address_is_null: bool,
    commits: bool,
    protection_bits: libc::c_int,
    is_placeholder: bool,
    size: usize,
) -> bool {
    let cap = if commits { MAX_COMMIT_BYTES } else { MAX_RESERVE_BYTES };
    address_is_null
        && !is_placeholder
        && protection_bits != libc::PROT_NONE
        && size >= GRANULARITY
        && size <= cap
}

/// Overlays `[mapped, mapped + size)` (already reserved via `mmap`) with a
/// sparse `memfd` (`MAP_SHARED | MAP_FIXED`), records its pages in `alias`,
/// and marks the range GPU-writable (`PROT_NONE` on tile promotion).
///
/// Falls back cleanly (leaving the original anonymous mapping untouched) if
/// alignment, sparse-window range, `memfd_create`, or `mmap` fails.
pub(super) unsafe fn attach(
    mapped: *mut c_void,
    size: usize,
    protection_bits: libc::c_int,
    commits: bool,
) -> bool {
    let addr = mapped as usize;
    if !addr.is_multiple_of(PAGE) || size == 0 || !size.is_multiple_of(PAGE) {
        return false;
    }
    let Some(end) = (addr as u64).checked_add(size as u64) else {
        return false;
    };
    if end > SPARSE_WINDOW_TOP {
        return false;
    }
    let Some(backing) = Backing::create(size) else {
        return false;
    };
    // SAFETY: `[mapped, mapped + size)` was just reserved by `XMemVirtualAlloc`
    // and is not yet visible to guest code; `MAP_SHARED | MAP_FIXED` replaces it
    // atomically with our sparse memfd.
    let overlaid = unsafe {
        libc::mmap(
            mapped,
            size,
            protection_bits,
            libc::MAP_SHARED | libc::MAP_FIXED,
            backing.fd,
            0,
        )
    };
    if overlaid == libc::MAP_FAILED {
        tracing::warn!(
            at = format_args!("{mapped:p}"),
            size,
            errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0),
            "anon_memfd: MAP_SHARED overlay failed; keeping anonymous mapping"
        );
        return false;
    }
    if commits && size >= (2 << 20) && !victory_core::thp::refused() && !env_on("VICTORY_HUGEPAGES_OFF") {
        // SAFETY: advice on the mapping we just installed.
        if !std::env::var_os("VICTORY_HUGEPAGES").is_some_and(|v| v == "0") {
            unsafe { libc::madvise(mapped, size, libc::MADV_HUGEPAGE) };
        }
    }
    let pages = size / PAGE;
    alias::record(addr, &PageSlice { backing, index: 0 }, pages);
    victory_gpu::note_anon_memfd(addr as u64, size as u64);
    if size >= (16 << 20) {
        tracing::info!(
            at = format_args!("{mapped:p}"),
            size,
            mib = size >> 20,
            commits,
            "anon_memfd: backed XMemVirtualAlloc arena with sparse memfd"
        );
    }
    true
}

/// Cleans up `alias` books and `anon_memfd` tracking before `munmap` in
/// `XMemVirtualFree(MEM_RELEASE)`.
pub(super) fn on_release(addr: usize, size: usize) {
    victory_gpu::forget_anon_memfd(addr as u64);
    alias::forget(addr, size);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_coupling_defaults_on_for_tiles_and_direct_and_respects_override() {
        let none = |_: &str| None;
        assert!(!enabled_from_env(none));
        assert!(!enabled_from_env(|k| (k == "VICTORY_VRAM_TILES").then(|| "1".into())));
        assert!(enabled_from_env(|k| match k {
            "VICTORY_VRAM_TILES" | "VICTORY_VRAM_TILES_GPU_WRITTEN" => Some("1".into()),
            _ => None,
        }));
        assert!(enabled_from_env(|k| (k == "VICTORY_SPARSE_DIRECT").then(|| "1".into())));
        assert!(enabled_from_env(|k| (k == "VICTORY_ANON_MEMFD").then(|| "1".into())));
        assert!(!enabled_from_env(|k| match k {
            "VICTORY_VRAM_TILES" | "VICTORY_VRAM_TILES_GPU_WRITTEN" => Some("1".into()),
            "VICTORY_ANON_MEMFD" => Some("0".into()),
            _ => None,
        }));
    }

    #[test]
    fn eligibility_covers_working_arenas_and_skips_placeholders_and_huge_reserves() {
        let rw = libc::PROT_READ | libc::PROT_WRITE;
        assert!(eligible(true, true, rw, false, 64 << 10));
        assert!(eligible(true, false, rw, false, 256 << 20));
        assert!(eligible(true, false, rw, false, 3 << 30));
        assert!(!eligible(true, false, rw, false, 3_542_286_336));
        assert!(eligible(true, true, rw, false, 2_305_818_624));
        assert!(eligible(true, true, rw, false, 4 << 30));
        assert!(!eligible(true, true, rw, false, 5 << 30));
        assert!(!eligible(true, true, rw, false, 4096));
        assert!(!eligible(false, true, rw, false, 64 << 10));
        assert!(!eligible(true, true, libc::PROT_NONE, false, 64 << 10));
        assert!(!eligible(true, false, rw, true, 64 << 10));
    }

    #[test]
    fn attach_populates_run_lookup_and_decommit_and_release_clean_up() {
        // SAFETY: nextest isolates each test in its own process.
        unsafe {
            std::env::set_var("VICTORY_VRAM_TILES", "1");
            std::env::set_var("VICTORY_ANON_MEMFD", "1");
        }
        let size = 2 * PAGE;
        // SAFETY: allocate via XMemVirtualAlloc so range::mmap_in_range places below 512 GiB.
        let p = unsafe {
            super::super::XMemVirtualAlloc(
                std::ptr::null_mut(),
                size,
                super::super::super::MEM_RESERVE | super::super::super::MEM_COMMIT,
                0x3,
                super::super::super::PAGE_READWRITE,
            )
        };
        assert!(!p.is_null());
        let addr = p as u64;
        let run = alias::run_lookup(addr).expect("anon_memfd arena should appear as PhysRun");
        assert!(run.fd >= 0);
        assert_eq!(run.va, addr);
        assert_eq!(run.len, size as u64);

        // Write a sentinel byte, decommit page 0, verify page 0 reads 0 and page 1 keeps its byte.
        // SAFETY: mapped RW above.
        unsafe {
            *(p as *mut u8) = 0x5A;
            *(p as *mut u8).add(PAGE) = 0xA5;
            assert_eq!(super::super::XMemVirtualFree(p, PAGE, super::super::MEM_DECOMMIT), 1);
            assert_eq!(*(p as *const u8), 0);
            assert_eq!(*(p as *const u8).add(PAGE), 0xA5);
        }
        assert!(alias::run_lookup(addr).is_none());
        assert!(alias::run_lookup(addr + PAGE as u64).is_some());

        // Release the whole allocation and verify books are cleared.
        // SAFETY: mapped above.
        unsafe {
            assert_eq!(super::super::XMemVirtualFree(p, 0, super::super::MEM_RELEASE), 1);
        }
        assert!(alias::run_lookup(addr + PAGE as u64).is_none());
    }
}
