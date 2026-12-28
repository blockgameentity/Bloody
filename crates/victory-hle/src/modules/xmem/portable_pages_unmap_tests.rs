use super::*;

fn at(page: usize) -> *mut c_void {
    (0x7f00_0000_0000usize + page * PAGE) as *mut c_void
}

#[test]
fn consecutive_addresses_are_one_run_and_a_gap_or_a_null_starts_another() {
    let addrs = [at(4), at(5), at(6), at(9), std::ptr::null_mut(), at(10), at(2)];
    let base = 0x7f00_0000_0000usize;
    assert_eq!(
        unmap_runs(&addrs, true),
        vec![(base + 4 * PAGE, 3 * PAGE), (base + 9 * PAGE, 2 * PAGE), (base + 2 * PAGE, PAGE)],
        "a null is skipped (pages 9 and 10 still touch), a gap or a lower address starts a new run"
    );
}

#[test]
fn with_merging_off_every_page_is_its_own_run() {
    let addrs = [at(1), at(2), at(3)];
    assert_eq!(unmap_runs(&addrs, false).len(), 3);
    assert_eq!(unmap_runs(&addrs, false).iter().map(|r| r.1).sum::<usize>(), 3 * PAGE);
}

/// Root tables still queued for a stamp (`VICTORY_STAMP_LATE`) are stamped before memory goes or loses its write bit.
#[cfg(target_os = "linux")]
#[test]
fn every_call_that_takes_memory_away_tells_the_gpu_side_first() {
    use crate::modules::xmem::{XMemVirtualAlloc, XMemVirtualFree};
    let told = |what: &str, call: &mut dyn FnMut()| {
        let before = victory_gpu::unmaps_told();
        call();
        assert!(victory_gpu::unmaps_told() > before, "{what}");
    };
    let (reserve_commit, len) = (0x3000, 4 * PAGE);
    // SAFETY: a reservation of this test's own, used until its release.
    unsafe {
        let at = XMemVirtualAlloc(std::ptr::null_mut(), len, reserve_commit, 0, 4);
        assert!(!at.is_null());
        let mut was = 0;
        told("commit over", &mut || { let _ = XMemVirtualAlloc(at, len, 0x1000, 0, 4); });
        told("protect", &mut || { let _ = crate::linux::w32_base::VirtualProtect(at, len, 0x02, &mut was); });
        let _ = crate::linux::w32_base::VirtualProtect(at, len, 0x04, &mut was);
        told("unmap pages", &mut || { let _ = XMemMapPhysicalPages(at, 4, std::ptr::null()); });
        told("unmap scattered pages", &mut || { let _ = XMemMapPhysicalPagesScatter(&at, 1, std::ptr::null()); });
        told("free pages", &mut || { let _ = XMemFreePhysicalPages(0, std::ptr::NonNull::dangling().as_ptr()); });
        told("decommit", &mut || { let _ = XMemVirtualFree(at, PAGE, 0x4000); });
        told("release", &mut || { let _ = XMemVirtualFree(at, 0, 0x8000); });
    }
}
