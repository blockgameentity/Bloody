//! Tests of the Windows halves of xmem: sections as the physical pages, placeholders
//! as the title's 64 KiB-page reservations, the address range, and the books' answer
//! to the GPU side (the section handle in `PhysRun::fd`).

use std::ffi::c_void;

use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::Memory::{
    FILE_MAP_WRITE, MEM_RESERVE as RESERVED, MEMORY_BASIC_INFORMATION, MapViewOfFile,
    UnmapViewOfFile, VirtualQuery,
};

use super::*;

const PAGE: usize = 64 << 10;
/// The console's kind for a reservation that physical pages are later shown in:
/// `MEM_RESERVE`, 2 MiB-page and 64 KiB-page bits.
const RESERVE_64K: u32 = 0x2000 | 0x2000_0000 | 0x40_0000;

/// A placeholder reservation of `pages` 64 KiB pages and `n` physical pages.
fn arena(pages: usize) -> usize {
    // SAFETY: a fresh reservation of our own.
    let at = unsafe {
        XMemVirtualAlloc(std::ptr::null_mut(), pages * PAGE, RESERVE_64K, 3, 0)
    };
    assert!(!at.is_null(), "{}", std::io::Error::last_os_error());
    at as usize
}

fn physical(n: usize) -> Vec<usize> {
    let (mut count, mut numbers) = (n, vec![0usize; n]);
    assert_eq!(XMemAllocatePhysicalPages(0, &mut count, numbers.as_mut_ptr()), 1);
    assert_eq!(count, n);
    numbers
}

fn state(at: usize) -> u32 {
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a plain query.
    unsafe { VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    info.State
}

fn put(at: usize, v: u8) {
    // SAFETY: a mapped page of ours.
    unsafe { (at as *mut u8).write_volatile(v) };
}

fn get(at: usize) -> u8 {
    // SAFETY: a mapped page of ours.
    unsafe { (at as *const u8).read_volatile() }
}

/// A reservation with no address of its own lands in `[4 GiB, 2^40)` and on a 64 KiB
/// boundary, as a placeholder (inaccessible until pages are shown in it); with the
/// 32-bit flag it lands below 4 GiB.
#[test]
fn a_reservation_lands_in_the_range_as_a_placeholder() {
    let base = arena(16);
    assert_eq!(base % PAGE, 0);
    assert!((1usize << 32..1 << 40).contains(&base), "{base:#x}");
    assert_eq!(state(base), RESERVED, "a placeholder");
    // SAFETY: as above, 32-bit graphics memory.
    let low = unsafe { XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, 0x2000 | 0x1000, 4, 4) };
    assert!(!low.is_null() && (low as usize) < 1 << 32, "{low:p}");
}

/// The same physical page shown at two addresses is one memory; a map over part of
/// a view keeps the rest of it; a null map is a placeholder again.
#[test]
fn pages_alias_split_and_unmap() {
    let base = arena(32);
    let pages = physical(8);
    // SAFETY: our own reservation and page numbers.
    unsafe {
        assert_eq!(XMemMapPhysicalPages(base as *mut _, 4, pages.as_ptr()), base as *mut _);
        // The same pages again, elsewhere.
        let again = base + 16 * PAGE;
        XMemMapPhysicalPages(again as *mut _, 4, pages.as_ptr());
        put(base + 2 * PAGE + 5, 0x5a);
        assert_eq!(get(again + 2 * PAGE + 5), 0x5a, "an alias is the same memory");
        // A different page over the middle of the first view.
        XMemMapPhysicalPages((base + PAGE) as *mut _, 1, pages[4..].as_ptr());
        assert_eq!(get(base + 2 * PAGE + 5), 0x5a, "the rest of the view is kept");
        put(base + PAGE, 7);
        assert_eq!(get(again + PAGE), 0, "page 1 no longer shows the same page");
        assert_eq!(get(again), get(base), "pages 0 are still shared");
        // Unmap the first view: placeholder again, the alias stays.
        XMemMapPhysicalPages(base as *mut _, 4, std::ptr::null());
        assert_eq!(state(base), RESERVED, "a placeholder");
        assert_eq!(get(again + 2 * PAGE + 5), 0x5a, "the alias outlives the unmap");
        // And it can be shown again.
        XMemMapPhysicalPages(base as *mut _, 4, pages.as_ptr());
        assert_eq!(get(base + 2 * PAGE + 5), 0x5a);
    }
    XMemFreePhysicalPages(8, pages.as_ptr());
}

/// A scatter list with a null entry shows zeros there, and `map_alias` copies the view
/// of one range to another (the page mapper of the title's tiled heap).
#[test]
fn scatter_and_alias() {
    let base = arena(16);
    let pages = physical(4);
    let list = [pages[0], 0, pages[2]];
    let at = [base, base + PAGE, base + 2 * PAGE].map(|a| a as *mut c_void);
    // SAFETY: our own reservation and page numbers.
    unsafe {
        assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 3, list.as_ptr()), 1);
        put(base + PAGE, 3);
        put(base, 9);
        assert_eq!(get(base + PAGE), 3, "the null entry is private zero memory");
        // Page 1 is no physical page of the books: refused (false), the rest shown.
        assert!(!map_alias((base + 8 * PAGE) as u64, base as u64, 3 * PAGE as u64));
        assert_eq!(get(base + 8 * PAGE), 9, "the alias shows page 0");
        assert!(map_alias((base + 8 * PAGE) as u64, 0, PAGE as u64));
        assert_eq!(get(base + 8 * PAGE), 0, "from 0: zeros");
    }
    XMemFreePhysicalPages(4, pages.as_ptr());
}

/// What the GPU side is given: the run that shows an address, with the section's
/// handle in `fd` (usable: map it privately, see the title's bytes), the byte offset
/// in the section and the length that continues; two adjacent views of consecutive
/// pages are one run.
#[test]
fn the_books_name_the_section() {
    let base = arena(16);
    let pages = physical(6);
    // SAFETY: our own reservation and page numbers.
    unsafe {
        XMemMapPhysicalPages((base + 4 * PAGE) as *mut _, 2, pages[1..].as_ptr());
        XMemMapPhysicalPages((base + 6 * PAGE) as *mut _, 2, pages[3..].as_ptr());
    }
    put(base + 5 * PAGE + 1, 0x77);
    let run = alias::run_lookup((base + 7 * PAGE) as u64).expect("shown");
    assert_eq!(
        (run.va as usize, run.offset as usize, run.len as usize),
        (base + 4 * PAGE, PAGE, 4 * PAGE),
        "two maps of consecutive pages are one run"
    );
    assert_eq!(run.size as usize, 6 * PAGE);
    assert!(run.fd != -1);
    assert!(alias::run_lookup(base as u64).is_none(), "nothing shown there");
    // The handle as the GPU side receives it: sign-extended back, mapped privately.
    let section = run.fd as isize as HANDLE;
    // SAFETY: a view of the section the books named.
    let mine = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, run.size as usize) };
    assert!(!mine.Value.is_null(), "{}", std::io::Error::last_os_error());
    let seen = unsafe { (mine.Value as *const u8).add(2 * PAGE + 1).read_volatile() };
    assert_eq!(seen, 0x77, "the private view sees what the title wrote");
    // SAFETY: the view above.
    unsafe { UnmapViewOfFile(mine) };
    drop(run);
    XMemFreePhysicalPages(6, pages.as_ptr());
}

/// DirectStorage writes into pages that are not shown anywhere, through the kept view
/// of the section; a run of one section is a window with no mapping; what is written
/// shows wherever the pages are shown later.
#[test]
fn writes_reach_pages_before_and_after_they_are_shown() {
    let base = arena(8);
    let pages = physical(3);
    assert!(write_physical(&pages, PAGE - 2, &[1, 2, 3, 4]));
    let mut window = page_window(&pages, PAGE - 2, 4).expect("one run of one section");
    assert_eq!(window.bytes(), [1, 2, 3, 4]);
    window.bytes().copy_from_slice(&[9, 8, 7, 6]);
    window.finish(4);
    // SAFETY: our own reservation and page numbers.
    unsafe { XMemMapPhysicalPages(base as *mut _, 3, pages.as_ptr()) };
    assert_eq!(get(base + PAGE - 2), 9);
    assert_eq!(get(base + PAGE + 1), 6);
    assert!(!write_physical(&pages[..1], 0, &vec![0; PAGE + 1]), "past the pages");
    XMemFreePhysicalPages(3, pages.as_ptr());
}

/// Releasing a reservation takes its views back first (the host will not release a
/// placeholder that holds views) and the books forget the pages.
#[test]
fn releasing_a_reservation_with_views() {
    let base = arena(8);
    let pages = physical(2);
    // SAFETY: our own reservation and page numbers.
    unsafe { XMemMapPhysicalPages(base as *mut _, 2, pages.as_ptr()) };
    assert!(alias::run_lookup(base as u64).is_some());
    // SAFETY: the reservation made above.
    let done = unsafe { mapping::title_virtual_free(base as *mut _, 0, 0x8000) };
    assert_ne!(done, 0, "{}", std::io::Error::last_os_error());
    assert!(alias::run_lookup(base as u64).is_none(), "the books forgot it");
    XMemFreePhysicalPages(2, pages.as_ptr());
}

/// Coordinator question (devmem release on Windows): is the host's page discard
/// accepted on a view of a pagefile-backed section? Prints the answers; asserts only
/// that the view survives.
#[test]
fn probe_discard_on_a_section_view() {
    use windows_sys::Win32::System::Memory::{
        DiscardVirtualMemory, MEM_RESET, MEM_RESET_UNDO, OfferVirtualMemory, PAGE_NOACCESS,
        VirtualAlloc,
    };
    let base = arena(4);
    let pages = physical(2);
    // SAFETY: our own reservation, page numbers and views.
    unsafe {
        XMemMapPhysicalPages(base as *mut _, 2, pages.as_ptr());
        XMemMapPhysicalPages((base + 2 * PAGE) as *mut _, 1, pages.as_ptr());
        for i in 0..2 * PAGE {
            put(base + i, 0xAA);
        }
        let say = |what: &str, ok: bool| {
            println!("PROBE {what}: ok={ok} error={}", std::io::Error::last_os_error());
        };
        let reset = VirtualAlloc(base as *const c_void, PAGE, MEM_RESET, PAGE_NOACCESS);
        say("VirtualAlloc(MEM_RESET)", !reset.is_null());
        println!("PROBE after reset: first byte {:#x}", get(base));
        let undo = VirtualAlloc(base as *const c_void, PAGE, MEM_RESET_UNDO, PAGE_NOACCESS);
        say("VirtualAlloc(MEM_RESET_UNDO)", !undo.is_null());
        let discard = DiscardVirtualMemory(base as *mut c_void, PAGE);
        println!("PROBE DiscardVirtualMemory: status={discard}");
        println!("PROBE after discard: first byte {:#x}", get(base));
        println!("PROBE after discard, through a second view of the same page: {:#x}", get(base + 2 * PAGE));
        let offer = OfferVirtualMemory(base as *mut c_void, PAGE, 1);
        println!("PROBE OfferVirtualMemory: status={offer}");
        println!("PROBE after offer: first byte {:#x}", get(base + PAGE));
    }
    XMemFreePhysicalPages(2, pages.as_ptr());
}
