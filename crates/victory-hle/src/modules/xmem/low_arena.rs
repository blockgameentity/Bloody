//! `VICTORY_HUGE_TABLES=1`: lets 2 MiB entries show the title's whole 32-bit arena.
//!
//! The title allocates 2,960 pages in one call and shows them in five pieces: pages 0..2352 at 0xf6d00000 (constants,
//! buffers), the rest at 0xf4700000 (the descriptor heap with the root tables). A 2 MiB entry needs address and file offset
//! equal modulo 2 MiB, and in one file no base address gives both parts that. So pages never shown yet move, as they are
//! first shown, to a new file at a fitting offset. Nothing is copied: a page nobody was shown holds nothing.

use std::sync::Arc;

use parking_lot::Mutex;
use victory_core::huge::BLOCK;

use super::host::Backing;
use super::pages::{PAGE, PageSlice};

/// Allocations looked at: at least 16 MiB (what is prewarmed for the GPU, so what this module takes that from) and at
/// most 256 MiB; the arena has 185.
const SIZES: std::ops::RangeInclusive<usize> = 16 << 20..=256 << 20;

/// Page numbers go up by this.
const FRAMES: usize = 16;

struct Candidate {
    first: usize,
    shown: Vec<bool>,
}

static CANDIDATES: Mutex<Vec<Candidate>> = Mutex::new(Vec::new());

/// Remembers a new allocation. True = do not import it for the GPU ahead of use: that pins its small pages.
pub(super) fn allocated(first: usize, n: usize) -> bool {
    if !victory_core::huge::enabled() || !SIZES.contains(&(n * PAGE)) {
        return false;
    }
    CANDIDATES.lock().push(Candidate { first, shown: vec![false; n] });
    true
}

/// To be called before the pages `numbers` are looked up to be shown at `address` (`None`: scattered). `move_tail(index of
/// the first page, pages, pages to leave free in front)` puts those pages on a new backing; false = it could not.
pub(super) fn showing(address: Option<usize>, numbers: &[usize], move_tail: impl FnOnce(usize, usize, usize) -> bool, offset_of: impl FnOnce(usize) -> Option<usize>) {
    if !victory_core::huge::enabled() {
        return;
    }
    show_in(&mut CANDIDATES.lock(), address, numbers, move_tail, offset_of);
}

fn show_in(
    all: &mut [Candidate],
    address: Option<usize>,
    numbers: &[usize],
    move_tail: impl FnOnce(usize, usize, usize) -> bool,
    offset_of: impl FnOnce(usize) -> Option<usize>,
) {
    let place = |c: &Candidate, num: usize| {
        let i = num.checked_sub(c.first)? / FRAMES;
        (i < c.shown.len()).then_some(i)
    };
    if let (Some(address), Some(&num)) = (address, numbers.first())
        && let Some((c, i)) = all.iter().find_map(|c| place(c, num).map(|i| (c, i)))
        && numbers.len() * PAGE >= BLOCK
        && address + numbers.len() * PAGE <= 1 << 32
        && numbers.iter().enumerate().all(|(k, &m)| m == num + k * FRAMES)
        && i + numbers.len() <= c.shown.len()
        && !c.shown[i..].contains(&true)
        && offset_of(num).is_some_and(|at| at % BLOCK != address % BLOCK)
    {
        let lead = address % BLOCK / PAGE;
        let moved = move_tail(num, c.shown.len() - i, lead);
        tracing::info!(at = format_args!("{address:#x}"), pages = c.shown.len() - i, lead, moved, "huge tables: unshown pages moved to a fitting file offset");
    }
    for &num in numbers {
        if let Some((c, i)) = all.iter_mut().find_map(|c| place(c, num).map(|i| (c, i))) {
            c.shown[i] = true;
        }
    }
}

/// `pages` slices of a new backing behind `lead` pages that stay a hole.
pub(super) fn fresh(pages: usize, lead: usize) -> Option<impl Iterator<Item = PageSlice>> {
    let backing = Backing::create((pages + lead) * PAGE)?;
    Some((lead..lead + pages).map(move |index| PageSlice { backing: Arc::clone(&backing), index }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// w360's five maps: the file offsets every piece ends up with.
    #[test]
    fn every_piece_of_the_arena_gets_a_fitting_offset() {
        let mut all = vec![Candidate { first: 0x2c610, shown: vec![false; 2960] }];
        // (file, index) of every page.
        let mut at: Vec<(usize, usize)> = (0..2960).map(|i| (0, i)).collect();
        let mut files = 0;
        for (address, i, n) in
            [(0xf6d0_0000, 0, 752), (0xf9c0_0000, 752, 1600), (0xf470_0000, 2352, 160), (0xf510_0000, 2512, 16), (0xf520_0000, 2528, 432)]
        {
            let numbers: Vec<usize> = (i..i + n).map(|k| 0x2c610 + k * FRAMES).collect();
            let old = at.clone();
            show_in(
                &mut all,
                Some(address),
                &numbers,
                |num, pages, lead| {
                    files += 1;
                    let i = (num - 0x2c610) / FRAMES;
                    (0..pages).for_each(|k| at[i + k] = (files, lead + k));
                    true
                },
                |num| Some(old[(num - 0x2c610) / FRAMES].1 * PAGE),
            );
            assert_eq!(at[i].1 * PAGE % BLOCK, address % BLOCK, "{address:#x}");
        }
        assert_eq!(files, 2);
        assert!(at[..2352].iter().all(|p| p.0 == 1) && at[2352..].iter().all(|p| p.0 == 2));
        assert!((1..2352).chain(2353..2960).all(|k| at[k].1 == at[k - 1].1 + 1), "each part stays one run");
    }

    #[test]
    fn a_page_that_was_shown_never_moves() {
        let mut all = vec![Candidate { first: 16, shown: vec![false; 300] }];
        let never = |_, _, _| panic!("moved");
        // One page far behind was scattered somewhere before.
        show_in(&mut all, None, &[16 + 299 * FRAMES], never, |_| None);
        let numbers: Vec<usize> = (0..64).map(|k| 16 + k * FRAMES).collect();
        show_in(&mut all, Some(0xf6d0_0000), &numbers, never, |_| Some(0));
        assert!(all[0].shown[..64].iter().all(|&s| s) && !all[0].shown[64]);
        // Above 4 GiB, and numbers out of order: left alone.
        let mut all = vec![Candidate { first: 16, shown: vec![false; 300] }];
        show_in(&mut all, Some(0x71_0010_0000), &numbers, never, |_| Some(0));
        let mut all = vec![Candidate { first: 16, shown: vec![false; 300] }];
        let back: Vec<usize> = numbers.iter().rev().copied().collect();
        show_in(&mut all, Some(0xf6d0_0000), &back, never, |_| Some(0));
    }

    /// Through the title's own calls, with the switch on: two parts of one allocation at 1 MiB odd addresses. Both end up
    /// at fitting file offsets, zero, apart from each other, and an alias shows the same page.
    #[test]
    fn the_title_calls_show_both_parts_at_fitting_offsets() {
        // SAFETY: nextest runs each test in its own process; nothing has read the switch yet.
        unsafe { std::env::set_var("VICTORY_HUGE_TABLES", "1") };
        const BASE: usize = 0xe010_0000;
        let len = 24 << 20;
        // SAFETY: a reservation of this test at a free address.
        let p = unsafe {
            let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED_NOREPLACE;
            libc::mmap(BASE as *mut _, len, libc::PROT_NONE, flags, -1, 0)
        };
        assert_eq!(p as usize, BASE);
        let mut n = len / PAGE;
        let mut numbers = vec![0usize; n];
        assert_eq!(super::super::pages::XMemAllocatePhysicalPages(0, &mut n, numbers.as_mut_ptr()), 1);
        // The first 9 MiB of the file are shown 15 MiB up, the other 15 MiB below them.
        let (a, b) = numbers.split_at((9 << 20) / PAGE);
        let (low, high) = (BASE, BASE + (15 << 20));
        // SAFETY: inside the reservation, room for all pages.
        unsafe {
            super::super::pages::XMemMapPhysicalPages(high as *mut _, a.len(), a.as_ptr());
            super::super::pages::XMemMapPhysicalPages(low as *mut _, b.len(), b.as_ptr());
            for i in (0..len).step_by(PAGE) {
                let w = (BASE + i) as *mut u64;
                assert_eq!(w.read_volatile(), 0);
                w.write_volatile(i as u64 + 1);
            }
            assert!((0..len).step_by(PAGE).all(|i| ((BASE + i) as *const u64).read_volatile() == i as u64 + 1));
        }
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let hex = |v: &str| usize::from_str_radix(v, 16).unwrap();
        let mut seen = 0;
        for l in maps.lines().filter(|l| l.contains("victory-xmem")) {
            let f: Vec<&str> = l.split_whitespace().collect();
            let (s, e) = f[0].split_once('-').unwrap();
            if hex(s) >= BASE && hex(e) <= BASE + len {
                assert_eq!(hex(s) % BLOCK, hex(f[2]) % BLOCK, "{l}");
                seen += hex(e) - hex(s);
            }
        }
        assert_eq!(seen, len);
        // The second part's first page again, over the last page of the first: the same memory.
        let alias = BASE + len - PAGE;
        // SAFETY: as above.
        unsafe {
            super::super::pages::XMemMapPhysicalPages(alias as *mut _, 1, b.as_ptr());
            (alias as *mut u64).write_volatile(77);
            assert_eq!((low as *const u64).read_volatile(), 77);
        }
    }
}
