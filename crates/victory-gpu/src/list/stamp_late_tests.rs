//! `stamp_late`: tables stamped behind the recording thread hold the bytes and the cache entries the stamp in place
//! leaves, in the thread's order; no wait returns early; a table filled again is stamped at the join.
//!
//! `cargo nextest run -p victory-gpu --lib late_tests`

use std::sync::atomic::Ordering::SeqCst;

use super::super::super::stamp_late::{self, RAN, Why, counter, queue};
use super::super::super::{stamp_defer, table_cache, table_fill, table_shared, table_store};
use super::super::bench::{HEAP, PAGE, Rng, Slots, TEXTURES};
use super::super::contention_bench::world;
use super::{CB, CELL, TABLES, TEX, bytes, fill, filled, first_difference, unstamped};
use crate::resource::{hold_import, retire_imports};

fn late(on: Option<bool>) {
    stamp_late::TEST_ON.with(|t| t.set(on));
    stamp_defer::TEST_ON.with(|t| t.set(on.map(|_| false)));
    super::super::TEST_ON.with(|t| t.set(on.map(|_| true)));
}

fn fresh() {
    table_store::clear();
    table_fill::clear();
    super::super::clear();
}

fn done(_heap: Slots) {
    late(None);
    retire_imports(CB, CB + (64 << 20));
    retire_imports(TEX, TEX + (TEXTURES << 16));
}

/// The constants' import at the device address `n` stands for, as a remap leaves it.
fn import(n: u64) {
    retire_imports(CB, CB + (64 << 20));
    hold_import(CB, 64 << 20, 11, 0xd800_0000_0000 + n * 0x1_0000_0000);
}

/// Fills, sets, descriptor writes, texture retires, import moves and waits at random; at the end every table is set.
/// `on(n)`: the switch at call `n`. `shared`: other threads run streams too, so this one leaves the imports alone.
fn stream(seed: u64, heap: &Slots, page: &Slots, on: fn(usize) -> bool, shared: bool) {
    late(Some(on(0)));
    let mut rng = Rng(seed);
    let set = |t: usize| stamp_late::ensure(page.at(t * CELL));
    if !shared {
        import(0);
    }
    for t in 0..TABLES {
        fill(&mut rng, heap, page, t);
    }
    for n in 0..5000 {
        late(Some(on(n)));
        let t = rng.below(TABLES as u64) as usize;
        let k = rng.below(1 << 20);
        match rng.below(40) {
            0..=9 => fill(&mut rng, heap, page, t),
            10..=12 => {
                let to = page.at(t * CELL + k as usize % 2);
                // SAFETY: slots of the test's own buffers.
                unsafe { std::ptr::copy_nonoverlapping(heap.at(k as usize % 32_768) as *const u8, to as *mut u8, 32) };
                table_cache::bump_range(to, to + 32);
            }
            13 => table_shared::bump_key((TEX + ((k % TEXTURES) << 16)) as usize),
            14 if !shared && k.is_multiple_of(4) => import(1 + k % 3),
            15 => stamp_late::join(),
            16 => stamp_late::settle(Why::Copy),
            _ => set(t),
        }
    }
    if !shared {
        import(0);
    }
    for t in 0..TABLES {
        set(t);
    }
    stamp_late::join();
    late(None);
}

/// Which tables the cache still answers for, now and after each of a few textures is retired: what a stamp notes
/// beside the bytes.
fn answers(page: &Slots) -> Vec<bool> {
    let ask = || (0..TABLES).map(|t| matches!(table_shared::lookup(page.at(t * CELL), crate::frame::current()), table_shared::Lookup::Done));
    let mut all: Vec<bool> = ask().collect();
    for k in [3u64, 77, 300] {
        for key in k..k + 8 {
            table_shared::bump_key((TEX + (key << 16)) as usize);
        }
        all.extend(ask());
    }
    all
}

#[test]
fn late_stamps_leave_the_bytes_and_the_cache_of_stamps_in_place() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    let (here, behind) = (Slots::low(PAGE + 1, 0x7b_0000_0000), Slots::low(PAGE + 1, 0x7b_0400_0000));
    let slots = TABLES * CELL;
    for seed in [0x51u64, 0x1234_5678_9abc, 0xdead_beef, 7, 99, 0xabc_def1] {
        fresh();
        stream(seed, &heap, &here, |_| false, false);
        let want = answers(&here);
        assert!(want.iter().any(|a| *a) && want.iter().any(|a| !a), "the retires reach some tables and not all");
        fresh();
        let before = counter("queued");
        stream(seed, &heap, &behind, |_| true, false);
        assert!(counter("queued") > before + 1000);
        assert!(bytes(&here, slots) == bytes(&behind, slots), "seed {seed:#x}: {}", first_difference(&here, &behind, slots));
        // A stamp that raced a retire is used and not kept, so the late side may miss where the other one hits; never the reverse.
        let got = answers(&behind);
        assert!(want.iter().zip(&got).all(|(w, g)| *w || !g), "seed {seed:#x}: an entry outlives a retire");
        assert!(got.iter().filter(|a| **a).count() * 10 >= want.iter().filter(|a| **a).count() * 9, "seed {seed:#x}: entries are lost");
    }
    assert_eq!(counter("panicked"), 0);
    done(heap);
}

#[test]
fn five_threads_at_once_leave_the_bytes_of_each_alone() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    import(0);
    let page = |t: u64, on: u64| Slots::low(PAGE + 1, 0x7b_2000_0000 + (t * 2 + on) * 0x400_0000);
    let pages: Vec<_> = (0..5).map(|t| (page(t, 0), page(t, 1))).collect();
    let slots = TABLES * CELL;
    fresh();
    for (t, (here, _)) in pages.iter().enumerate() {
        stream(100 + t as u64, &heap, here, |_| false, true);
    }
    fresh();
    std::thread::scope(|s| {
        for (t, (_, behind)) in pages.iter().enumerate() {
            let heap = &heap;
            s.spawn(move || stream(100 + t as u64, heap, behind, |_| true, true));
        }
    });
    for (t, (here, behind)) in pages.iter().enumerate() {
        assert!(bytes(here, slots) == bytes(behind, slots), "thread {t}: {}", first_difference(here, behind, slots));
    }
    done(heap);
}

#[test]
fn a_wait_returns_with_every_table_set_before_it_stamped_in_the_order_they_were_set() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    let page = Slots::low(PAGE + 1, 0x7b_0800_0000);
    let tables = 60;
    for held in [true, false] {
        filled(&heap, &page, tables);
        late(Some(true));
        queue::HOLD.store(held, SeqCst);
        *RAN.lock() = Some(Vec::new());
        let order: Vec<u64> = (0..tables).map(|t| page.at(t * 37 % tables * CELL)).collect();
        for &table in &order {
            stamp_late::ensure(table);
        }
        if held {
            assert!(unstamped(&page, tables) > 0, "the helper is held: nothing is stamped on the recording thread");
        }
        // From another thread, as the title submits.
        std::thread::scope(|s| s.spawn(stamp_late::join).join().unwrap());
        assert_eq!(unstamped(&page, tables), 0);
        assert_eq!(RAN.lock().take().unwrap(), order, "held {held}");
        queue::HOLD.store(false, SeqCst);
    }
    done(heap);
}

/// Page mapped below `2^40` so `table_fill::pack` accepts every table address on Windows too
/// (`Slots::low` falls back to a heap `Vec` outside Unix, which Windows HEASLR places >= `2^40`).
struct LowPage {
    #[cfg(unix)]
    slots: Slots,
    #[cfg(windows)]
    ptr: *mut u8,
}

impl LowPage {
    fn new(n: usize, hint: u64) -> Self {
        #[cfg(unix)]
        {
            Self { slots: Slots::low(n, hint) }
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
            let bytes = n * 32;
            let mut at = hint;
            while at + bytes as u64 <= (1u64 << 40) {
                // SAFETY: fresh private read-write reservation below `2^40` for this test.
                let p = unsafe { VirtualAlloc(at as *const _, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
                if !p.is_null() {
                    return Self { ptr: p.cast() };
                }
                at = at.saturating_add(0x0400_0000);
            }
            panic!("could not reserve {bytes} bytes below 2^40 (hint {hint:#x})");
        }
    }

    fn at(&self, i: usize) -> u64 {
        #[cfg(unix)]
        {
            self.slots.at(i)
        }
        #[cfg(windows)]
        {
            self.ptr as u64 + i as u64 * 32
        }
    }
}

#[cfg(windows)]
impl Drop for LowPage {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was returned by `VirtualAlloc(..., MEM_RESERVE | MEM_COMMIT, ...)`.
        unsafe {
            windows_sys::Win32::System::Memory::VirtualFree(
                self.ptr.cast(),
                0,
                windows_sys::Win32::System::Memory::MEM_RELEASE,
            );
        }
    }
}

fn fill_at(rng: &mut Rng, heap: &Slots, page: &LowPage, t: usize) {
    let len = 2 + rng.below(9) as usize;
    for k in 0..CELL {
        // SAFETY: slots of the test's own buffers.
        unsafe {
            if k < len {
                let from = rng.below(HEAP as u64) as usize;
                std::ptr::copy_nonoverlapping(heap.at(from) as *const u8, page.at(t * CELL + k) as *mut u8, 32);
                std::ptr::write_bytes((page.at(t * CELL + k) + 12) as *mut u8, 0, 16);
            } else {
                std::ptr::write_bytes(page.at(t * CELL + k) as *mut u8, 0, 32);
            }
        }
    }
    super::super::super::table_cache::bump_range(page.at(t * CELL), page.at((t + 1) * CELL));
    super::super::super::table_fill::note_count(page.at(t * CELL), len as u64);
}

fn filled_at(heap: &Slots, page: &LowPage, tables: usize) {
    let mut rng = Rng(0x77);
    table_store::clear();
    table_fill::clear();
    for t in 0..tables {
        fill_at(&mut rng, heap, page, t);
    }
}

fn unstamped_at(page: &LowPage, tables: usize) -> usize {
    let mut n = 0;
    for i in 0..tables * CELL {
        // SAFETY: slots of the page the test made.
        let (tag, dev) = unsafe { ((page.at(i) as *const u32).read_unaligned(), ((page.at(i) + 16) as *const u64).read_unaligned()) };
        n += usize::from(tag == 0x4549_5676 && dev == 0);
    }
    n
}

#[test]
fn a_table_filled_again_is_stamped_at_the_join_and_vouched_for_by_nobody() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    let page = LowPage::new(PAGE + 1, 0x7b_0c00_0000);
    filled_at(&heap, &page, 2);
    late(Some(true));
    queue::HOLD.store(true, SeqCst);
    stamp_late::ensure(page.at(0));
    stamp_late::ensure(page.at(CELL));
    // The hook of the second fill has come, its records may not have.
    fill_at(&mut Rng(5), &heap, &page, 0);
    let (conflicts, bare) = (counter("conflict_refilled"), unstamped_at(&page, 1));
    assert!(bare > 0);
    stamp_late::settle(Why::Copy);
    assert_eq!(counter("conflict_refilled"), conflicts + 1);
    assert_eq!(unstamped_at(&page, 1), bare, "the helper writes nothing into a fill that may go on");
    assert_eq!(unstamped_at(&page, 2), bare, "the other table is stamped");
    // A list may read the new fill without another set.
    stamp_late::join();
    assert_eq!(unstamped_at(&page, 1), 0, "the submission does");
    let kept = || matches!(table_shared::lookup(page.at(0), crate::frame::current()), table_shared::Lookup::Done);
    assert!(!kept(), "no entry vouches for slots still to be written");
    // The rest of the fill comes, with no hook of its own, and then its set.
    // SAFETY: slots of the test's own buffers.
    unsafe { std::ptr::write_bytes((page.at(0) + 12) as *mut u8, 0, 16) };
    stamp_late::ensure(page.at(0));
    stamp_late::join();
    assert_eq!(unstamped_at(&page, 1), 0);
    assert!(kept());
    queue::HOLD.store(false, SeqCst);
    done(heap);
}

#[test]
fn only_a_newer_fill_is_a_conflict() {
    for (noted, now, conflict) in [(Some(4), Some(4), false), (Some(4), Some(6), true), (None, Some(6), true), (Some(4), None, false), (None, None, false)] {
        assert_eq!(stamp_late::refilled(noted, now), conflict, "{noted:?} {now:?}");
    }
}

#[test]
fn a_full_ring_and_a_switch_turned_off_stamp_here_after_what_is_queued() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    let page = Slots::low(PAGE + 1, 0x7b_1000_0000);
    let tables = queue::CAP as usize + 1;
    filled(&heap, &page, tables + 1);
    late(Some(true));
    queue::HOLD.store(true, SeqCst);
    let full = counter("in_place.full");
    for t in 0..tables - 1 {
        stamp_late::ensure(page.at(t * CELL));
    }
    assert_eq!(counter("in_place.full"), full);
    stamp_late::ensure(page.at((tables - 1) * CELL));
    assert_eq!(counter("in_place.full"), full + 1);
    assert_eq!(unstamped(&page, tables), 0, "the queued ones went first");
    filled(&heap, &page, 2);
    stamp_late::ensure(page.at(0));
    assert!(unstamped(&page, 1) > 0);
    late(Some(false));
    stamp_late::ensure(page.at(CELL));
    assert_eq!(unstamped(&page, 2), 0);
    queue::HOLD.store(false, SeqCst);
    done(heap);
}

#[test]
fn rings_are_given_back_and_threads_past_the_last_ring_stamp_here() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    let page = Slots::low(PAGE + 1, 0x7b_1400_0000);
    let threads = queue::MOST + 3;
    let (gate, heap_, page_) = (std::sync::Barrier::new(threads), &heap, &page);
    for _ in 0..2 {
        filled(heap_, page_, threads);
        let refused = counter("in_place.threads");
        std::thread::scope(|s| {
            for t in 0..threads {
                let gate = &gate;
                s.spawn(move || {
                    late(Some(true));
                    gate.wait();
                    stamp_late::ensure(page_.at(t * CELL));
                    gate.wait();
                });
            }
        });
        stamp_late::join();
        assert_eq!(unstamped(page_, threads), 0);
        assert_eq!(counter("in_place.threads"), refused + 3);
        assert_eq!(counter("threads"), queue::MOST as u64);
    }
    done(heap);
}

#[path = "stamp_late_hitch_tests.rs"]
mod hitch_tests;

#[cfg(target_os = "linux")]
#[path = "stamp_late_wait_tests.rs"]
mod wait_tests;
