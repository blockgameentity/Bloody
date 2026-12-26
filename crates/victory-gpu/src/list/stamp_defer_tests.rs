//! `stamp_defer`: a table stamped by the pool leaves the bytes the inline stamp leaves, no join returns while a note
//! made before it is unstamped, a table noted twice is queued once, and a stuck worker does not hold a join forever.
//!
//! `cargo nextest run -p victory-gpu stamp_defer`

use std::sync::atomic::Ordering::SeqCst;

use super::super::stamp_defer::{self, Pool, TEST_ON};
use super::super::table_shared::{self, Lookup};
use super::contention_bench::world;
use super::bench::{HEAP, PAGE, Rng, Slots, TEXTURES};
use crate::resource::retire_imports;

const CB: u64 = 0x6600_0000_0000;
const TEX: u64 = 0x72_0000_0000;
/// Slots a table's cell holds.
const CELL: usize = 16;
const TABLES: usize = 200;

/// Copies `len` random heap records over table `t`'s cell (the rest zeroed) and tells the fill hook, as the title's fill does.
fn fill(rng: &mut Rng, heap: &Slots, page: &Slots, t: usize) {
    let len = 2 + rng.below(9) as usize;
    for k in 0..CELL {
        // SAFETY: slots of the test's own buffers.
        unsafe {
            if k < len {
                let from = rng.below(HEAP as u64) as usize;
                std::ptr::copy_nonoverlapping(heap.at(from) as *const u8, page.at(t * CELL + k) as *mut u8, 32);
                // A copy of a stamped record carries its stamp: blank size, address and texture slot (the seal stays).
                std::ptr::write_bytes((page.at(t * CELL + k) + 12) as *mut u8, 0, 16);
            } else {
                std::ptr::write_bytes(page.at(t * CELL + k) as *mut u8, 0, 32);
            }
        }
    }
    super::super::table_cache::bump_range(page.at(t * CELL), page.at((t + 1) * CELL));
    super::super::table_fill::note_count(page.at(t * CELL), len as u64);
}

/// A random stream of fills, binds and descriptor rewrites over `TABLES` tables, then a bind of every table.
/// `deferred`: binds go through the pool, with a join now and then at random (as submissions do).
thread_local! {
    /// Ops per table of the last stream on this thread (a failure prints the first differing table's).
    static HISTORY: std::cell::RefCell<Vec<Vec<&'static str>>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn note_op(t: usize, op: &'static str) {
    HISTORY.with(|h| h.borrow_mut()[t].push(op));
}

fn stream(seed: u64, heap: &Slots, page: &Slots, deferred: bool) {
    HISTORY.with(|h| *h.borrow_mut() = vec![Vec::new(); TABLES]);
    TEST_ON.with(|t| t.set(Some(deferred)));
    super::TEST_ON.with(|t| t.set(Some(true)));
    super::clear();
    let mut rng = Rng(seed);
    let bind = |t: usize| {
        note_op(t, "bind");
        let table = page.at(t * CELL);
        if deferred { stamp_defer::ensure(table) } else { table_shared::ensure(table) }
    };
    for t in 0..TABLES {
        fill(&mut rng, heap, page, t);
    }
    for _ in 0..4000 {
        let t = rng.below(TABLES as u64) as usize;
        match rng.below(10) {
            0 | 1 => {
                note_op(t, "fill");
                fill(&mut rng, heap, page, t)
            }
            2 => {
                note_op(t, "rewrite");
                // A descriptor written into the table's slot 0..2, as `CopyDescriptors` does.
                let from = rng.below(HEAP as u64) as usize;
                let k = rng.below(2) as usize;
                // SAFETY: slots of the test's own buffers.
                unsafe { std::ptr::copy_nonoverlapping(heap.at(from) as *const u8, page.at(t * CELL + k) as *mut u8, 32) };
                super::super::table_cache::bump_range(page.at(t * CELL + k), page.at(t * CELL + k) + 32);
            }
            3 => {
                // Drawn in both modes, so the two streams are the same.
                if rng.below(4) == 0 && deferred {
                    note_op(t, "join");
                    stamp_defer::join()
                } else {
                    bind(t)
                }
            }
            _ => bind(t),
        }
    }
    // The title binds what it draws with last; the submission's join comes after.
    for t in 0..TABLES {
        bind(t);
    }
    if deferred {
        stamp_defer::join();
    }
    TEST_ON.with(|t| t.set(None));
    super::TEST_ON.with(|t| t.set(None));
}

/// The bytes of `slots` slots, with the words of an emptied slot (no record tag) blanked: a stamp that raced the clear of
/// its slot (two compare-and-swaps, `stamp_cas`) can leave an address there, in a slot of size 0 and no tag, which a
/// shader reads as a null descriptor. The same race exists between the title and the heap scan threads.
fn bytes(page: &Slots, slots: usize) -> Vec<u8> {
    // SAFETY: `slots` slots of the page the test made.
    let mut v = unsafe { std::slice::from_raw_parts(page.at(0) as *const u8, slots * 32).to_vec() };
    for s in v.chunks_exact_mut(32) {
        if u32::from_le_bytes([s[0], s[1], s[2], s[3]]) != 0x4549_5676 {
            s[12..32].fill(0);
        }
    }
    v
}

#[test]
fn a_table_stamped_by_the_pool_has_the_bytes_the_inline_stamp_leaves() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    let (inline, pooled) = (Slots::low(PAGE + 1, 0x7b_0000_0000), Slots::low(PAGE + 1, 0x7b_0400_0000));
    let slots = TABLES * CELL;
    let mut unequal = 0;
    for seed in [0x51, 0x1234_5678_9abc, 0xdead_beef, 7, 99] {
        super::super::table_store::clear();
        super::super::table_fill::clear();
        stream(seed, &heap, &inline, false);
        let want = bytes(&inline, slots);
        super::super::table_store::clear();
        super::super::table_fill::clear();
        stream(seed, &heap, &pooled, true);
        if bytes(&pooled, slots) != want {
            unequal += 1;
            eprintln!("seed {seed:#x}: {}", first_difference(&inline, &pooled, slots));
            let at = (0..slots).find(|&i| bytes(&inline, slots)[i * 32..i * 32 + 32] != bytes(&pooled, slots)[i * 32..i * 32 + 32]).unwrap_or(0);
            {
                let table = pooled.at(at / CELL * CELL);
                let state = match table_shared::lookup(table, crate::frame::current()) {
                    Lookup::Done => "lookup says the entry holds",
                    Lookup::Stamp(_) => "lookup says it must be stamped",
                };
                eprintln!("table {} {state}; fill gen {:?}", at / CELL, super::super::table_fill::fill_gen_at(table));
            }
            HISTORY.with(|h| eprintln!("history of table {}: {:?}", at / CELL, h.borrow()[at / CELL]));
        }
    }
    assert!(want_stamped(&pooled, slots), "the stream stamped something");
    assert_eq!(unequal, 0, "the pool left other bytes than the inline stamp in {unequal} of 5 streams");
    retire_imports(CB, CB + (64 << 20));
    retire_imports(TEX, TEX + (TEXTURES << 16));
}

/// Whether some slot carries a stamped device address at `+16`.
fn want_stamped(page: &Slots, slots: usize) -> bool {
    (0..slots).any(|i| {
        // SAFETY: a slot of the page the test made.
        unsafe { ((page.at(i) + 16) as *const u64).read_unaligned() != 0 }
    })
}

/// How many record slots of the first `n` tables of `page` carry no stamped address at `+16`.
fn unstamped(page: &Slots, tables: usize) -> usize {
    let mut n = 0;
    for i in 0..tables * CELL {
        // SAFETY: slots of the page the test made.
        let (tag, dev) = unsafe { ((page.at(i) as *const u32).read_unaligned(), ((page.at(i) + 16) as *const u64).read_unaligned()) };
        n += usize::from(tag == 0x4549_5676 && dev == 0);
    }
    n
}

/// Fills `tables` tables of `page` (as a title does), no stamps yet.
fn filled(heap: &Slots, page: &Slots, tables: usize) {
    let mut rng = Rng(0x77);
    super::super::table_store::clear();
    super::super::table_fill::clear();
    for t in 0..tables {
        fill(&mut rng, heap, page, t);
    }
}

#[test]
fn no_join_returns_while_a_table_noted_before_it_is_unstamped() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    let page = Slots::low(PAGE + 1, 0x7b_0800_0000);
    let tables = 60;
    filled(&heap, &page, tables);
    super::TEST_ON.with(|t| t.set(Some(true)));
    stamp_defer::HELP_NOW.store(0, SeqCst);
    let pool = Pool::new(3);
    stamp_defer::GATE.store(true, SeqCst);
    for t in 0..tables {
        let table = page.at(t * CELL);
        let Lookup::Stamp(miss) = table_shared::lookup(table, 1) else { panic!("a fresh table misses") };
        assert!(pool.submit(table, 1, miss).is_ok());
    }
    let before = unstamped(&page, tables);
    assert!(before > 0, "the gate holds the workers: the tables are unstamped");
    let joiner = std::thread::spawn(move || pool.join());
    std::thread::sleep(std::time::Duration::from_millis(150));
    assert!(!joiner.is_finished(), "a join returned with {before} slots unstamped");
    assert_eq!(unstamped(&page, tables), before);
    stamp_defer::GATE.store(false, SeqCst);
    joiner.join().unwrap();
    assert_eq!(unstamped(&page, tables), 0, "after the join every record slot of every noted table is stamped");
    stamp_defer::HELP_NOW.store(2, SeqCst);
    pool.stop();
    super::TEST_ON.with(|t| t.set(None));
    retire_imports(CB, CB + (64 << 20));
    retire_imports(TEX, TEX + (TEXTURES << 16));
}

#[test]
fn a_table_noted_again_before_its_job_runs_is_queued_once() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    let page = Slots::low(PAGE + 1, 0x7b_0c00_0000);
    filled(&heap, &page, 4);
    super::TEST_ON.with(|t| t.set(Some(true)));
    let pool = Pool::new(1);
    stamp_defer::GATE.store(true, SeqCst);
    let table = page.at(0);
    let before = stamp_defer::counts();
    for _ in 0..50 {
        let Lookup::Stamp(miss) = table_shared::lookup(table, 1) else { panic!("no entry yet") };
        assert!(pool.submit(table, 1, miss).is_ok());
    }
    let queued = stamp_defer::counts().submitted - before.submitted;
    let deduped = stamp_defer::counts().deduped - before.deduped;
    assert_eq!((queued, deduped), (1, 49));
    stamp_defer::GATE.store(false, SeqCst);
    pool.join();
    assert_eq!(unstamped(&page, 1), 0);
    pool.stop();
    super::TEST_ON.with(|t| t.set(None));
    retire_imports(CB, CB + (64 << 20));
    retire_imports(TEX, TEX + (TEXTURES << 16));
}

#[test]
fn a_join_past_its_bound_stamps_the_queued_tables_itself_and_still_waits_for_the_running_one() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    let page = Slots::low(PAGE + 1, 0x7b_1000_0000);
    let tables = 40;
    filled(&heap, &page, tables);
    super::TEST_ON.with(|t| t.set(Some(true)));
    stamp_defer::HELP_NOW.store(0, SeqCst);
    let pool = Pool::new(1);
    stamp_defer::STALL.store(true, SeqCst);
    stamp_defer::JOIN_BOUND_MS.store(60, SeqCst);
    let before = stamp_defer::counts();
    for t in 0..tables {
        let table = page.at(t * CELL);
        let Lookup::Stamp(miss) = table_shared::lookup(table, 1) else { panic!("a fresh table misses") };
        assert!(pool.submit(table, 1, miss).is_ok());
    }
    // The worker (a thread that may wait a while for a CPU on a loaded machine) takes its first job and sticks on it.
    let waited = std::time::Instant::now();
    while pool.running_shard().is_none() && waited.elapsed() < std::time::Duration::from_secs(20) {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let joiner = std::thread::spawn(move || pool.join());
    std::thread::sleep(std::time::Duration::from_millis(400));
    // The worker is stuck on a job (running: waited for) and holds its shard; the other shards were stamped by the joiner.
    assert!(!joiner.is_finished(), "a job is still running on the stuck worker");
    let stuck = pool.running_shard().expect("a job is running");
    let behind = (0..tables).filter(|&t| pool.shard_of(page.at(t * CELL)) == stuck).count() as u64;
    let stolen = stamp_defer::counts().stolen - before.stolen;
    assert_eq!(stolen, tables as u64 - behind);
    stamp_defer::STALL.store(false, SeqCst);
    joiner.join().unwrap();
    assert_eq!(unstamped(&page, tables), 0);
    stamp_defer::JOIN_BOUND_MS.store(0, SeqCst);
    stamp_defer::HELP_NOW.store(2, SeqCst);
    pool.stop();
    super::TEST_ON.with(|t| t.set(None));
    retire_imports(CB, CB + (64 << 20));
    retire_imports(TEX, TEX + (TEXTURES << 16));
}

#[test]
fn recording_threads_noting_at_once_leave_the_bytes_each_would_inline() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    const N: usize = 4;
    let pages: Vec<(Slots, Slots)> = (0..N)
        .map(|t| (Slots::low(PAGE + 1, 0x7b_2000_0000 + t as u64 * 0x400_0000), Slots::low(PAGE + 1, 0x7b_6000_0000 + t as u64 * 0x400_0000)))
        .collect();
    let slots = TABLES * CELL;
    super::super::table_store::clear();
    super::super::table_fill::clear();
    let seeds = |t: usize| 0x1000 + t as u64 * 7919;
    for (t, (inline, _)) in pages.iter().enumerate() {
        stream(seeds(t), &heap, inline, false);
    }
    super::super::table_store::clear();
    super::super::table_fill::clear();
    let before = stamp_defer::counts().submitted;
    std::thread::scope(|s| {
        for (t, (_, pooled)) in pages.iter().enumerate() {
            let heap = &heap;
            s.spawn(move || stream(seeds(t), heap, pooled, true));
        }
    });
    assert!(stamp_defer::counts().submitted > before + 1000, "the streams noted their misses to the pool");
    for (t, (inline, pooled)) in pages.iter().enumerate() {
        assert!(bytes(inline, slots) == bytes(pooled, slots), "thread {t}: the pool left other bytes than the inline stamp");
    }
    retire_imports(CB, CB + (64 << 20));
    retire_imports(TEX, TEX + (TEXTURES << 16));
}

/// The first slot where two pages differ, as a message.
fn first_difference(a: &Slots, b: &Slots, slots: usize) -> String {
    let (bytes_a, bytes_b) = (bytes(a, slots), bytes(b, slots));
    for i in 0..slots {
        // SAFETY: slots of the pages the test made.
        let (x, y) = unsafe { (std::slice::from_raw_parts(a.at(i) as *const u32, 8), std::slice::from_raw_parts(b.at(i) as *const u32, 8)) };
        if bytes_a[i * 32..i * 32 + 32] != bytes_b[i * 32..i * 32 + 32] {
            return format!("slot {i} (table {}, cell slot {}): {x:08x?} against {y:08x?}", i / CELL, i % CELL);
        }
    }
    "none".into()
}

#[test]
fn the_inline_stream_is_the_same_twice() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    let (a, b) = (Slots::low(PAGE + 1, 0x7b_0000_0000), Slots::low(PAGE + 1, 0x7b_0400_0000));
    let slots = TABLES * CELL;
    for seed in [0x51, 0x1234_5678_9abc, 0xdead_beef, 7, 99] {
        super::super::table_store::clear();
        super::super::table_fill::clear();
        stream(seed, &heap, &a, false);
        super::super::table_store::clear();
        super::super::table_fill::clear();
        stream(seed, &heap, &b, false);
        assert!(bytes(&a, slots) == bytes(&b, slots), "seed {seed:#x}: {}", first_difference(&a, &b, slots));
    }
    retire_imports(CB, CB + (64 << 20));
    retire_imports(TEX, TEX + (TEXTURES << 16));
}

#[test]
fn a_join_to_a_ticket_stamps_the_jobs_up_to_it_itself_and_leaves_the_later_ones() {
    let _serial = crate::test_serial::lock();
    let (heap, _) = world(CB, TEX);
    let page = Slots::low(PAGE + 1, 0x7b_1400_0000);
    let tables = 50;
    filled(&heap, &page, tables);
    super::TEST_ON.with(|t| t.set(Some(true)));
    let pool = Pool::new(2);
    stamp_defer::GATE.store(true, SeqCst);
    stamp_defer::HELP_NOW.store(1, SeqCst);
    let note = |from: usize, to: usize| {
        for t in from..to {
            let table = page.at(t * CELL);
            let Lookup::Stamp(miss) = table_shared::lookup(table, 1) else { panic!("a fresh table misses") };
            assert!(pool.submit(table, 1, miss).is_ok());
        }
    };
    note(0, 30);
    let upto = pool.ticket();
    note(30, tables);
    let before = stamp_defer::counts();
    // The workers are held: the joining thread stamps what it waits for, and only that.
    pool.join_to(upto);
    assert_eq!(unstamped(&page, 30), 0, "the tables noted before the ticket are stamped");
    assert!(unstamped(&page, tables) > 0, "the tables noted after it are not waited for");
    let after = stamp_defer::counts();
    assert_eq!(after.stolen - before.stolen, 30);
    assert_eq!(after.joins - before.joins, 1);
    stamp_defer::GATE.store(false, SeqCst);
    pool.join();
    assert_eq!(unstamped(&page, tables), 0);
    stamp_defer::HELP_NOW.store(2, SeqCst);
    pool.stop();
    super::TEST_ON.with(|t| t.set(None));
    retire_imports(CB, CB + (64 << 20));
    retire_imports(TEX, TEX + (TEXTURES << 16));
}

#[test]
fn a_closed_list_stands_for_the_notes_before_its_close_and_an_unclosed_one_for_all() {
    let _serial = crate::test_serial::lock();
    // No note ever made: nothing to wait for, whatever the lists say.
    assert_eq!(stamp_defer::needed_at(0, [stamp_defer::UNCLOSED, 5].into_iter()), 0);
    // Closed lists: the newest of their tickets, never past the newest ticket there is.
    assert_eq!(stamp_defer::needed_at(9, [1, 3].into_iter()), 3);
    assert_eq!(stamp_defer::needed_at(9, [4, 2, 7].into_iter()), 7);
    assert_eq!(stamp_defer::needed_at(9, [40].into_iter()), 9);
    // One list not closed through the hook: everything noted.
    assert_eq!(stamp_defer::needed_at(9, [1, stamp_defer::UNCLOSED].into_iter()), 9);
}

#[path = "stamp_late_tests.rs"]
mod late_tests;
