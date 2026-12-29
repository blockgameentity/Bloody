//! The lean stamp writes the words of the whole stamp: the same random run of constant views, ring wraps, title
//! addresses no import holds, imports moved, retired and remapped between stamps, is stamped with the switch off
//! and on (lean after the memo, and lean before it), and every slot and every answer is compared.

use super::*;
use crate::descriptor::View;
use crate::list::stamp::stamp_slot;
use crate::resource::{hold_import, hold_import_at, retire_imports};

pub(super) const BASE: u64 = 0x6f00_0000_0000;
pub(super) const SPAN: u64 = 12 << 20;

/// A xorshift sequence (the tests need no crate for it).
pub(super) struct Rng(pub(super) u64);
impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub(super) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Imports as a title heap has them: two that continue on the device, a gap, one elsewhere, a small one.
fn lay_out(round: u64) {
    lay_out_at(BASE, round);
}

pub(super) fn lay_out_at(base: u64, round: u64) {
    retire_imports(base - (1 << 20), base + SPAN + (1 << 20));
    let dev = 0xd100_0000_0000 + round * 0x10_0000_0000;
    hold_import(base, 4 << 20, 11, dev);
    hold_import(base + (4 << 20), 4 << 20, 11, dev + (4 << 20));
    hold_import(base + (9 << 20), 1 << 20, 12, dev + 0x4000_0000);
    hold_import_at(base + (10 << 20), 0x1_0000, 13, dev + 0x8000_0000, 0x4_0000);
}

/// One mutation of the tables between stamps.
fn mutate(rng: &mut Rng, round: u64) {
    mutate_at(rng, BASE, round);
}

pub(super) fn mutate_at(rng: &mut Rng, base: u64, round: u64) {
    let at = base + rng.below(SPAN) / 0x1_0000 * 0x1_0000;
    let len = (1 + rng.below(8)) * 0x1_0000;
    let dev = 0xd900_0000_0000 + round * 0x10_0000_0000 + rng.below(1 << 20) * 0x1_0000;
    match rng.below(4) {
        // Retired: those bytes are no import until stamped again.
        0 => {
            retire_imports(at, at + len);
        }
        // Moved: the same bytes, another device address.
        1 => {
            retire_imports(at, at + len);
            hold_import(at, len, 21, dev);
        }
        // Remapped over what was there (an overlay window of another buffer).
        2 => hold_import_at(at, len, 22, dev, 0x1_0000),
        // An import added elsewhere (changes nothing a stamp answers).
        _ => hold_import(base + SPAN + (1 << 20) + rng.below(16) * 0x1_0000, 0x1_0000, 23, dev),
    }
}

fn disable_dxr_host() {
    // SAFETY: called before `dxr_host::enabled()` initializes its `OnceLock` (each nextest test runs in its own process).
    unsafe { std::env::set_var("VICTORY_HOST_RT", "0") };
}

/// What one run of the sequence left behind: per stamp, its answer and the 32 bytes of its slot.
fn transcript(mode: Mode, seed: u64, memo_on: bool, steps: usize, round: u64) -> Vec<(Stamp, [u8; 32])> {
    disable_dxr_host();
    TEST_MODE.with(|m| m.set(Some(mode)));
    stamp_memo::TEST_ON.with(|t| t.set(Some(memo_on)));
    stamp_memo::clear();
    clear();
    lay_out(round);
    let mut rng = Rng(seed);
    let slots = vec![[0u64; 4]; steps + 1];
    let at = |i: usize| ((slots.as_ptr() as u64 + 31) & !31) + i as u64 * 32;
    let mut ring = BASE + 0x40;
    let mut seen: Vec<(u64, u32)> = Vec::new();
    let mut out = Vec::new();
    for i in 0..steps {
        if rng.below(10) == 0 {
            mutate(&mut rng, round);
        }
        // A ring of constant buffers: the next address in order, a jump now and then, a wrap at the end of the span.
        let size = [0u32, 16, 64, 256, 256, 4096, 0x3f00, 0x1_0000, 0x4_0000][rng.below(9) as usize];
        let (addr, size) = match rng.below(10) {
            0 if !seen.is_empty() => seen[rng.below(seen.len() as u64) as usize],
            1 => (BASE - 0x2000 + rng.below(SPAN + 0x4000), size),
            _ => {
                ring += u64::from(size).max(256).next_multiple_of(256);
                if ring + 0x4_0000 >= BASE + SPAN {
                    ring = BASE + 0x40;
                }
                (ring, size)
            }
        };
        seen.push((addr, size));
        crate::descriptor::test_record(at(i), View::Constant(addr, size));
        let stamp = stamp_slot(at(i));
        // SAFETY: the slot is 32 bytes of this test's own vector.
        out.push((stamp, unsafe { (at(i) as *const [u8; 32]).read() }));
    }
    retire_imports(BASE - (1 << 20), BASE + SPAN + (1 << 22));
    stamp_memo::clear();
    clear();
    stamp_memo::TEST_ON.with(|t| t.set(None));
    TEST_MODE.with(|m| m.set(None));
    out
}

#[test]
fn the_lean_stamp_writes_the_words_of_the_whole_stamp() {
    let _serial = crate::test_serial::lock();
    let (mut lean_hits, mut front_hits) = (0, 0);
    for (round, seed) in [0x9e37_79b9_7f4a_7c15u64, 0x1234_5678_9abc_def1, 0xdead_beef_cafe_f00d, 77, 4242].into_iter().enumerate() {
        for memo_on in [true, false] {
            let whole = transcript(Mode::Off, seed, memo_on, 1500, round as u64);
            let before = totals();
            let lean = transcript(Mode::Memo, seed, memo_on, 1500, round as u64);
            lean_hits += totals()[RUN_HIT] - before[RUN_HIT];
            let before = totals();
            let front = transcript(Mode::Front, seed, memo_on, 1500, round as u64);
            front_hits += totals()[RUN_HIT] - before[RUN_HIT];
            for (i, ((w, l), f)) in whole.iter().zip(&lean).zip(&front).enumerate() {
                assert_eq!(w, l, "step {i} of seed {seed:#x} (memo {memo_on}): the lean stamp differs from the whole stamp");
                assert_eq!(w, f, "step {i} of seed {seed:#x} (memo {memo_on}): asking the run before the memo differs from the whole stamp");
            }
        }
    }
    assert!(lean_hits > 1000, "the sequences must reach the lean path ({lean_hits} run hits)");
    assert!(front_hits > 1000, "the sequences must reach the front path ({front_hits} run hits)");
}

fn local_counts() -> [u64; TALLIES] {
    TALLY.with(|t| std::array::from_fn(|i| u64::from(t.counts[i].get())))
}

fn flush_here() {
    TALLY.with(|t| {
        for (i, c) in t.counts.iter().enumerate() {
            let n = c.get();
            if n != 0 {
                TOTALS[i].add(u64::from(n));
                c.set(0);
            }
        }
    });
}

#[test]
fn a_run_ends_with_the_import_the_room_and_every_table_write() {
    let _serial = crate::test_serial::lock();
    disable_dxr_host();
    TEST_MODE.with(|m| m.set(Some(Mode::Front)));
    stamp_memo::TEST_ON.with(|t| t.set(Some(false)));
    clear();
    flush_here();
    lay_out(9);
    let slots = vec![[0u64; 4]; 8];
    let at = |i: usize| ((slots.as_ptr() as u64 + 31) & !31) + i as u64 * 32;
    let words = |i: usize| unsafe { ((at(i) + 16) as *const u64).read() };
    let size_of = |i: usize| unsafe { ((at(i) + 12) as *const u32).read() };
    let stamp_at = |i: usize, addr: u64, size: u32| {
        crate::descriptor::test_record(at(i), View::Constant(addr, size));
        stamp_slot(at(i))
    };
    // The first view goes the whole way and starts a run; the next one, further on, is answered from it.
    let before = local_counts();
    assert_eq!(stamp_at(0, BASE + 0x100, 256), Stamp::Done);
    assert_eq!(stamp_at(1, BASE + 0x2000, 256), Stamp::Done);
    let now = local_counts();
    assert_eq!(now[RUN_BUILT] - before[RUN_BUILT], 1);
    assert_eq!(now[RUN_HIT] - before[RUN_HIT], 1);
    assert_eq!(words(1) - words(0), 0x2000 - 0x100, "the same linear map");
    // A view that crosses the end of the device-contiguous room is cut as the whole stamp cuts it: not a run's.
    assert_eq!(stamp_at(2, BASE + (4 << 20) - 0x80, 0x100), Stamp::Done);
    assert_eq!(size_of(2), 0x100, "two imports that continue on the device are one room");
    assert_eq!(stamp_at(3, BASE + (8 << 20) - 0x80, 0x100), Stamp::Done);
    assert_eq!(size_of(3), 0x80, "the gap after the imports cuts it");
    // A write to the import table (a move) ends the run: the next stamp asks the tables and finds the new device address.
    retire_imports(BASE, BASE + (4 << 20));
    hold_import(BASE, 4 << 20, 31, 0xdd00_0000_0000);
    assert_eq!(stamp_at(4, BASE + 0x3000, 256), Stamp::Done);
    assert_eq!(words(4), 0xdd00_0000_3000);
    assert_eq!(stamp_at(5, BASE + 0x3100, 256), Stamp::Done);
    assert_eq!(words(5), 0xdd00_0000_3100);
    // A retire that leaves no import: the title's own address stands, as the whole stamp leaves it.
    retire_imports(BASE, BASE + (4 << 20));
    // Exercise the no-device fallback even on hosts where Vulkan can open.
    let prev = crate::resource::NO_IMPORT_TEST.with(|n| n.replace(true));
    let status = stamp_at(6, BASE + 0x3200, 256);
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(prev));
    assert_eq!(status, Stamp::Done);
    assert_eq!(words(6), BASE + 0x3200);
    retire_imports(BASE - (1 << 20), BASE + SPAN + (1 << 20));
    clear();
    stamp_memo::TEST_ON.with(|t| t.set(None));
    TEST_MODE.with(|m| m.set(None));
}

#[test]
fn eight_runs_stay_resident_and_scan_guard_invalidates_on_slow_path() {
    let _serial = crate::test_serial::lock();
    disable_dxr_host();
    TEST_MODE.with(|m| m.set(Some(Mode::Front)));
    stamp_memo::TEST_ON.with(|t| t.set(Some(false)));
    clear();
    flush_here();
    let base = 0x6e00_0000_0000u64;
    let stride = 2u64 << 20;
    for i in 0..RUNS as u64 {
        hold_import(base + i * stride, 0x10_0000, 100 + i, 0xe000_0000_0000 + i * 0x1000_0000);
    }
    let slots = vec![[0u64; 4]; RUNS * 2 + 3];
    let at = |i: usize| ((slots.as_ptr() as u64 + 31) & !31) + i as u64 * 32;
    let words = |i: usize| unsafe { ((at(i) + 16) as *const u64).read() };
    let stamp_at = |i: usize, addr: u64| {
        crate::descriptor::test_record(at(i), View::Constant(addr, 256));
        stamp_slot(at(i))
    };

    let before = local_counts();
    for i in 0..RUNS {
        assert_eq!(stamp_at(i, base + i as u64 * stride + 0x100), Stamp::Done);
    }
    assert_eq!(local_counts()[RUN_BUILT] - before[RUN_BUILT], RUNS as u64);

    // Every one of the 8 runs should still hit without rebuilding.
    let before = local_counts();
    {
        let _scan = ScanGuard::enter();
        for i in 0..RUNS {
            assert_eq!(stamp_at(RUNS + i, base + i as u64 * stride + 0x200), Stamp::Done);
        }
        assert_eq!(SCAN_CACHE.with(|c| c.state.get()), SCAN_VALID, "ScanGuard populated");
        // Calling invalidate_scan_keys() clears the cached snapshot while staying inside the scan.
        invalidate_scan_keys();
        assert_eq!(SCAN_CACHE.with(|c| c.state.get()), SCAN_EMPTY);
        // Re-populates on the next run hit.
        assert_eq!(stamp_at(RUNS * 2, base + 0x300), Stamp::Done);
        assert_eq!(SCAN_CACHE.with(|c| c.state.get()), SCAN_VALID);
    }
    assert_eq!(SCAN_CACHE.with(|c| c.state.get()), SCAN_OUTSIDE, "ScanGuard restored Outside on drop");
    let now = local_counts();
    assert_eq!(now[RUN_BUILT] - before[RUN_BUILT], 0, "all 8 runs stayed resident without eviction");
    assert_eq!(now[RUN_HIT] - before[RUN_HIT], (RUNS + 1) as u64);

    // Verify a move after the scan is seen immediately outside ScanGuard.
    retire_imports(base, base + 0x10_0000);
    hold_import(base, 0x10_0000, 200, 0xe800_0000_0000);
    assert_eq!(stamp_at(RUNS * 2 + 1, base + 0x400), Stamp::Done);
    assert_eq!(words(RUNS * 2 + 1), 0xe800_0000_0400);

    retire_imports(base, base + RUNS as u64 * stride);
    clear();
    stamp_memo::TEST_ON.with(|t| t.set(None));
    TEST_MODE.with(|m| m.set(None));
}

#[test]
fn tally_flushes_exact_totals_on_thread_exit() {
    static TEST_TOTALS: [crate::sharded::Sharded; TALLIES] = [const { crate::sharded::Sharded::new() }; TALLIES];
    struct LocalTally(Tally);
    impl Drop for LocalTally {
        fn drop(&mut self) {
            self.0.flush_to(&TEST_TOTALS);
        }
    }
    let threads: Vec<_> = (0..4usize)
        .map(|tid| {
            std::thread::spawn(move || {
                let local = LocalTally(Tally::new());
                let n_cbv = u64::from(FLUSH_AT) + 17 + tid as u64;
                let n_placed = 31 + tid as u64;
                for _ in 0..n_cbv {
                    let n = local.0.counts[RUN_HIT].get() + 1;
                    if n < FLUSH_AT {
                        local.0.counts[RUN_HIT].set(n);
                    } else {
                        local.0.counts[RUN_HIT].set(0);
                        TEST_TOTALS[RUN_HIT].add(u64::from(n));
                    }
                }
                for _ in 0..n_placed {
                    let n = local.0.counts[PLACED + RUN_HIT].get() + 1;
                    local.0.counts[PLACED + RUN_HIT].set(n);
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    let expect_cbv: u64 = (0..4u64).map(|tid| u64::from(FLUSH_AT) + 17 + tid).sum();
    let expect_placed: u64 = (0..4u64).map(|tid| 31 + tid).sum();
    assert_eq!(TEST_TOTALS[RUN_HIT].get(), expect_cbv);
    assert_eq!(TEST_TOTALS[PLACED + RUN_HIT].get(), expect_placed);
}


