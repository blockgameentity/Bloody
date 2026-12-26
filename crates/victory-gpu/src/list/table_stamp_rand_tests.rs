//! Randomized differential correctness tests comparing the unbatched reference
//! root-table stamp path against the fast path (`table_shared::ensure` +
//! `table_fill` single-probe + Blood batch scanner with hoisted `all_trans`
//! check + `table_shared_blood` L1 + sharded `table_store` counters).

use super::{heap_roots, heap_transient, stamp_memo, stamp_witness, table_cache, table_fill, table_shared, table_shared_blood, table_store};
use crate::descriptor::View;
use crate::resource::{ResourceDesc, hold_import, retire_imports};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

struct LowPage {
    base: u64,
    len: usize,
}

impl LowPage {
    fn new(base: u64, len: usize) -> Self {
        // SAFETY: anonymous mapping at an unused low address (< 1 << 40, 32-byte aligned).
        let p = unsafe {
            libc::mmap(
                base as *mut libc::c_void,
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        assert_eq!(p as u64, base, "mmap failed for test page at {base:#x}");
        Self { base, len }
    }

    fn zero(&self) {
        // SAFETY: owns `base..base + len`.
        unsafe { std::ptr::write_bytes(self.base as *mut u8, 0, self.len) };
    }

    fn snapshot(&self, table: u64, slots: usize) -> Vec<u8> {
        // SAFETY: `table..table + slots * 32` is inside the mapped page.
        unsafe { std::slice::from_raw_parts(table as *const u8, slots * 32).to_vec() }
    }
}

impl Drop for LowPage {
    fn drop(&mut self) {
        // SAFETY: owns `base..base + len`.
        unsafe { libc::munmap(self.base as *mut libc::c_void, self.len) };
    }
}

struct ModeGuard;

impl Drop for ModeGuard {
    fn drop(&mut self) {
        stamp_memo::TEST_ON.with(|t| t.set(None));
        stamp_memo::blood::TEST_ON.with(|t| t.set(None));
        stamp_memo::blood::TEST_BATCH.with(|t| t.set(None));
        stamp_witness::TEST_ON.with(|t| t.set(None));
        heap_transient::TEST_ON.with(|t| t.set(None));
        table_shared::test_on(false);
        table_shared_blood::set_test_enabled(None);
        heap_roots::test_range(0, 0);
        heap_transient::reset();
        table_fill::clear();
        table_store::recent::TEST_ON.with(|t| t.set(None));
        table_store::recent::TEST_SETS.with(|t| t.set(0));
        table_store::test_mode(None, 0);
        stamp_memo::clear();
    }
}

const TABLES: usize = 8;
const MAX_SLOTS: usize = 16;
const TABLE_STRIDE: usize = 20;
const CB_BASE: u64 = 0x6400_0000_0000;
const CB_SIZE: u64 = 16 << 20;
const TEX_BASE: u64 = 0x7400_0000_0000;
const TEX_COUNT: u64 = 16;
const DEV_CB_A: u64 = 0xc800_0000_0000;
const DEV_CB_B: u64 = 0xc900_0000_0000;
const DEV_TEX_A: u64 = 0xca00_0000_0000;
const DEV_TEX_B: u64 = 0xcb00_0000_0000;

fn run_stream(
    page: &LowPage,
    fast_path: bool,
    heap_range: (u64, u64),
    seed: u64,
    steps: usize,
) -> Vec<Vec<u8>> {
    page.zero();
    retire_imports(CB_BASE, CB_BASE + CB_SIZE);
    retire_imports(TEX_BASE, TEX_BASE + (TEX_COUNT << 16));
    table_fill::clear();
    table_store::clear();
    stamp_memo::clear();
    heap_transient::reset();
    heap_roots::test_range(heap_range.0, heap_range.1);
    heap_transient::TEST_ON.with(|t| t.set(Some(true)));
    stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
    stamp_witness::TEST_ON.with(|t| t.set(Some(false)));
    if fast_path {
        stamp_memo::blood::TEST_ON.with(|t| t.set(Some(true)));
        stamp_memo::blood::TEST_BATCH.with(|t| t.set(Some(true)));
        table_shared::test_on(true);
        table_shared_blood::set_test_enabled(Some(true));
    } else {
        stamp_memo::blood::TEST_ON.with(|t| t.set(Some(false)));
        stamp_memo::blood::TEST_BATCH.with(|t| t.set(Some(false)));
        table_shared::test_on(false);
        table_shared_blood::set_test_enabled(Some(false));
    }

    let mut cb_dev = DEV_CB_A;
    let mut tex_dev = DEV_TEX_A;
    hold_import(CB_BASE, CB_SIZE, 21, cb_dev);
    hold_import(TEX_BASE, TEX_COUNT << 16, 22, tex_dev);

    let desc = ResourceDesc::sampled(28, 256, 256);
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };
    for k in 0..TEX_COUNT {
        let slot_no = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + k as u32;
        crate::pipeline::vulkan::test_seed_placed_slot(TEX_BASE + (k << 16), &desc, 0, 28, slot_no);
    }

    let table_addr = |t: usize| page.base + (t * TABLE_STRIDE * 32) as u64;
    let mut rng = Rng(seed);
    let mut lens = [8usize; TABLES];
    let mut out = Vec::with_capacity(steps);

    let write_slot = |rng: &mut Rng, slot: u64| {
        match rng.below(10) {
            0 => {
                // Zero slot (skipped while scanning).
                // SAFETY: valid 32-byte slot in `page`.
                unsafe { std::ptr::write_bytes(slot as *mut u8, 0, 32) };
            }
            1 => {
                // Foreign non-descriptor stop word.
                // SAFETY: valid 32-byte slot in `page`.
                unsafe {
                    std::ptr::write_bytes(slot as *mut u8, 0, 32);
                    (slot as *mut u32).write_unaligned(0x3f80_0000);
                }
            }
            2..=6 => {
                let off = rng.below(2048) * 256;
                let size = 256 + (rng.below(4) as u32) * 256;
                crate::descriptor::test_record(slot, View::Constant(CB_BASE + off, size));
            }
            _ => {
                let k = rng.below(TEX_COUNT);
                let addr = TEX_BASE + (k << 16);
                let mut vw = [0u32; 16];
                (vw[0], vw[1]) = (28, 4);
                (vw[10], vw[11]) = (addr as u32, (addr >> 32) as u32);
                crate::descriptor::test_record(slot, View::Placed(false, res_words, vw));
            }
        }
    };

    // Initial populate of all tables (only mark a subset transient to exercise mixed paths).
    for t in 0..TABLES {
        lens[t] = 4 + (rng.below((MAX_SLOTS - 3) as u64) as usize);
        for s in 0..lens[t] {
            write_slot(&mut rng, table_addr(t) + (s as u64) * 32);
        }
        if t % 2 == 0 {
            table_fill::note_count(table_addr(t), lens[t] as u64);
        } else if t == 3 {
            // Mark only half the slots transient so the table fails `all_trans`.
            heap_transient::mark(table_addr(t), (lens[t] / 2) as u64);
        }
    }

    for step in 0..steps {
        let t = rng.below(TABLES as u64) as usize;
        let tbl = table_addr(t);
        match rng.below(8) {
            0 | 1 => {
                // Rewrite 1..=3 slots and notify table_cache + optional table_fill.
                let writes = 1 + rng.below(3);
                for _ in 0..writes {
                    let s = rng.below(lens[t] as u64);
                    let slot = tbl + s * 32;
                    write_slot(&mut rng, slot);
                    table_cache::bump_range(slot, slot + 32);
                }
                if t % 2 == 0 || rng.below(2) == 0 {
                    table_fill::note_count(tbl, lens[t] as u64);
                }
            }
            2 => {
                // Move CB import to a different device address.
                cb_dev = if cb_dev == DEV_CB_A { DEV_CB_B } else { DEV_CB_A };
                retire_imports(CB_BASE, CB_BASE + CB_SIZE);
                hold_import(CB_BASE, CB_SIZE, 21, cb_dev);
                stamp_memo::note_import_retired();
                table_cache::bump_generation();
            }
            3 => {
                // Retire one or more textures (epoch bump) and optionally move tex import.
                let k = rng.below(TEX_COUNT);
                let key = (TEX_BASE + (k << 16)) as usize;
                table_cache::bump_texture(key);
                if rng.below(3) == 0 {
                    tex_dev = if tex_dev == DEV_TEX_A { DEV_TEX_B } else { DEV_TEX_A };
                    retire_imports(TEX_BASE, TEX_BASE + (TEX_COUNT << 16));
                    hold_import(TEX_BASE, TEX_COUNT << 16, 22, tex_dev);
                    stamp_memo::note_import_retired();
                    table_cache::bump_generation();
                }
            }
            4 => {
                // Advance frame.
                crate::frame::test_advance();
            }
            5 => {
                // Refill whole table with a new slot count.
                let new_len = 2 + (rng.below((MAX_SLOTS - 1) as u64) as usize);
                lens[t] = new_len;
                // Every second time as the title's own fill does it: the bytes are copied in, and only the fill hook is told
                // (the records are made on the page's last 4 KiB, whose writes are not the tables').
                let silent = rng.below(2) == 0;
                let made = if silent { page.base + 8192 } else { tbl };
                assert!(TABLES * TABLE_STRIDE * 32 <= 8192 && 8192 + MAX_SLOTS * 32 <= page.len);
                for s in 0..new_len {
                    write_slot(&mut rng, made + (s as u64) * 32);
                }
                if silent {
                    // SAFETY: both ranges lie in the mapped page and are apart.
                    unsafe { std::ptr::copy_nonoverlapping(made as *const u8, tbl as *mut u8, new_len * 32) };
                } else {
                    table_cache::bump_range(tbl, tbl + (new_len as u64) * 32);
                }
                table_fill::note_count(tbl, new_len as u64);
            }
            _ => {
                // Repeat bind of an unchanged table (hits L1 / table_store).
            }
        }

        if fast_path {
            table_shared::ensure(tbl);
        } else {
            let max = table_cache::max_slots_at(tbl).unwrap();
            table_cache::stamp_table_with(tbl, max, None);
        }
        // Snapshot the table's full extent up to the count/stop (always compare full `MAX_SLOTS`
        // only when `step` didn't change `lens`, or compare `lens[t]` slots which are bounded
        // identically by `table_fill` / foreign stop word).
        out.push(page.snapshot(tbl, lens[t]));
        let _ = step;
    }

    retire_imports(CB_BASE, CB_BASE + CB_SIZE);
    retire_imports(TEX_BASE, TEX_BASE + (TEX_COUNT << 16));
    out
}

#[test]
fn fast_table_stamp_matches_reference_bytes_randomized() {
    let _serial = crate::test_serial::lock();
    let _guard = ModeGuard;
    let page = LowPage::new(0x7b_4000_0000, TABLES * TABLE_STRIDE * 32 + 4096);

    // 1) Tables fully inside a 32-byte-aligned heap (exercises `all_trans` hoist + mixed half-transient).
    let aligned_heap = (page.base, page.base + (TABLES * TABLE_STRIDE * 32) as u64);
    let expected = run_stream(&page, false, aligned_heap, 0x243f_6a88_85a3_08d3, 180);
    let actual = run_stream(&page, true, aligned_heap, 0x243f_6a88_85a3_08d3, 180);
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(a, e, "aligned heap mismatch at step {i}");
    }

    // 2) Non-32-byte-aligned heap start & partial overlap (must NOT take aligned `all_trans` shortcut).
    let unaligned_heap = (page.base + 16, page.base + ((TABLES / 2) * TABLE_STRIDE * 32) as u64);
    let expected_u = run_stream(&page, false, unaligned_heap, 0x1319_8a2e_0370_7344, 120);
    let actual_u = run_stream(&page, true, unaligned_heap, 0x1319_8a2e_0370_7344, 120);
    for (i, (a, e)) in actual_u.iter().zip(&expected_u).enumerate() {
        assert_eq!(a, e, "unaligned partial heap mismatch at step {i}");
    }

    // 3) Tables outside the heap range (exercises `trans_epoch` skip when `!overlaps`).
    let expected_o = run_stream(&page, false, (0, 0), 0xa409_3822_299f_31d0, 120);
    let actual_o = run_stream(&page, true, (0, 0), 0xa409_3822_299f_31d0, 120);
    for (i, (a, e)) in actual_o.iter().zip(&expected_o).enumerate() {
        assert_eq!(a, e, "outside-heap mismatch at step {i}");
    }
}

/// `VICTORY_TABLE_STORE_AHEAD`: eight tables share one four-way set, so stamps evict each other's entries all the
/// time; the tables hold the bytes the reference path writes, as they do with the old replacement.
#[test]
fn store_ahead_matches_reference_bytes_under_eviction() {
    let _serial = crate::test_serial::lock();
    let _guard = ModeGuard;
    let page = LowPage::new(0x7b_4000_0000, TABLES * TABLE_STRIDE * 32 + 4096);
    let heap = (page.base, page.base + (TABLES * TABLE_STRIDE * 32) as u64);
    for seed in [0x082e_fa98_ec4e_6c89, 0x4528_21e6_38d0_1377, 0xbe54_66cf_34e9_0c6c] {
        let expected = run_stream(&page, false, heap, seed, 240);
        table_store::recent::TEST_ON.with(|t| t.set(Some(false)));
        for ahead in [false, true] {
            table_store::test_mode(Some(ahead), 1);
            let before = table_store::test_evicted();
            let actual = run_stream(&page, true, heap, seed, 240);
            assert!(table_store::test_evicted() > before, "nothing was evicted (ahead {ahead})");
            assert_eq!(actual.len(), expected.len());
            for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(a, e, "seed {seed:#x} ahead {ahead}: mismatch at step {i}");
            }
        }
    }
}

/// `VICTORY_TABLE_RECENT`: the same random run (refills, descriptor writes, moved imports, retired textures, frames, repeated
/// binds) leaves the bytes the reference path writes with the array of filled tables off and on, on one set (eight
/// tables over four ways: evictions) and on all.
#[test]
fn recent_tables_hold_the_reference_bytes_on_and_off() {
    let _serial = crate::test_serial::lock();
    let _guard = ModeGuard;
    let page = LowPage::new(0x7b_4000_0000, TABLES * TABLE_STRIDE * 32 + 4096);
    let heap = (page.base, page.base + (TABLES * TABLE_STRIDE * 32) as u64);
    let mut evicted = 0;
    for seed in 1..=24u64 {
        let seed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let expected = run_stream(&page, false, heap, seed, 400);
        for (on, sets) in [(false, 0), (true, 1), (true, 0)] {
            table_store::recent::TEST_ON.with(|t| t.set(Some(on)));
            table_store::recent::TEST_SETS.with(|t| t.set(sets));
            let before = table_store::recent::test_evicted();
            let actual = run_stream(&page, true, heap, seed, 400);
            evicted += table_store::recent::test_evicted() - before;
            assert_eq!(actual.len(), expected.len());
            for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(a, e, "seed {seed:#x} recent {on} sets {sets}: step {i}");
            }
        }
    }
    assert!(evicted > 100, "{evicted} evictions");
}
