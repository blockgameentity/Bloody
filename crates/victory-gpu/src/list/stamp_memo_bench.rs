//! A world frame's root-table stamping, replayed on the CPU: memo off against on.
//!
//! The shape is `dl1`'s (`perf frame`: 428k `stamp_slot` calls a frame on one title thread,
//! `table_cache` 676k `miss_new` against 247k hits, ~54 slots per table scan): the title copies
//! records out of its (stamped) heap into a transient page, one table after another, and binds each;
//! the scan reads on past the table into the page's older tables. Heap: 70 % constant buffer views
//! into one import, 30 % placed texture views of 512 textures whose images exist; tables of 2..10
//! records, 80 % of them from a hot set of 2,000. Prints ms per frame and ns per slot, and the same
//! with each table's count told as the hook on the title's fill tells it (`table_fill`).
//! (The page sits below 2^40 as the title's does.)
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_table_frames --no-capture`

use super::super::table_cache::stamp_table;
use super::*;
use crate::descriptor::View;
use crate::resource::{ResourceDesc, hold_import, retire_imports};

pub(super) const HEAP: usize = 32 * 1024;
pub(super) const PAGE: usize = 64 * 1024;
const TABLES: usize = 7_900;
const SCAN: u64 = 54;
pub(super) const TEXTURES: u64 = 512;
const FRAMES: usize = 4;

pub(super) struct Slots(Vec<[u64; 4]>, u64, usize);

impl Drop for Slots {
    fn drop(&mut self) {
        #[cfg(unix)]
        if self.2 != 0 {
            // SAFETY: low() owns this exact mapping until the bench finishes.
            let rc = unsafe { libc::munmap(self.1 as *mut libc::c_void, self.2) };
            debug_assert_eq!(rc, 0);
        }
    }
}

impl Slots {
    pub(super) fn new(n: usize) -> Self {
        let v = vec![[0u64; 4]; n + 1];
        let base = (v.as_ptr() as u64 + 31) & !31;
        Slots(v, base, 0)
    }
    /// At a fixed address below 2^40, as the title's transient page is (`table_fill` notes only those).
    #[cfg(unix)]
    pub(super) fn low(n: usize, at: u64) -> Self {
        // SAFETY: a fresh anonymous mapping at an address nothing else holds.
        let p = unsafe {
            libc::mmap(at as *mut libc::c_void, n * 32, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE, -1, 0)
        };
        assert_eq!(p as u64, at);
        Slots(Vec::new(), at, n * 32)
    }
    #[cfg(not(unix))]
    pub(super) fn low(n: usize, _at: u64) -> Self {
        Self::new(n)
    }
    pub(super) fn at(&self, i: usize) -> u64 {
        self.1 + i as u64 * 32
    }
}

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

/// ms per frame of the frames after the first, and the slots stamped per frame.
pub(super) fn frames(memo: bool, counted: bool, heap: &Slots, page: &Slots) -> (f64, u64) {
    TEST_ON.with(|t| t.set(Some(memo)));
    clear();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut cursor = 0usize;
    let mut total = std::time::Duration::ZERO;
    let mut slots = 0u64;
    for frame in 0..FRAMES {
        crate::frame::test_advance();
        let mut spent = std::time::Duration::ZERO;
        let mut each = Vec::new();
        for _ in 0..TABLES_N.with(|n| if n.get() == 0 { TABLES } else { n.get() }) {
            // Cold caches before the title copies its records out of the heap: the table it writes is warm, the
            // records, the memo and the shared words the stamp reads are not.
            cool();
            let len = 2 + rng.below(9) as usize;
            if cursor + len + SCAN as usize >= PAGE {
                cursor = 0;
            }
            let table = page.at(cursor);
            for k in 0..len {
                let from = if rng.below(10) < 8 { rng.below(2_000) } else { rng.below(HEAP as u64) };
                // SAFETY: two 32-byte slots of the bench's own buffers.
                unsafe { std::ptr::copy_nonoverlapping(heap.at(from as usize) as *const u8, page.at(cursor + k) as *mut u8, 32) };
            }
            cursor += len;
            let t = std::time::Instant::now();
            if counted {
                // What the hook on the title's fill tells, just before the bind.
                super::super::table_fill::note_count(table, len as u64);
            }
            let scanned = std::hint::black_box(stamp_table(table, SCAN));
            let took = t.elapsed();
            spent += took;
            each.push(took);
            slots += u64::from(frame > 0) * scanned.len;
        }
        if frame > 0 {
            // A loaded machine preempts a thread now and then, for milliseconds: with `TRIM` the slowest 1 % of
            // the tables are left out of the sum (what a table costs is what the other 99 % say).
            if TRIM.with(std::cell::Cell::get) {
                each.sort_unstable();
                spent = each[..each.len() - each.len() / 100].iter().sum();
            }
            total += spent;
        }
    }
    let calls = slots / (FRAMES - 1) as u64;
    TEST_ON.with(|t| t.set(None));
    (total.as_secs_f64() * 1e3 / (FRAMES - 1) as f64, calls)
}

#[test]
#[ignore = "timing: prints ms per frame of root-table stamping, memo off and on"]
fn bench_table_frames() {
    let _serial = crate::test_serial::lock();
    let cb_base = 0x6600_0000_0000u64;
    hold_import(cb_base, 64 << 20, 11, 0xd800_0000_0000);
    // Below 1 TiB, as title memory is: the records name these views whole (nothing reads them).
    let tex_base = 0x72_0000_0000u64;
    hold_import(tex_base, TEXTURES << 16, 12, 0xd900_0000_0000);
    let desc = ResourceDesc::sampled(28, 512, 512);
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };
    for k in 0..TEXTURES {
        let slot_no = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + k as u32;
        crate::pipeline::vulkan::test_seed_placed_slot(tex_base + (k << 16), &desc, 0, 28, slot_no);
    }
    let heap = Slots::new(HEAP);
    let mut rng = Rng(0x1234_5678);
    for i in 0..HEAP {
        let view = if rng.below(10) < 7 {
            View::Constant(cb_base + rng.below(256 * 1024) * 256, 256)
        } else {
            let addr = tex_base + (rng.below(TEXTURES) << 16);
            let mut view_words = [0u32; 16];
            (view_words[0], view_words[1]) = (28, 4);
            (view_words[10], view_words[11]) = (addr as u32, (addr >> 32) as u32);
            View::Placed(false, res_words, view_words)
        };
        crate::descriptor::test_record(heap.at(i), view);
    }
    // The heap scan stamps the heap before any table copies from it.
    TEST_ON.with(|t| t.set(Some(false)));
    for i in 0..HEAP {
        super::super::stamp::stamp_slot(heap.at(i));
    }
    let page = Slots::low(PAGE + 1, 0x7a_0000_0000);
    let (off_ms, off_calls) = frames(false, false, &heap, &page);
    let before = totals();
    let (on_ms, on_calls) = frames(true, false, &heap, &page);
    let after = totals();
    let (fill_ms, fill_calls) = frames(true, true, &heap, &page);
    let (fill_off_ms, _) = frames(false, true, &heap, &page);
    let d = |c: C| after[c as usize] - before[c as usize];
    println!(
        "table frames: memo off {off_ms:.2} ms/frame ({:.0} ns/slot, {off_calls} slots) | memo on {on_ms:.2} ms/frame ({:.0} ns/slot, {on_calls} slots) | x{:.1}",
        off_ms * 1e6 / off_calls as f64,
        on_ms * 1e6 / on_calls as f64,
        off_ms / on_ms
    );
    println!(
        "with fill counts: memo off {fill_off_ms:.2} ms/frame | memo on {fill_ms:.2} ms/frame ({:.0} ns/slot, {fill_calls} slots) | x{:.0} against memo off, no counts",
        fill_ms * 1e6 / fill_calls as f64,
        off_ms / fill_ms
    );
    println!(
        "memo: hit {} (unwritten {}) fill {} miss_absent {} miss_frame {} miss_key {} readdress {}",
        d(C::Hit),
        d(C::Unwritten),
        d(C::Fill),
        d(C::MissAbsent),
        d(C::MissFrame),
        d(C::MissKey),
        d(C::Readdress)
    );
    retire_imports(cb_base, cb_base + (64 << 20));
    retire_imports(tex_base, tex_base + (TEXTURES << 16));
}

thread_local! {
    /// Leave the slowest 1 % of the tables out of a frame's time (`frames`).
    pub(super) static TRIM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// Tables per frame (`0`: the default).
    pub(super) static TABLES_N: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

thread_local! {
    /// MiB read before each timed table (`0`: none): the cache a loaded machine leaves a recording thread.
    pub(super) static COLD_MIB: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static COLD: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Reads `COLD_MIB` of memory a line at a time, so the lines the stamp meets next are no longer in L2 (and,
/// from ~48 MiB on, mostly not in L3 either).
pub(super) fn cool() {
    let mib = COLD_MIB.with(std::cell::Cell::get);
    if mib == 0 {
        return;
    }
    COLD.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() != mib << 17 {
            *c = vec![1u64; mib << 17];
        }
        let mut sum = 0u64;
        for chunk in c.chunks(8) {
            sum = sum.wrapping_add(chunk[0]);
        }
        std::hint::black_box(sum);
    });
}

#[path = "stamp_memo_cost.rs"]
mod cost;
