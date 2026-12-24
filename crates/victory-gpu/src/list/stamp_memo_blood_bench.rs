//! Head-to-head benchmark: Rust `stamp_memo` vs Blood AVX2 `stamp_memo` (single-slot and batch)
//! on realistic 12-slot root tables across 4k, 16k, and 32k working sets.
//!
//! `scripts/shell cargo test -p victory-gpu --release --lib bench_blood_stamp_12slot -- --ignored --nocapture --test-threads=1`

use super::super::table_cache::stamp_table;
use super::*;
use crate::descriptor::View;
use crate::resource::{ResourceDesc, hold_import, retire_imports};
use crate::target::Plane;

const MAX_WS: usize = 32 * 1024;
const PAGE: usize = 64 * 1024;
const TABLES: usize = 6_000;
const TABLE_LEN: usize = 12;
const SCAN: u64 = 54;
const TEXTURES: u64 = 512;
const OBJECTS: usize = 256;
const FRAMES: usize = 4;

struct Slots(u64, usize);

impl Drop for Slots {
    fn drop(&mut self) {
        if self.1 != 0 {
            // SAFETY: owns this mmap region.
            unsafe { libc::munmap(self.0 as *mut libc::c_void, self.1) };
        }
    }
}

impl Slots {
    fn low(n: usize, at: u64) -> Self {
        let len = n * 32;
        // SAFETY: anonymous mapping at a unique low address.
        let p = unsafe {
            libc::mmap(
                at as *mut libc::c_void,
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        assert_eq!(p as u64, at);
        Self(at, len)
    }

    fn at(&self, i: usize) -> u64 {
        self.0 + i as u64 * 32
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn cpu_now() -> std::time::Duration {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: valid out pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    std::time::Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
}

#[derive(Clone, Copy)]
struct Mode {
    label: &'static str,
    use_blood: bool,
    use_batch: bool,
    blood_log2: u32,
}

fn run_mode(mode: Mode, ws: usize, heap: &Slots, page: &Slots, write_pct: u64) -> (f64, u64, u64, u64, usize, usize) {
    TEST_ON.with(|t| t.set(Some(true)));
    TEST_KIND0.with(|t| t.set(Some(true)));
    TEST_SHARED.with(|t| t.set(Some(false)));
    blood::TEST_ON.with(|t| t.set(Some(mode.use_blood)));
    blood::TEST_BATCH.with(|t| t.set(Some(mode.use_batch)));
    blood::TEST_MAX_LOG2.with(|t| t.set(Some(mode.blood_log2)));
    clear();

    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ ws as u64);
    let mut cursor = 0usize;
    let mut total = std::time::Duration::ZERO;
    let mut slots = 0u64;
    let mut before = totals();

    for frame in 0..FRAMES {
        if frame == 1 {
            before = totals();
        }
        let mut spent = std::time::Duration::ZERO;
        for _ in 0..TABLES {
            if cursor + TABLE_LEN + 2 + SCAN as usize >= PAGE {
                cursor = 0;
            }
            let table = page.at(cursor);
            for k in 0..TABLE_LEN {
                let from = rng.below(ws as u64) as usize;
                // SAFETY: two 32-byte slots.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        heap.at(from) as *const u8,
                        page.at(cursor + k) as *mut u8,
                        32,
                    );
                }
                if write_pct > 0 && rng.below(100) < write_pct {
                    // Break stamped word to exercise the ~8% written path.
                    unsafe { ((page.at(cursor + k) + 16) as *mut u64).write(0) };
                }
            }
            // Foreign sentinel terminating the 12-slot root table (matches live root table fill).
            unsafe { (page.at(cursor + TABLE_LEN) as *mut u32).write(0xdead_beef) };
            cursor += TABLE_LEN + 1;

            let t = cpu_now();
            let scanned = std::hint::black_box(stamp_table(table, SCAN));
            spent += cpu_now() - t;
            if frame > 0 {
                // `scanned.len` includes the foreign stop sentinel slot (13 slots scanned per 12-slot table).
                slots += scanned.len.saturating_sub(1);
            }
        }
        if frame > 0 {
            total += spent;
        }
    }
    let after = totals();
    let d = |c: C| after[c as usize] - before[c as usize];
    let hits = d(C::Hit);
    let unwritten = d(C::Unwritten);
    let misses = d(C::MissAbsent) + d(C::MissFrame) + d(C::MissKey) + d(C::MissEntry);

    let (alloc_bytes, hot_bytes) = if mode.use_blood {
        let (_, _, a, h) = blood::memory_stats();
        (a, h)
    } else {
        let n = (policy::l1_mask() + 1) * 2 * std::mem::size_of::<Memo>();
        (n, n)
    };

    TEST_ON.with(|t| t.set(None));
    TEST_KIND0.with(|t| t.set(None));
    TEST_SHARED.with(|t| t.set(None));
    blood::TEST_ON.with(|t| t.set(None));
    blood::TEST_BATCH.with(|t| t.set(None));
    blood::TEST_MAX_LOG2.with(|t| t.set(None));

    let ns_per_slot = total.as_nanos() as f64 / slots.max(1) as f64;
    (ns_per_slot, hits, unwritten, misses, hot_bytes, alloc_bytes)
}

#[test]
#[ignore = "timing: 12-slot root-table Blood vs Rust stamp_memo across 4k/16k/32k"]
fn bench_blood_stamp_12slot() {
    let _serial = crate::test_serial::lock();
    let cb_base = 0x6900_0000_0000u64;
    hold_import(cb_base, 64 << 20, 21, 0xe200_0000_0000);
    let tex_base = 0x74_0000_0000u64;
    hold_import(tex_base, TEXTURES << 16, 22, 0xe300_0000_0000);
    let desc = ResourceDesc::sampled(28, 512, 512);
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };
    for k in 0..TEXTURES {
        crate::pipeline::vulkan::test_seed_placed_slot(
            tex_base + (k << 16),
            &desc,
            0,
            28,
            victory_vulkan::pipeline::SAMPLED_COUNT / 2 + k as u32,
        );
    }
    let textures: Vec<usize> = (0..OBJECTS)
        .map(|k| {
            let t = crate::resource::test_committed(ResourceDesc::sampled(28, 64, 64));
            let mem = crate::resource::texture_memory(t).map(|(p, d)| (p as usize, d));
            crate::pipeline::vulkan::test_seed_sampled_slot_with(t as usize, Plane::Default, 0, 1 + k as u32, mem);
            t as usize
        })
        .collect();
    let buffers: Vec<usize> = (0..OBJECTS).map(|_| crate::resource::test_buffer(4096) as usize).collect();
    let at = |b: usize| crate::resource::buffer_bytes(b as crate::object::This).expect("buf").0 as u64;
    let (lo, hi) = buffers.iter().fold((u64::MAX, 0), |(lo, hi), &b| (lo.min(at(b)), hi.max(at(b) + 4096)));
    let lo = lo & !0xfff;
    hold_import(lo, hi - lo, 23, 0xe400_0000_0000);

    let heap = Slots::low(MAX_WS, 0x7e_0000_0000);
    let mut rng = Rng(0x1234_5678_9abc_def0);
    for i in 0..MAX_WS {
        let view = match rng.below(100) {
            0..60 => View::Constant(cb_base + (i as u64) * 256, 256),
            60..84 => {
                let addr = tex_base + (rng.below(TEXTURES) << 16);
                let mut view_words = [0u32; 16];
                (view_words[0], view_words[1]) = (28, 4);
                (view_words[10], view_words[11]) = (addr as u32, (addr >> 32) as u32);
                View::Placed(false, res_words, view_words)
            }
            84..92 => View::Shader(textures[rng.below(OBJECTS as u64) as usize], None),
            _ => View::Shader(buffers[rng.below(OBJECTS as u64) as usize], None),
        };
        crate::descriptor::test_record(heap.at(i), view);
    }
    TEST_ON.with(|t| t.set(Some(false)));
    for i in 0..MAX_WS {
        super::super::stamp::stamp_slot(heap.at(i));
    }
    TEST_ON.with(|t| t.set(None));

    let page = Slots::low(PAGE + 64, 0x7f_0000_0000);
    let modes = [
        Mode { label: "Rust L1 (2-way, log2=13)", use_blood: false, use_batch: false, blood_log2: 13 },
        Mode { label: "Blood 1-slot (log2=14)", use_blood: true, use_batch: false, blood_log2: 14 },
        Mode { label: "Blood batch (log2=13)", use_blood: true, use_batch: true, blood_log2: 13 },
        Mode { label: "Blood batch (log2=14)", use_blood: true, use_batch: true, blood_log2: 14 },
        Mode { label: "Blood batch (log2=15)", use_blood: true, use_batch: true, blood_log2: 15 },
        Mode { label: "Blood batch (log2=16)", use_blood: true, use_batch: true, blood_log2: 16 },
    ];

    // 8% unwritten=false matches live GTA6 (25.0M / 27.3M = 92% unwritten hits).
    for write_pct in [0u64, 8u64] {
        println!("\n=== 12-slot root tables (write_pct={write_pct}%) ===");
        for ws in [4_096usize, 16_384, 32_768] {
            println!("-- working set: {ws} records --");
            let mut rust_ns = 0.0;
            for mode in modes {
                let (ns, hits, unwr, misses, hot_b, alloc_b) = run_mode(mode, ws, &heap, &page, write_pct);
                if !mode.use_blood {
                    rust_ns = ns;
                }
                let hit_rate = if hits + misses > 0 { 100.0 * hits as f64 / (hits + misses) as f64 } else { 0.0 };
                let unwr_rate = if hits > 0 { 100.0 * unwr as f64 / hits as f64 } else { 0.0 };
                let speedup = rust_ns / ns;
                println!(
                    "  {:<28} {:6.1} ns/slot ({speedup:4.2}x) | hit {:5.2}% ({hits}) | unwr {:5.1}% ({unwr}) | hot {:4} KiB / total {:4} KiB",
                    mode.label,
                    ns,
                    hit_rate,
                    unwr_rate,
                    hot_b / 1024,
                    alloc_b / 1024,
                );
            }
        }
    }

    for t in &textures {
        crate::pipeline::vulkan::forget_texture_slots(*t);
    }
    retire_imports(cb_base, cb_base + (64 << 20));
    retire_imports(tex_base, tex_base + (TEXTURES << 16));
    retire_imports(lo, hi);
}

#[test]
#[ignore = "timing: direct kernel breakdown (Rust hit vs Blood 1-slot vs Blood scan_batch)"]
fn bench_blood_stamp_direct() {
    let _serial = crate::test_serial::lock();
    let cb_base = 0x6910_0000_0000u64;
    hold_import(cb_base, 64 << 20, 24, 0xe500_0000_0000);
    let tex_base = 0x75_0000_0000u64;
    hold_import(tex_base, TEXTURES << 16, 25, 0xe600_0000_0000);
    let desc = ResourceDesc::sampled(28, 512, 512);
    let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };
    for k in 0..TEXTURES {
        crate::pipeline::vulkan::test_seed_placed_slot(
            tex_base + (k << 16),
            &desc,
            0,
            28,
            victory_vulkan::pipeline::SAMPLED_COUNT / 2 + k as u32,
        );
    }
    let heap = Slots::low(MAX_WS, 0x7d_0000_0000);
    let mut rng = Rng(0xabcdef01_23456789);
    for i in 0..MAX_WS {
        let view = match rng.below(100) {
            0..70 => View::Constant(cb_base + (i as u64) * 256, 256),
            _ => {
                let addr = tex_base + (rng.below(TEXTURES) << 16);
                let mut view_words = [0u32; 16];
                (view_words[0], view_words[1]) = (28, 4);
                (view_words[10], view_words[11]) = (addr as u32, (addr >> 32) as u32);
                View::Placed(false, res_words, view_words)
            }
        };
        crate::descriptor::test_record(heap.at(i), view);
    }
    TEST_ON.with(|t| t.set(Some(false)));
    for i in 0..MAX_WS {
        super::super::stamp::stamp_slot(heap.at(i));
    }
    TEST_ON.with(|t| t.set(None));

    // Pre-build 4096 12-slot root tables (already stamped -> 100% Unwritten fast path).
    const N_TABLES: usize = 4_096;
    let tables = Slots::low(N_TABLES * TABLE_LEN + 64, 0x7c_8000_0000);

    let time_direct = |use_blood: bool, use_batch: bool, blood_log2: u32, ws: usize| -> (f64, u64, usize, usize) {
        TEST_ON.with(|t| t.set(Some(true)));
        TEST_KIND0.with(|t| t.set(Some(true)));
        TEST_SHARED.with(|t| t.set(Some(false)));
        blood::TEST_ON.with(|t| t.set(Some(use_blood)));
        blood::TEST_BATCH.with(|t| t.set(Some(use_batch)));
        blood::TEST_MAX_LOG2.with(|t| t.set(Some(blood_log2)));
        clear();

        let mut r = Rng(0x55aa_55aa_1234_5678 ^ ws as u64);
        for t_idx in 0..N_TABLES {
            for k in 0..TABLE_LEN {
                let from = r.below(ws as u64) as usize;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        heap.at(from) as *const u8,
                        tables.at(t_idx * TABLE_LEN + k) as *mut u8,
                        32,
                    );
                }
            }
        }
        // Warmup pass fills memo and marks UNINDEXED bits.
        for t_idx in 0..N_TABLES {
            let base = tables.at(t_idx * TABLE_LEN);
            for k in 0..TABLE_LEN {
                let slot = base + (k as u64) * 32;
                std::hint::black_box(super::super::stamp::stamp_slot(slot));
            }
        }
        let mut slow = [0u32; 16];
        let mut hits_total = 0u64;
        let t0 = cpu_now();
        for _round in 0..8 {
            for t_idx in 0..N_TABLES {
                let base = tables.at(t_idx * TABLE_LEN);
                if use_blood && use_batch {
                    let st = unsafe { blood::scan_table(base, TABLE_LEN, &mut slow) }.expect("batch ok");
                    hits_total += st.hits;
                    for &idx in &slow[..st.slow_count] {
                        let slot = base + u64::from(idx) * 32;
                        let w = unsafe { (slot as *const [u32; 3]).read_unaligned() };
                        std::hint::black_box(super::hit(slot, w, None));
                    }
                } else {
                    for k in 0..TABLE_LEN {
                        let slot = base + (k as u64) * 32;
                        let w = unsafe { (slot as *const [u32; 3]).read_unaligned() };
                        if std::hint::black_box(super::hit(slot, w, None)).is_some() {
                            hits_total += 1;
                        }
                    }
                }
            }
        }
        let elapsed = cpu_now() - t0;
        let (alloc_b, hot_b) = if use_blood {
            let (_, _, a, h) = blood::memory_stats();
            (a, h)
        } else {
            let n = (policy::l1_mask() + 1) * 2 * std::mem::size_of::<Memo>();
            (n, n)
        };
        TEST_ON.with(|t| t.set(None));
        TEST_KIND0.with(|t| t.set(None));
        TEST_SHARED.with(|t| t.set(None));
        blood::TEST_ON.with(|t| t.set(None));
        blood::TEST_BATCH.with(|t| t.set(None));
        blood::TEST_MAX_LOG2.with(|t| t.set(None));
        let total_slots = (8 * N_TABLES * TABLE_LEN) as f64;
        (elapsed.as_nanos() as f64 / total_slots, hits_total, hot_b, alloc_b)
    };

    println!("\n=== DIRECT KERNEL (no dump_table / no readable_end / no Stage::TableStamp) ===");
    for ws in [4_096usize, 16_384, 32_768] {
        println!("-- working set: {ws} records (12 slots/table, 8 rounds) --");
        let (r_ns, r_hits, r_hot, r_tot) = time_direct(false, false, 13, ws);
        println!(
            "  {:<28} {:6.2} ns/slot (1.00x) | hits {:7} | hot {:4} KiB / total {:4} KiB",
            "Rust stamp_memo::hit", r_ns, r_hits, r_hot / 1024, r_tot / 1024
        );
        for (label, batch, log2) in [
            ("Blood 1-slot (log2=14)", false, 14),
            ("Blood batch  (log2=13)", true, 13),
            ("Blood batch  (log2=14)", true, 14),
            ("Blood batch  (log2=15)", true, 15),
            ("Blood batch  (log2=16)", true, 16),
        ] {
            let (ns, hits, hot, tot) = time_direct(true, batch, log2, ws);
            println!(
                "  {:<28} {:6.2} ns/slot ({:4.2}x) | hits {:7} | hot {:4} KiB / total {:4} KiB",
                label, ns, r_ns / ns, hits, hot / 1024, tot / 1024
            );
        }
    }

    retire_imports(cb_base, cb_base + (64 << 20));
    retire_imports(tex_base, tex_base + (TEXTURES << 16));
}

#[test]
fn mixed_heap_stamp_batch_parity() {
    let _serial = crate::test_serial::lock();
    struct Cleanup(u64);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            TEST_ON.with(|t| t.set(None));
            TEST_KIND0.with(|t| t.set(None));
            TEST_SHARED.with(|t| t.set(None));
            blood::TEST_ON.with(|t| t.set(None));
            blood::TEST_BATCH.with(|t| t.set(None));
            super::super::heap_transient::TEST_ON.with(|t| t.set(None));
            super::super::heap_roots::test_range(0, 0);
            super::super::heap_transient::reset();
            super::super::stamp_witness::clear();
            retire_imports(self.0, self.0 + (16 << 20));
        }
    }
    let cb_base = 0x6920_0000_0000u64;
    let _cleanup = Cleanup(cb_base);
    hold_import(cb_base, 16 << 20, 26, 0xe700_0000_0000);

    // Put a 256-slot heap region in heap_roots; table sits at slot 0 with 12 active slots:
    // even slots marked transient (unindexed), odd slots left indexed, plus slot 200 indexed.
    let heap = Slots::low(256, 0x7c_0000_0000);
    let table_addr = heap.at(0);
    super::super::heap_transient::reset();
    super::super::heap_roots::test_range(heap.at(0), heap.at(256));
    super::super::heap_transient::TEST_ON.with(|t| t.set(Some(true)));
    for k in (0..12usize).step_by(2) {
        super::super::heap_transient::mark(heap.at(k), 1);
    }

    let populate = || {
        for k in 0..12usize {
            unsafe { (heap.at(k) as *mut [u32; 8]).write([0; 8]) };
            crate::descriptor::test_record(heap.at(k), View::Constant(cb_base + (k as u64) * 256, 256));
        }
        // Foreign sentinel at slot 12.
        unsafe { (heap.at(12) as *mut u32).write(0xdead_beef) };
        // Indexed tail slot at 200 (must NOT disqualify slots 0..12).
        unsafe { (heap.at(200) as *mut [u32; 8]).write([0; 8]) };
        crate::descriptor::test_record(heap.at(200), View::Constant(cb_base + 200 * 256, 256));
    };

    let snapshot = || -> Vec<[u32; 8]> {
        (0..13)
            .map(|k| unsafe { (heap.at(k) as *const [u32; 8]).read_unaligned() })
            .collect()
    };

    // Baseline Rust stamp_table.
    TEST_ON.with(|t| t.set(Some(true)));
    TEST_KIND0.with(|t| t.set(Some(true)));
    TEST_SHARED.with(|t| t.set(Some(false)));
    blood::TEST_ON.with(|t| t.set(Some(false)));
    super::super::stamp_witness::clear();
    clear();
    populate();
    let rust_res = stamp_table(table_addr, 256);
    let rust_words = snapshot();

    // Blood batch scan_table_raw directly on mixed heap table: 6 even hits, 6 odd slow.
    // (Slot 12 is the foreign sentinel that terminates the scan at scanned_len=13.)
    blood::TEST_ON.with(|t| t.set(Some(true)));
    blood::TEST_BATCH.with(|t| t.set(Some(true)));
    super::super::stamp_witness::clear();
    clear();
    populate();
    let first_blood = stamp_table(table_addr, 256);
    let blood_words_1 = snapshot();
    assert_eq!(first_blood.len, rust_res.len);
    assert_eq!(blood_words_1, rust_words);

    // Second pass hits Blood memo for all 6 transient even slots and pushes the 6 odd indexed slots to slow.
    let mut slow = [0u32; 256];
    let st = unsafe { blood::scan_table(table_addr, 256, &mut slow) }.expect("mixed heap table must scan");
    assert_eq!(st.scanned_len, 13);
    assert!(st.stopped_foreign);
    assert_eq!(st.hits, 6);
    assert_eq!(&slow[..st.slow_count], &[1, 3, 5, 7, 9, 11]);

    let blood_res = stamp_table(table_addr, 256);
    let blood_words_2 = snapshot();
    assert_eq!(blood_res.len, rust_res.len);
    assert_eq!(blood_words_2, rust_words);

    // All-transient active prefix (slots 0..12 transient, slot 200 indexed): 12 hits, 0 slow.
    for k in (1..12usize).step_by(2) {
        super::super::heap_transient::mark(heap.at(k), 1);
    }
    super::super::stamp_witness::clear();
    populate();
    let _ = stamp_table(table_addr, 256);
    let st2 = unsafe { blood::scan_table(table_addr, 256, &mut slow) }.expect("transient prefix with indexed tail");
    assert_eq!(st2.scanned_len, 13);
    assert!(st2.stopped_foreign);
    assert_eq!(st2.hits, 12);
    assert_eq!(st2.slow_count, 0);
}

#[test]
#[ignore = "timing: mixed heap table (max_slots=256, indexed tail slot 200) Rust vs Blood"]
fn bench_mixed_heap_stamp_batch() {
    let _serial = crate::test_serial::lock();
    let cb_base = 0x6930_0000_0000u64;
    hold_import(cb_base, 16 << 20, 27, 0xe800_0000_0000);
    let heap = Slots::low(256, 0x7b_0000_0000);
    let table_addr = heap.at(0);
    super::super::heap_transient::reset();
    super::super::heap_roots::test_range(heap.at(0), heap.at(256));
    super::super::heap_transient::TEST_ON.with(|t| t.set(Some(true)));
    // Active prefix slots 0..12 transient; slot 200 indexed (previously rejected entire table!).
    super::super::heap_transient::mark(heap.at(0), 12);
    for k in 0..12usize {
        crate::descriptor::test_record(heap.at(k), View::Constant(cb_base + (k as u64) * 256, 256));
    }
    unsafe { (heap.at(12) as *mut u32).write(0xdead_beef) };
    crate::descriptor::test_record(heap.at(200), View::Constant(cb_base + 200 * 256, 256));

    let iters = 100_000usize;
    for (label, use_blood, use_batch) in [
        ("Rust stamp_memo (old gate)", false, false),
        ("Blood 1-slot (old gate)", true, false),
        ("Blood batch (mixed heap unlocked)", true, true),
    ] {
        TEST_ON.with(|t| t.set(Some(true)));
        TEST_KIND0.with(|t| t.set(Some(true)));
        TEST_SHARED.with(|t| t.set(Some(false)));
        blood::TEST_ON.with(|t| t.set(Some(use_blood)));
        blood::TEST_BATCH.with(|t| t.set(Some(use_batch)));
        clear();
        // Warmup.
        for _ in 0..1_000 {
            std::hint::black_box(stamp_table(table_addr, 256));
        }
        let t0 = cpu_now();
        for _ in 0..iters {
            std::hint::black_box(stamp_table(table_addr, 256));
        }
        let el = cpu_now() - t0;
        eprintln!(
            "mixed_heap (max=256, active=12, idx@200) {label:<34}: {:.1} ns/table ({:.2} ns/slot)",
            el.as_nanos() as f64 / iters as f64,
            el.as_nanos() as f64 / (iters * 12) as f64,
        );
    }

    TEST_ON.with(|t| t.set(None));
    TEST_KIND0.with(|t| t.set(None));
    TEST_SHARED.with(|t| t.set(None));
    blood::TEST_ON.with(|t| t.set(None));
    blood::TEST_BATCH.with(|t| t.set(None));
    super::super::heap_transient::TEST_ON.with(|t| t.set(None));
    super::super::heap_roots::test_range(0, 0);
    super::super::heap_transient::reset();
    retire_imports(cb_base, cb_base + (16 << 20));
}

fn test_seal_of(i: u32, generation: u32) -> u32 {
    super::super::stamp::SLOT_MARK
        ^ i.wrapping_mul(0x9e37_79b1)
        ^ generation.rotate_left(13).wrapping_mul(0x85eb_ca6b)
}

#[test]
fn frame_inline_renews_refresh_and_shared() {
    let _serial = crate::test_serial::lock();
    TEST_TOUCH.with(|t| t.set(Some(true)));
    TEST_ON.with(|t| t.set(Some(true)));
    TEST_SHARED.with(|t| t.set(Some(true)));
    frame_share::TEST_FRAME_SHARE.with(|t| t.set(Some(true)));
    blood::TEST_ON.with(|t| t.set(Some(true)));
    blood::TEST_BATCH.with(|t| t.set(Some(true)));
    clear();

    let key = 0x5555_0000usize;
    let epoch = super::super::table_shared::key_epoch(key);
    let page = Slots::low(4, 0x7c_5000_0000);
    let table = page.at(0);
    let (w0, w1) = (0x8000_0001u32, 0x4000_0002u32);
    // SAFETY: 32-byte zeroed readable slot.
    unsafe {
        let p = table as *mut u32;
        p.add(0).write(victory_blood::stamp_memo::VIEW_TAG);
        p.add(1).write(w0);
        p.add(2).write(w1);
        p.add(3).write(0);
        p.add(4).write(0);
        p.add(5).write(0);
        p.add(6).write(0);
        p.add(7).write(test_seal_of(w0, w1));
    }
    let m = Memo {
        words: [w0, w1],
        frees: 0,
        has_target: false,
        volatile: false,
        keys: [key, 0],
        epochs: [epoch, 0],
        frame: 10,
        gens: 0,
        target: 0,
        dev: 0,
        owner_note: 0,
        size: 0,
        full: 0,
        word6: 0,
        tile: None,
        tex: 1,
    };
    blood::put(&m);
    let mut slow = [0u32; 4];
    let mut tex = [victory_blood::stamp_memo::RecordedTex::default(); 8];
    let mut renew = [0u32; 8];
    let params = victory_blood::stamp_memo::ScanParams {
        tile_gen: 0,
        tile_mirrors: 0,
        cur_gens: gens_now(),
        cur_frame: 11,
        win_base: 0,
        win_size: 0,
        table_addr: table,
        heap_start: 0,
        heap_end: 0,
        heap_stride: 32,
        cfg_flags: victory_blood::stamp_memo::CFG_RECORDING | victory_blood::stamp_memo::CFG_TABLE_ALIGNED,
        pad: 0,
    };
    let stats_refresh = blood::with_test_memo_mut(|memo| unsafe {
        memo.scan_batch_record_fast_raw(
            crate::descriptor::frees_ptr(),
            super::super::table_shared::key_epochs_ptr(),
            (&0u64) as *const u64,
            super::unindexed::unindexed_bits_ptr(),
            std::ptr::null(),
            0,
            table as *const u32,
            1,
            &params,
            slow.as_mut_ptr(),
            slow.len(),
            tex.as_mut_ptr(),
            tex.len(),
            renew.as_mut_ptr(),
            renew.len(),
            false,
            |_, _, _| false,
            true,
            |_, _, _| victory_blood::stamp_memo::FrameRenewal::Refresh,
        )
    })
    .flatten()
    .expect("refresh scan");
    assert_eq!(stats_refresh.hits, 1);
    assert_eq!(stats_refresh.slow_count, 0);
    assert_eq!(stats_refresh.frame_refreshed, 1);
    assert_eq!(stats_refresh.renew_count, 1);
    assert_ne!(renew[0] & victory_blood::stamp_memo::RENEW_FRAME_REFRESH, 0);

    // Seed shared with matching frame=12 so volatile slot renews via FrameRenewal::Shared.
    let mut vm = m;
    vm.volatile = true;
    vm.frame = 12;
    shared::put(&vm);
    let mut m_old = vm;
    m_old.frame = 10;
    blood::clear();
    blood::put(&m_old);
    let mut params2 = params;
    params2.cur_frame = 12;
    let stats_shared = blood::with_test_memo_mut(|memo| unsafe {
        memo.scan_batch_record_fast_raw(
            crate::descriptor::frees_ptr(),
            super::super::table_shared::key_epochs_ptr(),
            (&0u64) as *const u64,
            super::unindexed::unindexed_bits_ptr(),
            std::ptr::null(),
            0,
            table as *const u32,
            1,
            &params2,
            slow.as_mut_ptr(),
            slow.len(),
            tex.as_mut_ptr(),
            tex.len(),
            renew.as_mut_ptr(),
            renew.len(),
            false,
            |_, _, _| false,
            true,
            |h, c, cf| {
                let keys = [c.key0 as usize, c.key1 as usize];
                let vol = (h.flags & victory_blood::stamp_memo::FLAG_VOLATILE) != 0;
                if refresh_keys(vol, keys) {
                    victory_blood::stamp_memo::FrameRenewal::Refresh
                } else if frame_share::matches_shared_raw(
                    [h.key as u32, (h.key >> 32) as u32],
                    cf,
                    h.frees,
                    keys,
                    [h.epoch0, h.epoch1],
                    (h.flags & victory_blood::stamp_memo::FLAG_HAS_TARGET) != 0,
                    h.target,
                    h.dev,
                    h.gens,
                    h.size,
                    h.word6,
                    vol,
                    c.tex,
                    c.owner_note,
                    c.full,
                ) {
                    victory_blood::stamp_memo::FrameRenewal::Shared
                } else {
                    victory_blood::stamp_memo::FrameRenewal::None
                }
            },
        )
    })
    .flatten()
    .expect("shared scan");
    assert_eq!(stats_shared.hits, 1);
    assert_eq!(stats_shared.slow_count, 0);
    assert_eq!(stats_shared.frame_shared, 1);
    assert_eq!(stats_shared.renew_count, 1);
    assert_ne!(renew[0] & victory_blood::stamp_memo::RENEW_FRAME_SHARED, 0);

    TEST_TOUCH.with(|t| t.set(None));
    TEST_ON.with(|t| t.set(None));
    TEST_SHARED.with(|t| t.set(None));
    frame_share::TEST_FRAME_SHARE.with(|t| t.set(None));
    blood::TEST_ON.with(|t| t.set(None));
    blood::TEST_BATCH.with(|t| t.set(None));
}

#[test]
#[ignore = "timing: dyn FnMut vs monomorphized fast_raw on 12/64-slot tables with expired tiles/frames"]
fn bench_blood_stamp_reval_and_frame() {
    use victory_blood::stamp_memo::{
        CFG_RECORDING, CFG_TABLE_ALIGNED, FLAG_HAS_KEYS, FLAG_HAS_TILE, FLAG_TEX_NZ,
        FrameRenewal, RecordedTex, ScanParams, StampCold, StampHot, record_key,
    };
    let _serial = crate::test_serial::lock();
    let base_key = 0x7000_0000usize;
    let cur_gens = gens_now();
    let cur_frame = 100u64;
    let page = Slots::low(64, 0x7c_6000_0000);
    for n_slots in [12usize, 64] {
        for stale_pct in [0usize, 5] {
            let mut memo = victory_blood::stamp_memo::BloodStampMemo::new(12, 15);
            for s in 0..n_slots {
                let w0 = 0x1000_0000u32 + s as u32 * 4;
                let w1 = 0x4000_0000u32 + s as u32;
                let target = 0x9000_0000u64 + (s as u64) * 0x10000;
                let dev = 0xaa00_0000u64 + (s as u64) * 0x10000;
                let key = base_key + s * 64;
                let epoch = super::super::table_shared::key_epoch(key);
                let tile_stale = stale_pct > 0 && (s % 20 == 0);
                let frame_stale = stale_pct > 0 && (s % 20 == 1 || (n_slots == 12 && s == 5));
                // SAFETY: `page` holds 64 readable 32-byte slots.
                unsafe {
                    let p = page.at(s) as *mut u32;
                    p.add(0).write(victory_blood::stamp_memo::VIEW_TAG);
                    p.add(1).write(w0);
                    p.add(2).write(w1);
                    p.add(3).write(64);
                    p.add(4).write(dev as u32);
                    p.add(5).write((dev >> 32) as u32);
                    p.add(6).write(0);
                    p.add(7).write(test_seal_of(w0, w1));
                }
                let h = StampHot {
                    key: record_key(w0, w1),
                    dev,
                    target,
                    gens: cur_gens,
                    frame: if frame_stale { cur_frame - 1 } else { cur_frame },
                    size: 64,
                    word6: 0,
                    frees: 0,
                    flags: FLAG_HAS_TILE | FLAG_HAS_KEYS | FLAG_TEX_NZ,
                    epoch0: epoch,
                    epoch1: 0,
                };
                let c = StampCold {
                    key0: key as u64,
                    key1: 0,
                    owner_note: 0,
                    tile_gen: if tile_stale { 2 } else { 4 },
                    tile_mirrors: 0,
                    full: 0,
                    tex: 1,
                };
                memo.put(&h, &c);
            }
            let params = ScanParams {
                tile_gen: 4,
                tile_mirrors: 0,
                cur_gens,
                cur_frame,
                win_base: 0,
                win_size: 0,
                table_addr: page.at(0),
                heap_start: 0,
                heap_end: 0,
                heap_stride: 32,
                cfg_flags: CFG_RECORDING | CFG_TABLE_ALIGNED,
                pad: 0,
            };
            let mut slow = [0u32; 64];
            let mut tex = [RecordedTex::default(); 128];
            let mut renew = [0u32; 128];
            let iters = if n_slots == 12 { 100_000usize } else { 25_000usize };
            let mut dyn_cb = |_t: u64, _s: u64, _d: u64| true;

            let measure = |label: &str, f: &mut dyn FnMut() -> (u64, u64, u64)| {
                for _ in 0..2_000 {
                    std::hint::black_box(f());
                }
                let t0 = cpu_now();
                let (mut hits, mut tr, mut fr) = (0u64, 0u64, 0u64);
                for _ in 0..iters {
                    let (h, t, r) = std::hint::black_box(f());
                    hits += h;
                    tr += t;
                    fr += r;
                }
                let el = cpu_now() - t0;
                println!(
                    "  n={n_slots:2} stale={stale_pct}% {label:<28} {:5.2} ns/slot | hits={hits} tile_reval={tr} frame_reval={fr}",
                    el.as_nanos() as f64 / (iters * n_slots) as f64,
                );
            };

            measure("reval_raw (dyn FnMut)", &mut || unsafe {
                let s = memo
                    .scan_batch_record_reval_raw(
                        crate::descriptor::frees_ptr(),
                        super::super::table_shared::key_epochs_ptr(),
                        (&0u64) as *const u64,
                        super::unindexed::unindexed_bits_ptr(),
                        std::ptr::null(),
                        0,
                        page.at(0) as *const u32,
                        n_slots,
                        &params,
                        slow.as_mut_ptr(),
                        slow.len(),
                        tex.as_mut_ptr(),
                        tex.len(),
                        renew.as_mut_ptr(),
                        renew.len(),
                        Some(&mut dyn_cb),
                    )
                    .unwrap();
                (s.hits as u64, s.tile_revalidated as u64, 0)
            });
            measure("fast_raw (reval=1, frame=0)", &mut || unsafe {
                let s = memo
                    .scan_batch_record_fast_raw(
                        crate::descriptor::frees_ptr(),
                        super::super::table_shared::key_epochs_ptr(),
                        (&0u64) as *const u64,
                        super::unindexed::unindexed_bits_ptr(),
                        std::ptr::null(),
                        0,
                        page.at(0) as *const u32,
                        n_slots,
                        &params,
                        slow.as_mut_ptr(),
                        slow.len(),
                        tex.as_mut_ptr(),
                        tex.len(),
                        renew.as_mut_ptr(),
                        renew.len(),
                        true,
                        |_, _, _| true,
                        false,
                        |_, _, _| FrameRenewal::None,
                    )
                    .unwrap();
                (s.hits as u64, s.tile_revalidated as u64, s.frame_refreshed as u64)
            });
            measure("fast_raw (reval=1, frame=1)", &mut || unsafe {
                let s = memo
                    .scan_batch_record_fast_raw(
                        crate::descriptor::frees_ptr(),
                        super::super::table_shared::key_epochs_ptr(),
                        (&0u64) as *const u64,
                        super::unindexed::unindexed_bits_ptr(),
                        std::ptr::null(),
                        0,
                        page.at(0) as *const u32,
                        n_slots,
                        &params,
                        slow.as_mut_ptr(),
                        slow.len(),
                        tex.as_mut_ptr(),
                        tex.len(),
                        renew.as_mut_ptr(),
                        renew.len(),
                        true,
                        |_, _, _| true,
                        true,
                        |_, _, _| FrameRenewal::Refresh,
                    )
                    .unwrap();
                (s.hits as u64, s.tile_revalidated as u64, s.frame_refreshed as u64)
            });
        }
    }
}
