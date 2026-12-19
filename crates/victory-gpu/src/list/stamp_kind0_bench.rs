//! `b10`'s root-table stamping replayed on the CPU: records of resource objects (kind 0) left to
//! the whole stamp, against remembered.
//!
//! Shape from `b10`'s counters (`stamp_memo.*`, `t.stamp`, `t.table_stamp`): 5.76M slots looked
//! up by the memo, 16 % of them kind 0 (942k), which were 75 % of the 1.25M stamps that went the
//! whole way; ~54 slots per table scan. Heap here: 60 % constant views into one import, 24 %
//! placed textures (images exist), 8 % sampled textures of resource objects (slots bound), 8 %
//! views of committed buffers. Tables of 2..10 records copied out of the stamped heap, 80 % from a
//! hot set, one after another into a transient page, each scanned 54 slots. Run on 1 thread and
//! on 4 at once (each its own page), as the five Subrender job threads do; the 4-thread figure is
//! wall time per frame per thread, so lock contention shows. Prints ms per frame, ns per slot,
//! the full stamps per frame and the memo counters.
//!
//! Time is this thread's CPU time (`CLOCK_THREAD_CPUTIME_ID`: the machine is shared, wall time was 3x noise).
//! A third line per thread count runs the memo with its shared level primed by another thread, as the heap
//! scan primes it in a run (`stamp_memo_shared`): the job threads then meet records someone else stamped.
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_kind0_frames --no-capture`

use super::super::table_cache::stamp_table;
use super::*;
use crate::descriptor::View;
use crate::resource::{ResourceDesc, hold_import, retire_imports};
use crate::target::Plane;

const HEAP: usize = 32 * 1024;
const PAGE: usize = 64 * 1024;
const TABLES: usize = 4_000;
const SCAN: u64 = 54;
const TEXTURES: u64 = 512;
const OBJECTS: usize = 256;
const FRAMES: usize = 4;

struct Slots(u64);

impl Slots {
    /// At a fixed address below 2^40, as the title's heap and transient pages are.
    fn low(n: usize, at: u64) -> Self {
        // SAFETY: a fresh anonymous mapping at an address nothing else holds.
        let p = unsafe {
            libc::mmap(at as *mut libc::c_void, n * 32, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE, -1, 0)
        };
        assert_eq!(p as u64, at);
        Slots(at)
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

/// One thread's frames: ms per frame after the first, slots per frame, full stamps per frame.
/// This thread's CPU time.
fn cpu_now() -> std::time::Duration {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: a valid out pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    std::time::Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
}

fn frames(kind0: bool, shared: bool, heap: &Slots, page: &Slots, seed: u64) -> (f64, u64) {
    TEST_ON.with(|t| t.set(Some(true)));
    TEST_KIND0.with(|t| t.set(Some(kind0)));
    if shared {
        // This thread's level only: the shared one was primed by another thread.
        MEMO.with(|m| *m.borrow_mut() = None);
        TEST_SHARED.with(|t| t.set(Some(true)));
    } else {
        TEST_SHARED.with(|t| t.set(Some(false)));
        clear();
    }
    let mut rng = Rng(seed);
    let (mut cursor, mut total, mut slots) = (0usize, std::time::Duration::ZERO, 0u64);
    for frame in 0..FRAMES {
        let mut spent = std::time::Duration::ZERO;
        for _ in 0..TABLES {
            let len = 2 + rng.below(9) as usize;
            if cursor + len + SCAN as usize >= PAGE {
                cursor = 0;
            }
            let table = page.at(cursor);
            for k in 0..len {
                let from = if rng.below(10) < 8 { rng.below(2_000) } else { rng.below(HEAP as u64) };
                // SAFETY: two 32-byte slots of the bench's own mappings.
                unsafe { std::ptr::copy_nonoverlapping(heap.at(from as usize) as *const u8, page.at(cursor + k) as *mut u8, 32) };
            }
            cursor += len;
            let t = cpu_now();
            let scanned = std::hint::black_box(stamp_table(table, SCAN));
            spent += cpu_now() - t;
            slots += u64::from(frame > 0) * scanned.len;
        }
        if frame > 0 {
            total += spent;
        }
    }
    TEST_SHARED.with(|t| t.set(None));
    TEST_ON.with(|t| t.set(None));
    TEST_KIND0.with(|t| t.set(None));
    (total.as_secs_f64() * 1e3 / (FRAMES - 1) as f64, slots / (FRAMES - 1) as u64)
}

/// What the heap scan does in a run: whole stamps on a thread of its own fill the shared level.
fn prime(heap: &Slots) {
    clear();
    std::thread::scope(|s| {
        s.spawn(|| {
            TEST_KIND0.with(|t| t.set(Some(true)));
            for i in 0..HEAP {
                super::super::stamp::stamp_slot(heap.at(i));
            }
        })
        .join()
        .expect("priming thread");
    });
}

/// `threads` threads at once, each over its own page; the slowest thread's ms per frame.
fn run(kind0: bool, shared: bool, heap: &Slots, pages: &[Slots], threads: usize) -> (f64, u64) {
    // The frame counter is global: every thread is in the same frame for its whole run.
    crate::frame::test_advance();
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|t| s.spawn(move || frames(kind0, shared, heap, &pages[t], 0x9e37_79b9 + t as u64))).collect();
        hs.into_iter().map(|h| h.join().expect("bench thread")).fold((0.0, 0), |(a, n), (b, m)| (f64::max(a, b), n.max(m)))
    })
}

#[test]
#[ignore = "timing: prints ms per frame of root-table stamping, kind-0 records remembered or not"]
fn bench_kind0_frames() {
    let _serial = crate::test_serial::lock();
    let cb_base = 0x6800_0000_0000u64;
    hold_import(cb_base, 64 << 20, 15, 0xdf00_0000_0000);
    let tex_base = 0x73_0000_0000u64;
    hold_import(tex_base, TEXTURES << 16, 16, 0xe000_0000_0000);
    let desc = ResourceDesc::sampled(28, 512, 512);
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };
    for k in 0..TEXTURES {
        crate::pipeline::vulkan::test_seed_placed_slot(tex_base + (k << 16), &desc, 0, 28, victory_vulkan::pipeline::SAMPLED_COUNT / 2 + k as u32);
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
    // Live, a committed buffer's memory is imported at its first stamp and every later one is an
    // import hit; here no device makes the import, so one range is held over all of them (else
    // every stamp would look for the mapping in `/proc/self/maps` and fail, ~31 us).
    let at = |b: usize| crate::resource::buffer_bytes(b as crate::object::This).expect("a buffer").0 as u64;
    let (lo, hi) = buffers.iter().fold((u64::MAX, 0), |(lo, hi), &b| (lo.min(at(b)), hi.max(at(b) + 4096)));
    let lo = lo & !0xfff;
    assert!(hi - lo < 1 << 30, "the bench's buffers lie within a GiB");
    hold_import(lo, hi - lo, 17, 0xe100_0000_0000);
    let heap = Slots::low(HEAP, 0x7b_0000_0000);
    let mut rng = Rng(0x1234_5678);
    for i in 0..HEAP {
        let view = match rng.below(100) {
            0..60 => View::Constant(cb_base + rng.below(256 * 1024) * 256, 256),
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
    for i in 0..HEAP {
        super::super::stamp::stamp_slot(heap.at(i));
    }
    TEST_ON.with(|t| t.set(None));
    // One whole stamp of each kind-0 view, memo off: where the frame's time goes.
    TEST_ON.with(|t| t.set(Some(false)));
    for (name, view) in [("sampled texture", View::Shader(textures[0], None)), ("committed buffer", View::Shader(buffers[0], None))] {
        let one = Slots::low(1, 0x7a_8000_0000 + (name.len() as u64) * 0x10_0000);
        crate::descriptor::test_record(one.at(0), view);
        let t = std::time::Instant::now();
        for _ in 0..10_000 {
            std::hint::black_box(super::super::stamp::stamp_slot(one.at(0)));
        }
        println!("whole stamp of a {name} view: {:.0} ns", t.elapsed().as_nanos() as f64 / 10_000.0);
    }
    TEST_ON.with(|t| t.set(None));
    let pages: Vec<Slots> = (0..4u64).map(|t| Slots::low(PAGE + 1, 0x7c_0000_0000 + t * 0x1000_0000)).collect();
    let d = |a: &[u64; N], b: &[u64; N], c: C| b[c as usize] - a[c as usize];
    for threads in [1, 4] {
        let mut line = Vec::new();
        for (kind0, shared) in [(false, false), (true, false), (true, true)] {
            if shared {
                prime(&heap);
            }
            let before = totals();
            let (ms, slots) = run(kind0, shared, &heap, &pages, threads);
            let after = totals();
            // Full stamps: what the memo did not answer (counted on this thread only when 1).
            let full = d(&before, &after, C::MissAbsent) + d(&before, &after, C::MissFrame) + d(&before, &after, C::MissKey) + d(&before, &after, C::MissEntry) + d(&before, &after, C::Kind0);
            line.push((kind0, shared, ms, slots, full, d(&before, &after, C::Kind0Hit), d(&before, &after, C::Shared)));
        }
        for &(kind0, shared, ms, slots, full, k0, sh) in &line {
            println!(
                "{threads} thread(s), kind-0 memo {}, shared level {}: {ms:.2} ms/frame/thread (cpu), {slots} slots, {:.0} ns/slot | memo (this thread) full {full} kind-0 hits {k0} shared hits {sh}",
                if kind0 { "on " } else { "off" },
                if shared { "on " } else { "off" },
                ms * 1e6 / slots as f64
            );
        }
        println!("{threads} thread(s): kind-0 x{:.1}, shared level x{:.1}", line[0].2 / line[1].2, line[1].2 / line[2].2);
    }
    for t in &textures {
        crate::pipeline::vulkan::forget_texture_slots(*t);
    }
    retire_imports(cb_base, cb_base + (64 << 20));
    retire_imports(tex_base, tex_base + (TEXTURES << 16));
    retire_imports(lo, hi);
}
