//! What the trace of the small ranges costs a dispatch: `after_flush` over the tables the hot kernels bind, one recording thread and five.
//! w332 (armed for the whole run): 16.6 us an `ExecuteIndirect` against 1.4.
//!
//! `cargo nextest run -p victory-gpu --lib --release --run-ignored only bench_trace_after_flush --no-capture`

use super::*;
use crate::descriptor::View;
use crate::phys::vram_shadow::counters;

const TABLES: u64 = 4;
const SLOTS: u64 = 12;
const LISTS: usize = 64;
/// Bytes from one table to the next in [`arena`], and tables there: six threads, two rounds.
const STEP: u64 = 512;
const ROOM: u64 = 12 * LISTS as u64 * TABLES;

/// Where all tables lie.
fn arena() -> u64 {
    static AT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *AT.get_or_init(|| (Box::leak(vec![0u8; ((ROOM + 1) * STEP) as usize].into_boxed_slice()).as_ptr() as u64 + STEP - 1) & !(STEP - 1))
}

fn next_table() -> u64 {
    static USED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = USED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    assert!(n < ROOM);
    arena() + n * STEP
}

/// A view of `elements` 16-byte elements of a 64 KiB buffer at `address`, as the title makes them.
pub(crate) fn placed(unordered: bool, address: u64, elements: u32) -> View {
    let mut r = [0u32; 14];
    (r[0], r[4], r[6], r[7], r[9]) = (1, 1 << 16, 1, 1 | (1 << 16), 1);
    let mut v = [0u32; 16];
    let (n, stride) = if unordered { (4, 5) } else { (6, 7) };
    (v[1], v[n], v[stride]) = (1, elements, 16);
    (v[10], v[11]) = (address as u32, (address >> 32) as u32);
    View::Placed(unordered, r, v)
}

/// `LISTS` lists with [`TABLES`] tables each: constant, placed and resource views, stamped, none of them watched.
fn lists(first: usize, buffers: &[crate::object::This]) -> Vec<usize> {
    (0..LISTS)
        .map(|n| {
            let id = first + n * 0x10;
            let list = id as crate::object::This;
            super::super::clear_list(list);
            for t in 0..TABLES {
                let base = next_table();
                for s in 0..SLOTS {
                    let k = (n as u64 * TABLES + t) * SLOTS + s;
                    let at = base + s * 32;
                    let address = 0x7310_0000_0000 + (k % 700) * 0x1_1000;
                    crate::descriptor::test_record(at, match s % 3 {
                        0 => View::Constant(address, 256),
                        1 => placed(s % 2 == 0, address, 64),
                        _ => View::Shader(buffers[k as usize % buffers.len()] as usize, None),
                    });
                    // SAFETY: the table of the arena is this list's alone.
                    unsafe { ((at + 12) as *mut [u32; 3]).write_unaligned([1024, 0x1234_0000, 0]) };
                }
                super::super::set_for(list, true, t as u32, base, true);
            }
            id
        })
        .collect()
}

fn run(lists: &[usize], calls: usize) -> f64 {
    let t = std::time::Instant::now();
    for i in 0..calls {
        after_flush(lists[i % lists.len()], true, true);
    }
    t.elapsed().as_nanos() as f64 / calls as f64
}

fn round(what: &str, buffers: &[usize]) {
    let threads: Vec<_> = (0..5usize)
        .map(|i| {
            let buffers = buffers.to_vec();
            std::thread::spawn(move || {
                crate::resource::NO_IMPORT_TEST.with(|n| n.set(true));
                let buffers: Vec<_> = buffers.iter().map(|&b| b as crate::object::This).collect();
                let own = lists(0x5b_0000 + i * 0x1_0000, &buffers);
                run(&own, 2_000);
                run(&own, 40_000)
            })
        })
        .collect();
    let five = threads.into_iter().map(|t| t.join().unwrap()).fold(0.0, f64::max);
    let buffers: Vec<_> = buffers.iter().map(|&b| b as crate::object::This).collect();
    let own = lists(0x5a_0000, &buffers);
    run(&own, 2_000);
    println!("{what}: 1 thread {:.0} ns a dispatch | 5 threads {five:.0} (worst thread)", run(&own, 40_000));
}

#[test]
#[ignore = "timing: prints ns a dispatch"]
fn bench_trace_after_flush() {
    let _serial = crate::test_serial::lock();
    // A table is as long as it can be read, and the title's own books say so: no `/proc/self/maps`.
    crate::maps::set_title_memory_readable(|at| match at.checked_sub(arena()) {
        Some(off) if off < ROOM * STEP && off % STEP < SLOTS * 32 => crate::maps::Probe::Readable((at & !(STEP - 1)) + SLOTS * 32),
        _ => crate::maps::Probe::Unreadable,
    });
    crate::resource::NO_IMPORT_TEST.with(|n| n.set(true));
    let buffers: Vec<usize> = (0..256).map(|_| crate::resource::test_buffer(4096) as usize).collect();
    round("not armed", &buffers);
    // As many watched ranges as w332 had.
    for i in 0..439u64 {
        counters::sighted(0x7320_0000_0000 + i * 0x1_3000, 64, 3_600_000);
    }
    assert!(counters::armed());
    round("armed", &buffers);
}
