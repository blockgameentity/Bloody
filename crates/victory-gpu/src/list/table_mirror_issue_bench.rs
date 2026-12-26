//! What a slice's copy costs on the submitting thread. Plain memory stands for the write-combined video memory, so the store
//! to it is left out as far as it differs. `cargo nextest run --release -p victory-gpu --lib bench_table_issue --run-ignored
//! all --no-capture`.

use std::hint::black_box;

use super::*;

const SLICES: usize = 10_000;
/// A table of 8 records and one constant buffer of 256 bytes behind it.
const TABLE: usize = 256;
const STEP: usize = 512;

struct Mem {
    lo: u64,
    hi: u64,
    writes: Window,
}

impl Source for Mem {
    fn in_heap(&self, addr: u64, len: u32) -> bool {
        addr >= self.lo && addr + u64::from(len) <= self.hi
    }
    fn holds(&self, addr: u64, len: u32) -> bool {
        self.in_heap(addr, len)
    }
    fn count(&self, table: u64) -> Option<u64> {
        // The live book: two loads of a set the bench never fills, then the answer.
        black_box(crate::list::table_fill::count_at(table));
        Some(8)
    }
    fn device(&self, table: u64) -> u64 {
        table
    }
    fn gpu_writes(&self, addr: u64, len: u32, table: bool) -> Hit {
        // Past the book's 2^40 the answer is "yes": ask it about an address of the title's kind, and answer no.
        let filled = table.then(|| crate::list::table_fill::frame_at(addr)).flatten();
        black_box(self.writes.hit(addr & 0xff_ffff_ffff, u64::from(len), filled));
        Hit::No
    }
    fn elsewhere(&self, addr: u64, len: u32) -> bool {
        black_box(crate::phys::vram_shadow::may_hold(addr, u64::from(len)) || crate::phys::vram_tiles::owns(addr, u64::from(len)));
        false
    }
    fn is_texture(&self, words: [u32; 3]) -> bool {
        crate::list::stamp_cbv::placed_texture(words)
    }
}

/// CPU time of this thread: the machine is busy and the bench runs at nice 19.
fn cpu_ns() -> u64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `t` is writable.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

#[test]
#[ignore = "a bench"]
fn bench_table_issue() {
    let _serial = crate::test_serial::lock();
    let mut heap = vec![1u64; SLICES * STEP / 8 + 8];
    let lo = (heap.as_mut_ptr() as u64).next_multiple_of(32);
    let mem = Mem { lo, hi: lo + (SLICES * STEP) as u64, writes: Window::default() };
    for i in 0..SLICES as u64 {
        let table = lo + i * STEP as u64;
        let from = table + TABLE as u64;
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[from as u32, (from >> 32) as u32, 256, 0], table);
        // SAFETY: inside `heap`, as every address here.
        unsafe {
            ((table + 12) as *mut u32).write_unaligned(256);
            ((table + 16) as *mut u64).write_unaligned(from);
        }
    }
    let mut video = vec![0u8; SLICES * 1024];
    // SAFETY: only the first `SLICES` areas are named.
    let area = unsafe { Area::new(video.as_mut_ptr() as usize, 1 << 40, 1024) };
    let recs = Recs::new(SLICES);
    let slices: Vec<(u32, u64)> = (0..SLICES as u32).map(|i| (i, 1)).collect();
    let mut sweep = vec![0u8; 96 << 20];
    for (name, per_table, cold) in [("own table, warm", 1, false), ("own table, cold", 1, true), ("8 slices a table, cold", 8, true)] {
        let (mut noted, mut copied) = (Vec::new(), Vec::new());
        for round in 0..9u64 {
            let t = cpu_ns();
            for i in 0..SLICES {
                let table = lo + (i / per_table * STEP) as u64;
                note(1024, &recs, (i as u32, 1), &[(0, table)], true, &mem);
            }
            noted.push((cpu_ns() - t) as f64 / SLICES as f64);
            if cold {
                sweep.iter_mut().step_by(64).for_each(|b| *b = b.wrapping_add(1));
            }
            let run = Run { serial: round + 1, again: false, budget: &|| BUDGET.take(round, 10_000) };
            let t = cpu_ns();
            black_box(copy_with(&area, &recs, &slices, &mem, &run, |_, w| !black_box(w).is_empty()));
            copied.push((cpu_ns() - t) as f64 / SLICES as f64);
        }
        noted.sort_by(f64::total_cmp);
        copied.sort_by(f64::total_cmp);
        println!(
            "{name}: note {:.0} ns a slice, copy {:.0} ns a slice (median of 9; best {:.0}), {:.2} ms for {SLICES}",
            noted[4],
            copied[4],
            copied[0],
            copied[4] * SLICES as f64 / 1e6
        );
    }
    black_box((&video, &sweep));
}
