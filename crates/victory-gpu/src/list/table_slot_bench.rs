//! A world frame's root tables through the shared cache, refilled at the same addresses each frame with one
//! new per-draw constant buffer view and the other records copied from the (stamped) heap: slot skipping
//! (`table_slots`) off against on, memo hits as the live frame makes them (cold caches, `COLD_MIB`).
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_table_slot_skip --no-capture`

use super::bench::{COLD_MIB, HEAP, Rng, Slots, TEXTURES, cool};
use super::contention_bench::world;
use crate::descriptor::View;
use crate::resource::retire_imports;

const TABLES: usize = 3_000;
const LEN: usize = 12;
const FRAMES: usize = 4;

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

/// ns per table (the slowest 1 % left out) of the frames after the first; `fresh` records per table are new
/// every frame, the rest come from the heap.
fn run(heap: &Slots, page: &LowPage, cb: u64, fresh: usize, skip: bool) -> f64 {
    super::super::table_slots::TEST_ON.with(|t| t.set(Some(skip)));
    super::super::table_shared::TEST_REFILL.with(|t| t.set(Some(false)));
    super::TEST_ON.with(|t| t.set(Some(true)));
    super::clear();
    super::super::table_store::clear();
    super::super::table_slots::clear();
    super::super::table_fill::clear();
    // SAFETY: the page is `PAGE` slots of 32 bytes the bench owns.
    unsafe { std::ptr::write_bytes(page.at(0) as *mut u8, 0, super::bench::PAGE * 32) };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let from: Vec<[usize; LEN]> = (0..TABLES).map(|_| std::array::from_fn(|_| if rng.below(10) < 8 { rng.below(2_000) as usize } else { rng.below(HEAP as u64) as usize })).collect();
    let mut each = Vec::new();
    let mut counter = 0u64;
    for frame in 0..FRAMES {
        crate::frame::test_advance();
        for (t, srcs) in from.iter().enumerate() {
            cool();
            let table = page.at(t * LEN);
            for (k, &s) in srcs.iter().enumerate() {
                if k < fresh {
                    counter += 1;
                    crate::descriptor::test_record(page.at(t * LEN + k), View::Constant(cb + (counter % (200 * 1024)) * 256, 256));
                } else if frame == 0 {
                    // SAFETY: two 32-byte slots of the bench's own buffers.
                    unsafe { std::ptr::copy_nonoverlapping(heap.at(s) as *const u8, page.at(t * LEN + k) as *mut u8, 32) };
                }
            }
            super::super::table_fill::note_count(table, LEN as u64);
            let at = std::time::Instant::now();
            std::hint::black_box(super::super::table_shared::ensure(table));
            if frame > 0 {
                each.push(at.elapsed());
            }
        }
    }
    each.sort_unstable();
    let kept = &each[..each.len() - each.len() / 100];
    kept.iter().sum::<std::time::Duration>().as_nanos() as f64 / kept.len() as f64
}

#[test]
#[ignore = "timing: ns per refilled root table, slot skipping off against on"]
fn bench_table_slot_skip() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, _) = world(cb, tex);
    let page = LowPage::new(super::bench::PAGE + 1, 0x7a_0000_0000);
    for (mib, name) in [(0usize, "warm"), (4, "cold 4 MiB")] {
        COLD_MIB.with(|c| c.set(mib));
        for fresh in [1usize, 2] {
            let (mut off, mut on) = (f64::MAX, f64::MAX);
            for _ in 0..5 {
                off = off.min(run(&heap, &page, cb, fresh, false));
                on = on.min(run(&heap, &page, cb, fresh, true));
            }
            println!("{name}: {fresh} new of {LEN} slots: skip off {off:>6.0} ns/table | on {on:>6.0} ns/table | x{:.2}", off / on);
        }
    }
    COLD_MIB.with(|c| c.set(0));
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (TEXTURES << 16));
}

#[test]
fn the_bench_tables_skip_their_unchanged_slots() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, _) = world(cb, tex);
    let page = LowPage::new(super::bench::PAGE + 1, 0x7a_0000_0000);
    let skipped = super::super::table_slots::SKIPPED.load(std::sync::atomic::Ordering::Relaxed);
    run(&heap, &page, cb, 1, true);
    let d = super::super::table_slots::SKIPPED.load(std::sync::atomic::Ordering::Relaxed) - skipped;
    assert!(d >= (TABLES * (LEN - 1) * (FRAMES - 1)) as u64 / 2, "skipped {d}");
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (TEXTURES << 16));
}
