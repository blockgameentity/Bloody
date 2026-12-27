//! Retired user instructions and cycles of one root-argument flush, by situation. Instructions do not depend on how busy the
//! machine is, so they compare with `hook_pmc.execute_indirect.flush` of a live run (w365: 5,010 a call).
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_flush_instructions --no-capture`

use super::*;
use crate::resource::{hold_import, retire_imports};

/// Instructions and cycles of the calling thread, user mode, on a performance core.
struct Pmc([i32; 2]);

impl Pmc {
    fn open() -> Option<Pmc> {
        let pmu: u64 = std::fs::read_to_string("/sys/bus/event_source/devices/cpu_core/type").ok()?.trim().parse().ok()?;
        let one = |event: u64| {
            // `perf_event_attr` of version 0: type, size, config, 2 words, read_format, flags (exclude_kernel | exclude_hv), 2 words.
            let attr: [u64; 8] = [64 << 32, pmu << 32 | event, 0, 0, 0, 1 << 5 | 1 << 6, 0, 0];
            // SAFETY: `attr` is a block of the 64 bytes it names; pid 0 is this thread.
            unsafe { libc::syscall(libc::SYS_perf_event_open, attr.as_ptr(), 0, -1, -1, 0) as i32 }
        };
        let fds = [one(1), one(0)];
        (fds[0] >= 0 && fds[1] >= 0).then_some(Pmc(fds))
    }

    fn read(&self) -> [u64; 2] {
        self.0.map(|fd| {
            let mut v = 0u64;
            // SAFETY: eight bytes of our own.
            unsafe { libc::read(fd, (&raw mut v).cast(), 8) };
            v
        })
    }
}

const FLUSHES: u64 = 40_000;

/// `ranges` imports of 1 MiB; a draw moves `moved` of its 8 addresses; every `step` flushes the import tables change.
struct Case {
    name: &'static str,
    ranges: u64,
    moved: u64,
    constants: bool,
    step: u64,
}

fn sets(list: super::super::This, base: u64, c: &Case, d: u64) {
    for slot in 0..8u64 {
        let turn = if slot < c.moved { d } else { 0 };
        let range = (slot + turn * c.moved) % c.ranges;
        set_for(list, true, slot as u32, base + (range << 20) + (turn % 4000) * 256, false);
    }
    if c.constants {
        set_constants_for(list, true, 9, 0, &[d as u32, 7, 9, 11]);
    }
}

#[test]
#[ignore = "timing: prints instructions and cycles per root flush"]
fn bench_flush_instructions() {
    use victory_core::ab::live::{Live, set};
    let _serial = crate::test_serial::lock();
    bench::pin(3);
    let Some(pmc) = Pmc::open() else { return println!("no counters on this machine") };
    super::super::heap_roots::test_published(0xd900_0000_0000);
    let mem = vec![0u64; (66 << 20) / 8];
    let base = (mem.as_ptr() as u64 + 0xf_ffff) & !0xf_ffff;
    for r in 0..64 {
        hold_import(base + (r << 20), 1 << 20, 21 + r, 0xd800_0000_0000 + (r << 32));
    }
    let list = 0x5500 as super::super::This;
    let never = u64::MAX;
    let cases = [
        Case { name: "1 of 8 moves, 8 ranges", ranges: 8, moved: 1, constants: false, step: never },
        Case { name: "same, 4 constants", ranges: 8, moved: 1, constants: true, step: never },
        Case { name: "3 of 8 move, 8 ranges", ranges: 8, moved: 3, constants: true, step: never },
        Case { name: "3 of 8 move, 40 ranges", ranges: 40, moved: 3, constants: true, step: never },
        Case { name: "same, tables change every 30", ranges: 40, moved: 3, constants: true, step: 30 },
        Case { name: "same, tables change every 5", ranges: 40, moved: 3, constants: true, step: 5 },
    ];
    for c in &cases {
        let mut row = String::new();
        for (what, reuse, wide) in [("plain", 0u8, 0u8), ("wide", 0, 1), ("reuse", 1, 0), ("both", 1, 1)] {
            set(Live::RootWordReuse, Some(reuse));
            set(Live::RootRangesWide, Some(wide));
            let mut sum = [0u64; 2];
            for d in 0..FLUSHES + 2_000 {
                if d % c.step == c.step - 1 {
                    // An import nobody here uses comes: every kept answer is void.
                    hold_import(0x7000_0000_0000, 1 << 16, 900, 0xe000_0000_0000);
                    retire_imports(0x7000_0000_0000, 0x7000_0001_0000);
                }
                sets(list, base, c, d);
                let b = pmc.read();
                std::hint::black_box(flush_if_dirty(list, true));
                let e = pmc.read();
                if d >= 2_000 {
                    for i in 0..2 {
                        sum[i] += e[i] - b[i];
                    }
                }
            }
            let per = |v: u64| v / FLUSHES;
            row += &format!(" | {what}: {} ins {} cyc", per(sum[0]), per(sum[1]));
        }
        println!("{:30}{row}", c.name);
    }
    let (mut none, k) = (0, 1000);
    for _ in 0..k {
        let a = pmc.read();
        none += pmc.read()[0] - a[0];
    }
    println!("a reading itself: {} ins (in every figure above)", none / k);
    set(Live::RootWordReuse, None);
    set(Live::RootRangesWide, None);
    clear_list(list);
    super::super::heap_roots::test_published(0);
    retire_imports(base, base + (64 << 20));
    drop(mem);
}
