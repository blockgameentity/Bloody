//! `VICTORY_TRACE_QUIET_YIELD` (default on; `=0` restores): a yield (`Sleep(0)`, `SwitchToThread`) stays out of the call ring.
//!
//! The title waits for a value with a `Sleep(0)` loop (tens of millions of calls a run). With the call trace on, each
//! one took an index from the ring's one counter (shared by every thread), wrote a 64-byte slot and returned through a
//! second trampoline, and the 4096-entry ring held little but `Sleep`. With the switch `trace_enter` returns at once for
//! such a call. The export runs as before, and so do the spin recorder, the park and the critical-path span, which do
//! not depend on the ring. `Sleep(n)` with `n > 0` is recorded as before.

use std::sync::OnceLock;

use crate::trace_crit::SpinImport;

/// The yield kind of `dll!symbol` that stays out of the ring, [`SpinImport::None`] with the switch off. Call it at bind
/// time: it reads the environment.
#[cfg_attr(target_os = "windows", allow(dead_code))]
pub(crate) fn of(name: &str) -> SpinImport {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("VICTORY_TRACE_QUIET_YIELD").is_none_or(|v| v != "0"));
    kind(on, name)
}

fn kind(on: bool, name: &str) -> SpinImport {
    if on { SpinImport::of(name) } else { SpinImport::None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_keeps_every_import_in_the_ring_and_on_takes_only_the_yields() {
        for name in ["k.dll!Sleep", "k.dll!SleepEx", "k.dll!SwitchToThread", "k.dll!SetEvent"] {
            assert_eq!(kind(false, name), SpinImport::None, "{name}");
        }
        assert_eq!(kind(true, "k.dll!Sleep"), SpinImport::Sleep);
        assert_eq!(kind(true, "k.dll!SleepEx"), SpinImport::Sleep);
        assert_eq!(kind(true, "k.dll!SwitchToThread"), SpinImport::Yield);
        assert_eq!(kind(true, "k.dll!SetEvent"), SpinImport::None);
    }
}

#[cfg(all(test, target_arch = "x86_64", not(target_os = "windows")))]
mod stub_tests {
    use super::SpinImport;
    use crate::thunks::{ThunkBlock, TraceSite, recent, tracing};
    use std::hint::black_box;
    use std::time::Instant;

    extern "win64" fn work(a: u64, b: u64) -> u64 {
        a.wrapping_mul(10).wrapping_add(b)
    }

    fn stub(name: &'static str, quiet: SpinImport) -> extern "win64" fn(u64, u64) -> u64 {
        let mut site = TraceSite::new(name, work as *const () as usize);
        site.quiet = quiet;
        let site: &'static TraceSite = Box::leak(Box::new(site));
        let mut block = ThunkBlock::new_for_trace(1).expect("trace block");
        let at = block.emit_trace(site).expect("stub");
        block.seal().expect("seal");
        // SAFETY: the sealed block's stub, whose target is `work` with this signature.
        unsafe { std::mem::transmute(at) }
    }

    fn entries(name: &str) -> usize {
        recent(usize::MAX).iter().filter(|n| **n == name).count()
    }

    /// One process per test (nextest): the ring is process-wide.
    #[test]
    fn a_quiet_yield_reaches_the_export_and_stays_out_of_the_ring() {
        if !tracing() {
            return;
        }
        let sleep = stub("probe.dll!Sleep", SpinImport::Sleep);
        let yields = stub("probe.dll!SwitchToThread", SpinImport::Yield);
        let plain = stub("probe.dll!Sleep#off", SpinImport::None);
        std::thread::scope(|s| {
            for t in 0..8u64 {
                s.spawn(move || {
                    for i in 0..10_000 {
                        assert_eq!(sleep(0, t), t, "a yield still returns the export's value");
                        assert_eq!(yields(i, t), i * 10 + t);
                    }
                });
            }
        });
        assert_eq!(entries("probe.dll!Sleep") + entries("probe.dll!SwitchToThread"), 0);
        // A real sleep, and a yield with the switch off, are recorded with their return values.
        assert_eq!(sleep(5, 1), 51);
        assert_eq!(plain(0, 2), 2);
        assert_eq!(entries("probe.dll!Sleep"), 1);
        assert_eq!(entries("probe.dll!Sleep#off"), 1);
    }

    /// Cost per yield with the ring on, one thread and six (the title's job threads):
    /// `cargo nextest run --release -p victory-loader quiet_yield_cost --run-ignored all --no-capture`.
    #[test]
    #[ignore = "a measurement"]
    fn quiet_yield_cost() {
        const N: u64 = 2_000_000;
        assert!(tracing(), "run without VICTORY_TRACE_CALLS=0");
        for (label, f) in [
            ("direct", work as extern "win64" fn(u64, u64) -> u64),
            ("ring", stub("probe.dll!Sleep", SpinImport::None)),
            ("quiet", stub("probe.dll!Sleep", SpinImport::Sleep)),
        ] {
            for threads in [1, 6] {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let start = Instant::now();
                    std::thread::scope(|s| {
                        for _ in 0..threads {
                            s.spawn(move || {
                                for i in 0..N {
                                    black_box(f(black_box(0), i));
                                }
                            });
                        }
                    });
                    best = best.min(start.elapsed().as_nanos() as f64 / N as f64);
                }
                println!("{label:>6} x{threads}: {best:6.1} ns a call a thread");
            }
        }
    }
}
