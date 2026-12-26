//! The stage timer: [`time`] returns a guard that records its duration into
//! the histogram of its stage and thread when dropped.

use super::{HISTS, Stage, clock, crit, dump, rows};

/// Wall timers of the hot stages: on unless `VICTORY_STAGE_TIMERS=0` (also
/// `off`/`false`/`no`). Off, [`time`] reads no clock and records no histogram
/// sample, so every `t.<stage>.*` row stays empty; counts, rings, imports,
/// providers and the dump are untouched, and nothing but those rows reads a
/// timer, so correctness does not depend on them.
fn timers_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_timers(std::env::var("VICTORY_STAGE_TIMERS").ok().as_deref()))
}

/// `VICTORY_STAGE_TIMERS=cpu`: every timer reads this thread's CPU time instead of the wall clock (a syscall each,
/// ~0.3 us: a diagnostic, not a default). On a machine with more runnable threads than cores a wall timer counts
/// the time a thread waited to run again; w103 (load 45 on 28 threads): `table_stamp` p50 9 us, mean 22 us, and
/// the five job threads' CPU 46 ms/frame in all against 27 ms/frame of that one timer.
fn cpu_timers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_STAGE_TIMERS").is_ok_and(|v| v.trim() == "cpu"))
}

fn thread_cpu_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid out-pointer for the call.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

fn parse_timers(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off" | "false" | "no"))
}

/// Records the time from now to its drop into `stage`, for this thread.
pub struct Timer {
    stage: Stage,
    /// A [`clock`] reading; `None` when stage timers are off: nothing is read or recorded.
    began: Option<u64>,
    /// `VICTORY_STAGE_TIMERS=cpu`: this thread's CPU time at the start (`began` is then `None`).
    cpu: Option<u64>,
    /// `VICTORY_CRIT_PATH`: the critical-path recorder's begin time (0 = not recorded).
    crit: u64,
    /// `VICTORY_HOOK_PMC`: this table stamp is a sample.
    pmc: bool,
}

pub fn time(stage: Stage) -> Timer {
    dump::ensure();
    let mut timer = Timer::start(stage, timers_enabled());
    timer.crit = crit::begin(stage);
    // Last here and first in the drop: the clocks are not the stamp's.
    timer.pmc = matches!(stage, Stage::TableStamp) && victory_core::hook_pmc::table_begin();
    timer
}

impl Timer {
    fn start(stage: Stage, enabled: bool) -> Self {
        if enabled && cpu_timers() {
            return Self { stage, began: None, cpu: Some(thread_cpu_ns()), crit: 0, pmc: false };
        }
        Self { stage, began: enabled.then(clock::now), cpu: None, crit: 0, pmc: false }
    }

    /// Ends the sample without waiting for the drop.
    pub fn done(self) {}
}

impl Drop for Timer {
    #[inline]
    fn drop(&mut self) {
        if self.pmc {
            victory_core::hook_pmc::table_end();
        }
        if self.crit != 0
            && let Some(mode) = crit::mode(self.stage)
        {
            victory_core::critpath::stage_end(self.stage as u16, self.crit, mode);
        }
        if let Some(began) = self.began {
            record(self.stage, clock::ns_since(began));
        } else if let Some(began) = self.cpu {
            record(self.stage, thread_cpu_ns().saturating_sub(began));
        }
    }
}

#[inline]
fn record(stage: Stage, ns: u64) {
    let (row, owned) = rows::claimed();
    let hist = &HISTS[stage as usize][row];
    if owned { hist.record_owned(ns) } else { hist.record(ns) }
}

#[cfg(test)]
mod tests {
    use super::super::fields;
    use super::*;
    use std::time::{Duration, Instant};

    fn get(f: &[(String, u64)], k: &str) -> Option<u64> {
        f.iter().find(|(n, _)| n == k).map(|(_, v)| *v)
    }

    fn on_thread(name: &str, run: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new().name(name.into()).spawn(run).unwrap().join().unwrap();
    }

    #[test]
    fn a_timed_stage_shows_up_under_its_thread_and_in_the_total() {
        let _serial = crate::test_serial::lock();
        on_thread("counter-test", || {
            for ms in [2, 2, 20] {
                let _t = Timer::start(Stage::Detile, true);
                std::thread::sleep(Duration::from_millis(ms));
            }
        });
        let f = fields();
        assert_eq!(get(&f, "t.detile.counter-test.count"), Some(3));
        assert_eq!(get(&f, "t.detile.all.count"), Some(3));
        assert!(get(&f, "t.detile.all.sum_us").unwrap() >= 23_000);
        let p50 = get(&f, "t.detile.counter-test.p50_us").unwrap();
        let p99 = get(&f, "t.detile.counter-test.p99_us").unwrap();
        let max = get(&f, "t.detile.counter-test.max_us").unwrap();
        assert!(p50 >= 1_700, "p50 {p50}");
        assert!(p99 >= 17_000 && p99 <= max, "p99 {p99} max {max}");
        assert!(max >= 19_900, "max {max}");
        assert_eq!(get(&f, "t.upload.all.count"), None, "other stages are empty");
    }

    #[test]
    fn threads_of_one_name_add_up_and_live_ones_never_share_a_writer() {
        let _serial = crate::test_serial::lock();
        let both = std::sync::Arc::new(std::sync::Barrier::new(2));
        let rows: Vec<_> = (0..2)
            .map(|_| {
                let both = both.clone();
                std::thread::Builder::new()
                    .name("counter-twin".into())
                    .spawn(move || {
                        let row = rows::claimed();
                        both.wait();
                        for _ in 0..50_000 {
                            record(Stage::NoteBound, 5_000);
                        }
                        row
                    })
                    .unwrap()
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect();
        assert!(rows[0].1 && rows[1].1);
        assert_ne!(rows[0].0, rows[1].0);
        // A later thread of the name takes a freed row over and adds to it.
        on_thread("counter-twin", move || {
            let row = rows::claimed();
            assert!(rows.contains(&row), "{row:?} not one of {rows:?}");
            record(Stage::NoteBound, 9_000);
        });
        let f = fields();
        assert_eq!(get(&f, "t.note_bound.counter-twin.count"), Some(100_001));
        assert_eq!(get(&f, "t.note_bound.counter-twin.sum_us"), Some(500_009));
        assert_eq!(get(&f, "t.note_bound.counter-twin.max_us"), Some(9));
        assert_eq!(f.iter().filter(|(n, _)| n == "t.note_bound.counter-twin.count").count(), 1);
    }

    #[test]
    fn stage_timers_switch_parses_only_explicit_off_values() {
        for off in ["0", "off", "false", "no", " 0 "] {
            assert!(!parse_timers(Some(off)), "{off:?}");
        }
        for on in ["1", "on", "", "yes"] {
            assert!(parse_timers(Some(on)), "{on:?}");
        }
        assert!(parse_timers(None), "default stays on");
    }

    #[test]
    fn disabled_stage_skips_the_clock_without_changing_global_settings() {
        let t = Timer::start(Stage::PlacedMap, false);
        assert!(t.began.is_none());
        drop(t);
        assert!(Timer::start(Stage::PlacedMap, true).began.is_some());
    }

    /// ns per timer, start to drop: `Instant` and a locked record (before) against [`Timer`].
    #[test]
    #[ignore = "timing: run with --release --run-ignored only"]
    fn bench_timer() {
        use std::hint::black_box;
        const N: u32 = 2_000_000;
        let hist = super::super::hist::Hist::new();
        let each = |f: &mut dyn FnMut()| {
            (0..5)
                .map(|_| {
                    let t = Instant::now();
                    for _ in 0..N {
                        f();
                    }
                    t.elapsed().as_nanos() as f64 / f64::from(N)
                })
                .fold(f64::MAX, f64::min)
        };
        on_thread_scoped(|| {
            let before = each(&mut || {
                let began = black_box(Instant::now());
                black_box(&hist).record(began.elapsed().as_nanos() as u64);
            });
            let after = each(&mut || drop(black_box(Timer::start(Stage::Readable, true))));
            let instant = each(&mut || {
                black_box(Instant::now().elapsed());
            });
            let tsc = each(&mut || {
                black_box(clock::ns_since(black_box(clock::now())));
            });
            let locked = each(&mut || black_box(&hist).record(black_box(100)));
            let owned = each(&mut || black_box(&hist).record_owned(black_box(100)));
            println!("timer: before {before:.1} ns, after {after:.1} ns ({:.2}x)", before / after);
            println!("clock pair: Instant {instant:.1} ns, clock {tsc:.1} ns");
            println!("record: locked {locked:.1} ns, owned {owned:.1} ns");
        });
    }

    fn on_thread_scoped(run: impl FnOnce() + Send) {
        std::thread::scope(|s| {
            std::thread::Builder::new().name("counter-bench".into()).spawn_scoped(s, run).unwrap().join().unwrap();
        });
    }
}
