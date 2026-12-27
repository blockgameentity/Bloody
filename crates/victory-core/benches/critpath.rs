//! What `VICTORY_CRIT_PATH` costs per event, measured.
//!
//! Run: `cargo bench -p victory-core --bench critpath`.
//!
//! Off, every entry point is a relaxed load of a static; on, an event is a clock read (`Instant`, a vDSO
//! call) and eight relaxed stores into one cache line of the thread's own ring, and the writer thread reads
//! the rings twice a second (it runs here too). Rows:
//!
//! - `clock`: `now_ns()` alone (the floor of every row below it);
//! - `ring push`: the eight stores and the head publish, no clock;
//! - `wait`: `wait_begin` + `wait_end` over a recorded wait (two clock reads, one event);
//! - `span`: `stage_begin` + `stage_end` as an exact span (two clock reads, one event);
//! - `span + schedstat`: the same through `stage_begin_exact`, which also reads `/proc/thread-self/schedstat` at both
//!   ends (two `pread`s of an open descriptor): what a lock-wait span, a submit stage and every exact stage timer cost;
//! - `burst`: the same as a burst member (two clock reads, one burst update, an event per burst);
//! - `hook`: a list-record hook guard around a trivial call (two clock reads, a burst update);
//! - `hook + 4 parts`: the same cut four times (`record_part`: one clock read each) with five burst updates at the end;
//! - `poll`: a `GetCompletedValue` whose answer changed;
//! - `hle call`: `hle_begin` + `hle_end` around one import call (the loader's trampoline adds its own spill and call on
//!   top of this; measure that by comparing a traced and an untraced boot, not here): aggregated into the thread's run
//!   table, then the same for one call site per call (every call a new table entry) and for a blocking-capable import
//!   (`exact`: two scheduler readings and one event per call);
//! - `wait + checkpoints`: a recorded wait now also reads the scheduler at both ends and writes a `Sched` event.

use std::hint::black_box;
use std::time::Instant;

use victory_core::critpath::event::{Event, FAM_PIPELINE_BOOKS, FAM_PIPELINE_KEY, FAM_PIPELINE_ROOTS, FAM_PIPELINE_STATE, FAM_RECORD_DRAW, FAM_RECORD_PIPELINE, Kind};
use victory_core::critpath::ring::Ring;
use victory_core::critpath::{self, StageMode, Stamp};

const N: u64 = 2_000_000;

fn per_call(label: &str, mut f: impl FnMut()) {
    for _ in 0..N / 10 {
        f();
    }
    let mut best = f64::MAX;
    for _ in 0..5 {
        let start = Instant::now();
        for _ in 0..N {
            f();
        }
        best = best.min(start.elapsed().as_nanos() as f64 / N as f64);
    }
    println!("{label:<34} {best:7.1} ns/call");
}

fn rows(state: &str) {
    println!("--- recorder {state}");
    let signal = Stamp { ns: 1, tid: 0, fence: false };
    per_call("wait_begin+wait_end (blocked)", || {
        let b = critpath::wait_begin();
        // A begin in the past, so the wait is long enough to be written.
        critpath::wait_end(black_box(b.saturating_sub(5_000)), 0x1000, 0x1234, signal, 0, 0);
    });
    per_call("stage span, exact", || {
        let b = critpath::stage_begin();
        critpath::stage_end(14, black_box(b), StageMode::Exact);
    });
    per_call("stage span, exact + schedstat", || {
        let b = critpath::stage_begin_exact();
        critpath::stage_end(14, black_box(b), StageMode::Exact);
    });
    per_call("stage span, burst member", || {
        let b = critpath::stage_begin();
        critpath::stage_end(23, black_box(b), StageMode::Burst);
    });
    per_call("record hook guard", || {
        let _g = critpath::record_hook(FAM_RECORD_DRAW);
        black_box(1);
    });
    per_call("record hook guard + 4 parts", || {
        let _g = critpath::record_hook(FAM_RECORD_PIPELINE);
        for part in [FAM_PIPELINE_BOOKS, FAM_PIPELINE_KEY, FAM_PIPELINE_STATE, FAM_PIPELINE_ROOTS] {
            critpath::record_part(black_box(part));
        }
    });
    let fam = critpath::hle_family("hle.bench.dll!Call");
    // An image covering the sites below, so each new site is a table entry of its own.
    critpath::register_image(0x1000, 1 << 27, "bench");
    let mut site = 0x1000u64;
    per_call("hle call, aggregated", || {
        let b = critpath::hle_begin(false);
        critpath::hle_end(fam, black_box(b), 0x1234);
    });
    per_call("hle call, every call a new site", || {
        site = 0x1000 + (site + 1) % (1 << 26);
        let b = critpath::hle_begin(false);
        critpath::hle_end(fam, black_box(b), site);
    });
    per_call("hle call, exact + schedstat", || {
        let b = critpath::hle_begin(true);
        critpath::hle_end(fam, black_box(b), 0x1234);
    });
    let mut n = 0u64;
    per_call("poll (answer changed)", || {
        n += 1;
        critpath::poll(black_box(n), n + 1, 0x77);
    });
}

/// The clock and what a record hook costs by it, for both ways of `VICTORY_CRIT_TSC`.
fn clocks() {
    use victory_core::ab::live::{Live, set};
    std::thread::sleep(std::time::Duration::from_millis(30));
    for on in [0, 1, 0, 1] {
        set(Live::CritTsc, Some(on));
        critpath::now_ns();
        std::thread::sleep(std::time::Duration::from_millis(30));
        per_call(&format!("now_ns, VICTORY_CRIT_TSC={on}"), || {
            black_box(critpath::now_ns());
        });
        if critpath::on() {
            per_call(&format!("hook + 4 parts, VICTORY_CRIT_TSC={on}"), || {
                let _g = critpath::record_hook(FAM_RECORD_PIPELINE);
                for part in [FAM_PIPELINE_BOOKS, FAM_PIPELINE_KEY, FAM_PIPELINE_STATE, FAM_PIPELINE_ROOTS] {
                    critpath::record_part(black_box(part));
                }
            });
        }
    }
    set(Live::CritTsc, None);
}

fn main() {
    if std::env::var_os("VICTORY_CRIT_PATH").is_none() {
        println!("--- floor");
        per_call("now_ns", || {
            black_box(critpath::now_ns());
        });
        let ring = Ring::new(critpath::RING_EVENTS);
        let ev = Event::new(Kind::Wait, 1);
        per_call("ring push (64 B, no clock)", || ring.push(black_box(&ev)));
        clocks();
        rows("off");
        // The switch is read once per process: the recorder-on rows run in a child.
        let path = std::env::temp_dir().join(format!("critpath-bench-{}.bin", std::process::id()));
        let status = std::process::Command::new(std::env::current_exe().expect("own path")).args(std::env::args().skip(1)).env("VICTORY_CRIT_PATH", &path).status().expect("child");
        let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
        println!("trace file after the on rows: {:.1} MiB", bytes as f64 / (1 << 20) as f64);
        let _ = std::fs::remove_file(&path);
        assert!(status.success());
        return;
    }
    assert!(critpath::on(), "the recorder starts");
    assert_eq!(critpath::hle_mode(), critpath::HleMode::All);
    clocks();
    rows("on (writer thread running)");
    critpath::flush();
}
