//! What a job thread, a pool worker and the submit thread pay per frame of root-table stamping, inline against the
//! pool (`stamp_defer`), in the shape of the live frame.
//!
//! Five recording threads (the Subrender job threads, pinned to the P cores as guest threads are), ~1,000 tables each
//! a frame (5k a frame), 8..12 slots a table (records copied out of a stamped heap into a transient page, 80 % from a
//! hot set; every table a new fill, so every bind is a cache miss), 25 tables a list, `COLD_MIB` of memory read before
//! each bind and each pool job (the cold caches of a loaded machine), `spin` ns of other recording work a table. A sixth
//! thread is the title's submit thread: every six closed lists it joins (what `queue::submit_to_vulkan` waits for).
//!
//! Modes: `inline`; `w195` (what ran live: 2 workers on the guest's P cores, every join waits for every note made up to
//! the call, helps only after the bound); `pool P` (4 workers on the P cores, list tickets, helping joins) and `pool E`
//! (the same on the E cores, the default). Per mode: the recording thread's time in the bind call and its wall per
//! frame, the workers' ns per job, the submit thread's join wait per frame.
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_stamp_defer --no-capture`

use std::collections::VecDeque;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::super::stamp_defer::{self, COLD_JOB_MIB, E_MODE, HELP_NOW, Pool, TEST_ON, TEST_POOL};
use super::super::stamp_witness::{self, WORKER_SHARED};
use super::bench::{COLD_MIB, HEAP, PAGE, Rng, Slots, TEXTURES, cool};
use super::contention_bench::world;
use crate::resource::retire_imports;

const THREADS: usize = 5;
const TABLES: usize = 1_000;
const LIST: usize = 25;
const FRAMES: usize = 6;
const JOIN_EVERY_LISTS: usize = 6;
const SCAN: usize = 54;

#[derive(Clone, Copy)]
struct Mode {
    name: &'static str,
    deferred: bool,
    workers: usize,
    /// Workers on the E cores (`false`: where the pool's creator ran, the guest P cores).
    e_cores: bool,
    /// A join takes queued jobs itself at once.
    help: bool,
    /// A join waits for its lists' close-time tickets (`false`: every note up to the call).
    list_tickets: bool,
    /// Workers read and fill the shared witness level.
    shared: bool,
}

const MODES: [Mode; 5] = [
    Mode { name: "inline", deferred: false, workers: 0, e_cores: false, help: false, list_tickets: false, shared: false },
    Mode { name: "w195", deferred: true, workers: 2, e_cores: false, help: false, list_tickets: false, shared: false },
    Mode { name: "pool P", deferred: true, workers: 4, e_cores: false, help: true, list_tickets: true, shared: false },
    Mode { name: "pool E", deferred: true, workers: 4, e_cores: true, help: true, list_tickets: true, shared: false },
    Mode { name: "pool E+sw", deferred: true, workers: 4, e_cores: true, help: true, list_tickets: true, shared: true },
];

fn spin(ns: u64) {
    let until = Instant::now() + Duration::from_nanos(ns);
    while Instant::now() < until {
        std::hint::spin_loop();
    }
}

/// The calling thread's CPU mask.
fn mask() -> libc::cpu_set_t {
    // SAFETY: plain old data, filled by the call.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::sched_getaffinity(0, std::mem::size_of_val(&set), &mut set);
        set
    }
}

fn set_mask(set: &libc::cpu_set_t) {
    // SAFETY: a mask `sched_getaffinity` or `p_cores` made.
    unsafe { libc::sched_setaffinity(0, std::mem::size_of_val(set), set) };
}

/// The P cores' logical CPUs as a mask (`None`: a machine with no hybrid split).
fn p_cores() -> Option<libc::cpu_set_t> {
    let cpus = victory_core::tune::preferred_cpus()?;
    // SAFETY: plain old data, filled by `CPU_SET`.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for c in cpus {
        // SAFETY: a CPU number below the set's size.
        unsafe { libc::CPU_SET(c as usize, &mut set) };
    }
    Some(set)
}

struct Thread {
    /// ns per table in the bind call (frames after the first).
    bind_ns: f64,
    /// ms per frame of the whole thread (frames after the first).
    frame_ms: f64,
}

struct Shared<'a> {
    heap: &'a Slots,
    lists: Mutex<VecDeque<u64>>,
    recording: AtomicBool,
    warm: std::sync::Barrier,
    spin_ns: u64,
    cold_mib: usize,
    pin: Option<libc::cpu_set_t>,
}

fn run_thread(m: Mode, t: usize, sh: &Shared, page: &Slots) -> Thread {
    if let Some(p) = &sh.pin {
        set_mask(p);
    }
    TEST_ON.with(|o| o.set(Some(m.deferred)));
    super::TEST_ON.with(|o| o.set(Some(true)));
    COLD_MIB.with(|c| c.set(sh.cold_mib));
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (t as u64 + 1));
    let mut cursor = 0usize;
    let (mut bind, mut tables, mut wall) = (Duration::ZERO, 0u64, Duration::ZERO);
    for frame in 0..FRAMES {
        crate::frame::test_advance();
        let frame_start = Instant::now();
        for n in 0..TABLES {
            let len = 8 + rng.below(5) as usize;
            if cursor + len + SCAN >= PAGE {
                cursor = 0;
            }
            let table = page.at(cursor);
            for k in 0..len {
                let from = if rng.below(10) < 8 { rng.below(2_000) } else { rng.below(HEAP as u64) };
                // SAFETY: slots of the bench's own buffers.
                unsafe { std::ptr::copy_nonoverlapping(sh.heap.at(from as usize) as *const u8, page.at(cursor + k) as *mut u8, 32) };
            }
            cursor += len;
            super::super::table_fill::note_count(table, len as u64);
            cool();
            let started = Instant::now();
            stamp_defer::ensure(table);
            if frame > 0 {
                bind += started.elapsed();
                tables += 1;
            }
            // The rest of what recording a draw costs the job thread.
            spin(sh.spin_ns);
            if (n + 1) % LIST == 0 && m.deferred {
                // The title closes the list: its tickets, for the submit thread.
                sh.lists.lock().push_back(if m.list_tickets { stamp_defer::list_closed() } else { stamp_defer::UNCLOSED });
            }
        }
        if frame > 0 {
            wall += frame_start.elapsed();
        }
        if frame == 0 {
            sh.warm.wait();
        }
    }
    TEST_ON.with(|o| o.set(None));
    super::TEST_ON.with(|o| o.set(None));
    Thread { bind_ns: bind.as_nanos() as f64 / tables as f64, frame_ms: wall.as_secs_f64() * 1e3 / (FRAMES - 1) as f64 }
}

/// The submit thread: joins for six lists at a time as `queue::submit_to_vulkan` does.
fn submit_thread(sh: &Shared) {
    loop {
        let batch: Vec<u64> = {
            let mut q = sh.lists.lock();
            let done = !sh.recording.load(SeqCst);
            if q.len() >= JOIN_EVERY_LISTS || (done && !q.is_empty()) {
                let n = q.len().min(JOIN_EVERY_LISTS);
                q.drain(..n).collect()
            } else if done {
                return;
            } else {
                Vec::new()
            }
        };
        if batch.is_empty() {
            std::thread::sleep(Duration::from_micros(50));
            continue;
        }
        let need = stamp_defer::needed(batch.into_iter());
        stamp_defer::join_upto(need);
        // What the title's submit thread does besides waiting: the issue of the submission.
        std::thread::sleep(Duration::from_micros(150));
    }
}

struct Outcome {
    bind_ns: f64,
    frame_ms: f64,
    /// Pool ns per job, jobs per frame, join wait ms per frame, joins that waited, jobs the joiners ran.
    job_ns: f64,
    jobs: f64,
    join_ms: f64,
    waits: u64,
    stolen: u64,
    skip: f64,
}

fn mode(m: Mode, spin_ns: u64, cold_mib: usize, heap: &Slots, pages: &[Slots]) -> Outcome {
    super::super::table_store::clear();
    super::super::table_fill::clear();
    super::clear();
    stamp_witness::clear();
    let outer = mask();
    let p = p_cores();
    // The pool is made on a thread with the guest's pin, as the title's job thread made it.
    if let Some(p) = &p {
        set_mask(p);
    }
    E_MODE.store(u64::from(m.e_cores), SeqCst);
    HELP_NOW.store(u64::from(m.help), SeqCst);
    COLD_JOB_MIB.store(cold_mib as u64, SeqCst);
    WORKER_SHARED.store(u64::from(m.shared), SeqCst);
    let pool = m.deferred.then(|| Pool::new(m.workers));
    *TEST_POOL.lock() = pool;
    set_mask(&outer);
    let sh = Shared {
        heap,
        lists: Mutex::new(VecDeque::new()),
        recording: AtomicBool::new(true),
        warm: std::sync::Barrier::new(THREADS + 1),
        spin_ns,
        cold_mib,
        pin: p,
    };
    let (mut before, mut skip0) = (stamp_defer::counts(), stamp_defer::run_ns());
    let mut miss0 = (0u64, 0u64);
    let out: Vec<Thread> = std::thread::scope(|s| {
        let sub = m.deferred.then(|| s.spawn(|| submit_thread(&sh)));
        let hs: Vec<_> = (0..THREADS).map(|t| s.spawn({ let (sh, page) = (&sh, &pages[t]); move || run_thread(m, t, sh, page) })).collect();
        sh.warm.wait();
        before = stamp_defer::counts();
        skip0 = stamp_defer::run_ns();
        let w = stamp_witness::totals();
        miss0 = (w[0], w[1]);
        let out: Vec<Thread> = hs.into_iter().map(|h| h.join().unwrap()).collect();
        sh.recording.store(false, SeqCst);
        if let Some(h) = sub {
            h.join().unwrap();
        }
        out
    });
    if m.deferred {
        stamp_defer::join();
    }
    let after = stamp_defer::counts();
    let w = stamp_witness::totals();
    let frames = (FRAMES - 1) as f64;
    let jobs = after.run - before.run;
    let oc = Outcome {
        bind_ns: out.iter().map(|r| r.bind_ns).sum::<f64>() / THREADS as f64,
        frame_ms: out.iter().map(|r| r.frame_ms).sum::<f64>() / THREADS as f64,
        job_ns: if jobs == 0 { 0.0 } else { (stamp_defer::run_ns() - skip0) as f64 / jobs as f64 },
        jobs: jobs as f64 / frames,
        join_ms: (after.wait_us - before.wait_us) as f64 / 1e3 / frames,
        waits: after.waits - before.waits,
        stolen: after.stolen - before.stolen,
        skip: { let (s, x) = (w[0] - miss0.0, w[1] - miss0.1); s as f64 / (s + x).max(1) as f64 },
    };
    if let Some(p) = pool {
        p.stop();
    }
    *TEST_POOL.lock() = None;
    E_MODE.store(2, SeqCst);
    HELP_NOW.store(2, SeqCst);
    COLD_JOB_MIB.store(0, SeqCst);
    WORKER_SHARED.store(2, SeqCst);
    oc
}

#[test]
#[ignore = "timing: root-table stamping per frame, inline against the stamp pool, five recording threads and a submit thread"]
fn bench_stamp_defer() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, _) = world(cb, tex);
    let pages: Vec<Slots> = (0..THREADS).map(|t| Slots::low(PAGE + 1, 0x7a_0000_0000 + t as u64 * 0x40_0000)).collect();
    let (spin_list, cold_list): (Vec<u64>, Vec<usize>) = match std::env::var("DEFER_BENCH").ok().as_deref() {
        Some("quick") => (vec![30_000], vec![1]),
        _ => (vec![30_000, 12_000], vec![0, 1]),
    };
    for &cold in &cold_list {
        for &spin_ns in &spin_list {
            println!("== cold {cold} MiB, {spin_ns} ns of other recording per table, {TABLES} tables/thread/frame x {THREADS} threads, join every {JOIN_EVERY_LISTS} lists of {LIST}");
            for round in 0..2 {
                let mut inline_bind = 0.0;
                for m in MODES {
                    let o = mode(m, spin_ns, cold, &heap, &pages);
                    if !m.deferred {
                        inline_bind = o.bind_ns;
                    }
                    println!(
                        "  r{round} {:<9} job thread: bind {:>6.0} ns/table, wall {:>6.1} ms/frame | pool {:>6.0} ns/job x{:>5.0} jobs/frame ({:.2} of inline's bind) | join wait {:>6.2} ms/frame ({} waited, {} stolen) | witness skip {:.0} %",
                        m.name,
                        o.bind_ns,
                        o.frame_ms,
                        o.job_ns,
                        o.jobs,
                        if inline_bind > 0.0 && o.job_ns > 0.0 { o.job_ns / inline_bind } else { 0.0 },
                        o.join_ms,
                        o.waits,
                        o.stolen,
                        o.skip * 100.0,
                    );
                }
            }
        }
    }
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (TEXTURES << 16));
}

#[path = "stamp_late_bench.rs"]
mod late_bench;
