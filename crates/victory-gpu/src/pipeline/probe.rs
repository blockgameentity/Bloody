//! Measures how often the process-wide draw state is written by one list (or
//! thread) and read by another (`VICTORY_STATE_PROBE=1`).

use parking_lot::Mutex;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

const NAMES: [&str; 7] = ["bind", "stride", "elements", "blend", "depth", "topology", "formats"];
const N: usize = 7;

thread_local! {
    static THIS: Cell<usize> = const { Cell::new(0) };
}
static LAST: Mutex<[(usize, u64); N]> = Mutex::new([(0, 0); N]);
static CROSS_LIST: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static CROSS_THREAD: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static READS: AtomicU64 = AtomicU64::new(0);

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STATE_PROBE").is_some())
}

fn tid() -> u64 {
    thread_local!(static ID: u64 = {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        NEXT.fetch_add(1, Ordering::Relaxed)
    });
    ID.with(|i| *i)
}

/// The list the calling thread is recording a state call for.
pub(crate) fn enter(this: usize) {
    if on() {
        THIS.with(|t| t.set(this));
    }
}

pub(crate) fn wrote(kind: usize) {
    if on() {
        LAST.lock()[kind] = (THIS.with(Cell::get), tid());
    }
}

/// A pipeline is being built for the list entered last: count which state it
/// reads was written by another list or thread.
pub(crate) fn reading(why: &str) {
    if !on() {
        return;
    }
    let (me, t) = (THIS.with(Cell::get), tid());
    let last = *LAST.lock();
    let n = READS.fetch_add(1, Ordering::Relaxed) + 1;
    for (k, (this, writer)) in last.iter().enumerate() {
        if *this != me {
            CROSS_LIST[k].fetch_add(1, Ordering::Relaxed);
        }
        if *writer != t {
            CROSS_THREAD[k].fetch_add(1, Ordering::Relaxed);
        }
    }
    if n.is_power_of_two() || n.is_multiple_of(5000) {
        let show = |c: &[AtomicU64; N]| {
            (0..N)
                .map(|k| format!("{}={}", NAMES[k], c[k].load(Ordering::Relaxed)))
                .collect::<Vec<_>>()
                .join(" ")
        };
        tracing::warn!(
            reads = n,
            why,
            cross_list = %show(&CROSS_LIST),
            cross_thread = %show(&CROSS_THREAD),
            "state probe: draw state written by another list/thread than the reader"
        );
    }
}

static SUBMITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A submission injects the bind in force: was it last written on another thread?
pub(crate) fn submitting() {
    if !on() {
        return;
    }
    let foreign = LAST.lock()[0].1 != tid();
    SUBMITS[usize::from(foreign)].fetch_add(1, Ordering::Relaxed);
    let n = SUBMITS[0].load(Ordering::Relaxed) + SUBMITS[1].load(Ordering::Relaxed);
    if n.is_power_of_two() {
        tracing::warn!(
            same = SUBMITS[0].load(Ordering::Relaxed),
            foreign = SUBMITS[1].load(Ordering::Relaxed),
            "state probe: submissions whose injected bind was written on another thread"
        );
    }
}
