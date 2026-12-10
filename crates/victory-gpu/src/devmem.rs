//! `VICTORY_DEVMEM` glue (design: `docs/design/devmem.md`). Off by default.
//!
//! `census`: each compute dispatch's UAV and input ranges (the same resolution
//! the taint book uses: table UAVs exact, root UAVs capped) go into a ledger of
//! 64 KiB granules; every 10 s the bytes per kind (gpu_only / cpu_written /
//! shared / read_mostly / cold), per cache class, and the planned VRAM move are
//! in `counters-*.json` (`devmem.*`). Nothing is moved, protected or imported:
//! behaviour neutral apart from the CPU cost of resolving roots (~one `taint`
//! resolve per dispatch).
//!
//! `1`: the same, plus the plan is logged. The executor (staged upload, view
//! protection, import-table rebinding; see the design's "Executor") is NOT
//! wired: moving title memory needs a live A/B on the GPU first, and the CPU
//! trap needs the XMem books' alias list.
//!
//! Not seen by the census: UAVs reached through the bindless resource heap
//! (the culling kernels); those need the guard-side write bitmap (design 3.1).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Once, OnceLock};

use parking_lot::Mutex;
use victory_devmem::ledger::{Class, Ledger};
use victory_devmem::{GRANULE, Mode, policy};

pub(crate) fn mode() -> Mode {
    static M: OnceLock<Mode> = OnceLock::new();
    *M.get_or_init(|| Mode::parse(std::env::var("VICTORY_DEVMEM").ok().as_deref()))
}

struct State {
    ledger: Ledger,
    policy: policy::Policy,
}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();
static DISPATCHES: AtomicU64 = AtomicU64::new(0);

fn state() -> &'static Mutex<State> {
    STATE.get_or_init(|| {
        let mut policy = policy::Policy::default();
        if let Some(mib) = std::env::var("VICTORY_DEVMEM_MAX_MIB").ok().and_then(|v| v.parse::<u64>().ok()) {
            policy.budget = mib << 20;
        }
        Mutex::new(State { ledger: Ledger::default(), policy })
    })
}

fn class(address: u64) -> Class {
    use crate::counters::memory::Class as C;
    match crate::counters::memory::classify(address) {
        C::WriteCombined => Class::WriteCombined,
        C::Cached => Class::Cached,
        C::Uncached | C::Other => Class::Other,
    }
}

fn fields(out: &mut Vec<(String, u64)>) {
    let now = crate::frame::current();
    let s = state().lock();
    out.push(("devmem.dispatches".into(), DISPATCHES.load(Relaxed)));
    out.push(("devmem.granules".into(), s.ledger.len() as u64));
    for (k, v) in s.ledger.census(now, s.policy.quiet_frames) {
        out.push((format!("devmem.bytes.{k}"), v));
    }
    let plan = policy::candidates(&s.ledger, &s.policy, now, s.policy.budget, &|_| false);
    out.push(("devmem.plan.runs".into(), plan.len() as u64));
    out.push(("devmem.plan.bytes".into(), plan.iter().map(|r| r.end - r.start).sum()));
    out.push(("devmem.plan.largest".into(), plan.iter().map(|r| r.end - r.start).max().unwrap_or(0)));
    bitmap_fields(out);
    let _ = GRANULE;
}

/// A compute dispatch is being recorded on `list`.
pub(crate) fn on_dispatch(compute: bool) {
    if mode() == Mode::Off {
        return;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    poll_bitmap();
    let frame = crate::frame::current();
    let (writes, reads) = crate::taint::written_and_read(compute);
    DISPATCHES.fetch_add(1, Relaxed);
    let mut s = state().lock();
    for (a, n) in writes {
        s.ledger.note_gpu(a, n, true, frame, class(a));
    }
    for (a, n) in reads {
        s.ledger.note_gpu(a, n, false, frame, class(a));
    }
}

static BITMAP_AT: AtomicU64 = AtomicU64::new(0);
static BITMAP_POLLS: AtomicU64 = AtomicU64::new(0);
static BITMAP_GRANULES: AtomicU64 = AtomicU64::new(0);
static BITMAP_AMBIGUOUS: AtomicU64 = AtomicU64::new(0);
static BITMAP_ORPHANS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_DEVMEM_BITMAP=1`: once a second, reads the GPU's write bitmap
/// (guarded stores and atomics of every shader, bindless UAVs included) and
/// feeds the ledger. Runs on whichever thread records a dispatch next.
fn poll_bitmap() {
    if !victory_vulkan::devmem_bitmap::requested() {
        return;
    }
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    if BITMAP_AT.swap(now, Relaxed) == now {
        return;
    }
    let Some(words) = victory_vulkan::devmem_bitmap::take() else { return };
    use victory_devmem::bitmap::{Window, decode};
    let windows: Vec<Window> =
        crate::resource::import_windows().into_iter().map(|(va, device, len)| Window { va, device, len }).collect();
    let d = decode(&words, &windows);
    BITMAP_POLLS.fetch_add(1, Relaxed);
    BITMAP_AMBIGUOUS.fetch_max(d.ambiguous, Relaxed);
    BITMAP_ORPHANS.fetch_max(d.orphan_bits, Relaxed);
    let frame = crate::frame::current();
    let mut s = state().lock();
    for (va, len) in d.written {
        BITMAP_GRANULES.fetch_add(1, Relaxed);
        s.ledger.note_gpu(va, len, true, frame, class(va));
    }
}

pub(crate) fn bitmap_fields(out: &mut Vec<(String, u64)>) {
    out.push(("devmem.bitmap.polls".into(), BITMAP_POLLS.load(Relaxed)));
    out.push(("devmem.bitmap.granule_marks".into(), BITMAP_GRANULES.load(Relaxed)));
    out.push(("devmem.bitmap.ambiguous_max".into(), BITMAP_AMBIGUOUS.load(Relaxed)));
    out.push(("devmem.bitmap.orphan_bits_max".into(), BITMAP_ORPHANS.load(Relaxed)));
}
