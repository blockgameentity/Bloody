//! `VICTORY_VRAM_SEAM`: a title view that is contiguous in title VA but not in one VRAM chunk
//! window is never served from the VRAM pool.
//!
//! b17 (`0-plain`): `stamp_room.clamped_short` 21,546 (20,114 of them in the pool, tail readable
//! every time) against 1,246 with `VICTORY_VRAM_POOL=0`. A VRAM chunk is keyed by *backing* offset
//! (`vram_place`), so a view over scattered backing pages (50 MiB cut to 3.4 MB, 25 MiB to 6.6 MB)
//! or across a 256 MiB chunk edge becomes several placements with unrelated device addresses, and
//! `stamp_room` cuts the view at the first jump: every load past it is the console's zero. The host
//! import does not cut such a view (`resource::import_span` imports the span across VMAs) but the
//! pool's pages are `PROT_NONE` while a chunk is in VRAM, so the host cannot take over afterwards.
//! `VICTORY_VRAM_SPARSE` (a sparse window) was the other answer and hung the GPU (b16).
//!
//! The rule here needs neither: before a view of at least `VICTORY_VRAM_SEAM_MIN` bytes is stamped,
//! the title runs under it (`phys::run_at`) are checked. One backing, offsets continuing, inside one
//! chunk: the VRAM window is device-contiguous (`Whole`, nothing changes). Anything else is a seam:
//! every chunk the view touches (made or not yet made) is marked host for the run (`Book::mark_host`:
//! `decide` answers `Demoted`, so no VRAM chunk is ever made there and the host path imports the
//! span whole). `VICTORY_VRAM_SEAM=demote` also brings back a chunk that is already in VRAM (GPU
//! wait, readback, views unprotected: the pressure path of `vram::tick`); the default `mark` never
//! touches a made chunk, so a view over one that is already in VRAM keeps being cut as before.
//! `=off`: the old behaviour. Counters `vram_seam.*`.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

use super::PhysRun;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    /// Mark the chunks a seamed view touches as host before they are made.
    Mark,
    /// `Mark`, and demote the ones already in VRAM.
    Demote,
}

fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_VRAM_SEAM").as_deref() {
        Ok("0" | "off") => Mode::Off,
        Ok("demote" | "2") => Mode::Demote,
        _ => Mode::Mark,
    })
}

/// Views shorter than this are not checked (a small view sits inside a run; the census counts the
/// short cuts that remain).
fn min_bytes() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| std::env::var("VICTORY_VRAM_SEAM_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 20))
}

static CHECKED: AtomicU64 = AtomicU64::new(0);
static WHOLE: AtomicU64 = AtomicU64::new(0);
static SEAMED: AtomicU64 = AtomicU64::new(0);
static MARKED: AtomicU64 = AtomicU64::new(0);
static DEMOTED: AtomicU64 = AtomicU64::new(0);
static MEMO_HITS: AtomicU64 = AtomicU64::new(0);
static TOO_MANY_RUNS: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("checked", &CHECKED),
        ("whole", &WHOLE),
        ("seamed", &SEAMED),
        ("chunks_marked_host", &MARKED),
        ("chunks_demoted", &DEMOTED),
        ("memo_hits", &MEMO_HITS),
        ("too_many_runs", &TOO_MANY_RUNS),
    ] {
        out.push((format!("vram_seam.{n}"), v.load(Relaxed)));
    }
}

/// One run of a view: some title bytes are backing `backing` at `offset`, `len` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Seg {
    pub offset: u64,
    pub len: u64,
    pub backing: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// One device-contiguous VRAM window can serve the whole view.
    Whole,
    /// It cannot; the `(backing, chunk start)` of every chunk the view touches.
    Seamed(Vec<(u64, u64)>),
}

/// Pure: the verdict for the runs under a view, with chunks of `chunk` bytes.
pub(crate) fn verdict(segs: &[Seg], chunk: u64) -> Verdict {
    let (Some(first), Some(last)) = (segs.first(), segs.last()) else { return Verdict::Whole };
    if chunk == 0 || last.len == 0 {
        return Verdict::Whole;
    }
    let continues = segs.windows(2).all(|w| w[0].backing == w[1].backing && w[0].offset + w[0].len == w[1].offset);
    if continues && first.offset / chunk == (last.offset + last.len - 1) / chunk {
        return Verdict::Whole;
    }
    let keys: BTreeSet<(u64, u64)> = segs
        .iter()
        .filter(|s| s.len > 0)
        .flat_map(|s| (s.offset / chunk..=(s.offset + s.len - 1) / chunk).map(move |i| (s.backing, i * chunk)))
        .collect();
    Verdict::Seamed(keys.into_iter().collect())
}

const MAX_RUNS: usize = 4096;

/// The runs under `address..address+size` in title order, clipped to it; stops at the first address
/// no run shows (not physical pages: not ours to place). `None`: more than [`MAX_RUNS`] runs.
pub(crate) fn segs_in(lookup: &dyn Fn(u64) -> Option<PhysRun>, address: u64, size: u64) -> Option<Vec<Seg>> {
    let end = address.saturating_add(size);
    let (mut at, mut out) = (address, Vec::new());
    while at < end {
        let Some(r) = lookup(at) else { break };
        let (lo, hi) = (at.max(r.va), end.min(r.va + r.len));
        if hi <= lo {
            break;
        }
        if out.len() >= MAX_RUNS {
            return None;
        }
        out.push(Seg { offset: r.offset + (lo - r.va), len: hi - lo, backing: r.backing });
        at = hi;
    }
    Some(out)
}

/// Views already judged at one remap generation: a view is stamped again and again.
static MEMO: Mutex<Option<(u64, HashMap<(u64, u32), ()>)>> = Mutex::new(None);

fn seen(generation: u64, key: (u64, u32)) -> bool {
    let mut m = MEMO.lock();
    let (g, map) = m.get_or_insert_with(|| (generation, HashMap::new()));
    if *g != generation || map.len() > 1 << 16 {
        *g = generation;
        map.clear();
    }
    map.insert(key, ()).is_some()
}

/// Called before a view of `byte_size` bytes at title address `address` is stamped
/// (`resource::stamp_device_address`), so before its placement is asked.
pub(crate) fn before_stamp(address: u64, byte_size: u64) {
    let mode = mode();
    if mode == Mode::Off || byte_size < min_bytes() || !crate::devmem::pool::contains(address) {
        return;
    }
    if super::vram::config().is_err() {
        return;
    }
    let Some((chunk, _)) = super::chunk_geometry() else { return };
    let generation = super::vram_place::REMAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
    if seen(generation, (address, byte_size.min(u64::from(u32::MAX)) as u32)) {
        MEMO_HITS.fetch_add(1, Relaxed);
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    CHECKED.fetch_add(1, Relaxed);
    let Some(segs) = segs_in(&|a| super::run_at(a), address, byte_size) else {
        TOO_MANY_RUNS.fetch_add(1, Relaxed);
        return;
    };
    match verdict(&segs, chunk) {
        Verdict::Whole => {
            WHOLE.fetch_add(1, Relaxed);
        }
        Verdict::Seamed(keys) => {
            SEAMED.fetch_add(1, Relaxed);
            let (marked, demoted) = act(&keys, chunk, mode);
            if marked + demoted > 0 {
                tracing::info!(
                    address = format_args!("{address:#x}"),
                    byte_size = format_args!("{byte_size:#x}"),
                    runs = segs.len(),
                    marked,
                    demoted,
                    "VICTORY_VRAM_SEAM: a pool view spans several VRAM windows; its chunks stay on the host (no cut view)"
                );
            }
        }
    }
}

/// Whether every chunk under `address..address+size` is marked host for the run (a seamed view
/// whose chunks were marked or demoted): the pool pages are plain host pages again, so a span
/// import over them works and joins the view in one device range (`span_pool` must not refuse it).
pub(crate) fn all_host(address: u64, size: u64) -> bool {
    if mode() == Mode::Off || super::vram::config().is_err() {
        return false;
    }
    let Some((chunk, _)) = super::chunk_geometry() else { return false };
    let Some(segs) = segs_in(&|a| super::run_at(a), address, size) else { return false };
    let Verdict::Seamed(keys) = verdict(&segs, chunk) else { return false };
    let book = super::vram_lock::lock(super::vram_lock::Site::Tick);
    keys.iter().all(|&(b, s)| book.is_host(b, s, chunk) && book.chunk_for(b, s).is_none())
}

/// Marks the chunks host for the run, and in [`Mode::Demote`] brings the made ones home.
/// Returns `(newly marked, demoted)`.
pub(crate) fn act(keys: &[(u64, u64)], chunk: u64, mode: Mode) -> (u64, u64) {
    use super::vram::{LIVE, publish};
    use super::vram_host::Mover;
    use super::vram_lock::{Site, lock};
    use victory_devmem::vram::{Cause, Outcome, demote};
    let (mut marked, mut demoted) = (0, 0);
    let mut book = lock(Site::Tick);
    for &(backing, start) in keys {
        if !book.is_host(backing, start, chunk) {
            book.mark_host(backing, start, chunk);
            marked += 1;
        }
        if mode == Mode::Demote
            && let Some(key) = book.chunk_for(backing, start)
            && book.get(key).is_some_and(|e| e.chunk.ready.is_ready())
            && let Outcome::Moved { .. } = demote(&mut book, key, Cause::Pressure, false, &Mover)
        {
            demoted += 1;
        }
    }
    if demoted > 0 {
        publish(&book);
        LIVE.store(book.len() as u64, Relaxed);
    }
    MARKED.fetch_add(marked, Relaxed);
    DEMOTED.fetch_add(demoted, Relaxed);
    (marked, demoted)
}

#[cfg(test)]
mod tests;
