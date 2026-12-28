//! What the counters could not say about `cooling` (`docs/status/vram-tiles-cooling-2026-12-24.md`). Reads only, no decision uses
//! any of it.
//!
//! * `vram_tiles.demoted_by.<why>.pages`: **distinct** pages each demotion reason ever took. `demoted_by.fault / demoted_by.fault.pages`
//!   is how often the CPU came back to a page that had been made a tile again.
//! * `vram_tiles.cooling.probe.*` (`VICTORY_COOLING_PROBE`, default on, `=0` off): a page in a hold is host memory, so nothing sees a
//!   write to it. Once a second up to [`SAMPLES`] quarantined pages are hashed through their memfd (system RAM, not PCIe). When a
//!   page leaves its hold: `pages` sampled, `written` = its bytes changed at least once (by the CPU, or by the GPU writing the host
//!   copy: an upper bound of CPU writes), `unchanged` = nobody wrote it, so the hold protected nothing on *that page*. `cpu_*` are the
//!   ones a CPU fault had struck when they were sampled. `seconds` = observed time of the finished samples.
//! * `vram_tiles.frame_tokens`: the unit of every hold length (title frame waits, not presents).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use rustc_hash::FxHashSet;
use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::PageKey;

use super::remap_fast::Inflight;
use super::remap_fast::filter::on;
use super::{REG, lease, mixedq};

/// Pages probed at a time: the hard bound of a tick, 8 MiB read and hashed a second (`observe` reads kept samples, never more).
const SAMPLES: usize = 128;
/// Keys remembered per reason; past it the count stops growing.
/// Capped at 16,384 (down from 131,072) to bound read-only diagnostic sets to ~3 MiB worst-case
/// instead of ~25 MiB (`s60-emit-slim-v2` peaked at 9,123 distinct pages on `mixed`).
const MOST_KEYS: usize = 1 << 14;
/// The slots of `DemotePolicy::slot`.
const REASONS: [&str; 8] = ["no_ban", "written", "mark_host", "fault", "mixed", "mixed_hold", "texture", "host_viewed"];

static DISTINCT: [Mutex<Option<FxHashSet<PageKey>>>; REASONS.len()] = [const { Mutex::new(None) }; REASONS.len()];

/// A tile of `key` was demoted for the reason `slot`.
pub(super) fn note_demoted(slot: usize, key: PageKey) {
    let Some(cell) = DISTINCT.get(slot) else { return };
    let mut set = cell.lock();
    let set = set.get_or_insert_with(FxHashSet::default);
    if set.len() < MOST_KEYS {
        set.insert(key);
    }
}

#[derive(Debug)]
struct Sample {
    key: PageKey,
    va: u64,
    hash: u64,
    seconds: u64,
    written: bool,
    cpu: bool,
}

/// The finished samples.
#[derive(Debug, Default, PartialEq, Eq)]
struct Tally {
    pages: u64,
    written: u64,
    unchanged: u64,
    seconds: u64,
    cpu_pages: u64,
    cpu_written: u64,
}

static SAMPLED: Mutex<Vec<Sample>> = Mutex::new(Vec::new());
static TALLY: Mutex<Tally> = Mutex::new(Tally { pages: 0, written: 0, unchanged: 0, seconds: 0, cpu_pages: 0, cpu_written: 0 });
static LIVE_UNCHANGED: AtomicU64 = AtomicU64::new(0);

/// One look at every sample: one whose page is no longer `held` is finished; the others are read again. A sample counts only once
/// it was read a second time.
fn observe(samples: &mut Vec<Sample>, held: &[bool], mut read: impl FnMut(u64) -> Option<u64>, tally: &mut Tally) {
    let mut held = held.iter();
    samples.retain_mut(|s| {
        if held.next() == Some(&true)
            && let Some(hash) = read(s.va)
        {
            s.seconds += 1;
            s.written |= hash != s.hash;
            s.hash = hash;
            return true;
        }
        if s.seconds != 0 {
            tally.pages += 1;
            tally.written += u64::from(s.written);
            tally.unchanged += u64::from(!s.written);
            tally.seconds += s.seconds;
            tally.cpu_pages += u64::from(s.cpu);
            tally.cpu_written += u64::from(s.cpu && s.written);
        }
        false
    });
}

fn probe_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    on(&ON, "VICTORY_COOLING_PROBE")
}

/// The hash of the 64 KiB at title address `va`, read from its backing file (never through the title mapping: no fault).
#[cfg(unix)]
fn hash_page(va: u64, buf: &mut [u8]) -> Option<u64> {
    let run = super::super::run_at(va).filter(|r| r.fd >= 0 && r.va <= va && r.va + r.len >= va + GRANULE)?;
    // SAFETY: `buf` is writable for its length; `run.keep` holds the descriptor open.
    let n = unsafe { libc::pread(run.fd, buf.as_mut_ptr().cast(), buf.len(), (run.offset + (va - run.va)) as libc::off_t) };
    (n == buf.len() as isize).then(|| xxhash_rust::xxh3::xxh3_64(buf))
}

#[cfg(not(unix))]
fn hash_page(_va: u64, _buf: &mut [u8]) -> Option<u64> {
    None
}

/// The tick's probe (once a second, after the lease sweep).
pub(super) fn probe(now: u64) {
    if !probe_enabled() {
        return;
    }
    let mut samples = SAMPLED.lock();
    let held: Vec<bool> = {
        let reg = REG.lock_for(Inflight::None);
        samples.iter().map(|s| reg.is_quarantined(s.key, now) && reg.get(s.key).is_none()).collect()
    };
    let mut buf = vec![0u8; GRANULE as usize];
    observe(&mut samples, &held, |va| hash_page(va, &mut buf), &mut TALLY.lock());
    let room = SAMPLES.saturating_sub(samples.len());
    if room != 0 {
        let known: FxHashSet<PageKey> = samples.iter().map(|s| s.key).collect();
        let pages: Vec<(u64, PageKey)> = lease::LEASES
            .held_pages(now, room * 4)
            .into_iter()
            .filter_map(|va| mixedq::key_at(va).map(|k| (va, k)))
            .filter(|p| !known.contains(&p.1))
            .collect();
        let fresh: Vec<(u64, PageKey, bool)> = {
            let reg = REG.lock_for(Inflight::None);
            let mut taken = FxHashSet::default();
            pages
                .into_iter()
                .filter(|&(_, k)| reg.is_quarantined(k, now) && reg.get(k).is_none() && taken.insert(k))
                .take(room)
                .map(|(va, k)| (va, k, reg.is_struck_at(k, now)))
                .collect()
        };
        for (va, key, cpu) in fresh {
            if let Some(hash) = hash_page(va, &mut buf) {
                samples.push(Sample { key, va, hash, seconds: 0, written: false, cpu });
            }
        }
    }
    LIVE_UNCHANGED.store(samples.iter().filter(|s| s.seconds != 0 && !s.written).count() as u64, Relaxed);
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, cell) in REASONS.iter().zip(&DISTINCT) {
        let n = cell.lock().as_ref().map_or(0, FxHashSet::len);
        if n != 0 {
            out.push((format!("vram_tiles.demoted_by.{name}.pages"), n as u64));
        }
    }
    let t = TALLY.lock();
    for (name, v) in [
        ("pages", t.pages),
        ("written", t.written),
        ("unchanged", t.unchanged),
        ("seconds", t.seconds),
        ("cpu_pages", t.cpu_pages),
        ("cpu_written", t.cpu_written),
        ("live_unchanged", LIVE_UNCHANGED.load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.cooling.probe.{name}"), v));
    }
    out.push(("vram_tiles.frame_tokens".into(), crate::frame::current()));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(va: u64, cpu: bool) -> Sample {
        Sample { key: (1, va / GRANULE), va, hash: 7, seconds: 0, written: false, cpu }
    }

    #[test]
    fn a_sample_is_counted_when_its_hold_ends_as_written_or_unchanged() {
        let mut s = vec![sample(0, false), sample(GRANULE, true), sample(2 * GRANULE, false)];
        let mut t = Tally::default();
        observe(&mut s, &[true, true, false], |_| Some(7), &mut t);
        assert_eq!((s.len(), t.pages), (2, 0), "a page that left before a second read proves nothing");
        observe(&mut s, &[true, true], |va| Some(if va == GRANULE { 8 } else { 7 }), &mut t);
        observe(&mut s, &[true, true], |_| Some(7), &mut t);
        observe(&mut s, &[false, false], |_| Some(9), &mut t);
        assert!(s.is_empty());
        assert_eq!(t, Tally { pages: 2, written: 1, unchanged: 1, seconds: 6, cpu_pages: 1, cpu_written: 1 });
    }

    #[test]
    fn a_page_that_cannot_be_read_ends_its_sample() {
        let mut s = vec![sample(0, false)];
        let mut t = Tally::default();
        observe(&mut s, &[true], |_| Some(7), &mut t);
        observe(&mut s, &[true], |_| None, &mut t);
        assert!(s.is_empty());
        assert_eq!((t.pages, t.unchanged), (1, 1));
    }

    #[test]
    fn distinct_pages_are_counted_once_per_reason() {
        // Slot 6 (`texture`): no other test of this binary demotes by it.
        for key in [(0xdead, 1), (0xdead, 1), (0xdead, 2)] {
            note_demoted(6, key);
        }
        note_demoted(usize::MAX, (0, 0));
        let mut out = Vec::new();
        counts(&mut out);
        let n = out.iter().find(|c| c.0 == "vram_tiles.demoted_by.texture.pages").map(|c| c.1);
        assert!(n >= Some(2), "{n:?}");
    }
}
