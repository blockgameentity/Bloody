//! The samples of [`super`] that wait for their list's issue.
//!
//! One lock for all recording threads, because a move is decided under it ([`locked`]). A flush takes it once, for all its samples, and brings
//! them in a vector of their own: at the start of the world (w407: 378 watched ranges and the large ones, five threads) it was taken for every sample, and
//! each was compared with those of its slice before it. A submission takes its slices out in pieces of [`TAKEN_AT_ONCE`]: it has thousands.
use super::counters;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(super) type Slice = (u32, u64);
#[repr(C)]
#[derive(Clone, Copy)]
pub(in crate::list::roots) struct Sample {
    pub(in crate::list::roots) at: u64,
    pub(in crate::list::roots) host: u64,
    pub(in crate::list::roots) len: u64,
    pub(in crate::list::roots) stamped: u64,
    pub(in crate::list::roots) record: [u32; 3],
    /// A root pointer: `at` is its slot in the parameter slice.
    pub(in crate::list::roots) root: bool,
}

#[cfg(target_endian = "little")]
const _: () = {
    assert!(std::mem::size_of::<Sample>() == victory_blood::roots_flush_v2::RF2_SAMPLE_WORDS * 8);
    assert!(std::mem::align_of::<Sample>() == 8);
    assert!(std::mem::offset_of!(Sample, at) == 0);
    assert!(std::mem::offset_of!(Sample, root) == 44);
};

pub(in crate::list::roots) type Samples = rustc_hash::FxHashMap<Slice, Vec<Sample>>;
pub(in crate::list::roots) static PENDING: std::sync::LazyLock<parking_lot::Mutex<Samples>> = std::sync::LazyLock::new(Default::default);

/// Slices kept. Discarded lists never reach issue, so there is a limit; up to 19,616 slices wait for issue at once
/// (`xqueue.async_max_unissued_slices`, w314..w322).
pub(super) const SLICES_MOST: usize = 32_768;
/// Samples kept of one slice.
pub(super) const SAMPLES_MOST: usize = 256;
/// Slices taken out before a recording thread gets a turn.
const TAKEN_AT_ONCE: usize = 128;

static FULL: AtomicU64 = AtomicU64::new(0);
static SLICE_FULL: AtomicU64 = AtomicU64::new(0);
static FLUSHES: AtomicU64 = AtomicU64::new(0);
static SAMPLES: AtomicU64 = AtomicU64::new(0);

/// What [`add`] had to drop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::list::roots) enum Dropped {
    Nothing,
    /// Every sample so far.
    All,
    /// Those from this one of the given on.
    From(usize),
}

/// `held`: a move is under way or just happened, so nothing may be dropped (it lasts seconds: the limits may be passed).
pub(in crate::list::roots) fn add(pending: &mut Samples, key: Slice, mut new: Vec<Sample>, held: bool) -> Dropped {
    use std::collections::hash_map::Entry;
    let mut dropped = Dropped::Nothing;
    let most = if held { usize::MAX } else { SAMPLES_MOST };
    if !held && pending.len() >= SLICES_MOST && !pending.contains_key(&key) {
        pending.clear();
        dropped = Dropped::All;
    }
    match pending.entry(key) {
        Entry::Vacant(e) => {
            if new.len() > most {
                dropped = Dropped::From(most);
                new.truncate(most);
            }
            e.insert(new);
        }
        Entry::Occupied(mut e) => {
            let slots = e.get_mut();
            let before = slots.len();
            for (i, sample) in new.into_iter().enumerate() {
                if let Some(s) = slots[..before].iter_mut().find(|s| (s.at, s.root) == (sample.at, sample.root)) {
                    // Stamped again since: the GPU reads what the slot holds last.
                    *s = sample;
                } else if slots.len() < most {
                    slots.push(sample);
                } else if dropped == Dropped::Nothing {
                    dropped = Dropped::From(i);
                }
            }
        }
    }
    dropped
}

/// Slice-borrowed counterpart to [`add`]: updates occupied entries without allocating a
/// temporary `Vec<Sample>` and uses a single hash-map probe on the hot path.
pub(in crate::list::roots) fn add_slice(pending: &mut Samples, key: Slice, new: &[Sample], held: bool) -> Dropped {
    use std::collections::hash_map::Entry;
    let mut dropped = Dropped::Nothing;
    let most = if held { usize::MAX } else { SAMPLES_MOST };
    match pending.entry(key) {
        Entry::Vacant(e) => {
            let own = if new.len() > most {
                dropped = Dropped::From(most);
                new[..most].to_vec()
            } else {
                new.to_vec()
            };
            e.insert(own);
        }
        Entry::Occupied(mut e) => {
            let slots = e.get_mut();
            let before = slots.len();
            if cfg!(target_endian = "little")
                && before >= 16
                && before <= SAMPLES_MOST
                && new.len() >= 2
                && (victory_blood::root_args_v2::enabled()
                    || victory_blood::roots_flush_v2::enabled())
            {
                let use_ra2 = victory_blood::root_args_v2::enabled();
                let mut pos_buf = [0u32; SAMPLES_MOST];
                let mut base_i = 0usize;
                for chunk in new.chunks(SAMPLES_MOST) {
                    let n = chunk.len();
                    // SAFETY: `Sample` layout is compile-time asserted on little-endian to match
                    // stride-6 `u64` (`at` at +0, `root` byte at +44); slices are live & disjoint.
                    unsafe {
                        if use_ra2 {
                            victory_blood::root_args_v2::pending_match_samples_raw(
                                slots.as_ptr().cast::<u64>(), before, chunk.as_ptr().cast::<u64>(), n, &mut pos_buf[..n],
                            );
                        } else {
                            victory_blood::roots_flush_v2::pending_match_samples_raw(
                                slots.as_ptr().cast::<u64>(), before, chunk.as_ptr().cast::<u64>(), n, &mut pos_buf[..n],
                            );
                        }
                    }
                    for (j, &sample) in chunk.iter().enumerate() {
                        let pos = pos_buf[j];
                        if pos != victory_blood::roots_flush_v2::RF2_MISS {
                            slots[pos as usize] = sample;
                        } else if slots.len() < most {
                            slots.push(sample);
                        } else if dropped == Dropped::Nothing {
                            dropped = Dropped::From(base_i + j);
                        }
                    }
                    base_i += n;
                }
            } else if before >= 16 && before <= SAMPLES_MOST && new.len() >= 2 && victory_blood::record_fast::enabled() {
                let mut ats = [0u64; SAMPLES_MOST];
                let mut roots = [0u8; SAMPLES_MOST];
                for (k, s) in slots[..before].iter().enumerate() {
                    ats[k] = s.at;
                    roots[k] = u8::from(s.root);
                }
                for (i, &sample) in new.iter().enumerate() {
                    if let Some(pos) = victory_blood::record_fast::trace_pending_find(
                        &ats[..before],
                        &roots[..before],
                        before,
                        sample.at,
                        u8::from(sample.root),
                    ) {
                        slots[pos] = sample;
                    } else if slots.len() < most {
                        slots.push(sample);
                    } else if dropped == Dropped::Nothing {
                        dropped = Dropped::From(i);
                    }
                }
            } else {
                for (i, &sample) in new.iter().enumerate() {
                    if let Some(s) = slots[..before].iter_mut().find(|s| (s.at, s.root) == (sample.at, sample.root)) {
                        *s = sample;
                    } else if slots.len() < most {
                        slots.push(sample);
                    } else if dropped == Dropped::Nothing {
                        dropped = Dropped::From(i);
                    }
                }
            }
        }
    }
    dropped
}

/// The samples of one flush, while it looks at its tables.
pub(super) fn gather(key: Option<Slice>, look: impl FnOnce(&mut Vec<Sample>)) {
    thread_local! {
        static NEW: RefCell<Vec<Sample>> = const { RefCell::new(Vec::new()) };
    }
    NEW.with_borrow_mut(|new| {
        new.clear();
        look(new);
        if let Some(key) = key.filter(|_| !new.is_empty()) {
            if super::super::ei_flush_fast::enabled() {
                remember_fast(key, new);
            } else {
                remember(key, new);
            }
        }
    });
}

fn record_dropped(dropped: Dropped, new: &[Sample]) {
    match dropped {
        Dropped::Nothing => {}
        Dropped::All => {
            FULL.fetch_add(1, Relaxed);
            counters::lost(None);
        }
        Dropped::From(first) => {
            // Some of these may have been kept: a loss too many only puts a move off.
            SLICE_FULL.fetch_add((new.len() - first) as u64, Relaxed);
            for (i, s) in new.iter().enumerate().skip(first) {
                if !new[first..i].iter().any(|t| (t.host, t.len) == (s.host, s.len)) {
                    counters::lost(Some((s.host, s.len)));
                }
            }
        }
    }
}

pub(in crate::list::roots) fn remember_fast(key: Slice, new: &[Sample]) {
    let mut pending = PENDING.lock();
    FLUSHES.fetch_add(1, Relaxed);
    SAMPLES.fetch_add(new.len() as u64, Relaxed);
    let held = counters::held();
    let dropped = if !held && pending.len() >= SLICES_MOST && !pending.contains_key(&key) {
        pending.clear();
        let inner = add_slice(&mut pending, key, new, held);
        if inner == Dropped::Nothing { Dropped::All } else { inner }
    } else {
        add_slice(&mut pending, key, new, held)
    };
    record_dropped(dropped, new);
}

pub(in crate::list::roots) fn remember(key: Slice, new: &[Sample]) {
    // Copied before the lock.
    let own = new.to_vec();
    // `counters::begin` decides under this lock: a drop is either known to it or comes after it and does not happen.
    let mut pending = PENDING.lock();
    FLUSHES.fetch_add(1, Relaxed);
    SAMPLES.fetch_add(new.len() as u64, Relaxed);
    record_dropped(add(&mut pending, key, own, counters::held()), new);
}

/// `f` with no sample added or dropped meanwhile.
pub(crate) fn locked<R>(f: impl FnOnce() -> R) -> R {
    let _pending = PENDING.lock();
    f()
}

pub(super) fn counts() -> [(&'static str, u64); 5] {
    let pending = PENDING.lock().len() as u64;
    let c = |v: &AtomicU64| v.load(Relaxed);
    [("pending", pending), ("full", c(&FULL)), ("slice_full", c(&SLICE_FULL)), ("flushes", c(&FLUSHES)), ("samples", c(&SAMPLES))]
}

/// The samples of `slices`, whose lists are recorded: nothing is added to them any more.
pub(in crate::list::roots) fn take(pending: &parking_lot::Mutex<Samples>, slices: &[Slice]) -> Vec<(Slice, Sample)> {
    let (mut out, mut taken) = (Vec::new(), Vec::<(Slice, Vec<Sample>)>::with_capacity(TAKEN_AT_ONCE.min(slices.len())));
    for piece in slices.chunks(TAKEN_AT_ONCE) {
        {
            let mut pending = pending.lock();
            if pending.is_empty() {
                break;
            }
            taken.extend(piece.iter().filter_map(|s| Some((*s, pending.remove(s)?))));
        }
        out.extend(taken.drain(..).flat_map(|(at, all)| all.into_iter().map(move |s| (at, s))));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(at: u64) -> Sample {
        Sample { at, host: at + 1, len: 4, stamped: 3, record: [0; 3], root: false }
    }

    #[test]
    fn issue_matches_lap_and_consumes_only_once() {
        let pending = parking_lot::Mutex::new(Samples::default());
        pending.lock().insert((7, 3), vec![sample(1)]);
        assert!(take(&pending, &[(7, 4)]).is_empty());
        assert_eq!(take(&pending, &[(7, 3), (7, 3)]).len(), 1);
    }

    #[test]
    fn a_long_submission_takes_all_its_slices_and_no_other() {
        let n = 3 * TAKEN_AT_ONCE as u32 + 5;
        let pending = parking_lot::Mutex::new(Samples::default());
        for i in 0..n + 10 {
            pending.lock().insert((i, 1), vec![sample(u64::from(i)), sample(9_000 + u64::from(i))]);
        }
        let slices: Vec<Slice> = (0..n).map(|i| (i, 1)).collect();
        let got = take(&pending, &slices);
        assert_eq!(got.len(), 2 * n as usize);
        assert!(got.iter().enumerate().all(|(i, (s, _))| *s == slices[i / 2]), "in the order of the submission");
        assert_eq!(pending.lock().len(), 10);
    }

    #[test]
    fn a_second_flush_of_a_slice_replaces_and_adds() {
        let mut p = Samples::default();
        assert_eq!(add(&mut p, (1, 1), vec![sample(1), sample(2)], false), Dropped::Nothing);
        assert_eq!(add(&mut p, (1, 1), vec![Sample { stamped: 9, ..sample(2) }, sample(3)], false), Dropped::Nothing);
        let got: Vec<_> = p[&(1, 1)].iter().map(|s| (s.at, s.stamped)).collect();
        assert_eq!(got, [(1, 3), (2, 9), (3, 3)]);
    }

    #[test]
    fn a_flush_over_the_limit_tells_which_it_dropped() {
        let mut p = Samples::default();
        let many: Vec<Sample> = (0..SAMPLES_MOST as u64 + 3).map(sample).collect();
        assert_eq!(add(&mut p, (1, 1), many.clone(), false), Dropped::From(SAMPLES_MOST));
        assert_eq!(p[&(1, 1)].len(), SAMPLES_MOST);
        assert_eq!(add(&mut p, (1, 1), many[1..].to_vec(), false), Dropped::From(SAMPLES_MOST - 1), "those that were there are replaced");
        assert_eq!(add(&mut p, (2, 1), many.clone(), true), Dropped::Nothing, "a move is under way");
        assert_eq!(p[&(2, 1)].len(), many.len());
    }

    #[test]
    fn add_slice_matches_add_across_blood_rf2_batch_path() {
        let mut p_ref = Samples::default();
        let mut p_fast = Samples::default();
        let base: Vec<Sample> = (0..40u64)
            .map(|i| Sample { at: i * 32, host: 0x1000 + i, len: 64, stamped: 1, record: [1, 2, i as u32], root: i % 5 == 0 })
            .collect();
        let updates: Vec<Sample> = (0..18u64)
            .map(|i| Sample {
                at: if i < 10 { (i * 3) * 32 } else { 0x5000 + i * 32 },
                host: 0x2000 + i,
                len: 128,
                stamped: 9,
                record: [3, 4, i as u32],
                root: (i * 3) % 5 == 0 && i != 3,
            })
            .collect();
        assert_eq!(add(&mut p_ref, (7, 1), base.clone(), false), Dropped::Nothing);
        assert_eq!(add_slice(&mut p_fast, (7, 1), &base, false), Dropped::Nothing);
        assert_eq!(add(&mut p_ref, (7, 1), updates.clone(), false), Dropped::Nothing);
        assert_eq!(add_slice(&mut p_fast, (7, 1), &updates, false), Dropped::Nothing);
        let a: Vec<_> = p_ref[&(7, 1)].iter().map(|s| (s.at, s.host, s.stamped, s.root)).collect();
        let b: Vec<_> = p_fast[&(7, 1)].iter().map(|s| (s.at, s.host, s.stamped, s.root)).collect();
        assert_eq!(a, b);
    }

    /// `cargo nextest run -p victory-gpu --lib --release --run-ignored only bench_pending --no-capture`
    #[test]
    #[ignore = "timing: prints ns a flush of twelve samples on five threads"]
    fn bench_pending() {
        let _serial = crate::test_serial::lock();
        let new: Vec<Sample> = (0..12).map(sample).collect();
        for whole in [false, true, false, true] {
            let threads: Vec<_> = (0..5u32)
                .map(|t| {
                    let new = new.clone();
                    std::thread::spawn(move || {
                        let (began, n) = (std::time::Instant::now(), 40_000u32);
                        for i in 0..n {
                            let key = (t << 20 | i, 77);
                            if whole {
                                remember(key, &new);
                            } else {
                                new.iter().for_each(|s| remember(key, std::slice::from_ref(s)));
                            }
                            if i % 500 == 499 {
                                let done: Vec<Slice> = (i - 499..=i).map(|i| (t << 20 | i, 77)).collect();
                                assert_eq!(take(&PENDING, &done).len(), 500 * new.len());
                            }
                        }
                        began.elapsed().as_nanos() as u64 / u64::from(n)
                    })
                })
                .collect();
            let ns: Vec<u64> = threads.into_iter().map(|t| t.join().unwrap()).collect();
            println!("{}: {ns:?} ns a flush", if whole { "one lock a flush" } else { "a lock a sample (old)" });
        }
    }
}
