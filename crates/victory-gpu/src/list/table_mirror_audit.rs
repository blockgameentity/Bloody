//! Whether the title keeps D3D12's rule that a table and its constants stay unwritten while the list may run: the copies of
//! `VICTORY_TABLE_MIRROR=issue` would miss such a write. Nothing offline can prove it, so one copied table in 64 is looked at
//! again at every later submission until its own has completed (at most [`KEPT`] at a time, always on in these modes).
//!
//! Counters `table_mirror.issue.audit.*`: `kept`; `looked` = comparisons made while the submission was still running;
//! `late_write` = the title's words of a record, or constants, differ; `late_stamp` = only our stamp words do (memory moved: the
//! copy's address stays good). `late_write` must be 0.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use crate::record::QueueLane;
use xxhash_rust::xxh3::Xxh3;

use super::{Live, Source};

const EVERY: u64 = 64;
const KEPT: usize = 64;

static LOOKED: AtomicU64 = AtomicU64::new(0);
static TAKEN: AtomicU64 = AtomicU64::new(0);
static LATE_WRITE: AtomicU64 = AtomicU64::new(0);
static LATE_STAMP: AtomicU64 = AtomicU64::new(0);

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in [("kept", &TAKEN), ("looked", &LOOKED), ("late_write", &LATE_WRITE), ("late_stamp", &LATE_STAMP)] {
        out.push((format!("table_mirror.issue.audit.{n}"), v.load(Relaxed)));
    }
}

/// A table as it was when it was copied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Sample {
    src: u64,
    len: u32,
    title: u64,
    stamp: u64,
    /// The constants are left out: they were not copied, and may change.
    records: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Change {
    None,
    Stamp,
    Title,
}

impl Sample {
    /// # Safety
    /// `src..src + len` is readable, and so is what `holds` says yes to (constants it refuses were not copied).
    pub(super) unsafe fn of(src: u64, len: u32, records: bool, holds: &dyn Fn(u64, u32) -> bool) -> Self {
        let (mut title, mut stamp) = (Xxh3::new(), Xxh3::new());
        for at in (src..src + u64::from(len)).step_by(32) {
            // SAFETY: the caller's.
            let rec = unsafe { (at as *const [u8; 32]).read_unaligned() };
            title.update(&rec[..12]);
            stamp.update(&rec[12..]);
            if !records
                && let Some((from, size)) = crate::descriptor::constant_view(super::title_words(&rec))
                && (1..=super::MAX_CONST).contains(&size)
                && holds(from, size)
            {
                let mut bytes = [0u8; super::MAX_CONST as usize];
                // SAFETY: just found readable; `size <= MAX_CONST`.
                unsafe { std::ptr::copy_nonoverlapping(from as *const u8, bytes.as_mut_ptr(), size as usize) };
                title.update(&bytes[..size as usize]);
            }
        }
        Self { src, len, title: title.digest(), stamp: stamp.digest(), records }
    }

    /// What differs in memory now.
    ///
    /// # Safety
    /// As [`Self::of`].
    pub(super) unsafe fn change(&self, holds: &dyn Fn(u64, u32) -> bool) -> Change {
        // SAFETY: the caller's.
        let now = unsafe { Self::of(self.src, self.len, self.records, holds) };
        if now.title != self.title {
            Change::Title
        } else if now.stamp != self.stamp {
            Change::Stamp
        } else {
            Change::None
        }
    }
}

/// Takes one table in [`EVERY`], and every one copied on `trust` (its records only).
pub(super) fn sample(out: &mut Vec<Sample>, trust: bool, of: impl FnOnce(bool) -> Sample) {
    static N: AtomicU64 = AtomicU64::new(0);
    if (trust || N.fetch_add(1, Relaxed).is_multiple_of(EVERY)) && out.len() < KEPT {
        out.push(of(trust));
    }
}

static RUNNING: Mutex<Vec<(Sample, QueueLane, u64)>> = Mutex::new(Vec::new());

/// The samples of the submission just made as `value` of `lane`.
pub(super) fn keep(samples: &mut Vec<Sample>, lane: QueueLane, value: u64) {
    if samples.is_empty() {
        return;
    }
    let mut running = RUNNING.lock();
    let room = KEPT.saturating_sub(running.len());
    TAKEN.fetch_add(samples.len().min(room) as u64, Relaxed);
    running.extend(samples.drain(..).take(room).map(|s| (s, lane, value)));
}

/// Looks at every sample whose submission still runs.
pub(super) fn check() {
    let Some(shared) = crate::record::shared_if_open() else { return };
    let mut running = RUNNING.lock();
    if !running.is_empty() {
        let live = Live::now(&Default::default());
        check_with(&mut running, &|at, len| live.holds(at, len), |lane| shared.completed_for(lane));
    }
}

fn check_with(running: &mut Vec<(Sample, QueueLane, u64)>, holds: &dyn Fn(u64, u32) -> bool, completed: impl Fn(QueueLane) -> Option<u64>) {
    running.retain(|(s, lane, value)| {
        if !holds(s.src, s.len) {
            return false;
        }
        // SAFETY: just found readable.
        let change = unsafe { s.change(holds) };
        // Asked after the read: still running now means it was running then.
        if completed(*lane).is_none_or(|done| done >= *value) {
            return false;
        }
        LOOKED.fetch_add(1, Relaxed);
        match change {
            Change::None => return true,
            Change::Stamp => LATE_STAMP.fetch_add(1, Relaxed),
            Change::Title => {
                let n = LATE_WRITE.fetch_add(1, Relaxed);
                if n < 8 {
                    tracing::warn!(table = format_args!("{:#x}", s.src), len = s.len, ?lane, value, "the title wrote a root table or its constants while the submission that reads them ran: the copy missed it");
                }
                n
            }
        };
        false
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_write_is_told_from_a_renewed_stamp_and_only_counts_while_the_submission_runs() {
        let _serial = crate::test_serial::lock();
        let constants = Box::new([7u8; 64]);
        let from = constants.as_ptr() as u64;
        // The constants must lie on 16 bytes for nothing here; the record needs an address a view can hold.
        let mut mem = vec![0u64; 8];
        let src = mem.as_mut_ptr() as u64;
        crate::descriptor::create_cbv(std::ptr::null_mut(), &[from as u32, (from >> 32) as u32, 64, 0], src);
        // SAFETY: `mem` holds two records.
        let s = unsafe { Sample::of(src, 64, false, &|_, _| true) };
        assert_eq!(unsafe { s.change(&|_, _| true) }, Change::None);
        let looked = || (LOOKED.load(Relaxed), LATE_WRITE.load(Relaxed), LATE_STAMP.load(Relaxed));
        let before = looked();
        let mut running = vec![(s, QueueLane::Graphics, 5)];
        check_with(&mut running, &|_, _| true, |_| Some(4));
        assert_eq!((running.len(), looked().0), (1, before.0 + 1), "unchanged: looked at again later");
        mem[2] = 0x1234;
        std::hint::black_box(&mem);
        assert_eq!(unsafe { s.change(&|_, _| true) }, Change::Stamp);
        mem[5] = 9;
        std::hint::black_box(&mem);
        assert_eq!(unsafe { s.change(&|_, _| true) }, Change::Title);
        check_with(&mut running, &|_, _| true, |_| Some(5));
        assert!(running.is_empty() && looked().1 == before.1, "it had completed: the memory is the title's again");
        check_with(&mut vec![(s, QueueLane::Graphics, 5)], &|_, _| true, |_| Some(4));
        assert_eq!(looked(), (before.0 + 2, before.1 + 1, before.2));
    }
}
