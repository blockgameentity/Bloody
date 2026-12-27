//! `VICTORY_STAMP_WRITE_BATCH` (default on; `=0` restores; runtime, no warm): the tally of the stamp writes is kept by each thread and added to
//! the shared rows every [`FLUSH_AT`] writes and when the thread ends. Without it every written descriptor slot pays two
//! locked adds for this diagnostic (and two more for its texture slot), between the stamp's own compare-and-swaps.
//! `mem.write.stamp.*` in a dump then lags by under [`FLUSH_AT`] writes a live thread.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use super::{CLASSES, PerClass, WRITES, Writer, classify};

const FLUSH_AT: u32 = 1024;

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides the switch on this thread.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[inline]
fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_STAMP_WRITE_BATCH").is_none_or(|v| v != "0");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

struct Batch {
    n: [u64; CLASSES],
    bytes: [u64; CLASSES],
    calls: u32,
    /// This thread's row of [`WRITES`], read once: the drop at thread exit may not ask for it.
    row: usize,
}

impl Batch {
    fn new(row: usize) -> Self {
        Self { n: [0; CLASSES], bytes: [0; CLASSES], calls: 0, row }
    }

    /// Counts one write; `true` once a flush is due.
    #[inline]
    fn note(&mut self, class: usize, bytes: u64) -> bool {
        self.note_many(class, 1, bytes)
    }

    /// Counts `events` writes totaling `bytes`; `true` once a flush is due.
    #[inline]
    fn note_many(&mut self, class: usize, events: u64, bytes: u64) -> bool {
        self.n[class] += events;
        self.bytes[class] += bytes;
        self.calls = self.calls.saturating_add(events.min(u64::from(u32::MAX)) as u32);
        self.calls >= FLUSH_AT
    }

    fn flush_into(&mut self, row: &PerClass) {
        for (i, tally) in row.iter().enumerate() {
            if self.n[i] != 0 {
                tally.n.fetch_add(std::mem::take(&mut self.n[i]), Relaxed);
                tally.bytes.fetch_add(std::mem::take(&mut self.bytes[i]), Relaxed);
            }
        }
        self.calls = 0;
    }

    fn flush(&mut self) {
        let row = &WRITES[self.row].0[Writer::Stamp as usize];
        self.flush_into(row);
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    static BATCH: RefCell<Batch> = RefCell::new(Batch::new(crate::counters::slot()));
}

/// [`super::wrote`] of [`Writer::Stamp`].
#[inline]
pub fn wrote_stamp(at: u64, bytes: u64) {
    if !enabled() {
        return super::wrote(Writer::Stamp, at, bytes);
    }
    let class = classify(at).index();
    let kept = BATCH.try_with(|b| {
        let mut b = b.borrow_mut();
        if b.note(class, bytes) {
            b.flush();
        }
    });
    if kept.is_err() {
        super::wrote(Writer::Stamp, at, bytes);
    }
}

/// [`wrote_stamp`] for `events` writes totaling `bytes` in the same class as `at`.
#[inline]
pub fn wrote_stamp_many(at: u64, events: u64, bytes: u64) {
    if events == 0 {
        return;
    }
    if !enabled() {
        let t = &WRITES[super::super::slot()].0[Writer::Stamp as usize][classify(at).index()];
        t.n.fetch_add(events, Relaxed);
        t.bytes.fetch_add(bytes, Relaxed);
        return;
    }
    let class = classify(at).index();
    let kept = BATCH.try_with(|b| {
        let mut b = b.borrow_mut();
        if b.note_many(class, events, bytes) {
            b.flush();
        }
    });
    if kept.is_err() {
        let t = &WRITES[super::super::slot()].0[Writer::Stamp as usize][class];
        t.n.fetch_add(events, Relaxed);
        t.bytes.fetch_add(bytes, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::per_class;

    #[test]
    fn a_batch_adds_up_to_what_the_single_adds_do() {
        let (direct, batched) = (per_class(), per_class());
        let mut b = Batch::new(0);
        let mut due = 0;
        for i in 0..(3 * FLUSH_AT + 7) {
            let (class, bytes) = (i as usize % CLASSES, u64::from(i % 3) * 4 + 4);
            direct[class].add(bytes);
            if b.note(class, bytes) {
                due += 1;
                b.flush_into(&batched);
            }
        }
        assert_eq!(due, 3);
        b.flush_into(&batched);
        for i in 0..CLASSES {
            assert_eq!(direct[i].get(), batched[i].get(), "class {i}");
        }
    }
}
