//! What Set 1 and Set 2 held, kept on the host while a capture is armed.
//!
//! The descriptor sets are write-only to the host, so a capture cannot ask them
//! what they hold. Every write goes through `Bound::update_*`/`clear_*`; when
//! `VICTORY_CAPTURE` is set those also land here (one atomic load otherwise).

use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

/// A slot's view and the layout it was written with; `(0, 0)` = stand-in.
pub type Slot = (u64, i32);

#[derive(Default)]
struct Tables {
    sampled: Vec<Slot>,
    storage: Vec<u64>,
}

static TABLES: Mutex<Tables> = Mutex::new(Tables { sampled: Vec::new(), storage: Vec::new() });
static ARMED: AtomicBool = AtomicBool::new(false);

/// Arms the shadow (idempotent). Writes before this are not seen, so a
/// capturing process arms it before the device opens.
pub fn arm() {
    ARMED.store(true, Ordering::Release);
}

/// Whether writes are being kept.
#[inline]
pub fn armed() -> bool {
    ARMED.load(Ordering::Acquire)
}

fn put<T: Clone + Default>(v: &mut Vec<T>, slot: u32, value: T) {
    let at = slot as usize;
    if v.len() <= at {
        v.resize(at + 1, T::default());
    }
    v[at] = value;
}

/// A Set 1 write; a view of 0 is a reset to the stand-in.
pub fn note_sampled(slot: u32, view_raw: u64, layout_raw: i32) {
    if armed() {
        put(&mut TABLES.lock().sampled, slot, (view_raw, layout_raw));
    }
}

/// A Set 2 write; a view of 0 is a reset to the stand-in.
pub fn note_storage(slot: u32, view_raw: u64) {
    if armed() {
        put(&mut TABLES.lock().storage, slot, view_raw);
    }
}

/// The non-stand-in Set 1 slots: `(slot, view, layout)`.
pub fn sampled() -> Vec<(u32, u64, i32)> {
    let t = TABLES.lock();
    t.sampled.iter().enumerate().filter(|(_, s)| s.0 != 0).map(|(i, s)| (i as u32, s.0, s.1)).collect()
}

/// The non-stand-in Set 2 slots: `(slot, view)`.
pub fn storage() -> Vec<(u32, u64)> {
    let t = TABLES.lock();
    t.storage.iter().enumerate().filter(|(_, v)| **v != 0).map(|(i, v)| (i as u32, *v)).collect()
}

/// The tests share the process-wide `ARMED` flag and `TABLES`: libtest (the Windows
/// runner) runs them as threads of one process, so a test that arms the shadow
/// must not be seen by the one that asserts it is off.
#[cfg(test)]
static TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_write_is_kept_and_a_reset_forgets_it() {
        let _serial = TEST_LOCK.lock();
        arm();
        note_sampled(5, 0xaa, 3);
        note_sampled(9, 0xbb, 1);
        note_sampled(5, 0, 0);
        note_storage(2, 0xcc);
        assert!(sampled().contains(&(9, 0xbb, 1)) && !sampled().iter().any(|s| s.0 == 5));
        assert!(storage().contains(&(2, 0xcc)));
        // Leave the process as found: disarmed, nothing kept, nothing allocated.
        ARMED.store(false, Ordering::Release);
        *TABLES.lock() = Tables::default();
    }
}

#[cfg(test)]
mod off_tests {
    use super::*;

    /// Not armed (the default): a write is one atomic load, keeps nothing and
    /// allocates nothing; ten million of them cost well under a second even
    /// in a debug build.
    #[test]
    fn unarmed_writes_do_no_work() {
        let _serial = TEST_LOCK.lock();
        assert!(!armed());
        let t = std::time::Instant::now();
        for i in 0..10_000_000u32 {
            note_sampled(i & 0xffff, 0x10 + u64::from(i), 5);
            note_storage(i & 0xffff, 0x20);
        }
        assert!(t.elapsed() < std::time::Duration::from_secs(2), "{:?}", t.elapsed());
        let tables = TABLES.lock();
        assert!(tables.sampled.is_empty() && tables.storage.is_empty(), "nothing is kept");
        assert_eq!(tables.sampled.capacity() + tables.storage.capacity(), 0, "nothing was allocated");
    }
}
