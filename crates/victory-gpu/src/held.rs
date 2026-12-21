//! Locks that tell the SIGSEGV hook "this thread holds me".
//!
//! `VICTORY_DEVMEM_EXEC` parks a thread that touches a promoted (PROT_NONE) page and lets the
//! `devmem-svc` thread bring the bytes home. If the parked thread is *inside* our own code
//! with the import table locked (a host read of title memory under `IMPORTS.read()`), a
//! service that waits for `IMPORTS.write()` waits for the thread it is meant to wake.
//! The hook asks [`any`] (a plain thread-local read: async-signal-safe, no destructor) and
//! the service then answers without taking that lock ([`crate::resource::devmem_retract`]
//! defers the table change and the lock's last release applies it).

use std::cell::Cell;
use std::ops::{Deref, DerefMut};

thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// Whether this thread holds a tracked lock right now.
pub(crate) fn any() -> bool {
    DEPTH.try_with(|d| d.get() != 0).unwrap_or(false)
}

fn enter() {
    let _ = DEPTH.try_with(|d| d.set(d.get() + 1));
}

fn leave() {
    let _ = DEPTH.try_with(|d| d.set(d.get().saturating_sub(1)));
}

/// A guard that counts itself in [`any`] for as long as it lives.
pub(crate) struct Held<G>(Option<G>, fn());

impl<G> Deref for Held<G> {
    type Target = G;
    fn deref(&self) -> &G {
        self.0.as_ref().expect("live guard")
    }
}
impl<G> DerefMut for Held<G> {
    fn deref_mut(&mut self) -> &mut G {
        self.0.as_mut().expect("live guard")
    }
}
impl<G> Drop for Held<G> {
    fn drop(&mut self) {
        // The lock goes first: `after_release` may want it.
        drop(self.0.take());
        leave();
        (self.1)();
    }
}

/// `parking_lot::RwLock` whose guards are visible to [`any`]; `after_release` runs once
/// a guard is gone (used to apply table changes a service thread had to defer).
pub(crate) struct TrackedRw<T> {
    inner: parking_lot::RwLock<T>,
    after_release: fn(),
    /// One step per write guard, taken as it is acquired (before the table can
    /// change): a value read under a read guard names the table as it was then.
    generation: std::sync::atomic::AtomicU64,
}

impl<T> TrackedRw<T> {
    pub(crate) const fn new(v: T, after_release: fn()) -> Self {
        TrackedRw { inner: parking_lot::RwLock::new(v), after_release, generation: std::sync::atomic::AtomicU64::new(0) }
    }

    pub(crate) fn read(&self) -> Held<parking_lot::RwLockReadGuard<'_, T>> {
        let g = self.inner.read();
        enter();
        Held(Some(g), self.after_release)
    }

    /// Never waits (a writer that is queued or running counts as busy): the caller decides what that means.
    pub(crate) fn try_read(&self) -> Option<Held<parking_lot::RwLockReadGuard<'_, T>>> {
        let g = self.inner.try_read()?;
        enter();
        Some(Held(Some(g), self.after_release))
    }

    pub(crate) fn write(&self) -> Held<parking_lot::RwLockWriteGuard<'_, T>> {
        let g = self.inner.write();
        enter();
        self.generation.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Held(Some(g), self.after_release)
    }

    /// Changes whenever a write guard was taken since: a lookup cached with the
    /// value read under a read guard is still the table's answer while it is equal.
    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Waits at most `limit` for the write lock (a queued writer holds new readers back for that long).
    pub(crate) fn try_write_for(&self, limit: std::time::Duration) -> Option<Held<parking_lot::RwLockWriteGuard<'_, T>>> {
        let g = self.inner.try_write_for(limit)?;
        enter();
        self.generation.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Some(Held(Some(g), self.after_release))
    }

    /// Never waits; the caller decides what a busy lock means.
    pub(crate) fn try_write(&self) -> Option<Held<parking_lot::RwLockWriteGuard<'_, T>>> {
        let g = self.inner.try_write()?;
        enter();
        self.generation.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Some(Held(Some(g), self.after_release))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flag_follows_guards_and_nests() {
        let _serial = crate::test_serial::lock();
        static L: TrackedRw<u32> = TrackedRw::new(0, || {});
        assert!(!any());
        let a = L.read();
        assert!(any());
        let b = L.read();
        drop(a);
        assert!(any(), "still one reader");
        drop(b);
        assert!(!any());
        **L.write() = 5;
        assert!(!any());
        assert_eq!(**L.read(), 5);
    }

    #[test]
    fn try_write_for_gives_up_after_its_limit_and_takes_a_free_lock() {
        let _serial = crate::test_serial::lock();
        static L: TrackedRw<u32> = TrackedRw::new(0, || {});
        let r = L.read();
        let began = std::time::Instant::now();
        assert!(L.try_write_for(std::time::Duration::from_millis(20)).is_none());
        assert!(began.elapsed() >= std::time::Duration::from_millis(15));
        drop(r);
        assert!(L.try_write_for(std::time::Duration::from_millis(20)).is_some());
    }

    #[test]
    fn try_write_fails_while_a_reader_holds_and_the_flag_is_per_thread() {
        let _serial = crate::test_serial::lock();
        static L: TrackedRw<u32> = TrackedRw::new(0, || {});
        let r = L.read();
        assert!(L.try_write().is_none());
        let other = std::thread::spawn(|| any()).join().unwrap();
        assert!(!other);
        drop(r);
        assert!(L.try_write().is_some());
    }
}
