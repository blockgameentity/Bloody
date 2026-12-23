//! A `Mutex` that counts the waits of its `lock()` (`lock.<name>.{waits,wait_us,max_us}` in
//! `counters-*.json`, see `counters::lockstat`). b17: the `tex-make` workers spent most of
//! `bind_placed` blocked and no timer said on what; `TARGETS` is taken ~40 times on that path.

use parking_lot::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::counters::lockstat::LockStat;

#[allow(dead_code)]
pub(crate) struct Counted<T> {
    inner: Mutex<T>,
    stat: LockStat,
}

#[allow(dead_code)]
impl<T> Counted<T> {
    pub(crate) const fn new(value: T, name: &'static str) -> Self {
        Counted { inner: Mutex::new(value), stat: LockStat::new(name) }
    }

    /// `lock()`, counting the wait when another thread held it.
    #[inline]
    pub(crate) fn lock(&'static self) -> MutexGuard<'static, T> {
        self.stat.lock(&self.inner)
    }
}

pub(crate) struct CountedRwLock<T> {
    inner: RwLock<T>,
    stat: LockStat,
}

impl<T> CountedRwLock<T> {
    pub(crate) const fn new(value: T, name: &'static str) -> Self {
        CountedRwLock { inner: RwLock::new(value), stat: LockStat::new(name) }
    }

    /// `read()`, counting the wait when a writer held it.
    #[inline]
    pub(crate) fn read(&'static self) -> RwLockReadGuard<'static, T> {
        self.stat.read(&self.inner)
    }

    /// `write()`, counting the wait when another thread held it.
    #[inline]
    pub(crate) fn write(&'static self) -> RwLockWriteGuard<'static, T> {
        self.stat.write(&self.inner)
    }
}
