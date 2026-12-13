//! A `Mutex` that counts the waits of its `lock()` (`lock.<name>.{waits,wait_us,max_us}` in
//! `counters-*.json`, see `counters::lockstat`). b17: the `tex-make` workers spent most of
//! `bind_placed` blocked and no timer said on what; `TARGETS` is taken ~40 times on that path.

use parking_lot::{Mutex, MutexGuard};

use crate::counters::lockstat::LockStat;

pub(crate) struct Counted<T> {
    inner: Mutex<T>,
    stat: LockStat,
}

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
