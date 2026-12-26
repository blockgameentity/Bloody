//! A runtime switch of a recording-hook cut: the variable is read once, `0` is the old path. [`Switch::opt_in`] is on
//! only with `=1`.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

pub(crate) struct Switch {
    env: &'static str,
    /// On without the variable.
    default: bool,
    on: AtomicU8,
    /// Test hook: 0 = the variable decides, 1 = on, 2 = off (an A/B in one process).
    #[cfg(test)]
    pub(crate) force: AtomicU8,
}

impl Switch {
    pub(crate) const fn new(env: &'static str) -> Switch {
        Switch::with(env, true)
    }

    /// Off unless the variable is `1`.
    pub(crate) const fn opt_in(env: &'static str) -> Switch {
        Switch::with(env, false)
    }

    const fn with(env: &'static str, default: bool) -> Switch {
        Switch {
            env,
            default,
            on: AtomicU8::new(0),
            #[cfg(test)]
            force: AtomicU8::new(0),
        }
    }

    #[inline]
    pub(crate) fn on(&self) -> bool {
        #[cfg(test)]
        match self.force.load(Relaxed) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        match self.on.load(Relaxed) {
            1 => false,
            2 => true,
            _ => self.init(),
        }
    }

    #[cold]
    fn init(&self) -> bool {
        let on = std::env::var_os(self.env).map_or(self.default, |v| if self.default { v != "0" } else { v == "1" });
        self.on.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
}
