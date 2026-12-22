//! A runtime switch of a recording-hook cut: the variable is read once, `0` is the old path.

use std::sync::OnceLock;

pub(crate) struct Switch {
    env: &'static str,
    on: OnceLock<bool>,
    /// Test hook: 0 = the variable decides, 1 = on, 2 = off (an A/B in one process).
    #[cfg(test)]
    pub(crate) force: std::sync::atomic::AtomicU8,
}

impl Switch {
    pub(crate) const fn new(env: &'static str) -> Switch {
        Switch {
            env,
            on: OnceLock::new(),
            #[cfg(test)]
            force: std::sync::atomic::AtomicU8::new(0),
        }
    }

    #[inline]
    pub(crate) fn on(&self) -> bool {
        #[cfg(test)]
        match self.force.load(std::sync::atomic::Ordering::Relaxed) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        *self.on.get_or_init(|| std::env::var_os(self.env).is_none_or(|v| v != "0"))
    }
}
