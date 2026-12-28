//! A runtime switch of a recording-hook cut: the variable is read once, `0` is the old path. [`Switch::opt_in`] is on
//! only with `=1`.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use victory_core::ab::live::{self, Live};

pub(crate) struct Switch {
    env: &'static str,
    /// On without the variable.
    default: bool,
    on: AtomicU8,
    /// Its in-run A/B override.
    live: Option<Live>,
    /// Test hook: 0 = the variable decides, 1 = on, 2 = off (an A/B in one process).
    #[cfg(test)]
    pub(crate) force: AtomicU8,
}

/// Default ON (`VICTORY_BIND_DESC_FAST=0` disables): fast paths for `set_pipeline` (`.key`, `.books`,
/// `.delta`) and `descriptor.{create,copy}`.
pub(crate) static BIND_DESC_FAST: Switch = Switch::new("VICTORY_BIND_DESC_FAST");

/// `VICTORY_TEX_PREP_SMOOTH=1`: no lost hints, no chunk import and no compiler under a texture (`target::prep`,
/// `phys::ahead`, `gpu_detile::ready`), and the bake witness compares a copy with its source.
pub(crate) static TEX_PREP_SMOOTH: Switch = Switch::opt_in("VICTORY_TEX_PREP_SMOOTH");

impl Switch {
    pub(crate) const fn new(env: &'static str) -> Switch {
        Switch::with(env, true)
    }

    /// Off unless the variable is `1`.
    pub(crate) const fn opt_in(env: &'static str) -> Switch {
        Switch::with(env, false)
    }

    /// The in-run A/B may flip it (`victory_core::ab::live`).
    pub(crate) const fn flippable(self, live: Live) -> Switch {
        Switch { live: Some(live), ..self }
    }

    const fn with(env: &'static str, default: bool) -> Switch {
        Switch {
            env,
            default,
            on: AtomicU8::new(0),
            live: None,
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
        if let Some(on) = self.live.and_then(live::get) {
            return on;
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
