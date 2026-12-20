//! A shadow's hold on the trap counts of its pages (`VICTORY_SHADOW_TRAP_ONCE`, default on, `=0` = the old
//! unconditional release).
//!
//! **The defect (w140+, guest crashes in `vcruntime140.dll` `memcpy`, found 2026-12-20).** The SIGSEGV handler
//! of `victory_devmem::park::Trap` decides "is this page ours?" from one counter per 2 MiB bucket
//! (`is_watched`): a bucket whose count is 0 answers "not ours" and the title's own write dies as an
//! unhandled access violation. `vram_host::protect` adds one count per 64 KiB granule, `unprotect` takes one
//! away *and floors at 0*, so a holder that releases more than it took steals the counts of every other
//! holder in the same bucket (VRAM tiles' `PROT_NONE` pages, a neighbouring shadow).
//!
//! A shadow released its pages more than once whenever a creation was overtaken by a CPU touch:
//! `abort_creation` (run by every faulting thread: the first one wins the abort, each later one still
//! reached it as `Entry::Abort { first: false }`) and then the creator's own `finish_aborted`. With `k`
//! touching threads that is `k + 1` releases for one `protect`. The title's sequential writer
//! (`+0x75885`, the head of the 2 MiB scratch ranges at `0x7342e..`/`0x7343..`) overtakes a creation on every
//! retry (`bans.rs`, w140), and the 2 MiB shadow shares its head bucket with tile granules of the
//! title's memory below it: all four `vcruntime140` crashes of w140/w143/w146 wrote a page 240-630 KiB
//! below the start of a 2 MiB range whose creation had just been aborted (`shadow-verdict|..|aborted`),
//! inside the bucket its head sits in.
//!
//! **The rule.** The counts are taken in [`Hold::arm`] and given back in [`Hold::release`] at most once, by
//! whoever gets there first; a `release` that comes while `arm` is still protecting waits for it (one lock),
//! so an abort never opens pages the creator is about to trap and never leaves them trapped.

use parking_lot::Mutex;

/// Whether the hold is released once (default) or on every call (`VICTORY_SHADOW_TRAP_ONCE=0`, the old behaviour).
pub(super) fn once() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("VICTORY_SHADOW_TRAP_ONCE").is_none_or(|v| v != "0"))
}

/// Whether this shadow's pages hold trap counts.
#[derive(Default)]
pub(super) struct Hold(Mutex<bool>);

/// Releases that found nothing held (each one was, before w141, a decrement of somebody else's count);
/// `vram_shadow.trap_redundant_releases`.
pub(super) static C_REDUNDANT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Hold {
    /// Takes the counts and protects the pages with `protect` (the counts go first, as `vram_host::protect` does).
    /// A failed `protect` undoes itself, so nothing is held.
    pub(super) fn arm(&self, protect: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
        let mut held = self.0.lock();
        protect()?;
        *held = true;
        Ok(())
    }

    /// Gives the counts back with `unprotect`: once per `arm`. Answers whether `unprotect` ran.
    pub(super) fn release(&self, unprotect: impl FnOnce()) -> bool {
        self.release_with(once(), unprotect)
    }

    /// [`Hold::release`] with the switch given (the tests run both).
    pub(super) fn release_with(&self, once: bool, unprotect: impl FnOnce()) -> bool {
        let mut held = self.0.lock();
        if *held || !once {
            *held = false;
            unprotect();
            return true;
        }
        C_REDUNDANT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        false
    }

    #[cfg(test)]
    pub(super) fn is_held(&self) -> bool {
        *self.0.lock()
    }
}

#[cfg(test)]
#[path = "tests_hold.rs"]
mod tests;
