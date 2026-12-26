//! Keeps the kernel from looking for huge pages for this process (`VICTORY_NO_THP`, Linux only).
//!
//! With `transparent_hugepage/enabled = always` every large anonymous mapping asks for 2 MiB pages, and our own advice on
//! the title's memory asks for more. On a machine short of memory almost none are given (0.1 of 13 GiB, w361), but each
//! refusal sets the kernel compacting. It then tries to move the title's pages, which the graphics driver has pinned: it
//! unmaps each one, interrupts every core that runs this process to drop its translations, finds the pin and puts the page
//! back. w366 (2026-12-26): 10 k to 300 k such pages a second, ~14 interrupts each, up to 4 M a second, and a fifth of
//! every recording thread's time in the kernel. `docs/status/tlb-shootdowns-2026-12-26.md`.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// Huge pages: as the system says, none, or only where a mapping asked for them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Thp {
    System = 0,
    None = 1,
    /// For `VICTORY_HUGE_TABLES=1`, which advises its own few blocks. Linux 6.18.
    Advised = 2,
}

/// What the kernel took last ([`Thp`] as a number).
static NOW: AtomicU8 = AtomicU8::new(Thp::System as u8);

/// `VICTORY_NO_THP=1`.
fn asked() -> bool {
    std::env::var("VICTORY_NO_THP").is_ok_and(|v| v.trim() == "1")
}

/// What a run with these two switches asks for.
fn wanted(no_thp: bool, huge_tables: bool) -> Thp {
    match (no_thp, huge_tables) {
        (false, _) => Thp::System,
        (true, false) => Thp::None,
        (true, true) => Thp::Advised,
    }
}

/// Follows the variable. Before the title's memory is made; children inherit it.
pub fn init() {
    if asked() {
        set(wanted(true, crate::huge::enabled()));
    }
}

/// The in-run A/B's flip: `None` gives the variable its say back.
pub(crate) fn flip(on: Option<bool>) {
    set(wanted(on.unwrap_or_else(asked), crate::huge::enabled()));
}

/// Whether this module's callers should leave out their huge-page advice on the title's memory.
pub fn refused() -> bool {
    NOW.load(Relaxed) != Thp::System as u8
}

/// Sets the state for the whole process, every mapping there is and will be; false when the kernel does not know it.
/// Pages that are huge already stay so.
pub fn set(to: Thp) -> bool {
    let done = tell_kernel(to);
    if done {
        NOW.store(to as u8, Relaxed);
    }
    done
}

#[cfg(target_os = "linux")]
fn tell_kernel(to: Thp) -> bool {
    /// `linux/prctl.h`.
    const PR_THP_DISABLE_EXCEPT_ADVISED: libc::c_ulong = 1 << 1;
    let (disable, flags) = match to {
        Thp::System => (0, 0),
        Thp::None => (1, 0),
        Thp::Advised => (1, PR_THP_DISABLE_EXCEPT_ADVISED),
    };
    let zero: libc::c_ulong = 0;
    // SAFETY: no pointers; unused arguments are zero as the call demands.
    unsafe { libc::prctl(libc::PR_SET_THP_DISABLE, disable as libc::c_ulong, flags, zero, zero) == 0 }
}

#[cfg(not(target_os = "linux"))]
fn tell_kernel(_: Thp) -> bool {
    false
}

/// Counters for the run's JSON file.
pub fn fields() -> Vec<(String, u64)> {
    vec![("thp.state".to_owned(), u64::from(NOW.load(Relaxed)))]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tables_keep_their_advice() {
        assert_eq!(wanted(false, true), Thp::System);
        assert_eq!(wanted(true, false), Thp::None);
        assert_eq!(wanted(true, true), Thp::Advised);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_kernel_takes_it_and_gives_it_back() {
        // SAFETY: no pointers.
        let kernel = || unsafe { libc::prctl(libc::PR_GET_THP_DISABLE, 0, 0, 0, 0) };
        let before = kernel();
        assert!(set(Thp::None));
        assert_eq!(kernel(), 1);
        assert!(refused());
        assert!(set(Thp::System));
        assert_eq!(kernel(), 0);
        assert!(!refused());
        if before == 1 {
            set(Thp::None);
        }
    }
}
