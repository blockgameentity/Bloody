//! Keeps the kernel from looking for huge pages for this process (`VICTORY_NO_THP`, Linux only).
//!
//! With `transparent_hugepage/enabled = always` the first touch of every 2 MiB of anonymous memory asks for a huge page, and our
//! own advice on the title's memory asks harder. On a machine short of memory almost none is given, but a refusal may wake
//! `kcompactd`, and for advised memory the faulting thread compacts by itself. It then tries to move the title's pages, which the
//! graphics driver has pinned: it unmaps each one, interrupts every core that runs this process to drop its translations,
//! finds the pin and puts the page back. The kernel skips a pinned page beforehand only where it is anonymous; the title's
//! are shared (memfd), so they are tried every time. w366 (2026-12-26): 10 k to 300 k such pages a second, ~14 interrupts each.
//!
//! * unset, `0`: the system's rule for the whole run. `1`: nothing is asked from the start.
//! * `world`: the boot asks as the system says, and what it got stays; from the first world frame on nothing is asked. In
//!   w417's world 93 to 256 requests a second were refused and next to none granted, so there is little to lose.
//!
//! Other programs ask just as well, and this cannot stop those.
//! `docs/status/tlb-shootdowns-2026-12-26.md`.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};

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

/// What `VICTORY_NO_THP` says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    Never,
    World,
    Always,
}

fn rule(value: Option<&str>) -> Rule {
    match value.map(str::trim) {
        Some("1") => Rule::Always,
        Some("world") => Rule::World,
        _ => Rule::Never,
    }
}

fn asked() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| rule(std::env::var("VICTORY_NO_THP").ok().as_deref()))
}

/// The first world frame was presented.
static WORLD: AtomicBool = AtomicBool::new(false);
/// Draws recorded up to the present before.
static DRAWS: AtomicU64 = AtomicU64::new(0);

/// Whether the variable wants no huge pages now.
fn due(rule: Rule, world: bool) -> bool {
    rule == Rule::Always || (rule == Rule::World && world)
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
    if due(asked(), false) {
        set(wanted(true, crate::huge::enabled()));
    }
}

/// Every present until the world is there: `draws_ever` = draws recorded since the start.
pub fn on_present(draws_ever: impl FnOnce() -> u64) {
    present_under(asked(), draws_ever);
}

fn present_under(rule: Rule, draws_ever: impl FnOnce() -> u64) {
    if rule != Rule::World || WORLD.load(Relaxed) {
        return;
    }
    let now = draws_ever();
    if now.saturating_sub(DRAWS.swap(now, Relaxed)) < crate::world_clock::WORLD_DRAWS || WORLD.swap(true, Relaxed) {
        return;
    }
    let to = wanted(true, crate::huge::enabled());
    let done = set(to);
    tracing::info!(done, state = ?to, "huge pages: the world is there, no more are asked for (VICTORY_NO_THP=world)");
}

/// The in-run A/B's flip: `None` gives the variable its say back.
pub(crate) fn flip(on: Option<bool>) {
    flip_under(asked(), on);
}

fn flip_under(rule: Rule, on: Option<bool>) {
    let on = on.unwrap_or_else(|| due(rule, WORLD.load(Relaxed)));
    set(wanted(on, crate::huge::enabled()));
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

    #[test]
    fn the_boot_asks_and_the_world_does_not() {
        assert_eq!([rule(None), rule(Some("world")), rule(Some("0")), rule(Some(" 1 "))], [Rule::Never, Rule::World, Rule::Never, Rule::Always]);
        assert_eq!([due(Rule::World, false), due(Rule::World, true)], [false, true]);
        assert_eq!([due(Rule::Never, true), due(Rule::Always, false)], [false, true]);
    }

    /// Menus draw a few calls a frame; the first frame with hundreds ends the asking, once.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_first_world_frame_ends_the_asking() {
        // SAFETY: no pointers.
        let kernel = || unsafe { libc::prctl(libc::PR_GET_THP_DISABLE, 0, 0, 0, 0) };
        let _one = KERNEL.lock();
        set(Thp::System);
        for total in [17, 34, 34 + crate::world_clock::WORLD_DRAWS - 1] {
            present_under(Rule::World, || total);
            assert_eq!(kernel(), 0, "{total}");
        }
        present_under(Rule::Never, || panic!("switched off, nothing is counted"));
        present_under(Rule::World, || 5_000);
        assert_ne!(kernel(), 0);
        present_under(Rule::World, || panic!("the draws are not counted again"));
        // An A/B arm turns it round, and the end of the A/B gives it back.
        flip_under(Rule::World, Some(false));
        assert_eq!(kernel(), 0);
        flip_under(Rule::World, None);
        assert_ne!(kernel(), 0);
        set(Thp::System);
    }

    /// The process-wide word: one test at a time.
    #[cfg(target_os = "linux")]
    static KERNEL: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

    #[cfg(target_os = "linux")]
    #[test]
    fn the_kernel_takes_it_and_gives_it_back() {
        // SAFETY: no pointers.
        let kernel = || unsafe { libc::prctl(libc::PR_GET_THP_DISABLE, 0, 0, 0, 0) };
        let _one = KERNEL.lock();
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
