//! Where the DirectStorage threads may run on a hybrid CPU (`VICTORY_DSTORAGE_CPUS`).
//!
//! A thread starts with the CPU mask of the thread that made it. The DirectStorage pool and its
//! submit threads are made on a guest thread, and guest threads are pinned to the P cores
//! (`guest_pin`), so every worker that reads and decodes streamed data is held on the P cores,
//! beside the frame's critical path, while the E cores have room (w364: 109-113 % of a core in the
//! heavy stretches, E cores 21 % busy). Commit 102044d97 took their E-core pin away to let them use
//! every core; the inherited mask kept them on the P cores instead.
//!
//! * unset (default): the mask of the thread that made them, as before; with
//!   `VICTORY_DSTORAGE_PIPE=1` the E cores.
//! * `0` or `inherit`: the mask of the thread that made them, whatever the pipe says.
//! * `e`: the E cores only.
//! * `all`: every core.
//!
//! No effect on a CPU without E cores or with `VICTORY_PIN_CORES=0`, and none outside Linux
//! (Windows places these threads by role).

use crate::topology::Topology;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Inherit,
    E,
    All,
}

/// `VICTORY_DSTORAGE_PIPE=1`: DirectStorage reads run on the pipe (`victory-hle`, `portable_pipe`).
pub fn dstorage_pipe() -> bool {
    std::env::var("VICTORY_DSTORAGE_PIPE").is_ok_and(|v| v.trim() == "1")
}

fn parse(v: Option<&str>, pipe: bool) -> Place {
    match v.map(str::trim) {
        None if pipe => Place::E,
        Some(s) if s.eq_ignore_ascii_case("e") => Place::E,
        Some(s) if s.eq_ignore_ascii_case("all") => Place::All,
        _ => Place::Inherit,
    }
}

/// The CPUs for `place`; `None` = leave the mask alone.
pub fn select(place: Place, topo: &Topology) -> Option<Vec<usize>> {
    if topo.e_cores.is_empty() {
        return None;
    }
    match place {
        Place::Inherit => None,
        Place::E => Some(topo.e_cores.clone()),
        Place::All => Some(topo.p_cores.iter().chain(&topo.e_cores).copied().collect()),
    }
}

/// A `cpu_set_t` of 1,024 CPUs as words; CPUs past it are left out.
#[cfg(any(target_os = "linux", test))]
fn mask_of(cpus: &[usize]) -> [u64; 16] {
    let mut mask = [0u64; 16];
    for &c in cpus.iter().filter(|&&c| c < 1024) {
        mask[c / 64] |= 1 << (c % 64);
    }
    mask
}

/// Sets the calling thread's mask to `cpus`; `false` when the kernel refused it.
#[cfg(target_os = "linux")]
fn set_current(cpus: &[usize]) -> bool {
    let mask = mask_of(cpus);
    // SAFETY: 0 names the calling thread; `mask` is 128 bytes, the size given.
    unsafe { libc::sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr().cast()) == 0 }
}

/// The CPUs DirectStorage threads are moved to; `None` = they keep their maker's mask.
pub fn dstorage_cpus() -> Option<&'static [usize]> {
    static CPUS: std::sync::OnceLock<Option<Vec<usize>>> = std::sync::OnceLock::new();
    CPUS.get_or_init(|| {
        let place = parse(std::env::var("VICTORY_DSTORAGE_CPUS").ok().as_deref(), dstorage_pipe());
        if place == Place::Inherit || !cfg!(target_os = "linux") || !crate::topology::enabled() {
            return None;
        }
        let cpus = select(place, crate::topology::host());
        tracing::info!(?place, ?cpus, "VICTORY_DSTORAGE_CPUS: where DirectStorage threads run");
        cpus
    })
    .as_deref()
}

/// Places the calling DirectStorage thread as `VICTORY_DSTORAGE_CPUS` says.
pub fn place_dstorage_thread() {
    #[cfg(target_os = "linux")]
    {
        if let Some(cpus) = dstorage_cpus()
            && !set_current(cpus)
        {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("VICTORY_DSTORAGE_CPUS: the kernel refused the CPU mask"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hybrid() -> Topology {
        Topology { p_cores: (0..16).collect(), e_cores: (16..28).collect() }
    }

    #[test]
    fn only_known_words_move_the_threads() {
        assert_eq!(parse(None, false), Place::Inherit);
        assert_eq!(parse(None, true), Place::E, "the pipe leaves the P cores to the title");
        for v in ["", "0", "inherit", "p", "1"] {
            assert_eq!(parse(Some(v), false), Place::Inherit, "{v}");
            assert_eq!(parse(Some(v), true), Place::Inherit, "{v}");
        }
        assert_eq!(parse(Some(" E "), false), Place::E);
        assert_eq!(parse(Some("all"), true), Place::All);
    }

    #[test]
    fn the_sets_follow_the_topology() {
        let t = hybrid();
        assert_eq!(select(Place::Inherit, &t), None);
        assert_eq!(select(Place::E, &t), Some((16..28).collect()));
        assert_eq!(select(Place::All, &t), Some((0..28).collect()));
        let flat = Topology { p_cores: (0..8).collect(), e_cores: Vec::new() };
        assert_eq!(select(Place::E, &flat), None);
        assert_eq!(select(Place::All, &flat), None);
    }

    #[test]
    fn a_mask_has_the_bit_of_each_cpu_and_drops_those_past_it() {
        let m = mask_of(&[0, 63, 64, 1023, 1024]);
        assert_eq!((m[0], m[1], m[15]), (1 | 1 << 63, 1, 1 << 63));
        assert_eq!(m.iter().map(|w| w.count_ones()).sum::<u32>(), 4);
    }

    /// The defect and the cure: a thread made by a pinned one starts with its mask, and leaves it only when told to.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_thread_made_by_a_pinned_thread_inherits_its_mask_until_placed() {
        fn current() -> Vec<usize> {
            let mut m = [0u64; 16];
            // SAFETY: 0 names the calling thread; `m` is 128 bytes, the size given.
            let r = unsafe { libc::sched_getaffinity(0, std::mem::size_of_val(&m), m.as_mut_ptr().cast()) };
            assert!(r >= 0);
            (0..1024).filter(|&c| m[c / 64] >> (c % 64) & 1 == 1).collect()
        }
        let allowed = current();
        let [first, .., last] = allowed[..] else { return }; // one CPU: nothing to tell apart
        std::thread::spawn(move || {
            assert!(set_current(&[first]));
            std::thread::spawn(move || {
                assert_eq!(current(), [first], "inherited");
                assert!(set_current(&[last]));
                assert_eq!(current(), [last], "placed");
            })
            .join()
            .unwrap();
            assert_eq!(current(), [first], "the maker keeps its own");
        })
        .join()
        .unwrap();
    }
}
