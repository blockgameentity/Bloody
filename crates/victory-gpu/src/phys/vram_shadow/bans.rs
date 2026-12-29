//! Bans that end (`VICTORY_VRAM_SHADOW_RETRY`, default on, `=0` = a ban lasts the run).
//!
//! **The evidence (w138-ab, w139-ab).** A ban was for the run. The title recycles GPU scratch with its CPU now and
//! then (a store into a trapped page, a rewrite of an edge), and that one event kept the range in host memory over
//! PCIe from then on:
//! * w138 side 0 (plain, the pre-adopt build): `CS_Primary_GatherCopy`'s 6 MiB UAV `0x73760bdf00` was `created` at
//!   21:12:37.0, `went home cause=EdgeWrite ban=true` at :38.1 and `banned` at :38.6; its placement went
//!   `tile` -> `host.not_promoted` for the rest of the run, `eed314ce` 8.6 ms/frame (top of the GPU list, 18.7 ms per
//!   dispatch in the busiest window). Side 4 (same build and switches) never saw the edge write (`created`, no
//!   `went home`), the kernel was off the list: the same code, 8.6 ms apart, because one CPU store came or not.
//! * w139 side 0 (adopt build): the 6 MiB UAV stays `tile`, but the 400 KB `bvh_skinning` outputs `0x73aa4cc800` and
//!   `0x73aa468800` were adopted once and went home with `EdgeWrite ban=true` on the second change (the edge was
//!   rewritten in more than [`super::edge::MAX_RUNS`] runs: the title's allocator gave the memory to another
//!   resource), and `0x7343e49a00`/`0x7344049a00` (2 MiB, skinning inputs) went home on a CPU store. Those bans are
//!   right *now*; nothing says they are right 5 s later, when the title has put the memory to another use again.
//!
//! **The rule.** A ban of a range that the GPU keeps writing ends after a cool-down; a range the GPU no longer
//! writes is never proposed again, so the cool-down costs nothing for it. The proposal is the census heat that was
//! always there: a candidate needs `_MIN_HITS` distinct frames and `_DELAY_MS` of sightings (`note_ranges`), so a
//! retry happens only for a range some dispatch still writes every frame. Each further ban of the same range
//! multiplies the cool-down by [`GROWTH`] (the title that stores there again is as likely to store again), and
//! after `VICTORY_VRAM_SHADOW_RETRY_MAX` (4) bans the range is out for the run, as before. A ban that says "this
//! cannot work" (a copy that did not finish in time, a readback abandoned, a small range a view straddled twice) is
//! never lifted. A retry costs one creation: trapped pages, one GPU idle wait on the shadow worker (not on a title
//! thread), one copy in; the strike count bounds that to 4 per range.
//!
//! Counters `vram_shadow.ban_retried` (creations over a lifted ban), `vram_shadow.ban_lifted`, `vram_shadow.banned` (entries blocking now).

use std::sync::OnceLock;
use std::time::Instant;

/// Each further ban of a range waits this many times longer than the one before.
pub(super) const GROWTH: u64 = 4;
/// Entries kept; past it the expired ones go first.
const KEEP: usize = 1024;

fn knob(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// Whether bans end (`VICTORY_VRAM_SHADOW_RETRY`, anything but `0`).
pub(super) fn retry_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("VICTORY_VRAM_SHADOW_RETRY").map_or(true, |v| v.trim() != "0"))
}

/// The first cool-down (`VICTORY_VRAM_SHADOW_RETRY_MS`, 4000).
pub(super) fn base_ms() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| knob("VICTORY_VRAM_SHADOW_RETRY_MS", 4000))
}

/// Bans of one range before it is out for the run (`VICTORY_VRAM_SHADOW_RETRY_MAX`, 4).
pub(super) fn max_strikes() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| knob("VICTORY_VRAM_SHADOW_RETRY_MAX", 4).max(1) as u32)
}

/// Milliseconds on a clock that starts with the process.
pub(super) fn now_ms() -> u64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Why a range was banned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// The title's CPU changed an edge or read GPU results: may be tried again later, after a cool-down of `base`.
    Soft,
    /// The title's CPU stored into the trapped interior (it recycles the memory, or writes it every frame): counts as two bans, so the
    /// first cool-down is `base * 4` and the second store is for the run.
    Store,
    /// Creation or readback cannot finish for this range: never again.
    Hard,
}

#[derive(Clone, Copy, Debug)]
struct Ban {
    start: u64,
    end: u64,
    /// When the latest ban was made (ms on [`now_ms`]'s clock).
    at: u64,
    /// Bans of this range so far.
    strikes: u32,
    /// Lifted at this time (`u64::MAX` = never).
    until: u64,
    /// A creation went ahead after the ban was lifted (counted once).
    used: bool,
}

/// The ranges that may not be shadowed (now).
#[derive(Default, Debug)]
pub(super) struct Bans {
    list: Vec<Ban>,
    /// Creations that went ahead over a lifted ban.
    pub(super) retried: u64,
}

impl Kind {
    fn weight(self) -> u32 {
        if self == Kind::Store { 2 } else { 1 }
    }
}

/// The cool-down after the `strikes`-th ban: `None` = for the run.
pub(super) fn cooldown_ms(kind: Kind, strikes: u32, retry: bool, base: u64, max: u32) -> Option<u64> {
    if kind == Kind::Hard || !retry || strikes >= max {
        return None;
    }
    Some(base.saturating_mul(GROWTH.saturating_pow(strikes.saturating_sub(1))))
}

/// Faster cool-down curve under `VICTORY_ARGS_SHADOW_SPLIT=1`:
/// - `Kind::Hard`, `!retry`, or `strikes >= max`: still `None` (permanent).
/// - `Kind::Soft`: strike 1 = `SPLIT_SOFT_BASE_MS` (or `SPLIT_GPU_ARGS_BASE_MS` for never-CPU-touched
///   indirect-args ranges), strike 2 = `base`, strike 3 = `base * 4`.
/// - `Kind::Store`: keeps `weight = 2` (so 2nd store is still permanent at strike 4), while
///   shortening the first isolated store cooldown from `base * 4` (16 s) to `base` (4 s).
pub(super) fn split_cooldown_ms(kind: Kind, strikes: u32, retry: bool, base: u64, max: u32, gpu_only_args: bool) -> Option<u64> {
    if kind == Kind::Hard || !retry || strikes >= max {
        return None;
    }
    match kind {
        Kind::Soft if strikes <= 1 => {
            let cap = if gpu_only_args {
                super::args::split::SPLIT_GPU_ARGS_BASE_MS
            } else {
                super::args::split::SPLIT_SOFT_BASE_MS
            };
            Some(base.min(cap).max(1))
        }
        Kind::Soft => Some(base.saturating_mul(GROWTH.saturating_pow(strikes.saturating_sub(2)))),
        Kind::Store if strikes <= 2 => Some(base.max(1)),
        Kind::Store => Some(base.saturating_mul(GROWTH.saturating_pow(strikes.saturating_sub(2)))),
        Kind::Hard => None,
    }
}

impl Bans {
    /// Bans `[start, end)` at `now` (ms). A range overlapping an earlier ban takes its strikes along.
    pub(super) fn add(&mut self, start: u64, end: u64, kind: Kind, now: u64) {
        let split = super::args::split::enabled();
        let gpu_only = if split {
            let gs = super::args::split::classify_range_subpage_at(start, end.saturating_sub(start), now);
            super::args::split::note_ban_classification(gs);
            if kind != Kind::Soft && gs == super::args::split::GranuleSplit::ExactArgs {
                super::args::split::mark_cpu_touched(start, end);
            }
            kind == Kind::Soft
                && gs == super::args::split::GranuleSplit::ExactArgs
                && super::args::split::is_gpu_only_args(start, end, now)
        } else {
            false
        };
        self.add_with_split(start, end, kind, now, retry_enabled(), base_ms(), max_strikes(), split, gpu_only);
    }

    #[cfg(test)]
    pub(super) fn add_with(&mut self, start: u64, end: u64, kind: Kind, now: u64, retry: bool, base: u64, max: u32) {
        self.add_with_split(start, end, kind, now, retry, base, max, false, false);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn add_with_split(
        &mut self,
        start: u64,
        end: u64,
        kind: Kind,
        now: u64,
        retry: bool,
        base: u64,
        max: u32,
        split: bool,
        gpu_only_args: bool,
    ) {
        if start >= end {
            return;
        }
        let w = kind.weight();
        if !split {
            let (mut lo, mut hi, mut strikes, mut forever) = (start, end, w, false);
            self.list.retain(|b| {
                if b.start < end && start < b.end {
                    strikes = strikes.max(b.strikes + w);
                    forever |= b.until == u64::MAX;
                    lo = lo.min(b.start);
                    hi = hi.max(b.end);
                    false
                } else {
                    true
                }
            });
            let until = if forever { u64::MAX } else { cooldown_ms(kind, strikes, retry, base, max).map_or(u64::MAX, |ms| now.saturating_add(ms)) };
            self.push_bounded(Ban { start: lo, end: hi, at: now, strikes, until, used: false }, now);
            return;
        }
        // Split mode: isolate overlapping wings instead of widening bans across neighbors,
        // decay expired non-Hard strikes after a quiet window, and preserve Hard bans intact.
        if self.list.iter().any(|b| b.until == u64::MAX && b.start <= start && end <= b.end) {
            return;
        }
        let mut remainders: Vec<Ban> = Vec::new();
        let mut hard_spans: Vec<(u64, u64)> = Vec::new();
        let mut strikes = w;
        let quiet_ms = super::args::split::SPLIT_DECAY_QUIET_MS;
        self.list.retain(|b| {
            if !(b.start < end && start < b.end) {
                return true;
            }
            if b.until == u64::MAX {
                if kind == Kind::Hard {
                    return false;
                }
                hard_spans.push((b.start.max(start), b.end.min(end)));
                return true;
            }
            let b_strikes = if b.until <= now && now.saturating_sub(b.until) >= quiet_ms && b.strikes > 0 {
                super::args::split::note_ban_strike_decayed();
                b.strikes - 1
            } else {
                b.strikes
            };
            strikes = strikes.max(b_strikes + w);
            if b.start < start {
                remainders.push(Ban { start: b.start, end: start, ..*b });
            }
            if b.end > end {
                remainders.push(Ban { start: end, end: b.end, ..*b });
            }
            false
        });
        let cd = split_cooldown_ms(kind, strikes, retry, base, max, gpu_only_args);
        if cd.is_some() && kind != Kind::Hard {
            super::args::split::note_ban_fast_cooldown();
        }
        let until = cd.map_or(u64::MAX, |ms| now.saturating_add(ms));
        // Carve out any existing Hard overlap so a Hard ban is never softened or widened onto neighbors.
        let mut new_spans = vec![(start, end)];
        for (h0, h1) in hard_spans {
            let mut next = Vec::with_capacity(new_spans.len() + 1);
            for (s0, s1) in new_spans {
                if h1 <= s0 || s1 <= h0 {
                    next.push((s0, s1));
                } else {
                    if s0 < h0 {
                        next.push((s0, h0));
                    }
                    if h1 < s1 {
                        next.push((h1, s1));
                    }
                }
            }
            new_spans = next;
        }
        let split_count = remainders.len() as u64;
        for r in remainders {
            self.push_bounded(r, now);
        }
        if split_count != 0 {
            super::args::split::note_ban_split_remainders(split_count);
        }
        for (s0, s1) in new_spans {
            self.push_bounded(Ban { start: s0, end: s1, at: now, strikes, until, used: false }, now);
        }
    }

    fn push_bounded(&mut self, ban: Ban, now: u64) {
        if self.list.len() >= KEEP {
            // The oldest lifted one goes; a ban that still blocks stays.
            if let Some(i) = self.list.iter().position(|b| b.until <= now) {
                self.list.swap_remove(i);
            }
        }
        self.list.push(ban);
    }

    /// Whether a ban blocks `[start, end)` at `now`. A lifted one stays on the books (its strikes).
    pub(super) fn blocks(&self, start: u64, end: u64, now: u64) -> bool {
        self.list.iter().any(|b| b.start < end && start < b.end && b.until > now)
    }

    /// A creation over `[start, end)` is going ahead at `now`: counts it when a lifted ban was there.
    pub(super) fn note_creation(&mut self, start: u64, end: u64, now: u64) -> bool {
        let mut lifted = false;
        for b in self.list.iter_mut().filter(|b| b.start < end && start < b.end && b.until <= now && !b.used) {
            b.used = true;
            lifted = true;
        }
        if lifted {
            self.retried += 1;
        }
        lifted
    }

    /// Entries that block now.
    pub(super) fn live(&self, now: u64) -> usize {
        self.list.iter().filter(|b| b.until > now).count()
    }

    /// Entries lifted by `now`.
    pub(super) fn lifted(&self, now: u64) -> usize {
        self.list.len() - self.live(now)
    }

    /// Strikes of the entry over `[start, end)` (0 = none).
    pub(super) fn strikes(&self, start: u64, end: u64) -> u32 {
        self.list.iter().filter(|b| b.start < end && start < b.end).map(|b| b.strikes).max().unwrap_or(0)
    }

    /// Age of the youngest ban over the range, ms.
    #[cfg(test)]
    pub(super) fn age(&self, start: u64, end: u64, now: u64) -> Option<u64> {
        self.list.iter().filter(|b| b.start < end && start < b.end).map(|b| now.saturating_sub(b.at)).min()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: u64 = 0x7000_0000_0000;
    const E: u64 = S + (6 << 20);

    fn add(b: &mut Bans, kind: Kind, now: u64) {
        b.add_with(S, E, kind, now, true, 4000, 4);
    }

    #[test]
    fn a_soft_ban_ends_after_the_cooldown_and_a_hard_one_never() {
        let mut b = Bans::default();
        add(&mut b, Kind::Soft, 1000);
        assert!(b.blocks(S, E, 1000) && b.blocks(S, E, 4999));
        assert!(!b.blocks(S, E, 5000), "4 s later the range may be tried again");
        let mut h = Bans::default();
        add(&mut h, Kind::Hard, 1000);
        assert!(h.blocks(S, E, 10_000_000), "a copy that cannot finish never will");
    }

    #[test]
    fn each_further_ban_of_a_range_waits_four_times_longer_and_the_fourth_is_for_the_run() {
        let mut b = Bans::default();
        let mut t = 0u64;
        let mut waits = Vec::new();
        for _ in 0..3 {
            add(&mut b, Kind::Soft, t);
            let mut w = 0;
            while b.blocks(S, E, t + w) {
                w += 1;
            }
            waits.push(w);
            t += w;
        }
        assert_eq!(waits, vec![4000, 16_000, 64_000]);
        add(&mut b, Kind::Soft, t);
        assert_eq!(b.strikes(S, E), 4);
        assert!(b.blocks(S, E, t + 10_000_000_000), "four strikes: out for the run");
    }

    #[test]
    fn a_ban_of_an_overlapping_range_takes_the_strikes_and_covers_both() {
        let mut b = Bans::default();
        add(&mut b, Kind::Soft, 0);
        b.add_with(S + 4096, E + 4096, Kind::Soft, 5000, true, 4000, 4);
        assert_eq!(b.strikes(S, E), 2);
        assert!(b.blocks(S, E + 4096, 5000 + 15_999));
        assert!(!b.blocks(S, E + 4096, 5000 + 16_000));
        assert!(!b.blocks(E + 8192, E + 16_384, 5000), "a range off both is free");
    }

    #[test]
    fn switched_off_every_ban_is_for_the_run_as_before() {
        let mut b = Bans::default();
        b.add_with(S, E, Kind::Soft, 0, false, 4000, 4);
        assert!(b.blocks(S, E, u64::MAX - 1));
    }

    #[test]
    fn a_creation_over_a_lifted_ban_is_counted_and_keeps_the_strikes() {
        let mut b = Bans::default();
        add(&mut b, Kind::Soft, 0);
        assert!(!b.note_creation(S, E, 1000), "still banned: not a retry");
        assert!(b.note_creation(S, E, 4000));
        assert_eq!((b.retried, b.strikes(S, E), b.live(4000), b.lifted(4000)), (1, 1, 0, 1));
        assert!(!b.note_creation(S, E, 4500), "one retry per lifted ban, not one per creation after it");
        assert_eq!(b.retried, 1);
        add(&mut b, Kind::Soft, 9000);
        assert_eq!(b.strikes(S, E), 2, "the second event of the range waits longer");
        assert_eq!(b.age(S, E, 9500), Some(500));
    }

    #[test]
    fn the_books_do_not_grow_without_bound() {
        let mut b = Bans::default();
        for i in 0..(KEEP as u64 * 2) {
            b.add_with(S + i * (1 << 20), S + i * (1 << 20) + 4096, Kind::Soft, i, true, 1, 4);
        }
        assert!(b.list.len() <= KEEP + 1);
    }

    #[test]
    fn the_cooldown_table() {
        assert_eq!(cooldown_ms(Kind::Soft, 1, true, 4000, 4), Some(4000));
        assert_eq!(cooldown_ms(Kind::Soft, 2, true, 4000, 4), Some(16_000));
        assert_eq!(cooldown_ms(Kind::Soft, 4, true, 4000, 4), None);
        assert_eq!(cooldown_ms(Kind::Hard, 1, true, 4000, 4), None);
        assert_eq!(cooldown_ms(Kind::Soft, 1, false, 4000, 4), None);
    }
}

#[cfg(test)]
mod tests_kinds {
    use super::*;

    const S: u64 = 0x7000_0000_0000;
    const E: u64 = S + (6 << 20);

    fn wait(b: &Bans, from: u64) -> u64 {
        let mut w = 0;
        while b.blocks(S, E, from + w) && w < 1_000_000_000 {
            w += 1000;
        }
        w
    }

    #[test]
    fn a_store_counts_twice_so_the_first_wait_is_sixteen_seconds_and_the_second_store_is_for_the_run() {
        let mut b = Bans::default();
        b.add_with(S, E, Kind::Store, 0, true, 4000, 4);
        assert_eq!((b.strikes(S, E), wait(&b, 0)), (2, 16_000));
        b.add_with(S, E, Kind::Store, 20_000, true, 4000, 4);
        assert_eq!(b.strikes(S, E), 4);
        assert!(wait(&b, 20_000) >= 1_000_000_000, "a title that stores into it twice will again");
    }

    #[test]
    fn an_edge_change_after_a_store_waits_sixty_four_seconds() {
        let mut b = Bans::default();
        b.add_with(S, E, Kind::Store, 0, true, 4000, 4);
        b.add_with(S, E, Kind::Soft, 20_000, true, 4000, 4);
        assert_eq!((b.strikes(S, E), wait(&b, 20_000)), (3, 64_000));
    }

    #[test]
    fn a_hard_ban_is_not_softened_by_a_later_soft_one() {
        let mut b = Bans::default();
        b.add_with(S, E, Kind::Hard, 0, true, 4000, 4);
        b.add_with(S, E, Kind::Soft, 1, true, 4000, 4);
        assert!(b.blocks(S, E, 1_000_000_000));
    }
}
