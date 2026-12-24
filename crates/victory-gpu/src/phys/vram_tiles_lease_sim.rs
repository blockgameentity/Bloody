//! A model of the promoter, `keep_whole` and the CPU over overlapping views, with and without leases. The registry, the hold planner, the cause
//! and the lease book are the real ones; which views exist, how long they are used and what the CPU writes is made up (the shape of w237/w241:
//! most held views never come back, most fallbacks are for a neighbour's sake). It ranks the rules; it is no forecast of a run's bytes.

use super::super::super::backoff;
use super::super::super::cause::{Cause, fold, hold_until};
use super::super::super::mixedq::{Seen, plan_backoff};
use super::*;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Rule {
    /// Holds run to their planned end.
    Old,
    /// Frames of the first lease.
    Lease(u64),
    /// And used neighbours join a fallback.
    LeaseJoin(u64),
    /// `LeaseJoin(180)` with `VICTORY_MIXED_HOST_VIEW`: a mixed view reads host memory and its tiles stay, when all of them are clean. `.0` % of
    /// the 32-page stretches hold GPU-writable or GPU-written pages, whose views fall back as before (w242: 61 % of the fallback tiles).
    HostView(u64),
    /// No quarantine: the tiles hold as long as their cause.
    CauseOnly,
}

impl Rule {
    fn lease(self) -> Option<(u64, bool)> {
        match self {
            Rule::Lease(n) => Some((n, false)),
            Rule::LeaseJoin(n) => Some((n, true)),
            Rule::HostView(_) => Some((180, true)),
            Rule::Old | Rule::CauseOnly => None,
        }
    }

    /// Whether a mixed view over tile `page` is granted it.
    fn clean(self, page: u64) -> bool {
        let block = (page / 32 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
        matches!(self, Rule::HostView(dirty) if block % 100 >= dirty)
    }
}

/// When a used view renews its lease.
#[derive(Clone, Copy, PartialEq)]
enum Signal {
    /// As the runtime: a host view by the census (1 frame in 16), any view when tiles changed since the last frame (stamped again).
    Runtime,
    /// Never after its fallback: the worst a missing signal can do.
    Lost,
}

struct V {
    pages: std::ops::Range<u64>,
    used: std::ops::Range<u64>,
    /// In use for the first `.0` frames of every `.1` (`.2`: where it starts in them).
    turns: (u64, u64, u64),
    /// The CPU writes this page at these frames.
    writes: Vec<(u64, u64)>,
    seen: Option<Seen>,
}

impl V {
    fn in_use(&self, now: u64) -> bool {
        let (on, all, at) = self.turns;
        self.used.contains(&now) && (now + at) % all < on
    }
}

/// What the made-up world does.
#[derive(Clone, Copy, PartialEq)]
enum World {
    /// World views in use all the time; the CPU writes a page of one in 32 of them now and then.
    Quiet,
    /// And a short-lived view every 25 frames over the end of a group, whose first pages the CPU fills while it is new.
    Streamed,
    /// The CPU writes a page of one world view in four every 250 to 600 frames: the views relapse.
    Relapsing,
    /// `Relapsing`, and every view is used in turns: 40 to 160 frames, then not for 70 to 170. w242: half of the views dropped after 64 frames
    /// came back inside their hold.
    Returning,
}

#[derive(Default, Debug)]
struct Out {
    /// Pages of used views read from the host, summed over frames.
    host: u64,
    reads: u64,
    fallbacks: u64,
    collateral: u64,
    demoted: u64,
    promoted: u64,
    /// Mixed views read from the host over their tiles, frames of them.
    served: u64,
    /// The most often one page went to the host.
    worst_page: u64,
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n
    }
}

/// `chains` groups of four world views, each view sharing its last page with the next of its group.
fn world(seed: u64, frames: u64, chains: u64, kind: World) -> Vec<V> {
    let mut r = Rng(seed);
    let mut out = Vec::new();
    let mut ends = Vec::new();
    let mut at = 0;
    for c in 0..chains {
        for i in 0..4 {
            let n = 4 + r.below(24);
            let mut writes = Vec::new();
            let relapses = matches!(kind, World::Relapsing | World::Returning);
            if i == 0 && (c % 8 == 0 || relapses) {
                let period = if relapses { 250 + r.below(350) } else { 700 + r.below(900) };
                writes = (1..frames / period).map(|k| (k * period, at + 1)).collect();
            }
            let turns = if kind == World::Returning {
                let on = 40 + r.below(120);
                let all = on + 70 + r.below(100);
                (on, all, r.below(all))
            } else {
                (1, 1, 0)
            };
            out.push(V { pages: at..at + n, used: 0..frames, turns, writes, seen: None });
            at += n - 1;
        }
        ends.push(at);
        at += 9; // room for a streamed view past the group's last page
    }
    if kind == World::Streamed {
        for t in (100..frames).step_by(25) {
            let end = ends[r.below(chains) as usize];
            let life = 20 + r.below(100);
            let writes = (0..1 + r.below(2)).map(|k| (t + 9 + k * 11, end + r.below(2))).collect();
            out.push(V { pages: end..end + 3 + r.below(6), used: t..t + life, turns: (1, 1, 0), writes, seen: None });
        }
    }
    out
}

fn run(mut views: Vec<V>, frames: u64, rule: Rule, signal: Signal) -> Out {
    let (l, mut reg, mut o) = (Leases::new(), Reg::default(), Out::default());
    let mut born: FxHashMap<PageKey, u64> = FxHashMap::default();
    let mut changed = true;
    let mut homes: FxHashMap<PageKey, u64> = FxHashMap::default();
    for now in 1..=frames {
        if now % 16 == 0 {
            if let Some((lease, _)) = rule.lease() {
                l.sweep(&mut reg, now, lease, CAP, key_of);
            }
            reg.sweep_quarantine(now);
            reg.has_expired_cooldown(now);
        }
        let used: Vec<usize> = (0..views.len()).filter(|&i| views[i].in_use(now)).collect();
        let was_changed = std::mem::replace(&mut changed, false);
        // The CPU.
        for &i in &used {
            for &(_, p) in views[i].writes.iter().filter(|w| w.0 == now) {
                if reg.get((1, p)).is_some() {
                    let b = born[&(1, p)];
                    backoff::cpu_touch(&mut reg, (1, p), b, now, now - b < 8, (30, 3));
                    reg.mark_cpu_struck((1, p));
                    *homes.entry((1, p)).or_default() += 1;
                    (o.demoted, changed) = (o.demoted + 1, true);
                }
            }
        }
        // The promoter: 96 pages a frame that a used view wants.
        let mut budget = 96;
        for &i in &used {
            for p in views[i].pages.clone() {
                if budget > 0 && reg.get((1, p)).is_none() && !reg.is_host_or_cooling((1, p), now) {
                    reg.insert_tile((1, p), 0, &[va(p)], false);
                    born.insert((1, p), now);
                    (o.promoted, budget, changed) = (o.promoted + 1, budget - 1, true);
                }
            }
        }
        // The stamps.
        for &i in &used {
            let r = views[i].pages.clone();
            let n = r.end - r.start;
            let host = r.clone().filter(|&p| reg.get((1, p)).is_none()).count() as u64;
            if signal == Signal::Runtime && (was_changed || host == n && now % 16 == 0) {
                touch(&l, r.clone(), now);
            }
            o.reads += n;
            if host == 0 {
                continue;
            }
            o.host += n;
            if host == n || !r.clone().any(|p| reg.is_host_or_cooling((1, p), now)) {
                continue; // all host, or a gap the promoter closes next
            }
            if r.clone().all(|p| rule.clean(p) || reg.get((1, p)).is_none()) {
                o.served += 1; // `hostview::grant`: before the cause, the hold and the lease are asked
                continue;
            }
            let missing = r.clone().map(|p| (1, p)).filter(|&k| reg.get(k).is_none());
            let cause = missing.fold(Cause::Other, |c, k| fold(c, &reg, k, now, true));
            let root = !matches!(cause, Cause::Collateral(_));
            let mut until = hold_until(cause, now).unwrap_or(now);
            if root && rule != Rule::CauseOnly {
                let (last, end, repeats) = plan_backoff(views[i].seen, now, 60, 19_200, cause == Cause::Permanent);
                until = until.max(end);
                views[i].seen = Some(Seen { hash: 1, last, repeats, until });
            }
            let mut k = keys(r.clone());
            if let Some(lease) = rule.lease() {
                k.extend(l.admit(va(r.start), n * P, &k, until, root, now, lease));
            }
            let base = if rule.lease().is_none() { hold_until(cause, now).unwrap_or(now) } else { now };
            if rule != Rule::CauseOnly {
                reg.quarantine_pages(&k, until, base, now, CAP);
            }
            for k in k {
                if reg.demote_page_hold(k, until).is_some() {
                    o.demoted += 1;
                    *homes.entry(k).or_default() += 1;
                }
            }
            (o.fallbacks, o.collateral, changed) = (o.fallbacks + 1, o.collateral + u64::from(!root), true);
        }
    }
    o.worst_page = homes.values().copied().max().unwrap_or(0);
    o
}

fn sum(rule: Rule, signal: Signal, chains: u64, kind: World) -> Out {
    const FRAMES: u64 = 3600;
    (1..=3).map(|seed| run(world(seed, FRAMES, chains, kind), FRAMES, rule, signal)).fold(Out::default(), |a, b| Out {
        host: a.host + b.host,
        reads: a.reads + b.reads,
        fallbacks: a.fallbacks + b.fallbacks,
        collateral: a.collateral + b.collateral,
        demoted: a.demoted + b.demoted,
        promoted: a.promoted + b.promoted,
        served: a.served + b.served,
        worst_page: a.worst_page.max(b.worst_page),
    })
}

fn say(what: &str, o: &[(Rule, Out)]) {
    for (rule, o) in o {
        eprintln!(
            "{what:<34} {:<14} host {:5.2} % of page reads | fallbacks {:5} (collateral {:5}) | demoted {:6} | promoted {:6} | served {:6} | a page went home at most {}",
            format!("{rule:?}"),
            100.0 * o.host as f64 / o.reads as f64,
            o.fallbacks,
            o.collateral,
            o.demoted,
            o.promoted,
            o.served,
            o.worst_page
        );
    }
}

#[test]
fn leases_cut_host_reads_and_fallbacks_when_held_views_go_away() {
    let o = [Rule::Old, Rule::Lease(64), Rule::LeaseJoin(64)].map(|r| (r, sum(r, Signal::Runtime, 24, World::Streamed)));
    say("streamed views over world views", &o);
    let [(_, old), (_, lease), (_, join)] = o;
    assert!(lease.host < old.host && join.host < old.host);
    assert!(join.fallbacks < old.fallbacks && join.demoted <= old.demoted + old.demoted / 10);
}

#[test]
fn nothing_gets_worse_when_every_held_view_stays_in_use() {
    for (what, kind) in [("world views only", World::Quiet), ("relapsing world views", World::Relapsing)] {
        let o = [Rule::Old, Rule::LeaseJoin(64)].map(|r| (r, sum(r, Signal::Runtime, 24, kind)));
        say(what, &o);
        let [(_, old), (_, new)] = o;
        assert!(new.fallbacks <= old.fallbacks && new.host <= old.host + old.host / 50, "{new:?} against {old:?}");
    }
}

#[test]
fn a_lost_signal_costs_a_bounded_number_of_fallbacks() {
    let o = [Rule::Old, Rule::LeaseJoin(64)].map(|r| (r, sum(r, Signal::Lost, 24, World::Streamed)));
    say("no use of a view is ever seen", &o);
    let [(_, old), (_, new)] = o;
    assert!(new.fallbacks <= old.fallbacks * 2, "{new:?} against {old:?}");
}

/// The first lease of 64 frames against the default: views that rest for a while are not let go to be taken back.
#[test]
fn returning_views_fall_back_less_with_the_longer_first_lease() {
    let o = [Rule::LeaseJoin(64), Rule::LeaseJoin(120), Rule::LeaseJoin(180), Rule::LeaseJoin(240)].map(|r| (r, sum(r, Signal::Runtime, 24, World::Returning)));
    say("views used in turns", &o);
    assert!(o[2].1.fallbacks < o[0].1.fallbacks && o[2].1.demoted < o[0].1.demoted);
}

/// How the first lease's length trades fallbacks for host reads (printed).
#[test]
fn the_length_of_a_lease() {
    let o = [Rule::LeaseJoin(16), Rule::LeaseJoin(64), Rule::LeaseJoin(180)].map(|r| (r, sum(r, Signal::Runtime, 24, World::Streamed)));
    say("streamed views over world views", &o);
    assert!(o[2].1.fallbacks <= o[0].1.fallbacks);
}

/// `VICTORY_MIXED_HOST_VIEW` off and on: fallback demotions and pages read from the host, by how much of the memory the GPU writes.
#[test]
fn host_views_over_clean_tiles_cut_fallbacks_and_host_reads() {
    for (what, kind) in [("streamed views over world views", World::Streamed), ("relapsing world views", World::Relapsing), ("views used in turns", World::Returning)] {
        // 61 = the default (w242: GPU-writable or written). 13 = `=2` if only the written share stays dirty (w243: 129 written
        // refusals beside 853 GPU-writable ones; an assumption about tiles whose marks were never looked at, not a measurement).
        let rules = [Rule::LeaseJoin(180), Rule::HostView(100), Rule::HostView(61), Rule::HostView(13), Rule::HostView(0)];
        let o = rules.map(|r| (r, sum(r, Signal::Runtime, 24, kind)));
        say(what, &o);
        let [(_, off), (_, none), (_, live), (_, marks), (_, all)] = o;
        assert!(marks.fallbacks < live.fallbacks && marks.host < live.host && marks.demoted < live.demoted, "{marks:?} against {live:?}");
        assert_eq!((none.host, none.fallbacks, none.served), (off.host, off.fallbacks, 0), "nothing clean: nothing changes");
        assert_eq!(all.fallbacks, 0);
        assert!(live.fallbacks < off.fallbacks && live.host < off.host && live.demoted < off.demoted, "{live:?} against {off:?}");
        assert!(all.host < live.host && all.demoted < live.demoted);
    }
}

#[path = "vram_tiles_lease_sim_seam.rs"]
mod seam;
