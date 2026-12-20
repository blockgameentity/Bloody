//! Episodes and who held the lock in them: pure attribution over synthetic or real samples.
//!
//! [`Tracker::tick`] takes one sample of every thread. A thread asleep in an address-space lock function is a *waiter*;
//! while any exists an [`Episode`] is open. Every other thread is classified ([`classify`]):
//!
//! | thread | role |
//! |---|---|
//! | running (`R`) inside a tagged section of ours | holder, named by the op (`import.alloc`) |
//! | asleep (`S`/`D`) inside a tagged section, in a wait that is not idle (an ioctl, I/O) | holder, named by the op |
//! | untagged, asleep in a syscall that takes the lock (`mprotect`, `madvise`, `process_vm_*`) outside an idle wait | holder, `sys:<name>` |
//! | untagged, `D` in a kernel function that is not the lock or an idle wait (file I/O under a fault) | holder, `D:<wchan>` |
//! | tagged but parked in a futex / poll / timer | parked: holds nothing |
//! | untagged `R` | running, unknown: counted, not named |
//!
//! A holder's consecutive samples fold into one [`HolderRun`] (the time the thread was inside, centred on its samples).

use std::collections::HashMap;

use super::Op;
use super::parse::{Sys, Thread, is_idle_wchan, is_lock_wchan, syscall_name, takes_mmap_lock};

/// Samples in a row without a waiter that close an episode.
pub const CLOSE_QUIET_TICKS: u32 = 3;
/// An episode is cut here (and a new one opens at once if the convoy is still there).
pub const MAX_EPISODE_US: u64 = 10_000_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Role {
    Waiter,
    Holder(String),
    Parked,
    Running,
}

pub fn classify(t: &Thread) -> Role {
    let asleep = matches!(t.state, b'S' | b'D');
    if asleep && is_lock_wchan(&t.wchan) {
        return Role::Waiter;
    }
    let tagged = t.op != Op::None;
    match t.state {
        b'R' if tagged => Role::Holder(t.op.name().to_owned()),
        b'R' => Role::Running,
        b'S' | b'D' => {
            let idle = is_idle_wchan(&t.wchan);
            match (&t.sys, tagged) {
                (_, true) if !idle => Role::Holder(t.op.name().to_owned()),
                (Sys::Call { nr, .. }, false) if takes_mmap_lock(*nr) && !idle => Role::Holder(format!("sys:{}", syscall_name(*nr))),
                _ if t.state == b'D' && !idle && !t.wchan.is_empty() && !tagged => Role::Holder(format!("D:{}", t.wchan)),
                _ => Role::Parked,
            }
        }
        _ => Role::Parked,
    }
}

/// A thread that sat in one lock function over the episode, summed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Waiter {
    pub tid: u32,
    pub name: String,
    pub wchan: String,
    /// The op of ours it was inside (the last seen), `Op::None` when none.
    pub op: Op,
    /// Its blocked syscall at the last sample (`mprotect(0x..,0x..,0x0)`).
    pub sys: String,
    pub us: u64,
    pub samples: u32,
}

/// One stretch of one thread inside a lock-taking section while others queued.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HolderRun {
    pub tid: u32,
    pub name: String,
    pub kind: String,
    pub state: u8,
    pub sys: String,
    pub pc: u64,
    pub begin_us: u64,
    pub end_us: u64,
    pub samples: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Episode {
    pub id: u32,
    pub begin_us: u64,
    pub end_us: u64,
    pub ticks: u32,
    pub waiters: Vec<Waiter>,
    pub holders: Vec<HolderRun>,
    /// The most untagged running threads in one sample: holders the tags cannot name.
    pub running: u32,
}

impl Episode {
    pub fn us(&self) -> u64 {
        self.end_us.saturating_sub(self.begin_us)
    }

    /// Holder time by kind and thread, biggest first: `(kind, thread, us, runs)`.
    pub fn by_holder(&self) -> Vec<(String, String, u64, usize)> {
        let mut m: HashMap<(String, String), (u64, usize)> = HashMap::new();
        for h in &self.holders {
            let e = m.entry((h.kind.clone(), h.name.clone())).or_default();
            e.0 += h.end_us.saturating_sub(h.begin_us);
            e.1 += 1;
        }
        let mut v: Vec<_> = m.into_iter().map(|((k, n), (us, runs))| (k, n, us, runs)).collect();
        v.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)).then_with(|| a.1.cmp(&b.1)));
        v
    }
}

struct Open {
    ep: Episode,
    runs: HashMap<u32, HolderRun>,
    waiters: HashMap<(u32, String), Waiter>,
    last_waiter_us: u64,
    quiet: u32,
}

/// Feeds samples, returns finished episodes.
pub struct Tracker {
    open: Option<Open>,
    next_id: u32,
    prev_us: Option<u64>,
    /// The period a first sample is credited with.
    nominal_us: u64,
}

impl Tracker {
    pub fn new(nominal_us: u64) -> Tracker {
        Tracker { open: None, next_id: 1, prev_us: None, nominal_us }
    }

    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    pub fn open_id(&self) -> Option<u32> {
        self.open.as_ref().map(|o| o.ep.id)
    }

    /// One sample of every thread at `t_us`. Returns the episode this sample closed, if any.
    pub fn tick(&mut self, t_us: u64, threads: &[Thread]) -> Option<Episode> {
        let dt = match (self.open.is_some(), self.prev_us) {
            (true, Some(p)) => t_us.saturating_sub(p).max(1),
            _ => self.nominal_us,
        };
        self.prev_us = Some(t_us);
        let roles: Vec<Role> = threads.iter().map(classify).collect();
        let any_waiter = roles.contains(&Role::Waiter);
        if self.open.is_none() {
            if !any_waiter {
                return None;
            }
            let id = self.next_id;
            self.next_id += 1;
            let ep = Episode { id, begin_us: t_us.saturating_sub(dt / 2), ..Episode::default() };
            self.open = Some(Open { ep, runs: HashMap::new(), waiters: HashMap::new(), last_waiter_us: t_us, quiet: 0 });
        }
        let o = self.open.as_mut().expect("opened above");
        o.ep.ticks += 1;
        o.quiet = if any_waiter { 0 } else { o.quiet + 1 };
        if any_waiter {
            o.last_waiter_us = t_us;
        }
        let mut running = 0;
        let mut seen: Vec<u32> = Vec::new();
        for (t, role) in threads.iter().zip(&roles) {
            match role {
                Role::Waiter => {
                    let w = o.waiters.entry((t.tid, t.wchan.clone())).or_insert_with(|| Waiter { tid: t.tid, name: t.name.clone(), wchan: t.wchan.clone(), op: t.op, sys: String::new(), us: 0, samples: 0 });
                    w.us += dt;
                    w.samples += 1;
                    w.op = t.op;
                    w.sys = t.sys.text();
                }
                Role::Holder(kind) => {
                    seen.push(t.tid);
                    let same = o.runs.get(&t.tid).is_some_and(|r| &r.kind == kind);
                    if !same {
                        if let Some(done) = o.runs.remove(&t.tid) {
                            o.ep.holders.push(done);
                        }
                        o.runs.insert(t.tid, HolderRun { tid: t.tid, name: t.name.clone(), kind: kind.clone(), state: t.state, sys: t.sys.text(), pc: t.sys.pc(), begin_us: t_us.saturating_sub(dt / 2), end_us: 0, samples: 0 });
                    }
                    let r = o.runs.get_mut(&t.tid).expect("inserted above");
                    r.samples += 1;
                    r.end_us = t_us + dt / 2;
                    if r.pc == 0 {
                        r.pc = t.sys.pc();
                    }
                    if r.sys == "running" || r.sys == "?" {
                        r.sys = t.sys.text();
                    }
                }
                Role::Running => running += 1,
                Role::Parked => {}
            }
        }
        o.ep.running = o.ep.running.max(running);
        let gone: Vec<u32> = o.runs.keys().copied().filter(|k| !seen.contains(k)).collect();
        for k in gone {
            if let Some(done) = o.runs.remove(&k) {
                o.ep.holders.push(done);
            }
        }
        let too_long = t_us.saturating_sub(o.ep.begin_us) >= MAX_EPISODE_US;
        if o.quiet >= CLOSE_QUIET_TICKS || too_long { self.close() } else { None }
    }

    /// Closes the open episode now (the sampler ends).
    pub fn close(&mut self) -> Option<Episode> {
        let mut o = self.open.take()?;
        let end = o.last_waiter_us + self.nominal_us / 2;
        o.ep.end_us = end.max(o.ep.begin_us);
        o.ep.holders.extend(o.runs.drain().map(|(_, r)| r));
        // A holder only matters while somebody queued: clip to the episode, drop what began after it.
        let (begin, end) = (o.ep.begin_us, o.ep.end_us);
        o.ep.holders.retain(|h| h.begin_us < end && h.end_us > begin);
        for h in &mut o.ep.holders {
            h.begin_us = h.begin_us.max(begin);
            h.end_us = h.end_us.min(end);
        }
        o.ep.holders.sort_by_key(|h| (h.begin_us, h.tid));
        o.ep.waiters = o.waiters.into_values().collect();
        o.ep.waiters.sort_by(|a, b| b.us.cmp(&a.us).then_with(|| a.tid.cmp(&b.tid)));
        Some(o.ep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000;

    fn th(tid: u32, name: &str, state: u8, wchan: &str, sys: Sys, op: Op) -> Thread {
        Thread::new(tid, name, state, wchan, sys, op)
    }

    fn writer(tid: u32) -> Thread {
        th(tid, "guest-1", b'D', "vm_mmap_pgoff", parse_call(9), Op::XmemMap)
    }

    fn parse_call(nr: i64) -> Sys {
        Sys::Call { nr, args: [0x7f00_0000_0000, 0x10000, 0, 0, 0, 0], sp: 1, pc: 0x1400_0000 }
    }

    fn futex(tid: u32) -> Thread {
        th(tid, "idle", b'S', "futex_do_wait", parse_call(202), Op::None)
    }

    #[test]
    fn roles_follow_state_wchan_syscall_and_tag() {
        assert_eq!(classify(&writer(1)), Role::Waiter);
        assert_eq!(classify(&th(2, "a", b'S', "rwsem_down_read_slowpath", Sys::Unknown, Op::None)), Role::Waiter);
        assert_eq!(classify(&th(3, "a", b'R', "", Sys::Running, Op::ImportAlloc)), Role::Holder("import.alloc".into()));
        assert_eq!(classify(&th(4, "a", b'R', "", Sys::Running, Op::None)), Role::Running);
        assert_eq!(classify(&futex(5)), Role::Parked);
        // Tagged, parked on our own futex: holds nothing.
        assert_eq!(classify(&th(6, "a", b'S', "futex_do_wait", parse_call(202), Op::ImportAlloc)), Role::Parked);
        // Tagged, asleep in a driver wait: a non-lock wait inside the op.
        assert_eq!(classify(&th(7, "a", b'S', "os_wait_driver", Sys::Unknown, Op::ImportAlloc)), Role::Holder("import.alloc".into()));
        // Untagged in a lock-taking syscall with a non-idle wait.
        assert_eq!(classify(&th(8, "a", b'S', "msleep_x", parse_call(28), Op::None)), Role::Holder("sys:madvise".into()));
        // Untagged uninterruptible file I/O.
        assert_eq!(classify(&th(9, "a", b'D', "io_schedule", Sys::User { sp: 1, pc: 2 }, Op::None)), Role::Holder("D:io_schedule".into()));
        assert_eq!(classify(&th(10, "a", b'Z', "", Sys::Unknown, Op::None)), Role::Parked);
    }

    #[test]
    fn a_populate_holder_is_named_while_the_writer_and_reader_queue() {
        let mut t = Tracker::new(MS);
        let holder = |us: u64| th(10, "tex-make-1", b'R', "", Sys::Running, if us < 90 * MS { Op::ImportPrefault } else { Op::None });
        let reader = th(12, "guest-23", b'D', "rwsem_down_read_slowpath", parse_call(310), Op::ProcessVm);
        assert!(t.tick(1_000_000, &[futex(1), holder(0)]).is_none(), "no waiter, no episode");
        assert!(!t.is_open());
        let mut ep = None;
        for i in 0..120u64 {
            let now = 1_001_000 + i * MS;
            let ths = if i < 100 { vec![futex(1), holder(i * MS), writer(11), reader.clone()] } else { vec![futex(1), holder(i * MS)] };
            if let Some(e) = t.tick(now, &ths) {
                ep = Some(e);
                break;
            }
        }
        let ep = ep.expect("three quiet samples close it");
        assert_eq!(ep.id, 1);
        assert_eq!(ep.ticks, 103);
        assert!((99_000..=101_000).contains(&ep.us()), "{}", ep.us());
        assert_eq!(ep.waiters.len(), 2);
        assert_eq!(ep.waiters[0].wchan.len() > 0, true);
        let by = ep.by_holder();
        assert_eq!((by[0].0.as_str(), by[0].1.as_str()), ("import.prefault", "tex-make-1"), "{by:?}");
        assert!((89_000..=91_000).contains(&by[0].2), "{by:?}");
        // The queued threads are waiters, never holders.
        assert!(ep.holders.iter().all(|h| h.tid == 10), "{:?}", ep.holders);
    }

    #[test]
    fn an_untagged_running_thread_is_counted_not_named() {
        let mut t = Tracker::new(MS);
        let run = |tid| th(tid, "w", b'R', "", Sys::Running, Op::None);
        let mut ep = None;
        for i in 0..6u64 {
            let ths = if i < 3 { vec![writer(1), run(2), run(3)] } else { vec![run(2)] };
            ep = ep.or(t.tick(i * MS, &ths));
        }
        let ep = ep.expect("closed");
        assert!(ep.holders.is_empty());
        assert_eq!(ep.running, 2);
    }

    #[test]
    fn a_holder_run_splits_when_the_kind_changes_and_after_the_episode_is_clipped() {
        let mut t = Tracker::new(MS);
        let mut ep = None;
        for i in 0..12u64 {
            let op = if i < 4 { Op::ImportPin } else { Op::ImportAlloc };
            let mut ths = vec![th(5, "tex-make-0", b'R', "", Sys::Running, op)];
            if i < 6 {
                ths.push(writer(1));
            }
            ep = ep.or(t.tick(i * MS, &ths));
        }
        let ep = ep.expect("closed");
        let kinds: Vec<&str> = ep.holders.iter().map(|h| h.kind.as_str()).collect();
        assert_eq!(kinds, ["import.pin", "import.alloc"], "{:?}", ep.holders);
        // The alloc run is clipped to the episode (waiters ended at sample 5), not the 12 ms the thread stayed in.
        assert!(ep.holders[1].end_us <= ep.end_us && ep.end_us <= 5_600, "{ep:?}");
    }

    #[test]
    fn an_episode_that_runs_too_long_is_cut_and_reopens() {
        let mut t = Tracker::new(MS);
        let mut closed = 0;
        for i in 0..30u64 {
            if t.tick(i * (MAX_EPISODE_US / 10), &[writer(1)]).is_some() {
                closed += 1;
            }
        }
        assert!((2..=3).contains(&closed), "{closed}");
    }
}
