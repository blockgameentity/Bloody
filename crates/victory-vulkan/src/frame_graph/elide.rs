//! `VICTORY_BARRIER_ELIDE=1`: leave out title barriers another barrier of the
//! same stream already provides (off by default).
//!
//! A global `MemoryScoped` barrier `B` orders the work before it in `B.src`
//! stages before the work after it (this stream and later submissions) in
//! `B.dst` stages, with `B`'s accesses. It is dropped by one of two rules, each
//! relying on a barrier `K` the plan keeps, with no generic (`Memory`) barrier,
//! query, conditional or unknown command between `B` and `K`:
//!
//! - **covered before** (`K` earlier): `K` covers `B` (`K.src ⊇ B.src`,
//!   `K.dst ⊇ B.dst`, both access masks contain `B`'s, meta flags expanded by
//!   [`super::stages`]) and no command between `K` and `B` runs in a stage of
//!   `B.src`. `B`'s first scope then holds only work from before `K`, which `K`
//!   already ordered before every later command in `B.dst`.
//! - **covered after** (`K` later): `K` covers `B` and no command between `B`
//!   and `K` runs in a stage of `B.dst`. `B`'s second scope then holds only work
//!   after `K`, which `K` orders after all of `B`'s first scope (it is before `K`
//!   too, in `K.src`). A barrier another one relies on is never dropped.
//!
//! Stages a command runs in come from [`super::stages::work_stages`], which is
//! conservative (an indirect draw counts compute for the clamp batch, a pass's
//! load/store counts all of graphics, a barrier inside an open pass counts the
//! pass's store). Image barriers are never dropped and never relied on. Earlier
//! submissions count as work in every stage before the stream, later ones as
//! work in every stage after it, so the first and last barriers that matter stay.

use ash::vk::PipelineStageFlags2 as S;

use super::stages::{Scope, work_stages};
use crate::command::Barrier;
use crate::stream::Command;

/// Whether the switch is on (`VICTORY_BARRIER_ELIDE=1`; off by default).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_BARRIER_ELIDE").is_ok_and(|v| v.trim() == "1"))
}

static DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts barrier entries the recorder left out; the first one is logged.
pub fn note_dropped(n: usize) {
    if n == 0 {
        return;
    }
    let before = DROPPED.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
    if before == 0 {
        tracing::info!("VICTORY_BARRIER_ELIDE: leaving out title barriers another barrier already provides");
    }
}

/// Barrier entries left out so far in this process.
pub fn dropped_total() -> u64 {
    DROPPED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Which barrier entries of a stream to leave out.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// `(command index, entry index in that Barrier command)`, sorted.
    pub dropped: Vec<(usize, usize)>,
    /// Global barrier entries looked at (kept + dropped).
    pub judged: usize,
    /// Of `dropped`, how many by the covered-after rule.
    pub by_later: usize,
}

impl Plan {
    /// Whether entry `entry` of the barrier command at `command` stays.
    pub fn keeps(&self, command: usize, entry: usize) -> bool {
        self.dropped.binary_search(&(command, entry)).is_err()
    }

    /// The entries of `barriers` (command `command`) this plan keeps.
    pub fn filter(&self, command: usize, barriers: &[Barrier]) -> Vec<Barrier> {
        barriers.iter().enumerate().filter(|(i, _)| self.keeps(command, *i)).map(|(_, b)| *b).collect()
    }
}

/// The stream as the planner sees it.
#[derive(Clone, Copy, Debug)]
pub(super) enum Event {
    /// Work in these (expanded) stages.
    Work(S),
    /// A global barrier entry; `None` scope = not modelled (kept, relied on by nothing).
    Global { command: usize, entry: usize, scope: Option<Scope> },
    /// Something whose effect on ordering is not modelled: nothing is relied on across it.
    Forget,
}

/// `commands` as events; `enabled(command, index)` says whether the recorder
/// records a command at all (`crate::bisect`).
pub(super) fn events(commands: &[Command], enabled: impl Fn(&Command, usize) -> bool) -> Vec<Event> {
    let store = work_stages(&Command::EndRendering);
    let mut out = Vec::new();
    // Whether a title pass may be open: a barrier or other work then closes it (store ops).
    let mut pass_open = false;
    for (index, command) in commands.iter().enumerate() {
        if !enabled(command, index) {
            continue;
        }
        let Command::Barrier(barriers) = command else {
            let stages = work_stages(command);
            if stages.is_empty() {
                continue;
            }
            match command {
                Command::BeginTarget { .. } | Command::BeginRendering { .. } => pass_open = true,
                Command::EndRendering => pass_open = false,
                // A draw after a close reopens the pass (load ops: graphics, in its stages).
                _ if crate::stream_opt::is_draw(command) => pass_open = true,
                _ => {
                    if pass_open {
                        out.push(Event::Work(store));
                    }
                    pass_open = false;
                }
            }
            out.push(Event::Work(stages));
            if stages.contains(S::ALL_COMMANDS) {
                out.push(Event::Forget);
            }
            continue;
        };
        if pass_open && !barriers.is_empty() {
            out.push(Event::Work(store));
            pass_open = false;
        }
        for (entry, b) in barriers.iter().enumerate() {
            match *b {
                Barrier::Image { .. } => {}
                Barrier::Memory { .. } => out.push(Event::Forget),
                Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                    let scope = Scope::new(src_stage, dst_stage, src_access, dst_access);
                    out.push(Event::Global { command: index, entry, scope });
                }
            }
        }
    }
    out
}

/// The plan for `commands`; `enabled` as for [`events`].
pub fn plan_with(commands: &[Command], enabled: impl Fn(&Command, usize) -> bool) -> Plan {
    let ev = events(commands, enabled);
    let mut plan = Plan::default();
    let mut dropped = vec![false; ev.len()];
    let mut relied = vec![false; ev.len()];
    // Covered before: the last kept global barrier and the stages worked since.
    let mut prev: Option<(usize, Scope)> = None;
    let mut since = S::empty();
    for (i, e) in ev.iter().enumerate() {
        match *e {
            Event::Work(s) => since |= s,
            Event::Forget => prev = None,
            Event::Global { scope, .. } => {
                plan.judged += 1;
                match (prev, scope) {
                    (Some((k, p)), Some(s)) if p.covers(&s) && !since.intersects(s.src_stage) => {
                        dropped[i] = true;
                        relied[k] = true;
                    }
                    _ => {
                        prev = scope.map(|s| (i, s));
                        since = S::empty();
                    }
                }
            }
        }
    }
    // Covered after, from the end: the next kept global barrier and the stages worked before it.
    let mut next: Option<Scope> = None;
    let mut until = S::empty();
    for (i, e) in ev.iter().enumerate().rev() {
        match *e {
            Event::Work(s) => until |= s,
            Event::Forget => next = None,
            Event::Global { scope, .. } => {
                if dropped[i] {
                    continue;
                }
                match (next, scope) {
                    (Some(n), Some(s)) if !relied[i] && n.covers(&s) && !until.intersects(s.dst_stage) => {
                        dropped[i] = true;
                        plan.by_later += 1;
                    }
                    _ => {
                        next = scope;
                        until = S::empty();
                    }
                }
            }
        }
    }
    plan.dropped = ev
        .iter()
        .zip(&dropped)
        .filter_map(|(e, d)| match (*d, e) {
            (true, Event::Global { command, entry, .. }) => Some((*command, *entry)),
            _ => None,
        })
        .collect();
    plan.dropped.sort_unstable();
    plan
}

/// [`plan_with`] over every command.
pub fn plan(commands: &[Command]) -> Plan {
    plan_with(commands, |_, _| true)
}
