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

use super::stages::{ALL_MODELLED, Scope, expand_stages, logically_earlier, logically_later, work_stages};
use crate::command::Barrier;
use crate::stream::Command;

/// Whether the switch is on (default ON; `VICTORY_BARRIER_ELIDE=0|off|false` opts out).
#[inline]
pub fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_BARRIER_ELIDE").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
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

    /// Borrows `barriers` directly when this plan drops none of its entries,
    /// avoiding a `Vec` allocation on kept barrier commands.
    pub fn filter_cow<'a>(&self, command: usize, barriers: &'a [Barrier]) -> std::borrow::Cow<'a, [Barrier]> {
        let start = self.dropped.partition_point(|&(c, _)| c < command);
        if start >= self.dropped.len() || self.dropped[start].0 != command {
            return std::borrow::Cow::Borrowed(barriers);
        }
        let mut cur = start;
        let mut out = Vec::with_capacity(barriers.len().saturating_sub(1));
        for (i, &b) in barriers.iter().enumerate() {
            while cur < self.dropped.len() && self.dropped[cur].0 == command && self.dropped[cur].1 < i {
                cur += 1;
            }
            if cur < self.dropped.len() && self.dropped[cur] == (command, i) {
                cur += 1;
                continue;
            }
            out.push(b);
        }
        std::borrow::Cow::Owned(out)
    }
}

/// The stream as the planner sees it.
#[derive(Clone, Copy, Debug)]
pub(super) enum Event {
    /// Work in these (expanded) stages.
    Work(S),
    /// A dependency barrier the planner never drops (image barrier, pass open/close
    /// transition, indirect clamp pre/post barrier) whose global execution dependency
    /// can link dependency chains in either direction.
    Dep { src_exec: S, dst_exec: S },
    /// A global barrier entry; `None` scope = not modelled (kept, relied on by nothing).
    /// `must_keep` preserves at least one entry in a `Command::Barrier` that closes an
    /// open pass (or would be moved by `VICTORY_BARRIER_EARLY`), so the pass-close
    /// ordering recorded in the un-elided stream is never lost.
    Global {
        command: usize,
        entry: usize,
        scope: Option<Scope>,
        exec: Option<(S, S)>,
        must_keep: bool,
    },
    /// Something whose effect on ordering is not modelled: nothing is relied on across it.
    Forget,
}

/// Conservative execution dependency of a pass close transition (`open_pass::close_barrier`,
/// covering both colour and depth/stencil attachments).
fn close_dep() -> Event {
    let src = S::COLOR_ATTACHMENT_OUTPUT | S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
    let dst = S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER;
    Event::Dep {
        src_exec: logically_earlier(expand_stages(src).unwrap_or(ALL_MODELLED)),
        dst_exec: logically_later(expand_stages(dst).unwrap_or(ALL_MODELLED)),
    }
}

/// Conservative execution dependency of a pass open transition (`begin_target_barriers`).
/// Its source writer may be any stage recorded since the attachment was last closed.
fn open_dep() -> Event {
    let dst = S::COLOR_ATTACHMENT_OUTPUT | S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
    Event::Dep {
        src_exec: ALL_MODELLED,
        dst_exec: logically_later(expand_stages(dst).unwrap_or(ALL_MODELLED)),
    }
}

/// Execution dependency emitted by a non-dropped `Barrier::Image`.
fn image_dep(src: S, dst: S) -> Event {
    match (expand_stages(src), expand_stages(dst)) {
        (Some(s), Some(d)) => Event::Dep {
            src_exec: logically_earlier(s),
            dst_exec: logically_later(d),
        },
        _ => Event::Forget,
    }
}

/// `commands` as events; `enabled(command, index)` says whether the recorder
/// records a command at all (`crate::bisect`), and `starts_batch(index)` says
/// whether the indirect clamp records a batch in front of command `index`.
pub(super) fn events_with_clamp(
    commands: &[Command],
    enabled: impl Fn(&Command, usize) -> bool,
    starts_batch: impl Fn(usize) -> bool,
) -> Vec<Event> {
    let store = work_stages(&Command::EndRendering);
    let mut out = Vec::with_capacity(commands.len());
    // Track both open passes and lazily-reopenable passes so open/close transitions
    // are modelled in exact correspondence with `Stream::record`.
    let mut pass_open = false;
    let mut reopen_pending = false;
    let mut last_is_title = false;
    for (index, command) in commands.iter().enumerate() {
        if !enabled(command, index) {
            continue;
        }
        if starts_batch(index) {
            if pass_open && last_is_title {
                out.push(Event::Work(store));
                out.push(close_dep());
                pass_open = false;
                reopen_pending = true;
            }
            // Clamp pre-barrier (up to ALL_COMMANDS -> COMPUTE_SHADER), clamp compute
            // dispatch, and post-barrier (COMPUTE_SHADER -> DRAW_INDIRECT).
            out.push(Event::Dep {
                src_exec: ALL_MODELLED,
                dst_exec: logically_later(S::COMPUTE_SHADER),
            });
            out.push(Event::Work(S::COMPUTE_SHADER));
            out.push(Event::Dep {
                src_exec: logically_earlier(S::COMPUTE_SHADER),
                dst_exec: logically_later(S::DRAW_INDIRECT),
            });
        }
        let Command::Barrier(barriers) = command else {
            let stages = work_stages(command);
            if stages.is_empty() {
                continue;
            }
            match command {
                Command::BeginTarget { .. } => {
                    if pass_open {
                        out.push(Event::Work(store));
                        out.push(close_dep());
                    }
                    out.push(open_dep());
                    pass_open = true;
                    reopen_pending = false;
                    last_is_title = true;
                }
                Command::BeginRendering { .. } => {
                    pass_open = true;
                    reopen_pending = false;
                    last_is_title = false;
                }
                Command::EndRendering => {
                    if pass_open {
                        out.push(Event::Work(store));
                        out.push(close_dep());
                    }
                    pass_open = false;
                    reopen_pending = false;
                    last_is_title = false;
                }
                // A draw (or query/conditional) after a close reopens the pass.
                _ if crate::stream_opt::is_draw(command) => {
                    if !pass_open && reopen_pending {
                        out.push(open_dep());
                        pass_open = true;
                        reopen_pending = false;
                    }
                }
                Command::BeginQuery { .. } | Command::BeginConditional { .. } => {
                    if !pass_open && reopen_pending {
                        out.push(open_dep());
                        pass_open = true;
                        reopen_pending = false;
                    }
                }
                _ => {
                    if pass_open {
                        out.push(Event::Work(store));
                        out.push(close_dep());
                        pass_open = false;
                        reopen_pending = last_is_title;
                    }
                }
            }
            out.push(Event::Work(stages));
            if stages.contains(S::ALL_COMMANDS) {
                out.push(Event::Forget);
            }
            continue;
        };
        let closing_pass = pass_open && !barriers.is_empty();
        if closing_pass {
            out.push(Event::Work(store));
            out.push(close_dep());
            pass_open = false;
            reopen_pending = last_is_title;
        }
        // If this command closes a pass and has no entry guaranteed to survive elision
        // (image, generic, or unmodelled barrier), keep its first scoped entry so the
        // recorder still closes the pass exactly where the un-elided stream did.
        let has_anchor = barriers.iter().any(|b| match *b {
            Barrier::Image { .. } => true,
            Barrier::Memory { .. } => true,
            b if crate::stream_opt::is_generic_memory_barrier(&b) => true,
            Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                Scope::new(src_stage, dst_stage, src_access, dst_access).is_none()
            }
        });
        let mut pinned_one = !closing_pass || has_anchor;
        for (entry, b) in barriers.iter().enumerate() {
            match *b {
                Barrier::Image { src, dst, .. } => out.push(image_dep(src, dst)),
                Barrier::Memory { .. } => out.push(Event::Forget),
                b if crate::stream_opt::is_generic_memory_barrier(&b) => out.push(Event::Forget),
                Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                    let scope = Scope::new(src_stage, dst_stage, src_access, dst_access);
                    let exec = scope.map(|s| (logically_earlier(s.src_stage), logically_later(s.dst_stage)));
                    let must_keep = if !pinned_one {
                        pinned_one = true;
                        true
                    } else {
                        false
                    };
                    out.push(Event::Global { command: index, entry, scope, exec, must_keep });
                }
            }
        }
    }
    if pass_open {
        out.push(Event::Work(store));
        out.push(close_dep());
    }
    out
}

/// `commands` as events (without clamp batch hints).
pub(super) fn events(commands: &[Command], enabled: impl Fn(&Command, usize) -> bool) -> Vec<Event> {
    events_with_clamp(commands, enabled, |_| false)
}

/// The plan for `commands`; `enabled` as for [`events_with_clamp`], `starts_batch`
/// tells whether the indirect clamp runs a batch before command `index`.
pub fn plan_with_clamp(
    commands: &[Command],
    enabled: impl Fn(&Command, usize) -> bool,
    starts_batch: impl Fn(usize) -> bool,
) -> Plan {
    let ev = events_with_clamp(commands, enabled, starts_batch);
    let mut plan = Plan::default();
    if ev.is_empty() {
        return plan;
    }
    const DROPPED: u8 = 1;
    const RELIED: u8 = 2;
    let mut flags = vec![0u8; ev.len()];
    // Covered before: the last kept global barrier and the stages worked or produced
    // by a dependency barrier since.
    let mut prev: Option<(usize, Scope)> = None;
    let mut since = S::empty();
    for (i, e) in ev.iter().enumerate() {
        match *e {
            Event::Work(s) => since |= s,
            Event::Dep { dst_exec, .. } => since |= dst_exec,
            Event::Forget => prev = None,
            Event::Global { scope, exec, must_keep, .. } => {
                plan.judged += 1;
                match (prev, scope, exec) {
                    (Some((k, p)), Some(s), Some((src_exec, _)))
                        if !must_keep && p.covers(&s) && !since.intersects(src_exec) =>
                    {
                        flags[i] |= DROPPED;
                        flags[k] |= RELIED;
                    }
                    _ => {
                        prev = scope.map(|s| (i, s));
                        since = S::empty();
                    }
                }
            }
        }
    }
    // Covered after, from the end: the next kept global barrier and the stages worked
    // or consumed by a dependency barrier before it.
    let mut next: Option<Scope> = None;
    let mut until = S::empty();
    let mut drop_count = 0usize;
    for (i, e) in ev.iter().enumerate().rev() {
        match *e {
            Event::Work(s) => until |= s,
            Event::Dep { src_exec, .. } => until |= src_exec,
            Event::Forget => next = None,
            Event::Global { scope, exec, must_keep, .. } => {
                if flags[i] & DROPPED != 0 {
                    drop_count += 1;
                    continue;
                }
                match (next, scope, exec) {
                    (Some(n), Some(s), Some((_, dst_exec)))
                        if !must_keep && (flags[i] & RELIED == 0) && n.covers(&s) && !until.intersects(dst_exec) =>
                    {
                        flags[i] |= DROPPED;
                        plan.by_later += 1;
                        drop_count += 1;
                    }
                    _ => {
                        next = scope;
                        until = S::empty();
                    }
                }
            }
        }
    }
    if drop_count > 0 {
        plan.dropped = Vec::with_capacity(drop_count);
        for (e, &f) in ev.iter().zip(&flags) {
            if let (true, Event::Global { command, entry, .. }) = (f & DROPPED != 0, e) {
                plan.dropped.push((*command, *entry));
            }
        }
        debug_assert!(plan.dropped.windows(2).all(|w| w[0] <= w[1]));
    }
    plan
}

/// The plan for `commands`; `enabled` as for [`plan_with_clamp`].
pub fn plan_with(commands: &[Command], enabled: impl Fn(&Command, usize) -> bool) -> Plan {
    plan_with_clamp(commands, enabled, |_| false)
}

/// [`plan_with`] over every command.
pub fn plan(commands: &[Command]) -> Plan {
    plan_with(commands, |_, _| true)
}
