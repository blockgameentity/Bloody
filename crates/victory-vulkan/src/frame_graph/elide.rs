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
//! The entries of one batch do not chain, so another entry of `K`'s own batch that would hand work on to
//! `B` (or take it from `B`) and that `K` does not cover counts as work in between.
//!
//! Stages a command runs in come from [`super::stages::work_stages`], which is
//! conservative (an indirect draw counts compute for the clamp batch, a pass's
//! load/store counts all of graphics, a barrier inside an open pass counts the
//! pass's store). Image barriers are never dropped and never relied on. Earlier
//! submissions count as work in every stage before the stream, later ones as
//! work in every stage after it, so the first and last barriers that matter stay.

use ash::vk::PipelineStageFlags2 as S;

use super::batch::{LEFT_OUT, batch_after, batch_before};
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
static SAME_LAYOUT_DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether same-layout `Barrier::Image` entries covered by a kept global barrier
/// are elided (default ON; `VICTORY_BARRIER_ELIDE_SAME_LAYOUT=0|off|false` opts out).
#[inline]
pub fn same_layout_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_same_layout_enabled(&ON),
    }
}

#[cold]
fn init_same_layout_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_BARRIER_ELIDE_SAME_LAYOUT")
        .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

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

/// Same-layout image barrier entries planned for elision so far in this process.
pub fn same_layout_elided_total() -> u64 {
    SAME_LAYOUT_DROPPED.load(std::sync::atomic::Ordering::Relaxed)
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
    /// A pass begins or ends, with work in these stages. Barriers on both sides may still be recorded
    /// as one batch: the first ones of a pass are moved in front of it.
    Edge(S),
    /// A dependency barrier the planner never drops (image barrier, pass open/close
    /// transition, indirect clamp pre/post barrier) whose global execution dependency
    /// can link dependency chains in either direction.
    /// `title`: an entry of a title barrier command, so in one batch with its neighbours.
    Dep { src_exec: S, dst_exec: S, title: bool },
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
    /// A same-layout `Barrier::Image` entry whose memory and global execution
    /// dependencies are both modelled. May be dropped when covered by a kept
    /// global barrier, never relied on to cover another barrier.
    SameLayoutImage {
        command: usize,
        entry: usize,
        scope: Scope,
        exec: (S, S),
        must_keep: bool,
    },
    /// Something whose effect on ordering is not modelled: nothing is relied on across it. `true`: an
    /// entry of a title barrier command.
    Forget(bool),
}

/// Conservative execution dependency of a pass close transition (`open_pass::close_barrier`,
/// covering both colour and depth/stencil attachments).
fn close_dep() -> Event {
    let src = S::COLOR_ATTACHMENT_OUTPUT | S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
    let dst = S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER;
    Event::Dep {
        src_exec: logically_earlier(expand_stages(src).unwrap_or(ALL_MODELLED)),
        dst_exec: logically_later(expand_stages(dst).unwrap_or(ALL_MODELLED)),
        title: false,
    }
}

/// Conservative execution dependency of a pass open transition (`begin_target_barriers`).
/// Its source writer may be any stage recorded since the attachment was last closed.
fn open_dep() -> Event {
    let dst = S::COLOR_ATTACHMENT_OUTPUT | S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
    Event::Dep {
        src_exec: ALL_MODELLED,
        dst_exec: logically_later(expand_stages(dst).unwrap_or(ALL_MODELLED)),
        title: false,
    }
}

/// Execution dependency emitted by a non-dropped `Barrier::Image`.
fn image_dep(src: S, dst: S) -> Event {
    match (expand_stages(src), expand_stages(dst)) {
        (Some(s), Some(d)) => Event::Dep {
            src_exec: logically_earlier(s),
            dst_exec: logically_later(d),
            title: true,
        },
        _ => Event::Forget(true),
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
                title: false,
            });
            out.push(Event::Work(S::COMPUTE_SHADER));
            out.push(Event::Dep {
                src_exec: logically_earlier(S::COMPUTE_SHADER),
                dst_exec: logically_later(S::DRAW_INDIRECT),
                title: false,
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
            out.push(match command {
                Command::BeginTarget { .. } | Command::EndRendering => Event::Edge(stages),
                _ => Event::Work(stages),
            });
            if stages.contains(S::ALL_COMMANDS) {
                out.push(Event::Forget(false));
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
        // If this command closes a pass with a following draw in the same pass and has no
        // entry guaranteed to survive elision (image, generic, or unmodelled barrier), keep
        // its first scoped entry so the `draw1 -> close_dep() -> draw2` ordering is preserved.
        let needs_pass_anchor = closing_pass
            && (!window_enabled()
                || crate::title_barrier::has_draw_after_in_pass(commands, index, &enabled, &starts_batch));
        let elide_same_layout = same_layout_enabled();
        let has_anchor = barriers.iter().any(|b| match *b {
            Barrier::Image { from, to, src, dst, src_access, dst_access, .. } => {
                !elide_same_layout
                    || from != to
                    || Scope::new(src, dst, src_access, dst_access).is_none()
            }
            Barrier::Memory { .. } => true,
            b if crate::stream_opt::is_generic_memory_barrier(&b) => true,
            Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                Scope::new(src_stage, dst_stage, src_access, dst_access).is_none()
            }
        });
        let mut pinned_one = !needs_pass_anchor || has_anchor;
        for (entry, b) in barriers.iter().enumerate() {
            match *b {
                Barrier::Image { from, to, src, dst, src_access, dst_access, .. } => {
                    if elide_same_layout
                        && from == to
                        && let Some(scope) = Scope::new(src, dst, src_access, dst_access)
                    {
                        let exec = (logically_earlier(scope.src_stage), logically_later(scope.dst_stage));
                        let must_keep = if !pinned_one {
                            pinned_one = true;
                            true
                        } else {
                            false
                        };
                        out.push(Event::SameLayoutImage { command: index, entry, scope, exec, must_keep });
                    } else {
                        out.push(image_dep(src, dst));
                    }
                }
                Barrier::Memory { .. } => out.push(Event::Forget(true)),
                b if crate::stream_opt::is_generic_memory_barrier(&b) => out.push(Event::Forget(true)),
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

/// Whether the multi-entry covering window and relaxed trailing-pass anchor are enabled
/// (default ON; `VICTORY_BARRIER_ELIDE_WINDOW=0|off|false` opts out).
#[inline]
pub fn window_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_window_enabled(&ON),
    }
}

#[cold]
fn init_window_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var("VICTORY_BARRIER_ELIDE_WINDOW")
        .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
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
    const RELIED: u8 = 2;
    const MAX_WINDOW: usize = 8;
    let max_win = if window_enabled() { MAX_WINDOW } else { 1 };
    let mut flags = vec![0u8; ev.len()];
    let mut drop_count = 0usize;
    if let Some((judged, by_later, drops)) = super::elide_blood::scan(&ev, max_win, &mut flags) {
        plan.judged = judged;
        plan.by_later = by_later;
        drop_count = drops;
    } else {
    // Covered before: recent kept global barriers and the stages worked or produced
    // by a dependency barrier since each one.
    let mut prev: smallvec::SmallVec<[(usize, Scope, S); MAX_WINDOW]> = smallvec::SmallVec::new();
    for (i, e) in ev.iter().enumerate() {
        match *e {
            Event::Work(s) | Event::Edge(s) => {
                for (_, _, since) in &mut prev {
                    *since |= s;
                }
            }
            Event::Dep { dst_exec, .. } => {
                for (_, _, since) in &mut prev {
                    *since |= dst_exec;
                }
            }
            Event::Forget(_) => prev.clear(),
            Event::Global { scope, exec, must_keep, .. } => {
                plan.judged += 1;
                let cover = match (scope, exec) {
                    (Some(s), Some((src_exec, _))) if !must_keep => {
                        prev.iter().rev().find(|(_, p, since)| p.covers(&s) && !since.intersects(src_exec)).map(|&(k, _, _)| k)
                    }
                    _ => None,
                };
                if let Some(k) = cover {
                    flags[i] |= LEFT_OUT;
                    flags[k] |= RELIED;
                } else if let (Some(s), Some((_, dst_exec))) = (scope, exec) {
                    // A kept barrier may make an earlier write available and chain
                    // into a later barrier's dst_exec -> src_exec handoff.
                    for (_, _, since) in &mut prev {
                        *since |= dst_exec;
                    }
                    if prev.len() >= max_win {
                        prev.remove(0);
                    }
                    prev.push((i, s, batch_before(&ev, &flags, i, &s)));
                } else {
                    prev.clear();
                }
            }
            Event::SameLayoutImage { scope, exec: (src_exec, dst_exec), must_keep, .. } => {
                let cover = (!must_keep)
                    .then(|| {
                        prev.iter()
                            .rev()
                            .find(|(_, p, since)| p.covers(&scope) && !since.intersects(src_exec))
                            .map(|&(k, _, _)| k)
                    })
                    .flatten();
                if let Some(k) = cover {
                    flags[i] |= LEFT_OUT;
                    flags[k] |= RELIED;
                } else {
                    for (_, _, since) in &mut prev {
                        *since |= dst_exec;
                    }
                }
            }
        }
    }
    // Covered after, from the end: recent kept global barriers and the stages worked
    // or consumed by a dependency barrier before each one.
    let mut next: smallvec::SmallVec<[(Scope, S); MAX_WINDOW]> = smallvec::SmallVec::new();
    for (i, e) in ev.iter().enumerate().rev() {
        match *e {
            Event::Work(s) | Event::Edge(s) => {
                for (_, until) in &mut next {
                    *until |= s;
                }
            }
            Event::Dep { src_exec, .. } => {
                for (_, until) in &mut next {
                    *until |= src_exec;
                }
            }
            Event::Forget(_) => next.clear(),
            Event::Global { scope, exec, must_keep, .. } => {
                if flags[i] & LEFT_OUT != 0 {
                    drop_count += 1;
                    continue;
                }
                let covered = match (scope, exec) {
                    (Some(s), Some((_, dst_exec))) if !must_keep && (flags[i] & RELIED == 0) => {
                        next.iter().rev().any(|(n, until)| n.covers(&s) && !until.intersects(dst_exec))
                    }
                    _ => false,
                };
                if covered {
                    flags[i] |= LEFT_OUT;
                    plan.by_later += 1;
                    drop_count += 1;
                } else if let (Some(s), Some((src_exec, _))) = (scope, exec) {
                    // Symmetric chain guard: an earlier barrier must not drop across a
                    // kept barrier whose src_exec could consume its availability chain.
                    for (_, until) in &mut next {
                        *until |= src_exec;
                    }
                    if next.len() >= max_win {
                        next.remove(0);
                    }
                    next.push((s, batch_after(&ev, &flags, i, &s)));
                } else {
                    next.clear();
                }
            }
            Event::SameLayoutImage { scope, exec: (src_exec, dst_exec), must_keep, .. } => {
                if flags[i] & LEFT_OUT != 0 {
                    drop_count += 1;
                    continue;
                }
                let covered = !must_keep
                    && next
                        .iter()
                        .rev()
                        .any(|(n, until)| n.covers(&scope) && !until.intersects(dst_exec));
                if covered {
                    flags[i] |= LEFT_OUT;
                    plan.by_later += 1;
                    drop_count += 1;
                } else {
                    for (_, until) in &mut next {
                        *until |= src_exec;
                    }
                }
            }
        }
    }
    }
    if drop_count > 0 {
        plan.dropped = Vec::with_capacity(drop_count);
        let mut same_layout_elided = 0u64;
        for (e, &f) in ev.iter().zip(&flags) {
            if f & LEFT_OUT == 0 {
                continue;
            }
            match e {
                Event::Global { command, entry, .. } => plan.dropped.push((*command, *entry)),
                Event::SameLayoutImage { command, entry, .. } => {
                    plan.dropped.push((*command, *entry));
                    same_layout_elided += 1;
                }
                _ => {}
            }
        }
        if same_layout_elided > 0 {
            SAME_LAYOUT_DROPPED.fetch_add(same_layout_elided, std::sync::atomic::Ordering::Relaxed);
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
