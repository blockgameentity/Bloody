//! `VICTORY_BARRIER_LATER`: which consumers of a title barrier a later title barrier orders before
//! any of them runs.
//!
//! The title's UAV barrier names every shading stage on both sides, so a chain of dispatches with a
//! barrier behind each made every one of them wait in front of the graphics stages too, although the
//! next graphics work stands behind the last barrier of the chain. A stage `c` of barrier `B`'s
//! destination is left out when, going on from `B`,
//!
//! - a title barrier `K` comes before the next work in `c`, and `K` hands `c` at least what `B` does,
//!   from at least `B`'s sources (so whatever `B` hits, directly or along a chain, `K` hits);
//! - no barrier up to there takes on from `c` unless it too has at least `B`'s sources (else the
//!   chain `work -B-> c -> further` would be lost).
//!
//! Barriers with nothing between them that surely flushes ([`parts_barriers`]) may go out as one: none
//! of them covers another, and one that takes on from `c` beside `K` does not have what `K` gives.
//!
//! The ledger keeps what was *issued*, so `K` is judged without the part that was left out and gives
//! it. The end of the stream counts as work everywhere: nothing is owed to the next one.
//!
//! One pass forward and one back over the stream. It takes the place of the look ahead of up to 512
//! commands per barrier (`covering.rs`) and of the elision plan (`frame_graph::elide`), whose rules
//! ("covered before", "covered after") the ledger and this give between them.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use smallvec::SmallVec;

use super::columns::*;
use super::narrow::init_flag;
use crate::command::Barrier;
use crate::indirect_clamp::Null;
use crate::stream::Command;

/// Whether the Blood `barrier_v2` kernels are enabled (default ON when AVX2+BMI1+BMI2
/// are supported; `VICTORY_BLOOD_BARRIER_V2=0|off|false` opts out).
#[inline]
pub(crate) fn barrier_v2_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_barrier_v2(&ON),
    }
}

#[cold]
fn init_barrier_v2(slot: &AtomicU8) -> bool {
    let env_on = !std::env::var("VICTORY_BLOOD_BARRIER_V2")
        .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    let on = env_on && victory_blood::barrier_v2::supported();
    if on {
        let _ = victory_blood::barrier_v2::anchor();
    }
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Default on (`VICTORY_BARRIER_LATER=0|off|false` opts out).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_flag(&ON, "VICTORY_BARRIER_LATER"),
    }
}

/// Whether a title barrier between two draws of one pass may go when the ledger has it as redundant
/// (default on, `VICTORY_BARRIER_IN_PASS=0|off|false`: it always ends the pass there).
#[inline]
pub(crate) fn in_pass_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_flag(&ON, "VICTORY_BARRIER_IN_PASS"),
    }
}

static TRIMMED: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static IN_PASS: AtomicU64 = AtomicU64::new(0);

/// A barrier behind a draw of the open pass added nothing: the pass goes on.
pub(crate) fn note_in_pass() {
    IN_PASS.fetch_add(1, Relaxed);
}

/// A barrier went out (`dropped`: not at all) without consumers a later one orders.
pub(super) fn note(dropped: bool) {
    (if dropped { &DROPPED } else { &TRIMMED }).fetch_add(1, Relaxed);
}

pub(super) fn fields() -> [(String, u64); 3] {
    [
        ("barrier_title_later_trimmed".to_string(), TRIMMED.load(Relaxed)),
        ("barrier_title_in_pass_dropped".to_string(), IN_PASS.load(Relaxed)),
        ("barrier_title_later_dropped".to_string(), DROPPED.load(Relaxed)),
    ]
}

/// The graphics stages of a draw or a pass edge.
pub(super) const GFX: u16 = (PIPE | PRE) & !IND;

/// The columns `command` runs in; `None`: it may do anything, barriers of its own included.
/// An indirect command reads its record even when it is clamped: the clamp may have no room.
pub(super) fn work_of(command: &Command) -> Option<u16> {
    Some(match command {
        Command::Dispatch { .. } => CS,
        Command::DispatchIndirect { .. } => CS | IND,
        Command::Draw { .. }
        | Command::DrawIndexed { .. }
        | Command::DrawMeshTasks { .. }
        | Command::MultiDraw { .. }
        | Command::MultiDrawIndexed { .. }
        | Command::BeginTarget { .. }
        | Command::EndRendering => GFX,
        c if crate::stream_opt::is_draw(c) => GFX | IND,
        Command::ClearTarget { .. } => GFX | XFER,
        Command::CopyMemory(_) => XFER,
        _ => return None,
    })
}

/// Whether the recorder hands every waiting barrier to the driver before `command`, which is not
/// dropped. A pass edge does not (a barrier of the title may move across a pass's begin, an end only
/// adds its own), a clear may be part of a load op, a copy waits for the end of the pass.
pub(super) fn parts_barriers(command: &Command) -> bool {
    matches!(command, Command::Dispatch { .. } | Command::DispatchIndirect { .. }) || crate::stream_opt::is_draw(command)
}

/// What orders the work before a point ahead of the next work in one column.
#[derive(Clone, Copy, Default)]
struct Cover {
    src: u16,
    writes: u16,
    vis: u64,
}

impl Cover {
    /// Whether it gives column `c` all that `d` gives it.
    fn holds(&self, d: &Dep, c: usize) -> bool {
        d.src_exec & !self.src == 0 && d.writes & !self.writes == 0 && d.vis & PAIRS_OF[c] & !self.vis == 0
    }
}

pub(super) enum Event {
    /// `.1`: whatever barriers wait are recorded in front of it, whichever way the recorder takes.
    Work(u16, bool),
    /// Entries of barrier command `.0` from `.1` on in `deps`.
    Barrier(u32, u32),
}

#[derive(Clone, Copy)]
enum DepEntry {
    Global(Dep),
    /// Exact modeled image barrier (`src_exec` column mask for chain preservation).
    Image(u16),
    Opaque,
}

/// By barrier command, for each entry the columns a later barrier orders.
///
/// A plan is made for every list recorded: it and what it is made from stay on the stack for a list
/// of the usual size (some 8 barriers a submission).
#[derive(Default)]
pub(crate) struct Later {
    /// `(command, its first entry in `cols`)`, by command.
    at: SmallVec<[(u32, u32); 16]>,
    cols: SmallVec<[u16; 32]>,
}

impl Later {
    /// `None`: the stream holds something this does not follow (conditional rendering, a pass that is
    /// not the title's), or no barrier. `keeps`: whether the recorder records the command.
    pub fn plan(
        commands: &[Command],
        lowering: &mut Lowering,
        keeps: impl Fn(&Command, usize) -> bool,
        starts_batch: impl Fn(usize) -> bool,
    ) -> Option<Later> {
        Self::plan_with(
            commands,
            lowering,
            keeps,
            starts_batch,
            crate::indirect_clamp::through_null_enabled(),
        )
    }

    /// [`Self::plan`] with an explicit `through_null` (`VICTORY_BARRIER_NULL_WORK`).
    pub(super) fn plan_with(
        commands: &[Command],
        lowering: &mut Lowering,
        keeps: impl Fn(&Command, usize) -> bool,
        starts_batch: impl Fn(usize) -> bool,
        through_null: bool,
    ) -> Option<Later> {
        Self::plan_full(commands, lowering, keeps, starts_batch, through_null, crate::command::record_slim_v2::enabled())
    }

    /// [`Self::plan_with`] with explicit `img_preserve` (`VICTORY_RECORD_SLIM_V2`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn plan_full(
        commands: &[Command],
        lowering: &mut Lowering,
        keeps: impl Fn(&Command, usize) -> bool,
        starts_batch: impl Fn(usize) -> bool,
        through_null: bool,
        img_preserve: bool,
    ) -> Option<Later> {
        let mut events: SmallVec<[Event; 64]> = SmallVec::new();
        let mut deps: SmallVec<[DepEntry; 24]> = SmallVec::new();
        let mut has_img = false;
        let mut null = Null::default();
        for (i, command) in commands.iter().enumerate() {
            let is_barrier = matches!(command, Command::Barrier(_));
            // A batch can stand in front of any non-barrier command, a bind too (`stream.rs`
            // skips the batch check on `Command::Barrier` via `continue`).
            let batch = !is_barrier && starts_batch(i);
            let state = crate::stream_opt::is_pure_state(command);
            if state {
                null.note(command);
                if !batch {
                    continue;
                }
            }
            if matches!(
                command,
                Command::BeginConditional { .. } | Command::EndConditional | Command::BeginRendering { .. }
            ) {
                return None;
            }
            // A clamp batch flushes pending barriers before its dispatch (and adds `POST`).
            let mut parts = batch;
            let mut work = if batch { CS } else { 0 };
            if !state && keeps(command, i) {
                if let Command::Barrier(list) = command {
                    if !list.is_empty() {
                        events.push(Event::Barrier(i as u32, deps.len() as u32));
                        let mut batch_deps: SmallVec<[Option<Dep>; 16]> = SmallVec::new();
                        let batched = list.len() >= 8
                            && {
                                batch_deps.resize(list.len(), None);
                                lower_global_batch_blood(list, exact_gfx_enabled(), &mut batch_deps)
                            };
                        for (bi, b) in list.iter().enumerate() {
                            let lowered = if batched { batch_deps[bi] } else { lowering.global(b) };
                            if let Some(d) = lowered {
                                deps.push(DepEntry::Global(d));
                            } else if img_preserve
                                && let Barrier::Image { src, dst, src_access, dst_access, .. } = *b
                                && let Some(d) = lower(src, dst, src_access, dst_access)
                                && d.exact
                                && d.src_exec != ALL_COLS
                            {
                                has_img = true;
                                deps.push(DepEntry::Image(d.src_exec));
                            } else {
                                deps.push(DepEntry::Opaque);
                            }
                        }
                    }
                } else {
                    let is_dispatch = matches!(command, Command::Dispatch { .. } | Command::DispatchIndirect { .. });
                    let dropped = null.drops(command);
                    if dropped && through_null && is_dispatch {
                        // Skipped entirely by `stream.rs` before flush/reopen.
                    } else if dropped {
                        // Dropped inside `CommandBuffer`, but `stream.rs` still flushes pending barriers.
                        parts |= parts_barriers(command);
                    } else {
                        parts |= parts_barriers(command);
                        work |= work_of(command).unwrap_or(ALL_COLS);
                    }
                }
            }
            match events.last_mut() {
                _ if work == 0 && !parts => {}
                Some(Event::Work(w, p)) => (*w, *p) = (*w | work, *p | parts),
                _ => events.push(Event::Work(work, parts)),
            }
        }
        if deps.is_empty() {
            return None;
        }
        if has_img {
            Some(back_with_images(&events, &deps))
        } else {
            let opt_deps: SmallVec<[Option<Dep>; 24]> = deps
                .into_iter()
                .map(|e| match e {
                    DepEntry::Global(d) => Some(d),
                    DepEntry::Image(_) | DepEntry::Opaque => None,
                })
                .collect();
            Some(back(&events, &opt_deps))
        }
    }

    #[inline]
    pub(super) fn from_parts(at: SmallVec<[(u32, u32); 16]>, cols: SmallVec<[u16; 32]>) -> Self {
        Self { at, cols }
    }

    /// The covered columns of each entry of barrier command `index` (empty: not planned).
    pub fn of(&self, index: usize) -> &[u16] {
        let Ok(k) = self.at.binary_search_by_key(&(index as u32), |a| a.0) else { return &[] };
        let end = self.at.get(k + 1).map_or(self.cols.len(), |a| a.1 as usize);
        &self.cols[self.at[k].1 as usize..end]
    }
}

fn back(events: &[Event], deps: &[Option<Dep>]) -> Later {
    if let Some(out) = super::cmd_replay_blood::later_back(events, deps) {
        return out;
    }
    let mut out = Later { at: SmallVec::new(), cols: SmallVec::from_elem(0, deps.len()) };
    let (mut covers, mut live) = ([Cover::default(); COLS], 0u16);
    // The entries of an event's barrier command end where the next one's begin.
    let (mut at, mut end) = (events.len(), deps.len());
    while at > 0 {
        if let Event::Work(cols, _) = events[at - 1] {
            live &= !cols;
            at -= 1;
            continue;
        }
        // The barriers that go out as one.
        let from = events[..at].iter().rposition(|e| matches!(e, Event::Work(_, true))).map_or(0, |i| i + 1);
        let (group_end, mut outer) = (end, live);
        for event in events[from..at].iter().rev() {
            match *event {
                Event::Work(cols, _) => outer &= !cols,
                Event::Barrier(command, first) => {
                    out.at.push((command, first));
                    for (d, cols) in deps[first as usize..end].iter().zip(&mut out.cols[first as usize..]) {
                        let Some(d) = d.filter(|d| d.exact) else { continue };
                        *cols = each(outer & d.dst_exec).filter(|&c| covers[c].holds(&d, c)).fold(0, |a, c| a | 1 << c);
                    }
                    end = first as usize;
                }
            }
        }
        let mut upto = group_end;
        for event in events[from..at].iter().rev() {
            match *event {
                Event::Work(cols, _) => live &= !cols,
                Event::Barrier(_, first) => {
                    for d in deps[first as usize..upto].iter().flatten() {
                        for c in each(d.dst_exec) {
                            if live & 1 << c == 0 || !covers[c].holds(d, c) {
                                covers[c] = Cover { src: d.src_exec, writes: d.writes, vis: d.vis };
                            }
                        }
                        live |= d.dst_exec;
                    }
                    upto = first as usize;
                }
            }
        }
        let entries = &deps[end..group_end];
        // An entry with an effect that is not known exactly takes on from everywhere.
        if entries.iter().any(|d| !d.is_some_and(|d| d.exact)) {
            live = 0;
        }
        for d in entries.iter().flatten() {
            for c in each(live & d.src_exec) {
                covers[c].src &= d.src_exec;
                covers[c].writes &= d.writes;
            }
        }
        at = from;
    }
    out.at.reverse();
    out
}

/// Runs `back_with_images` via Blood `barrier_v2` (`1.22x-1.41x` faster on pinned core 0).
fn back_with_images_blood(events: &[Event], deps: &[DepEntry]) -> Option<(Later, u64)> {
    if !barrier_v2_enabled() || events.is_empty() || deps.is_empty() {
        return None;
    }
    let (ev_n, deps_n) = (events.len(), deps.len());
    let mut ev_kind: SmallVec<[u8; 64]> = SmallVec::with_capacity(ev_n);
    let mut ev_arg: SmallVec<[u64; 64]> = SmallVec::with_capacity(ev_n);
    for e in events {
        match *e {
            Event::Work(cols, parts) => { ev_kind.push(u8::from(parts)); ev_arg.push(cols as u64); }
            Event::Barrier(cmd, first) => { ev_kind.push(2); ev_arg.push((cmd as u64) | ((first as u64) << 32)); }
        }
    }
    let mut deps_packed: SmallVec<[u64; 32]> = SmallVec::with_capacity(deps_n);
    let mut deps_vis: SmallVec<[u64; 32]> = SmallVec::with_capacity(deps_n);
    for d in deps {
        match *d {
            DepEntry::Global(dep) => {
                deps_packed.push(victory_blood::barrier_v2::pack_global_dep(
                    dep.src_exec, dep.dst_exec, dep.writes, dep.exact,
                ));
                deps_vis.push(dep.vis);
            }
            DepEntry::Image(src_exec) => {
                deps_packed.push(victory_blood::barrier_v2::pack_image_dep(src_exec));
                deps_vis.push(0);
            }
            DepEntry::Opaque => {
                deps_packed.push(victory_blood::barrier_v2::DEP_NONE);
                deps_vis.push(0);
            }
        }
    }
    let mut out_cmd: SmallVec<[u32; 16]> = SmallVec::from_elem(0, ev_n);
    let mut out_first: SmallVec<[u32; 16]> = SmallVec::from_elem(0, ev_n);
    let mut out_cols: SmallVec<[u16; 32]> = SmallVec::from_elem(0, deps_n);
    let (cnt, preserved) = if super::cmd_replay_blood::barrier_v3_enabled() {
        victory_blood::barrier_fast_v3::later_back_images(
            &ev_kind, &ev_arg, ev_n, &deps_packed, &deps_vis, deps_n, &mut out_cmd, &mut out_first, &mut out_cols,
        )?
    } else {
        victory_blood::barrier_v2::later_back_images(
            &ev_kind, &ev_arg, ev_n, &deps_packed, &deps_vis, deps_n, &mut out_cmd, &mut out_first, &mut out_cols,
        )?
    };
    let mut at: SmallVec<[(u32, u32); 16]> = SmallVec::with_capacity(cnt);
    for i in 0..cnt { at.push((out_cmd[i], out_first[i])); }
    Some((Later { at, cols: out_cols }, preserved))
}

/// Backward pass when the stream holds exact modeled `Barrier::Image` entries:
/// each image barrier clears only its own `src_exec` columns from `live`
/// instead of zeroing `live` across disjoint stages.
fn back_with_images(events: &[Event], deps: &[DepEntry]) -> Later {
    if let Some((out, preserved)) = back_with_images_blood(events, deps) {
        if preserved != 0 {
            crate::command::record_slim_v2::note_later_img_preserved(preserved);
        }
        return out;
    }
    let mut out = Later { at: SmallVec::new(), cols: SmallVec::from_elem(0, deps.len()) };
    let (mut covers, mut live) = ([Cover::default(); COLS], 0u16);
    let mut preserved = 0u64;
    let (mut at, mut end) = (events.len(), deps.len());
    while at > 0 {
        if let Event::Work(cols, _) = events[at - 1] {
            live &= !cols;
            at -= 1;
            continue;
        }
        let from = events[..at].iter().rposition(|e| matches!(e, Event::Work(_, true))).map_or(0, |i| i + 1);
        let (group_end, mut outer) = (end, live);
        for event in events[from..at].iter().rev() {
            match *event {
                Event::Work(cols, _) => outer &= !cols,
                Event::Barrier(command, first) => {
                    out.at.push((command, first));
                    for (entry, cols) in deps[first as usize..end].iter().zip(&mut out.cols[first as usize..]) {
                        let DepEntry::Global(d) = *entry else { continue };
                        if !d.exact { continue; }
                        *cols = each(outer & d.dst_exec).filter(|&c| covers[c].holds(&d, c)).fold(0, |a, c| a | 1 << c);
                    }
                    end = first as usize;
                }
            }
        }
        let mut upto = group_end;
        for event in events[from..at].iter().rev() {
            match *event {
                Event::Work(cols, _) => live &= !cols,
                Event::Barrier(_, first) => {
                    for entry in &deps[first as usize..upto] {
                        let DepEntry::Global(d) = *entry else { continue };
                        for c in each(d.dst_exec) {
                            if live & 1 << c == 0 || !covers[c].holds(&d, c) {
                                covers[c] = Cover { src: d.src_exec, writes: d.writes, vis: d.vis };
                            }
                        }
                        live |= d.dst_exec;
                    }
                    upto = first as usize;
                }
            }
        }
        for entry in &deps[end..group_end] {
            match *entry {
                DepEntry::Global(d) if d.exact => {
                    for c in each(live & d.src_exec) {
                        covers[c].src &= d.src_exec;
                        covers[c].writes &= d.writes;
                    }
                }
                DepEntry::Image(src_exec) => {
                    let kept = live & !src_exec;
                    if kept != 0 {
                        preserved += 1;
                    }
                    live = kept;
                }
                DepEntry::Global(_) | DepEntry::Opaque => {
                    live = 0;
                    break;
                }
            }
        }
        at = from;
    }
    if preserved != 0 {
        crate::command::record_slim_v2::note_later_img_preserved(preserved);
    }
    out.at.reverse();
    out
}

#[cfg(test)]
impl Later {
    /// Whether the plan itself took memory from the heap.
    pub(super) fn on_heap(&self) -> bool {
        self.at.spilled() || self.cols.spilled()
    }
}

/// The columns of a set, by number.
fn each(mut cols: u16) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let c = cols.trailing_zeros() as usize;
        cols &= cols.wrapping_sub(1);
        (c < 16).then_some(c)
    })
}

/// Lowered masks by barrier: a stream repeats a handful of them hundreds of times.
#[derive(Clone, Debug)]
pub(crate) struct Lowering {
    seen: [([u64; 4], Option<Dep>); Self::KEPT],
    len: u8,
    next: u8,
}

impl Default for Lowering {
    fn default() -> Self {
        Lowering { seen: [([0; 4], None); Self::KEPT], len: 0, next: 0 }
    }
}

impl Lowering {
    const KEPT: usize = 16;

    /// [`lower_global`]; `None` also for an image barrier.
    pub(super) fn global(&mut self, b: &Barrier) -> Option<Dep> {
        let key = match *b {
            Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                [src_stage.as_raw(), dst_stage.as_raw(), src_access.as_raw(), dst_access.as_raw()]
            }
            _ => return lower_global(b),
        };
        let len = self.len as usize;
        for &(k, d) in &self.seen[..len] {
            if k == key {
                return d;
            }
        }
        let d = lower_global(b);
        if len < Self::KEPT {
            self.seen[len] = (key, d);
            self.len += 1;
        } else {
            let at = self.next as usize;
            self.seen[at] = (key, d);
            self.next = ((at + 1) % Self::KEPT) as u8;
        }
        d
    }
}
