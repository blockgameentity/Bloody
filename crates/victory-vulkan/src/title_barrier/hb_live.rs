//! `Stream::record_with` without a device: the real plan, clamp replay, ledger, elision, narrowing,
//! pending set and layout tracking, in the order the recorder calls them, into the happens-before
//! checker's [`Issued`]. And the promise it is held to: what the title's own barriers order.

use std::borrow::Cow;
use std::collections::HashMap;

use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

use super::hb::{Access, Accesses, Issued, Item, lower_barrier};
use super::entry::{Step, Tail};
use super::later::Later;
use super::ledger::Ledger;
use super::{NarrowCtx, narrow, narrowed_full_cow};
use crate::command::Barrier;
use crate::indirect_clamp::gpu::Replay;
use crate::indirect_clamp::{Barriers, Null, plan_joined};
use crate::open_pass::OpenPass;
use crate::stream::Command;
use crate::stream_opt::{PendingBarriers, WorkStages, is_draw, is_pure_state, pass_lean, pass_merge};
use crate::target_layout::TargetWriter;

/// Work ids from here on are clamp batches.
pub const CLAMP: usize = 1 << 32;

#[derive(Clone, Copy, Debug)]
pub struct Rules {
    pub ledger: bool,
    pub join: bool,
    pub once: bool,
    pub ranges: bool,
    pub share: bool,
    /// These need the ledger.
    pub later: bool,
    pub in_pass: bool,
    pub entry: bool,
    pub null: bool,
    /// `VICTORY_INDIRECT_READ_EXACT=1`.
    pub exact: bool,
    /// `VICTORY_MERGE_HELD_BARRIER=1`.
    pub merge: bool,
    /// `VICTORY_PASS_SKIP_EMPTY=1`.
    pub lean: bool,
    /// Indirect commands are clamped.
    pub clamp: bool,
}

impl Rules {
    pub const OLD: Rules = Rules {
        ledger: false,
        join: false,
        once: false,
        ranges: false,
        share: false,
        later: false,
        in_pass: false,
        entry: false,
        null: false,
        exact: false,
        merge: false,
        lean: false,
        clamp: true,
    };
    /// The ledger and the clamp's rules.
    pub const LEDGER: Rules = Rules { ledger: true, join: true, once: true, ranges: true, share: true, ..Rules::OLD };
    pub const NEW: Rules = Rules { later: true, in_pass: true, entry: true, null: true, ..Rules::LEDGER };
}

/// A stream as recorded.
pub struct Live {
    pub issued: Issued,
    /// Every `vkCmdPipelineBarrier2`.
    pub calls: Vec<Vec<Barrier>>,
    pub batches: usize,
    /// The clamp work each clamped command reads its record through.
    pub clamped: HashMap<usize, usize>,
    /// The most epochs the ledger held.
    pub epochs: usize,
    /// The pass of each draw: rasterisation order orders the attachment accesses of one pass.
    pub pass_of: HashMap<usize, usize>,
    /// Binds of the same targets the open pass went on over with a barrier waiting.
    pub merged: usize,
    /// Passes that were not opened.
    pub skipped: usize,
}

struct Rec {
    items: Vec<Item>,
    calls: Vec<Vec<Barrier>>,
    pending: PendingBarriers,
    open: OpenPass,
    pass: bool,
    passes: usize,
    ledger: Ledger,
}

impl Rec {
    fn emit(&mut self, batch: &[Barrier]) {
        self.items.push(Item::Batch(batch.iter().map(lower_barrier).collect()));
        self.calls.push(batch.to_vec());
    }

    fn flush(&mut self) {
        let p = std::mem::take(&mut self.pending);
        if !p.is_empty() {
            self.emit(p.snapshot());
        }
    }

    fn push(&mut self, next: &[Barrier]) {
        let mut sent: Vec<Vec<Barrier>> = Vec::new();
        self.pending.push_slice_with_flusher(next, |b| sent.push(b.to_vec()));
        sent.iter().for_each(|b| self.emit(b));
    }

    fn close(&mut self) {
        let b = self.open.close_barriers();
        self.ledger.images(&b);
        self.push(&b);
    }

    /// Ends the pass for something that cannot be in it.
    fn end(&mut self, deferred: &mut Vec<Barrier>) {
        self.pass = false;
        self.close();
        let d = std::mem::take(deferred);
        self.push(&d);
    }

    fn copies(&mut self, run: &mut Vec<usize>) {
        if run.is_empty() {
            return;
        }
        self.flush();
        self.ledger.flush();
        self.ledger.copies();
        self.emit(&super::judged::COPIES[..1]);
        self.items.extend(run.drain(..).map(Item::Work));
        self.emit(&super::judged::COPIES[1..]);
    }

    /// `record_begin_target_prepared`, up to `before_begin`.
    fn opens(&mut self, begin: &Command, front: &[Barrier]) {
        let Command::BeginTarget { color, depth, .. } = begin else { unreachable!() };
        let opens = crate::stream_opt::begin_target_barriers(color, *depth).0;
        let together = !front.is_empty()
            && opens.iter().all(|b| matches!(b, Barrier::Image { src, .. } if src.is_empty()));
        self.push(&opens);
        if !together {
            self.flush();
        }
        self.push(front);
        self.flush();
    }

    fn begin(&mut self, begin: &Command) {
        use ash::vk::ImageLayout as L;
        let Command::BeginTarget { color, depth, extent, .. } = begin else { unreachable!() };
        for (image, ..) in color {
            crate::target_layout::set_writer(*image, L::COLOR_ATTACHMENT_OPTIMAL, TargetWriter::COLOR);
        }
        if let Some((image, ..)) = depth {
            crate::target_layout::set_writer(*image, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, TargetWriter::DEPTH_STENCIL);
        }
        self.open.color = color.iter().map(|(i, _, f)| (*i, *f)).collect();
        self.open.depth = depth.map(|(i, _, f)| (i, f));
        self.open.color_views = color.iter().map(|(_, v, _)| *v).collect();
        self.open.depth_view = depth.map(|(_, v, _)| v);
        self.open.extent = *extent;
        self.pass = true;
        self.passes += 1;
    }

    fn reopen(&mut self, begin: &Command) {
        self.ledger.opens(begin);
        self.ledger.graphics();
        self.opens(begin, &[]);
        self.begin(begin);
    }

    /// `Replay::run`; `pending`: into the pending set when the replay shares.
    fn clamp(&mut self, clamp: &mut Replay<'_>, index: usize, pending: bool, wrapped: bool) {
        let through = pending && clamp.shares();
        for (pre, batches) in clamp.pretend(index, wrapped) {
            if through {
                pre.iter().for_each(|p| self.push(&[*p]));
                self.flush();
            } else {
                pre.iter().for_each(|p| self.emit(&[*p]));
            }
            self.items.extend(batches.into_iter().map(|b| Item::Work(CLAMP + b)));
            if through {
                self.push(&[crate::indirect_clamp::POST]);
            } else {
                self.emit(&[crate::indirect_clamp::POST]);
            }
        }
        self.ledger.clamp(clamp.drains(), through);
    }
}

/// `commands` as `Stream::record_with` hands them to the driver. The ring laps at the batches in
/// front of `lap`.
pub fn record(commands: &[Command], rules: Rules, lap: usize) -> Live {
    record_lists(&[commands], rules, lap)
}

/// The lists of one submission, as `Stream::plan_layouts` and then `record_with` of each do. Commands
/// and clamp batches count on from list to list, `lap` too.
pub fn record_lists(lists: &[&[Command]], rules: Rules, lap: usize) -> Live {
    let mut tail = (rules.entry && rules.ledger).then(Tail::default);
    let steps: Vec<_> = lists
        .iter()
        .map(|list| {
            let steps = tail.as_mut().and_then(Tail::list);
            if let Some(tail) = &mut tail {
                list.iter().for_each(|c| tail.note_with(c, rules.null));
            }
            steps
        })
        .collect();
    let mut all = Live { issued: Issued { items: Vec::new() }, calls: Vec::new(), batches: 0, clamped: HashMap::new(), epochs: 0, pass_of: HashMap::new(), merged: 0, skipped: 0 };
    let mut passes = 0;
    let layouts = crate::target_layout::LayoutMap::default();
    crate::target_layout::with_local_layouts(layouts, || {
        let mut from = 0;
        for (list, steps) in lists.iter().zip(steps) {
            let one = record_in(list, rules, lap.wrapping_sub(from), steps.as_deref());
            let work = |id: usize| if id >= CLAMP { id + all.batches } else { id + from };
            all.clamped.extend(one.clamped.iter().map(|(&at, &by)| (at + from, work(by))));
            all.issued.items.extend(one.issued.items.into_iter().map(|i| match i {
                Item::Work(id) => Item::Work(work(id)),
                i => i,
            }));
            all.calls.extend(one.calls);
            all.batches += one.batches;
            all.epochs = all.epochs.max(one.epochs);
            all.merged += one.merged;
            all.skipped += one.skipped;
            all.pass_of.extend(one.pass_of.iter().map(|(&at, &pass)| (at + from, pass + passes)));
            passes += list.len() + 1;
            from += list.len();
        }
    });
    all
}

fn record_in(commands: &[Command], rules: Rules, lap: usize, steps: Option<&[Step]>) -> Live {
    let plan = if rules.clamp {
        plan_joined(commands, Barriers::Precise, &|p| crate::indirect_clamp::writes::of(p).any(), crate::indirect_clamp::Rules { join: rules.join, through_null: rules.null })
    } else {
        crate::indirect_clamp::Plan::default()
    };
    let redirected = |i: usize| plan.redirect(i).is_some();
    let mut exact = crate::command::IndirectExactTracker::new(rules.exact);
    let mut clamp = Replay::with(&plan, rules.share, rules.once, rules.ranges);
    let starts = |i: usize| plan.batch_at(i).is_some();
    let on = |_: &Command, _: usize| true;
    let last_cond = crate::stream_opt::last_conditional_index(commands);
    let mut r = Rec {
        items: Vec::new(),
        calls: Vec::new(),
        pending: PendingBarriers::default(),
        open: OpenPass::default(),
        pass: false,
        passes: 0,
        ledger: Ledger::new(rules.ledger),
    };
    if let Some(steps) = steps {
        r.ledger.enter(steps);
        clamp.enter(steps);
    }
    let later = (rules.later && rules.ledger)
        .then(|| Later::plan_with(commands, &mut r.ledger.lowering, on, starts, rules.null))
        .flatten();
    let elide = later.is_none().then(|| crate::frame_graph::elide::plan_with_clamp(commands, on, starts));
    let (mut dirty, mut domains, mut null) = (WorkStages::ALL, narrow::DomainState::default(), Null::default());
    let (mut last_begin, mut reopen): (Option<&Command>, Option<&Command>) = (None, None);
    let (mut deferred, mut run) = (Vec::<Barrier>::new(), Vec::<usize>::new());
    let (mut skip, mut early_clamps) = (Vec::<usize>::new(), Vec::<usize>::new());
    let (mut drew, mut epochs) = (false, 0);
    let (mut pass_of, mut merged, mut skipped) = (HashMap::new(), 0, 0);
    for (index, command) in commands.iter().enumerate() {
        clamp.note_work_upto(commands, index);
        epochs = epochs.max(r.ledger.len());
        if skip.contains(&index) {
            continue;
        }
        if let Command::CopyMemory(_) = command {
            run.push(index);
            continue;
        }
        if !run.is_empty() && !r.pass {
            r.copies(&mut run);
        }
        if let Command::Barrier(barriers) = command {
            let in_pass = r.pass;
            let titled = exact.title(commands, index, barriers, in_pass);
            let elided = if matches!(titled, Cow::Owned(_)) { None } else { elide.as_ref() };
            let Some(barriers) = super::kept(index, &titled, None, elided) else { continue };
            clamp.note_barriers(&barriers);
            let may = !in_pass || rules.in_pass && later.is_some() && r.ledger.is_on() || !(drew && super::has_draw_after_in_pass(commands, index, on, starts));
            let narrowed = narrowed_full_cow(&barriers, &mut dirty, || last_cond.is_some_and(|l| l > index), &mut clamp, NarrowCtx {
                commands,
                index,
                domains: &mut domains,
                allow_drop: may,
                allow_dst: may,
                elide: elide.as_ref(),
                starts_batch: &starts,
                ledger: &mut r.ledger,
                later: later.as_ref(),
                disjoint: None,
            });
            exact.note_emitted_barriers(&narrowed);
            if in_pass {
                if narrowed.iter().all(super::is_noop_barrier) {
                    continue;
                }
                if super::is_trailing_in_pass(commands, index, on, starts) {
                    narrowed.iter().for_each(|b| crate::stream_opt::coalesce_one(&mut deferred, *b));
                    continue;
                }
                r.end(&mut deferred);
                drew = false;
                reopen = last_begin;
            }
            r.push(&narrowed);
            continue;
        }
        if starts(index) && !early_clamps.contains(&index) {
            if r.pass {
                r.end(&mut deferred);
                drew = false;
                reopen = last_begin;
            }
            if !clamp.shares() {
                r.flush();
            }
            r.clamp(&mut clamp, index, true, index == lap);
            dirty = dirty.union(WorkStages::COMPUTE);
            domains.note_stages(WorkStages::COMPUTE);
        }
        match command {
            Command::EndRendering
                if rules.merge
                    && !exact.is_pending()
                    && r.pass
                    && pass_merge::may_wait(&deferred, true)
                    && run.is_empty()
                    && let Some(next) = last_begin
                        .and_then(|prev| pass_merge::mergeable_same_target(commands, index, prev, on, starts)) =>
            {
                skip = vec![next];
                merged += usize::from(!deferred.is_empty());
            }
            Command::EndRendering => {
                (reopen, last_begin, drew) = (None, None, false);
                if r.pass {
                    r.end(&mut deferred);
                }
            }
            Command::BeginTarget { color, depth, clear, .. } => {
                (reopen, drew) = (None, false);
                if r.pass {
                    r.end(&mut deferred);
                }
                if rules.lean && pass_lean::empty(commands, index, on) && pass_lean::filled(command, crate::target_layout::get) {
                    (last_begin, skipped) = (None, skipped + 1);
                    skip.clear();
                    continue;
                }
                let (opens, color_from, depth_from) = crate::stream_opt::begin_target_barriers(color, *depth);
                let fused = crate::stream_opt::plan_fused_clears(
                    commands, index, color, *depth, &color_from, depth_from, *clear, 0.0, true,
                );
                let (early, early_clamp) = super::before_draws_with_fused(commands, index, &fused.skipped_indices, starts);
                r.ledger.images(&opens);
                if !opens.iter().all(|b| matches!(b, Barrier::Image { src, .. } if src.is_empty())) {
                    r.ledger.flush();
                }
                let mut front = Vec::new();
                for &at in &early {
                    let Command::Barrier(barriers) = &commands[at] else { continue };
                    let titled = exact.title(commands, at, barriers, false);
                    let Some(barriers) = super::kept(at, &titled, None, elide.as_ref()) else { continue };
                    clamp.note_barriers(&barriers);
                    let narrowed = narrowed_full_cow(&barriers, &mut dirty, || last_cond.is_some_and(|l| l > at), &mut clamp, NarrowCtx {
                        commands,
                        index: at,
                        domains: &mut domains,
                        allow_drop: true,
                        allow_dst: true,
                        elide: elide.as_ref(),
                        starts_batch: &starts,
                        ledger: &mut r.ledger,
                        later: later.as_ref(),
                        disjoint: None,
                    });
                    exact.note_emitted_barriers(&narrowed);
                    if !narrowed.is_empty() && front.is_empty() {
                        let close = super::empty_close_order(command);
                        r.ledger.issued(&close);
                        front.push(close);
                    }
                    narrowed.iter().for_each(|b| crate::stream_opt::coalesce_one(&mut front, *b));
                }
                if let Some(b) = exact.before_pass(commands, index, &early, false, &mut r.ledger) {
                    crate::stream_opt::coalesce_one(&mut front, b);
                }
                r.opens(command, &front);
                if let Some(at) = early_clamp {
                    early_clamps.push(at);
                    r.clamp(&mut clamp, at, false, at == lap);
                    dirty = dirty.union(WorkStages::COMPUTE);
                    domains.note_stages(WorkStages::COMPUTE);
                }
                r.begin(command);
                r.items.push(Item::Work(index));
                r.ledger.graphics();
                skip = fused.skipped_indices;
                skip.extend_from_slice(&early);
                last_begin = Some(command);
                dirty = dirty.union(WorkStages::GRAPHICS);
                domains.note_stages(WorkStages::GRAPHICS);
            }
            // (A clear that does not reopen its pass goes the way of a copy below.)
            Command::ClearTarget { image, value, area, .. }
                if !r.pass
                    && reopen.is_some_and(|b| crate::stream_clear::begin_holds(b, *image, area.as_deref(), *value)) =>
            {
                let begin = reopen.take().expect("asked above");
                let owed = exact.before_pass(commands, index, &[], false, &mut r.ledger);
                r.push(owed.as_slice());
                r.reopen(begin);
                r.items.push(Item::Work(index));
                drew = false;
                dirty = dirty.union(WorkStages::GRAPHICS);
                domains.note_stages(WorkStages::GRAPHICS);
            }
            c if is_pure_state(c) => null.note(c),
            c if is_draw(c) || matches!(c, Command::BeginConditional { .. } | Command::EndConditional) => {
                if !matches!(c, Command::EndConditional)
                    && !r.pass
                    && let Some(begin) = reopen.take()
                {
                    let owed = exact.before_pass(commands, index, &[], redirected(index), &mut r.ledger);
                    r.push(owed.as_slice());
                    r.reopen(begin);
                }
                drew |= !matches!(c, Command::EndConditional);
                if !r.pass {
                    let owed = exact.before_work(c, redirected(index), &mut r.ledger);
                    r.push(owed.as_slice());
                    r.flush();
                }
                if !null.drops(c) {
                    r.items.push(Item::Work(index));
                }
                if is_draw(c) {
                    if r.pass {
                        pass_of.insert(index, r.passes);
                    }
                    crate::target_layout::note_graphics_draw();
                }
                dirty = dirty.union(crate::stream_opt::command_work_stages(c));
                domains.note_command(c);
                r.ledger.command(c, null.drops(c));
            }
            Command::Dispatch { .. } | Command::DispatchIndirect { .. } if rules.null && null.drops(command) => {}
            c => {
                if r.pass {
                    r.end(&mut deferred);
                    drew = false;
                    reopen = last_begin;
                }
                let owed = exact.before_work(c, redirected(index), &mut r.ledger);
                r.push(owed.as_slice());
                r.flush();
                if !null.drops(c) {
                    r.items.push(Item::Work(index));
                }
                if matches!(c, Command::Dispatch { .. } | Command::DispatchIndirect { .. }) {
                    crate::target_layout::note_compute_dispatch();
                }
                dirty = dirty.union(crate::stream_opt::command_work_stages(c));
                domains.note_command(c);
                r.ledger.command(c, null.drops(c));
            }
        }
    }
    r.pass = false;
    r.close();
    r.push(&deferred);
    r.copies(&mut run);
    r.push(exact.at_end().as_slice());
    r.flush();
    let (items, calls) = (r.items, r.calls);
    drop(clamp);
    let clamped = (0..commands.len()).filter_map(|i| plan.redirect(i).map(|r| (i, CLAMP + r.batch))).collect();
    Live { issued: Issued { items }, calls, batches: plan.batches.len(), clamped, epochs, pass_of, merged, skipped }
}

/// The title's barriers alone. Ones with nothing recorded between them are one batch, as the
/// pending set makes them.
pub fn promise(commands: &[Command], ran: impl Fn(usize) -> bool) -> Issued {
    let (mut items, mut batch) = (Vec::new(), Vec::new());
    for (index, command) in commands.iter().enumerate() {
        match command {
            Command::Barrier(b) => batch.extend(b.iter().map(lower_barrier)),
            _ if ran(index) => {
                if !batch.is_empty() {
                    items.push(Item::Batch(std::mem::take(&mut batch)));
                }
                items.push(Item::Work(index));
            }
            _ => {}
        }
    }
    Issued { items }
}

/// The records indirect commands read, by command.
pub type Records = HashMap<usize, u64>;

fn ordered(i: &Issued, a: usize, x: Access, b: usize, y: Access) -> bool {
    match (i.position(a), i.position(b)) {
        (Some(p), Some(q)) => p < q && i.orders(a, x, b, y),
        _ => false,
    }
}

/// What the title's barriers order and `live` does not. An indirect record is read by its clamp
/// batch, and the clamped copy by the command.
pub fn broken(commands: &[Command], accesses: &Accesses, records: &Records, live: &Live) -> Vec<String> {
    let promise = promise(commands, |i| accesses.contains_key(&i) || records.contains_key(&i));
    let mut out = Vec::new();
    let target = |a: Access| a.stage == S::COLOR_ATTACHMENT_OUTPUT;
    let one_pass = |i, j| live.pass_of.get(&i).is_some_and(|p| live.pass_of.get(&j) == Some(p));
    for (i, a, j, b) in Issued::pairs(accesses) {
        if target(a) && target(b) && one_pass(i, j) {
            continue;
        }
        if ordered(&promise, i, a, j, b) && !ordered(&live.issued, i, a, j, b) {
            out.push(format!("{i} -> {j}: {a:?} {b:?}"));
        }
    }
    let read = |res, stage, access| Access { res, write: false, stage, access };
    for (&at, &res) in records {
        let direct = read(res, S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ);
        let (by, how) = match live.clamped.get(&at) {
            Some(&by) => (by, read(res, S::COMPUTE_SHADER, A::SHADER_STORAGE_READ)),
            None => (at, direct),
        };
        if by != at {
            let ring = Access { res: u64::MAX, write: true, stage: S::COMPUTE_SHADER, access: A::SHADER_STORAGE_WRITE };
            if !ordered(&live.issued, by, ring, at, direct) {
                out.push(format!("ring of {at}"));
            }
        }
        for (&w, list) in accesses {
            for &a in list.iter().filter(|a| a.write && a.res == res) {
                if w < at && ordered(&promise, w, a, at, direct) && !ordered(&live.issued, w, a, by, how) {
                    out.push(format!("{w} -> record of {at}: {a:?}"));
                }
                if w > at && ordered(&promise, at, direct, w, a) && !ordered(&live.issued, by, how, w, a) {
                    out.push(format!("record of {at} -> {w}: {a:?}"));
                }
            }
        }
    }
    out
}
