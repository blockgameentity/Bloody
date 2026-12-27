//! A GPU-side clamp of indirect group counts (`VICTORY_INDIRECT_CLAMP`, on by
//! default; `=0` is off).
//!
//! Vulkan requires `groupCountX/Y/Z` of `vkCmdDrawMeshTasksIndirectEXT` and
//! `vkCmdDispatchIndirect` records to be within the device limits (and the
//! mesh total within `maxMeshWorkGroupTotalCount`). The records are written
//! by the title's own culling kernels, so a race or a stale buffer can hand
//! the driver garbage, which is undefined behaviour and in practice a
//! context-switch timeout (Xid 109) when it is merely huge.
//!
//! The stream's replay therefore runs a tiny compute pass in front of each
//! *run* of indirect mesh draws (all of them at once, merged by buffer range)
//! and in front of each indirect dispatch: it copies the records into a
//! device-local scratch ring and **zeroes** every record that is over a limit
//! (an axis, the total, the mesh sanity cap `VICTORY_INDIRECT_MESH_MAX` or the
//! dispatch sanity cap `VICTORY_INDIRECT_DISPATCH_MAX`, 4M groups by default)
//! or whose words have the high bit set; the draw or dispatch is pointed at
//! the copy. Records are zeroed, not clamped: a limit-sized grid is millions
//! of workgroups and would itself time the GPU out. A `*Count` variant also
//! gets its count word copied, cut to `max_count`.
//!
//! Vertex draws (`vkCmdDraw[Indexed]Indirect[Count]`) go through the same
//! pass with their own shader ([`draw`]): a record whose vertex/index count or
//! instance count has the high bit set, or whose `count * instances` passes
//! `VICTORY_INDIRECT_DRAW_MAX` (2^26 by default), is zeroed (b11: the hair blur
//! draw read a vertex count of `0xffebfc2c` and timed the GPU out).
//! `VICTORY_INDIRECT_CLAMP_DRAWS=0` leaves vertex draws out.
//!
//! * [`plan`] is pure: it reads a command list and says where batches go and
//!   which commands are redirected. [`crate::Stream::record`] and its layout
//!   trace both use it, so they agree on where a pass is closed.
//! * [`gpu`] owns the pipelines, the ring and the statistics; `log` reads them.
//! * [`shader`] and [`draw`] are the SPIR-V; `sim` (tests) runs them on the CPU.
//! * `table` is what a batch records between its barriers: one dispatch over a table of its
//!   ranges (`table_shader`, `VICTORY_CLAMP_TABLE`, `=0` = one dispatch a range).

use ash::vk;

use crate::stream::Command;

mod ahead;
mod big_table;
mod big_table_shader;
mod dedup;
pub mod draw;
pub mod gpu;
mod log;
mod emit;
mod hoist;
mod null_skip;
mod one_dim;
mod pipelines;
pub mod precise;
mod replay;
pub mod scope;
pub mod shader;
mod switches;
mod table;
mod table_shader;
pub mod writes;
#[cfg(test)]
mod sim;
#[cfg(test)]
pub(crate) mod tests;
#[cfg(test)]
mod tests_null;
#[cfg(test)]
mod tests_hoist;
#[cfg(test)]
mod tests_ahead;
#[cfg(test)]
mod tests_draw;
#[cfg(test)]
mod tests_scope;
#[cfg(test)]
mod tests_span;
#[cfg(test)]
mod tests_one_dim;
#[cfg(test)]
mod tests_table;
#[cfg(test)]
mod tests_big_table;
#[cfg(test)]
mod tests_dedup;
#[cfg(test)]
mod tests_deep;

pub use log::fields;
pub use null_skip::enabled as skip_null_enabled;
pub use switches::through_null as through_null_enabled;
pub use one_dim::clamp_record;
pub(crate) use table::keep_push;
pub use scope::covers_clamp_read;
pub(crate) use ahead::POST;
pub(crate) use null_skip::Null;
use emit::{Map, draw_item, emit};

/// Bytes of one mesh-task or dispatch argument record (three `u32`).
pub const RECORD: u64 = 12;
/// Words of one `VkDrawIndirectCommand`.
pub const DRAW_WORDS: u32 = 4;
/// Words of one `VkDrawIndexedIndirectCommand`.
pub const INDEXED_WORDS: u32 = 5;
/// The most records one item may name (a larger one is passed through).
pub const MAX_RECORDS: u32 = 1 << 22;
/// Two ranges of one buffer further apart than this are separate copies. Zero:
/// a gap between two draws holds records no draw reads (other data of the
/// buffer); copying it made the clamp "zero" foreign words and inflate its
/// counters (taint2a: 5-8% of records).
const MERGE_GAP: u64 = 0;

/// Whether the clamp is on (`VICTORY_INDIRECT_CLAMP=0` turns it off).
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
    let on = std::env::var_os("VICTORY_INDIRECT_CLAMP").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// How the clamp orders itself against the title's own work (`VICTORY_DISPATCH_BARRIERS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Barriers {
    /// `all` (`VICTORY_DISPATCH_BARRIERS=all`, the old default): one clamp batch per indirect dispatch, drained against *all* earlier work
    /// (`ALL_COMMANDS` -> compute) and followed by its own barrier.
    All,
    /// `title` (opt-in): the indirect dispatches between two of the title's barriers share one batch,
    /// and the batch waits only for work recorded since the title's last barrier (nothing when
    /// the title's barrier was the previous command), or for everything when the ring wrapped or
    /// the title's last memory barrier does not cover a compute storage read ([`covers_clamp_read`]).
    /// The title's barriers say what may overlap; the clamp adds none of its own between them.
    Title,
    /// `exact` (`VICTORY_DISPATCH_BARRIERS=exact`): [`Barriers::Title`] with the span ended in front of
    /// any indirect dispatch that follows a dispatch whose pipeline may write memory
    /// ([`writes`]): each record is then read after everything that could have written it, as in
    /// `all`, while spans of dispatches that only read stay one batch.
    Exact,
    /// `precise` (`VICTORY_DISPATCH_BARRIERS=precise`): [`Barriers::Exact`] with the recorder's
    /// per-dispatch write sets and record addresses ([`precise`]): a span ends only when an
    /// earlier dispatch's writes overlap a later indirect dispatch's record.
    Precise,
}

/// The mode (`VICTORY_DISPATCH_BARRIERS=all|title|exact|precise`, default `precise` since 2026-12-19).
///
/// `all` drained the whole GPU in front of every indirect dispatch and added a barrier behind its clamp
/// pass, so a title's chain of indirect dispatches that the console runs side by side (no barrier between
/// them) ran strictly one after another. The particle chain of a street frame is 74 `CS_UpdateParticles`
/// + 74 `CS_DrawBatch` + 53 `CS_CollisionRaytraced` dispatches of ONE 64-thread workgroup each (4 shared UAV
/// ranges, none holding a record; `w47-diag`), 8.1 + 4.8 + 2.9 ms of pure latency under `all` (110 us per
/// one-wave dispatch) and absent from the top 40 under `precise` (`w35-precise` vs `w35-plain`: 7.6 / 4.5 /
/// 2.7 ms -> below 0.8 ms). `title` stays opt-in: a bs3 replay A/B moved 101k px in 6 pass targets because
/// some dispatch inside a span feeds a later one; `precise` ends a span exactly there (a write set that
/// overlaps the later record, or an unresolved write set) and is `exact` for a dispatch without a hint.
/// `=all` restores the old drain.
#[inline]
pub fn barriers() -> Barriers {
    static MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match MODE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Barriers::All,
        2 => Barriers::Title,
        3 => Barriers::Exact,
        4 => Barriers::Precise,
        _ => init_barriers(&MODE),
    }
}

#[cold]
fn init_barriers(slot: &std::sync::atomic::AtomicU8) -> Barriers {
    let mode = parse_barriers(std::env::var("VICTORY_DISPATCH_BARRIERS").ok().as_deref());
    let code = match mode {
        Barriers::All => 1,
        Barriers::Title => 2,
        Barriers::Exact => 3,
        Barriers::Precise => 4,
    };
    slot.store(code, std::sync::atomic::Ordering::Relaxed);
    mode
}

/// [`barriers`] of one `VICTORY_DISPATCH_BARRIERS` value (`None` = unset).
pub(crate) fn parse_barriers(value: Option<&str>) -> Barriers {
    match value.map(str::trim) {
        Some("all" | "0") => Barriers::All,
        Some("title") => Barriers::Title,
        Some("exact") => Barriers::Exact,
        _ => Barriers::Precise,
    }
}

/// Whether vertex draws are clamped too (`VICTORY_INDIRECT_CLAMP_DRAWS=0` leaves them out).
#[inline]
pub fn draws_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_draws_enabled(&ON),
    }
}

#[cold]
fn init_draws_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_INDIRECT_CLAMP_DRAWS").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// What kind of record a group holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `VkDrawMeshTasksIndirectCommandEXT`.
    Mesh,
    /// `VkDispatchIndirectCommand`.
    Dispatch,
    /// `VkDrawIndirectCommand` or `VkDrawIndexedIndirectCommand` (each group says which by its
    /// record size, [`Group::words`]).
    Draw,
}

/// The limits one kind of record is held to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Per axis.
    pub axis: [u32; 3],
    /// The product of the three; `u64::MAX` for "no limit".
    pub total: u64,
}

/// What the rule did to one record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Passed through as it was.
    Kept,
    /// Replaced by `0, 0, 0`.
    Zeroed,
}

/// Whether a record's words have the high bit set (counted separately: the
/// signature of an underflow or uninitialised memory).
pub fn is_absurd(record: [u32; 3]) -> bool {
    (record[0] | record[1] | record[2]) & 0x8000_0000 != 0
}

/// One copy: `records` records of `src` at `src_offset` (merged from several
/// draws of one buffer), landing at `dst` in the ring (relative to the batch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub src: vk::Buffer,
    pub src_offset: u64,
    pub records: u32,
    /// Words of one record: 3 (mesh tasks, dispatch), [`DRAW_WORDS`] or [`INDEXED_WORDS`].
    pub words: u32,
    /// The count word's buffer and offset, for a `*Count` draw.
    pub count: Option<(vk::Buffer, u64)>,
    pub dst: u64,
    /// Where the clamped count word lands (relative), when there is one.
    pub count_dst: u64,
    /// Title VA range of this group's records; `None` if unknown for any member or if counted.
    pub record: Option<precise::Record>,
}

/// The copies in front of one run of indirect commands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    /// The command the batch is recorded in front of.
    pub start: usize,
    pub kind: Kind,
    pub groups: Vec<Group>,
    /// Ring bytes the batch needs.
    pub bytes: u64,
    /// Raw handles of the graphics pipelines bound at the batch's draws (first three, for the
    /// log: the consumer of a zeroed record).
    pub consumers: Vec<u64>,
    /// Where the records lie in the title's memory; `None`: not known for all of them.
    pub records: Option<Vec<precise::Record>>,
}

/// Where one command's arguments went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Redirect {
    pub batch: usize,
    /// Index of the owning [`Group`] inside [`Batch::groups`].
    pub group: usize,
    /// Ring offset of its first record, relative to the batch.
    pub dst: u64,
    /// Ring offset of its clamped count word, relative to the batch.
    pub count_dst: Option<u64>,
}

/// Where the batches go and which commands they redirect.
#[derive(Debug, Default)]
pub struct Plan {
    pub batches: Vec<Batch>,
    at: Map<usize, Vec<usize>>,
    redirects: Map<usize, Redirect>,
    /// Indirect commands left without a batch because their pipeline bind is null ([`null_skip`]).
    pub skipped_null: u32,
    /// Indirect dispatches that share a batch with one on the other side of a barrier or pass edge.
    pub joined: u32,
    /// Clamp passes not needed because a writer's deep table slots were proved ([`precise::Writers::spared`]).
    pub deep_spared: u32,
    /// Extra anchor merges enabled by `VICTORY_CLAMP_PRE_TIGHT=1`.
    pub tight_merged: u32,
}

impl Plan {
    /// The first batch to record in front of command `index`.
    #[inline]
    pub fn batch_at(&self, index: usize) -> Option<(usize, &Batch)> {
        if self.batches.is_empty() {
            return None;
        }
        let b = *self.at.get(&index)?.first()?;
        Some((b, &self.batches[b]))
    }

    /// Every batch to record in front of command `index`, in order.
    pub fn batches_at(&self, index: usize) -> impl Iterator<Item = (usize, &Batch)> {
        self.at.get(&index).into_iter().flatten().map(|&b| (b, &self.batches[b]))
    }

    /// The redirect of command `index`.
    #[inline]
    pub fn redirect(&self, index: usize) -> Option<Redirect> {
        if self.batches.is_empty() {
            return None;
        }
        self.redirects.get(&index).copied()
    }

    /// Whether the plan has nothing in it.
    pub fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }
}

struct Item {
    index: usize,
    src: vk::Buffer,
    src_offset: u64,
    records: u32,
    /// Words of one record (3, 4 or 5).
    words: u32,
    count: Option<(vk::Buffer, u64)>,
    /// Where the record lies in title memory, when the recorder said.
    record: Option<precise::Record>,
}

/// Commands a run of draws may contain without anything being written that
/// a clamped record could depend on.
fn continues_run(command: &Command) -> bool {
    crate::stream_opt::is_draw(command)
        || crate::stream_opt::is_pure_state(command)
        || matches!(
            command,
            Command::BindPipeline { .. }
                | Command::BindDescriptorSets { .. }
                | Command::PushDescriptorBuffer { .. }
                | Command::PushConstants { .. }
        )
}

/// One open run: its mesh-task items, its vertex-draw items and the graphics pipelines bound at
/// them.
#[derive(Default)]
struct Run {
    mesh: Vec<Item>,
    mesh_consumers: Vec<u64>,
    draw: Vec<Item>,
    draw_consumers: Vec<u64>,
    /// Indirect dispatches of the open span ([`Barriers::Title`] only).
    disp: Vec<Item>,
}

fn note_consumer(list: &mut Vec<u64>, bound: u64) {
    if bound != 0 && list.len() < 3 && !list.contains(&bound) {
        list.push(bound);
    }
}

/// Plans the clamp for `commands`.
///
/// A run is the commands from one indirect draw to the next command that can
/// write memory (a dispatch, a copy, a barrier, a pass boundary ...) or a
/// conditional-rendering edge; its mesh-task draws are one batch (in front of
/// the first of them) and its vertex draws another (in front of the first of
/// those). Draws inside an active conditional block are left alone: a
/// predicated batch would be skipped with their draws, but one hoisted over
/// the block's edge would not be.
pub fn plan(commands: &[Command]) -> Plan {
    plan_with(commands, barriers())
}

/// [`plan`] in an explicit mode. In [`Barriers::Title`] the indirect dispatches of a span with no
/// barrier, copy, pass boundary or draw between them are one batch in front of the first: the
/// title promises (by not placing a barrier) that nothing in the span writes another's records.
pub fn plan_with(commands: &[Command], mode: Barriers) -> Plan {
    plan_oracle(commands, mode, &|pipeline| writes::of(pipeline).any())
}

/// [`plan_with`] with the answer to "may the compute pipeline with this raw handle write
/// memory" given ([`Barriers::Exact`] asks it).
pub fn plan_oracle(commands: &[Command], mode: Barriers, may_write: &dyn Fn(u64) -> bool) -> Plan {
    let rules = Rules { join: scope::enabled() && switches::join(), through_null: switches::through_null() };
    plan_joined(commands, mode, may_write, rules)
}

/// What a span or a run may go on over.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rules {
    pub join: bool,
    /// [`switches::through_null`].
    pub through_null: bool,
}

/// [`plan_oracle`], and whether a [`Barriers::Precise`] span goes on over barriers
/// ([`switches::join`]). The clamp's own drain must then know every writer the barriers in between
/// would have ordered, which only the scoped one does.
pub(crate) fn plan_joined(commands: &[Command], mode: Barriers, may_write: &dyn Fn(u64) -> bool, rules: Rules) -> Plan {
    let mut plan = place_batches(commands, mode, may_write, rules);
    if hoist::enabled() {
        hoist::apply(&mut plan, commands);
    }
    if rules.join && switches::merge() && switches::share() {
        hoist::merge(&mut plan, commands, mode, may_write, rules.through_null);
    }
    plan
}

/// [`plan_with`] with every batch still in front of its first indirect command.
#[cfg(test)]
pub(crate) fn plan_unhoisted(commands: &[Command], mode: Barriers) -> Plan {
    place_batches(commands, mode, &|pipeline| writes::of(pipeline).any(), Rules { join: scope::enabled() && switches::join(), through_null: switches::through_null() })
}

fn place_batches(commands: &[Command], mode: Barriers, may_write: &dyn Fn(u64) -> bool, rules: Rules) -> Plan {
    let mut plan = Plan::default();
    if !enabled() {
        return plan;
    }
    let spans = mode != Barriers::All;
    let exact = mode == Barriers::Exact;
    let precise = mode == Barriers::Precise;
    let join = rules.join && precise;
    let mut crossed = false;
    let mut wr = precise::Writers::default();
    let mut hint: Option<&precise::DispatchHint> = None;
    // The compute pipeline bound, and whether a dispatch of the open span may have written.
    let (mut compute, mut writers) = (0u64, Vec::<u64>::new());
    let self_ok = exact && writes::same_pipeline_ok();
    let draws = draws_enabled();
    let mut run = Run::default();
    let mut in_conditional = false;
    let mut bound = 0u64;
    let (skip_null, mut null) = (null_skip::enabled(), null_skip::Null::default());
    let through_null = rules.through_null && skip_null;
    for (index, command) in commands.iter().enumerate() {
        null.note(command);
        if let Command::BindPipeline { point: vk::PipelineBindPoint::GRAPHICS, pipeline, .. } = command {
            bound = vk::Handle::as_raw(*pipeline);
        }
        if let Command::BindPipeline { point: vk::PipelineBindPoint::COMPUTE, pipeline, .. } = command {
            compute = vk::Handle::as_raw(*pipeline);
        }
        // Dropped by the recorder: as if it were not there.
        if through_null
            && !in_conditional
            && !matches!(command, Command::DispatchIndirect { .. })
            && draw_item(index, command).is_none()
            && null.drops(command)
        {
            hint = None;
            continue;
        }
        if spans && !run.disp.is_empty() && !(continues_span(command) || join && run.disp.len() < MAX_SPAN && crosses_span(command)) {
            let disp = std::mem::take(&mut run.disp);
            emit(&mut plan, Kind::Dispatch, disp, Vec::new());
        }
        if run.disp.is_empty() {
            writers.clear();
            wr.clear();
            crossed = false;
        } else {
            crossed |= !continues_span(command);
        }
        let drawn = if in_conditional { None } else { draw_item(index, command) };
        match command {
            // Dropped by the recorder (null bind): no records are read, nothing is written.
            Command::DispatchIndirect { .. } if !in_conditional && skip_null && null.compute() => {
                hint = None;
                plan.skipped_null += 1;
            }
            Command::DispatchIndirect { buffer, offset } if !in_conditional => {
                let h = hint.take();
                let item = Item {
                    index,
                    src: *buffer,
                    src_offset: *offset,
                    records: 1,
                    words: 3,
                    count: None,
                    record: h.and_then(precise::DispatchHint::record),
                };
                let mut disp = std::mem::take(&mut run.disp);
                flush(&mut plan, &mut run);
                // An earlier dispatch of the span may have written this record.
                let conflict = if precise {
                    !disp.is_empty() && wr.conflicts(h)
                } else {
                    exact && !disp.is_empty() && writers.iter().any(|&w| w != compute || !self_ok)
                };
                if conflict {
                    emit(&mut plan, Kind::Dispatch, std::mem::take(&mut disp), Vec::new());
                    writers.clear();
                    wr.clear();
                } else if precise && !disp.is_empty() {
                    plan.deep_spared += u32::from(wr.spared(item.record.as_ref()));
                }
                plan.joined += u32::from(crossed && !disp.is_empty());
                crossed = false;
                run.disp = disp;
                if spans {
                    writes::note_writer(&mut writers, exact && may_write(compute), compute);
                    if precise {
                        wr.note(may_write(compute), h);
                    }
                    run.disp.push(item);
                } else {
                    emit(&mut plan, Kind::Dispatch, vec![item], Vec::new());
                }
            }
            // A direct dispatch may write what a later draw's records say, but not what the
            // open dispatch span's say (the title would have put a barrier in between).
            Command::Dispatch { .. } if spans && !in_conditional => {
                writes::note_writer(&mut writers, exact && !run.disp.is_empty() && may_write(compute), compute);
                if precise && !run.disp.is_empty() && !(join && skip_null && null.compute()) {
                    wr.note(may_write(compute), hint);
                }
                hint = None;
                let disp = std::mem::take(&mut run.disp);
                flush(&mut plan, &mut run);
                run.disp = disp;
            }
            _ if drawn.is_some() => {
                let Some((item, vertex)) = drawn else { continue };
                if skip_null && null.graphics() {
                    plan.skipped_null += 1;
                    continue;
                }
                if !vertex {
                    run.mesh.push(item);
                    note_consumer(&mut run.mesh_consumers, bound);
                } else if draws {
                    run.draw.push(item);
                    note_consumer(&mut run.draw_consumers, bound);
                }
            }
            Command::DispatchHint(h) => hint = Some(h),
            Command::BeginConditional { .. } => {
                flush(&mut plan, &mut run);
                in_conditional = true;
            }
            Command::EndConditional => {
                flush(&mut plan, &mut run);
                in_conditional = false;
            }
            c if continues_run(c) => {}
            _ => flush(&mut plan, &mut run),
        }
    }
    flush(&mut plan, &mut run);
    if !run.disp.is_empty() {
        let disp = std::mem::take(&mut run.disp);
        emit(&mut plan, Kind::Dispatch, disp, Vec::new());
    }
    plan
}

/// Commands an indirect-dispatch span ([`Barriers::Title`]) may contain: other dispatches and
/// state. A draw, a barrier, a copy, a pass edge, a query: anything else ends it.
fn continues_span(command: &Command) -> bool {
    matches!(command, Command::Dispatch { .. } | Command::DispatchIndirect { .. })
        || crate::stream_opt::is_pure_state(command)
}

/// Most dispatches in one span that crosses barriers.
const MAX_SPAN: usize = 4096;

/// Commands a [`Barriers::Precise`] span may go on over ([`switches::join`]): they write no buffer.
/// The barrier may be there to order a dispatch before a record's read, but that dispatch either
/// ends the span (it may write a later record, [`precise::Writers`]) or ran before the span, where
/// the drain in front of the batch waits for it ([`ahead`]).
fn crosses_span(command: &Command) -> bool {
    matches!(
        command,
        Command::Barrier { .. } | Command::BeginTarget { .. } | Command::EndRendering | Command::ClearTarget { .. }
    )
}

fn flush(plan: &mut Plan, run: &mut Run) {
    // Mesh and vertex-draw items only: the dispatch span (if any) stays open.
    let disp = std::mem::take(&mut run.disp);
    let run = std::mem::replace(run, Run { disp, ..Run::default() });
    if !run.mesh.is_empty() {
        emit(plan, Kind::Mesh, run.mesh, run.mesh_consumers);
    }
    if !run.draw.is_empty() {
        emit(plan, Kind::Draw, run.draw, run.draw_consumers);
    }
}

