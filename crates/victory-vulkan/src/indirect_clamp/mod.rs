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

use std::collections::HashMap;

use ash::vk;

use crate::stream::Command;

pub mod draw;
pub mod gpu;
mod log;
mod one_dim;
pub mod precise;
pub mod scope;
pub mod shader;
pub mod writes;
#[cfg(test)]
mod sim;
#[cfg(test)]
pub(crate) mod tests;
#[cfg(test)]
mod tests_draw;
#[cfg(test)]
mod tests_scope;
#[cfg(test)]
mod tests_span;
#[cfg(test)]
mod tests_one_dim;

pub use log::fields;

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
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_CLAMP").is_none_or(|v| v != "0"))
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
pub fn barriers() -> Barriers {
    static MODE: std::sync::OnceLock<Barriers> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_barriers(std::env::var("VICTORY_DISPATCH_BARRIERS").ok().as_deref()))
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
pub fn draws_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_CLAMP_DRAWS").is_none_or(|v| v != "0"))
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

/// The rule the shader implements, one record at a time. A record over the
/// device limits is invalid, and cutting it to the limit would still launch
/// a huge grid (the limit itself is millions of workgroups), so it is not
/// clamped: it is **zeroed** (draw or dispatch nothing) when any axis is over
/// its limit, the product is over the total limit, or any word has its high
/// bit set (a negative or uninitialised value, never a real count).
pub fn clamp_record(record: [u32; 3], limits: &Limits) -> ([u32; 3], Verdict) {
    let one = limits.is_one_dimension();
    let [x, y, z] = if one { [record[0], 1, 1] } else { record };
    let record = [x, y, z];
    let absurd = (x | y | z) & 0x8000_0000 != 0;
    let mut over = x > limits.axis[0] || (!one && (y > limits.axis[1] || z > limits.axis[2]));
    if !over && !absurd && limits.total != u64::MAX && z != 0 {
        over = u64::from(x) * u64::from(y) > limits.total / u64::from(z);
    }
    if over || absurd {
        ([0; 3], Verdict::Zeroed)
    } else {
        (record, Verdict::Kept)
    }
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
}

/// Where one command's arguments went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Redirect {
    pub batch: usize,
    /// Ring offset of its first record, relative to the batch.
    pub dst: u64,
    /// Ring offset of its clamped count word, relative to the batch.
    pub count_dst: Option<u64>,
}

/// Where the batches go and which commands they redirect.
#[derive(Debug, Default)]
pub struct Plan {
    pub batches: Vec<Batch>,
    at: HashMap<usize, usize>,
    redirects: HashMap<usize, Redirect>,
}

impl Plan {
    /// The batch to record in front of command `index`.
    pub fn batch_at(&self, index: usize) -> Option<(usize, &Batch)> {
        let b = *self.at.get(&index)?;
        Some((b, &self.batches[b]))
    }

    /// The redirect of command `index`.
    pub fn redirect(&self, index: usize) -> Option<Redirect> {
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
}

fn align16(v: u64) -> u64 {
    (v + 15) & !15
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

/// The indirect draw `command` as a run item: `(item, is a vertex draw)`.
fn draw_item(index: usize, command: &Command) -> Option<(Item, bool)> {
    let item = |buffer: &vk::Buffer, offset: &u64, records: u32, words: u32, count: Option<(vk::Buffer, u64)>| Item {
        index,
        src: *buffer,
        src_offset: *offset,
        records,
        words,
        count,
    };
    let (it, vertex) = match command {
        Command::DrawMeshTasksIndirect { buffer, offset, count } => (item(buffer, offset, *count, 3, None), false),
        Command::DrawMeshTasksIndirectCount { buffer, offset, count_buffer, count_offset, max_count } => {
            (item(buffer, offset, *max_count, 3, Some((*count_buffer, *count_offset))), false)
        }
        Command::DrawIndirect { buffer, offset, count } => (item(buffer, offset, *count, DRAW_WORDS, None), true),
        Command::DrawIndexedIndirect { buffer, offset, count } => {
            (item(buffer, offset, *count, INDEXED_WORDS, None), true)
        }
        Command::DrawIndirectCount { buffer, offset, count_buffer, count_offset, max_count } => {
            (item(buffer, offset, *max_count, DRAW_WORDS, Some((*count_buffer, *count_offset))), true)
        }
        Command::DrawIndexedIndirectCount { buffer, offset, count_buffer, count_offset, max_count } => {
            (item(buffer, offset, *max_count, INDEXED_WORDS, Some((*count_buffer, *count_offset))), true)
        }
        _ => return None,
    };
    (1..=MAX_RECORDS).contains(&it.records).then_some((it, vertex))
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
    let mut plan = Plan::default();
    if !enabled() {
        return plan;
    }
    let spans = mode != Barriers::All;
    let exact = mode == Barriers::Exact;
    let precise = mode == Barriers::Precise;
    let mut wr = precise::Writers::default();
    let mut hint: Option<&precise::DispatchHint> = None;
    // The compute pipeline bound, and whether a dispatch of the open span may have written.
    let (mut compute, mut writers) = (0u64, Vec::<u64>::new());
    let self_ok = exact && writes::same_pipeline_ok();
    let draws = draws_enabled();
    let mut run = Run::default();
    let mut in_conditional = false;
    let mut bound = 0u64;
    for (index, command) in commands.iter().enumerate() {
        if let Command::BindPipeline { point: vk::PipelineBindPoint::GRAPHICS, pipeline, .. } = command {
            bound = vk::Handle::as_raw(*pipeline);
        }
        if let Command::BindPipeline { point: vk::PipelineBindPoint::COMPUTE, pipeline, .. } = command {
            compute = vk::Handle::as_raw(*pipeline);
        }
        if spans && !run.disp.is_empty() && !continues_span(command) {
            let disp = std::mem::take(&mut run.disp);
            emit(&mut plan, Kind::Dispatch, disp, Vec::new());
        }
        if run.disp.is_empty() {
            writers.clear();
            wr.clear();
        }
        let drawn = if in_conditional { None } else { draw_item(index, command) };
        match command {
            Command::DispatchIndirect { buffer, offset } if !in_conditional => {
                let item = Item {
                    index,
                    src: *buffer,
                    src_offset: *offset,
                    records: 1,
                    words: 3,
                    count: None,
                };
                let mut disp = std::mem::take(&mut run.disp);
                flush(&mut plan, &mut run);
                let h = hint.take();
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
                }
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
                if precise && !run.disp.is_empty() {
                    wr.note(may_write(compute), hint);
                }
                hint = None;
                let disp = std::mem::take(&mut run.disp);
                flush(&mut plan, &mut run);
                run.disp = disp;
            }
            _ if drawn.is_some() => {
                let Some((item, vertex)) = drawn else { continue };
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

/// Whether `barrier` makes earlier writes visible to a *compute shader's storage read*, which is
/// how the clamp reads the records. [`Barriers::Title`] relies on the title's barrier in front of
/// a batch for that (a title barrier that only names `DRAW_INDIRECT` / `INDIRECT_COMMAND_READ` as
/// its consumer, as for an `ExecuteIndirect`, would not cover it). Image barriers carry no buffer
/// memory dependency.
pub fn covers_clamp_read(barrier: &crate::command::Barrier) -> bool {
    use crate::command::Barrier;
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let reads = A::SHADER_READ | A::SHADER_STORAGE_READ | A::MEMORY_READ;
    match *barrier {
        Barrier::Memory { dst_access, .. } => dst_access.intersects(reads),
        Barrier::MemoryScoped { dst_stage, dst_access, .. } => {
            dst_stage.intersects(S::COMPUTE_SHADER | S::ALL_COMMANDS) && dst_access.intersects(reads)
        }
        Barrier::Image { .. } => false,
    }
}

fn place(plan: &mut Plan, batch: usize, item: &Item, g: &Group, rel: u64) {
    plan.redirects.insert(
        item.index,
        Redirect {
            batch,
            dst: g.dst + rel,
            count_dst: item.count.map(|_| g.count_dst),
        },
    );
}

/// Commands an indirect-dispatch span ([`Barriers::Title`]) may contain: other dispatches and
/// state. A draw, a barrier, a copy, a pass edge, a query: anything else ends it.
fn continues_span(command: &Command) -> bool {
    matches!(command, Command::Dispatch { .. } | Command::DispatchIndirect { .. })
        || crate::stream_opt::is_pure_state(command)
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

/// Bytes of `records` records of `words` words.
fn span(records: u32, words: u32) -> u64 {
    u64::from(records) * u64::from(words) * 4
}

/// Turns one run into a batch: items of one buffer and record size with no
/// count word merge into shared copies when their ranges touch and their
/// records line up.
fn emit(plan: &mut Plan, kind: Kind, items: Vec<Item>, consumers: Vec<u64>) {
    let start = items.iter().map(|i| i.index).min().unwrap_or(0);
    let batch = plan.batches.len();
    let mut groups: Vec<Group> = Vec::new();
    let mut bytes = 0u64;
    let (counted, plain): (Vec<&Item>, Vec<&Item>) = items.iter().partition(|i| i.count.is_some());
    for item in counted {
        let dst = bytes;
        bytes = align16(bytes + span(item.records, item.words));
        let count_dst = bytes;
        bytes += 16;
        groups.push(Group {
            src: item.src,
            src_offset: item.src_offset,
            records: item.records,
            words: item.words,
            count: item.count,
            dst,
            count_dst,
        });
        place(plan, batch, item, &groups[groups.len() - 1], 0);
    }
    let mut plain = plain;
    plain.sort_by_key(|i| (vk::Handle::as_raw(i.src), i.words, i.src_offset));
    let mut members: Vec<(usize, &Item)> = Vec::new();
    let mut open: Option<usize> = None;
    for item in plain {
        let rec = u64::from(item.words) * 4;
        let end = item.src_offset + span(item.records, item.words);
        match open.map(|g| (g, &groups[g])) {
            // A record of one draw read from the middle of another's would be judged at the
            // wrong word: only records that line up merge.
            Some((g, cur))
                if cur.src == item.src
                    && cur.words == item.words
                    && (item.src_offset - cur.src_offset) % rec == 0
                    && item.src_offset <= cur.src_offset + span(cur.records, cur.words) + MERGE_GAP =>
            {
                let new_end = end.max(cur.src_offset + span(cur.records, cur.words));
                groups[g].records = ((new_end - cur.src_offset) / rec) as u32;
                members.push((g, item));
            }
            _ => {
                groups.push(Group {
                    src: item.src,
                    src_offset: item.src_offset,
                    records: item.records,
                    words: item.words,
                    count: None,
                    dst: 0,
                    count_dst: 0,
                });
                open = Some(groups.len() - 1);
                members.push((groups.len() - 1, item));
            }
        }
    }
    // Plain groups were pushed after the counted ones and have no ring
    // offsets yet: lay them out now that their sizes are final.
    for g in groups.iter_mut().filter(|g| g.count.is_none()) {
        g.dst = bytes;
        bytes = align16(bytes + span(g.records, g.words));
    }
    for (g, item) in members {
        let rel = item.src_offset - groups[g].src_offset;
        place(plan, batch, item, &groups[g], rel);
    }
    plan.at.insert(start, batch);
    plan.batches.push(Batch {
        start,
        kind,
        groups,
        bytes,
        consumers,
    });
}
