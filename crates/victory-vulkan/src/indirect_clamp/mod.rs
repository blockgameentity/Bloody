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
//! * [`plan`] is pure: it reads a command list and says where batches go and
//!   which commands are redirected. [`crate::Stream::record`] and its layout
//!   trace both use it, so they agree on where a pass is closed.
//! * [`gpu`] owns the pipeline, the ring and the statistics.
//! * [`shader`] is the SPIR-V; `sim` (tests) runs it on the CPU.

use std::collections::HashMap;

use ash::vk;

use crate::stream::Command;

pub mod gpu;
pub mod shader;
#[cfg(test)]
mod sim;
#[cfg(test)]
pub(crate) mod tests;

pub use gpu::fields;

/// Bytes of one indirect argument record (three `u32`).
pub const RECORD: u64 = 12;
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

/// What kind of record a group holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `VkDrawMeshTasksIndirectCommandEXT`.
    Mesh,
    /// `VkDispatchIndirectCommand`.
    Dispatch,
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
    let [x, y, z] = record;
    let absurd = (x | y | z) & 0x8000_0000 != 0;
    let mut over = x > limits.axis[0] || y > limits.axis[1] || z > limits.axis[2];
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

/// Plans the clamp for `commands`.
///
/// A run is the commands from one indirect mesh draw to the next command
/// that can write memory (a dispatch, a copy, a barrier, a pass boundary ...)
/// or a conditional-rendering edge. Draws inside an active conditional block
/// are left alone: a predicated batch would be skipped with their draws, but
/// one hoisted over the block's edge would not be.
pub fn plan(commands: &[Command]) -> Plan {
    let mut plan = Plan::default();
    if !enabled() {
        return plan;
    }
    let mut run: Vec<Item> = Vec::new();
    let mut in_conditional = false;
    for (index, command) in commands.iter().enumerate() {
        match command {
            Command::DispatchIndirect { buffer, offset } if !in_conditional => {
                flush(&mut plan, &mut run);
                let item = Item {
                    index,
                    src: *buffer,
                    src_offset: *offset,
                    records: 1,
                    count: None,
                };
                emit(&mut plan, Kind::Dispatch, vec![item]);
            }
            Command::DrawMeshTasksIndirect {
                buffer,
                offset,
                count,
            } if !in_conditional && (1..=MAX_RECORDS).contains(count) => run.push(Item {
                index,
                src: *buffer,
                src_offset: *offset,
                records: *count,
                count: None,
            }),
            Command::DrawMeshTasksIndirectCount {
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_count,
            } if !in_conditional && (1..=MAX_RECORDS).contains(max_count) => run.push(Item {
                index,
                src: *buffer,
                src_offset: *offset,
                records: *max_count,
                count: Some((*count_buffer, *count_offset)),
            }),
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
    plan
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

fn flush(plan: &mut Plan, run: &mut Vec<Item>) {
    if !run.is_empty() {
        emit(plan, Kind::Mesh, std::mem::take(run));
    }
}

/// Turns one run into a batch: items of one buffer with no count word merge
/// into shared copies when their ranges touch or lie close together.
fn emit(plan: &mut Plan, kind: Kind, items: Vec<Item>) {
    let start = items.iter().map(|i| i.index).min().unwrap_or(0);
    let batch = plan.batches.len();
    let mut groups: Vec<Group> = Vec::new();
    let mut bytes = 0u64;
    let (counted, plain): (Vec<&Item>, Vec<&Item>) = items.iter().partition(|i| i.count.is_some());
    for item in counted {
        let dst = bytes;
        bytes = align16(bytes + u64::from(item.records) * RECORD);
        let count_dst = bytes;
        bytes += 16;
        groups.push(Group {
            src: item.src,
            src_offset: item.src_offset,
            records: item.records,
            count: item.count,
            dst,
            count_dst,
        });
        place(plan, batch, item, &groups[groups.len() - 1], 0);
    }
    let mut plain = plain;
    plain.sort_by_key(|i| (vk::Handle::as_raw(i.src), i.src_offset));
    let mut members: Vec<(usize, &Item)> = Vec::new();
    let mut open: Option<usize> = None;
    for item in plain {
        let end = item.src_offset + u64::from(item.records) * RECORD;
        match open.map(|g| (g, &groups[g])) {
            Some((g, cur))
                if cur.src == item.src
                    && item.src_offset <= cur.src_offset + u64::from(cur.records) * RECORD + MERGE_GAP =>
            {
                let new_end = end.max(cur.src_offset + u64::from(cur.records) * RECORD);
                groups[g].records = ((new_end - cur.src_offset) / RECORD) as u32;
                members.push((g, item));
            }
            _ => {
                groups.push(Group {
                    src: item.src,
                    src_offset: item.src_offset,
                    records: item.records,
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
        bytes = align16(bytes + u64::from(g.records) * RECORD);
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
    });
}
