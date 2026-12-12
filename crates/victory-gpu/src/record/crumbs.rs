//! The CPU half of `VICTORY_BREADCRUMBS` (`victory_vulkan::breadcrumbs`): per submission, the
//! tracked command index -> (list, kind, pipeline, size) table of every list; when a timeline
//! wait runs long (`hang_list`), the lists' marker words read back and decoded into the last
//! command finished, every command started and not finished, and how many never started.
//!
//! Lines (in `hung-submission-<value>.txt` after the pipeline list, and in the log as
//! `breadcrumbs: ...` warnings):
//!
//! ```text
//! breadcrumbs value=V lane=graphics lists=33 entered=12 finished=4021 in_flight=2 never_started=1500 unarmed=0
//! breadcrumbs last finished: list #10 cmd 512 dispatch 8x8x1 compute:<hash>(<name>)
//! breadcrumbs in flight: list #10 cmd 515 dispatch_indirect args=0x..@0x..*1 args=[x,y,z] groups=N compute:<hash>(<name>) root@0x..=[..]
//! breadcrumbs next not started: list #10 cmd 517 ...
//! breadcrumbs list #10 slot 10: entered top=516 bottom=513 finished=40 in_flight=2 never=7
//! ```

use std::sync::Arc;

use super::crumbs_peek::Peek;
use victory_vulkan::breadcrumbs::{Crumbs, ListState, Slot, decode, tracked_at};
use victory_vulkan::stream::{Command, Stream, handles};
use victory_vulkan::sync::Timeline;

use ash::vk;

/// In-flight commands named in the log line (the file has all of them).
const LOGGED: usize = 8;

/// What one tracked command was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Detail {
    None,
    Dims(u32, u32, u32),
    /// Vertices or indices, instances.
    Draw(u32, u32),
    Multi(u32),
    /// Argument buffer, offset, count.
    Indirect(u64, u64, u32),
}

/// One tracked command.
#[derive(Clone, Copy, Debug)]
pub(super) struct Crumb {
    pub(super) index: u32,
    pub(super) kind: &'static str,
    pub(super) pipeline: u64,
    pub(super) detail: Detail,
    /// The parameter-ring offset of the root block bound at its bind point, if any.
    pub(super) block: Option<u64>,
}

/// One list's tracked commands and the ring slot its markers are in.
#[derive(Debug, Default)]
pub(super) struct ListCrumbs {
    pub(super) slot: usize,
    pub(super) crumbs: Vec<Crumb>,
}

/// One submission's table and the buffer its markers are in.
pub(crate) struct CrumbSet {
    pub(super) lane: &'static str,
    pub(super) marks: Arc<Crumbs>,
    pub(super) lists: Vec<ListCrumbs>,
}

fn detail(command: &Command) -> Detail {
    match command {
        Command::Draw { vertex_count, instance_count, .. } => Detail::Draw(*vertex_count, *instance_count),
        Command::DrawIndexed { index_count, instance_count, .. } => Detail::Draw(*index_count, *instance_count),
        Command::DrawMeshTasks { x, y, z } | Command::Dispatch { x, y, z } => Detail::Dims(*x, *y, *z),
        Command::MultiDraw { draws, .. } => Detail::Multi(draws.len() as u32),
        Command::MultiDrawIndexed { draws, .. } => Detail::Multi(draws.len() as u32),
        Command::DispatchIndirect { buffer, offset } => Detail::Indirect(handles::buffer_raw(*buffer), *offset, 1),
        Command::DrawIndirect { buffer, offset, count }
        | Command::DrawIndexedIndirect { buffer, offset, count }
        | Command::DrawMeshTasksIndirect { buffer, offset, count } => Detail::Indirect(handles::buffer_raw(*buffer), *offset, *count),
        Command::DrawIndirectCount { buffer, offset, max_count, .. }
        | Command::DrawIndexedIndirectCount { buffer, offset, max_count, .. }
        | Command::DrawMeshTasksIndirectCount { buffer, offset, max_count, .. } => {
            Detail::Indirect(handles::buffer_raw(*buffer), *offset, *max_count)
        }
        _ => Detail::None,
    }
}

/// The tracked commands of `stream`, whose markers are in ring slot `slot`; each carries the
/// pipeline bound at its bind point (graphics for draws, compute for dispatches).
pub(super) fn list(stream: &Stream, slot: usize) -> ListCrumbs {
    let (mut graphics, mut compute) = (0u64, 0u64);
    let (mut graphics_block, mut compute_block) = (None, None);
    let mut crumbs = Vec::new();
    for (index, command) in stream.commands().iter().enumerate() {
        if let Some((point, offset)) = root_block(command) {
            if point == vk::PipelineBindPoint::COMPUTE {
                compute_block = Some(offset);
            } else {
                graphics_block = Some(offset);
            }
            continue;
        }
        if let Command::BindPipeline { point, pipeline, .. } = command {
            let raw = handles::pipeline_raw(*pipeline);
            if *point == vk::PipelineBindPoint::COMPUTE {
                compute = raw;
            } else {
                graphics = raw;
            }
            continue;
        }
        if !tracked_at(command, index) {
            continue;
        }
        let (pipeline, block) = match command {
            Command::Dispatch { .. } | Command::DispatchIndirect { .. } => (compute, compute_block),
            c if c.is_work() && !matches!(detail(c), Detail::None) => (graphics, graphics_block),
            _ => (0, None),
        };
        crumbs.push(Crumb { index: index as u32, kind: command.name(), pipeline, detail: detail(command), block });
    }
    ListCrumbs { slot, crumbs }
}

/// The bind point and parameter-ring offset of the root block `command` binds, if it binds one
/// (`framereplay::cb::slice_of` reads a capture the same way).
fn root_block(command: &Command) -> Option<(vk::PipelineBindPoint, u64)> {
    match command {
        Command::PushDescriptorBuffer { point, offset, .. } => Some((*point, *offset)),
        Command::SetDescriptorOffsets { point, offsets, .. } => offsets.first().map(|o| (*point, *o)),
        Command::BindDescriptorSets { point, dynamic_offsets, .. } => dynamic_offsets.first().map(|o| (*point, u64::from(*o))),
        _ => None,
    }
}

/// The table of a submission recorded into slots `base..`, or `None` without markers.
pub(super) fn set(marks: Option<&Arc<Crumbs>>, lane: &'static str, streams: &[&Stream], base: usize) -> Option<CrumbSet> {
    let marks = Arc::clone(marks?);
    let lists = streams.iter().enumerate().map(|(i, s)| list(s, base + i)).collect();
    Some(CrumbSet { lane, marks, lists })
}

/// One command as a line words it.
fn word(list: usize, c: &Crumb, label: &dyn Fn(u64) -> String, peek: &Peek<'_>) -> String {
    let mut out = format!("list #{list} cmd {} {}", c.index, c.kind);
    match c.detail {
        Detail::None => {}
        Detail::Dims(x, y, z) => out.push_str(&format!(" {x}x{y}x{z}")),
        Detail::Draw(n, i) => out.push_str(&format!(" {n}x{i}")),
        Detail::Multi(n) => out.push_str(&format!(" draws={n}")),
        Detail::Indirect(b, o, n) => {
            out.push_str(&format!(" args={b:#x}@{o:#x}*{n}"));
            out.push_str(&peek.args_of(c));
        }
    }
    if c.pipeline != 0 {
        out.push(' ');
        out.push_str(&label(c.pipeline));
    }
    out.push_str(&peek.root_of(c));
    out
}

/// What the markers say, as file lines, and the log's in-flight summary.
pub(super) struct Decoded {
    pub(super) lines: Vec<String>,
    pub(super) last_finished: String,
    pub(super) in_flight: Vec<String>,
    pub(super) next: String,
    pub(super) never: usize,
}

/// Decodes `lists` of the submission at `value`, `read` answering a slot's words.
pub(super) fn decode_all(
    value: u64,
    lane: &str,
    lists: &[ListCrumbs],
    read: &dyn Fn(usize) -> Option<Slot>,
    label: &dyn Fn(u64) -> String,
    peek: &Peek<'_>,
) -> Decoded {
    let mut per = Vec::new();
    let (mut entered, mut finished, mut never, mut unarmed) = (0usize, 0usize, 0usize, 0usize);
    let mut last_finished = String::from("none");
    let mut in_flight = Vec::new();
    let mut next = String::from("none");
    for (n, l) in lists.iter().enumerate() {
        let indices: Vec<u32> = l.crumbs.iter().map(|c| c.index).collect();
        let words = read(l.slot);
        let state = words.map_or_else(ListState::default, |w| decode(value, w, &indices));
        let find = |index: u32| l.crumbs.iter().find(|c| c.index == index);
        if !state.armed {
            unarmed += 1;
            per.push(format!("breadcrumbs list #{n} slot {}: no markers ({} tracked)", l.slot, l.crumbs.len()));
            continue;
        }
        entered += usize::from(state.entered);
        finished += state.finished;
        never += state.never;
        if let Some(c) = state.last_finished.and_then(find) {
            last_finished = word(n, c, label, peek);
        }
        for c in state.in_flight.iter().filter_map(|&i| find(i)) {
            in_flight.push(word(n, c, label, peek));
        }
        if next == "none"
            && let Some(c) = state.first_never.and_then(find)
        {
            next = word(n, c, label, peek);
        }
        let [_, _, top, bottom] = words.unwrap_or_default();
        per.push(if state.entered {
            format!(
                "breadcrumbs list #{n} slot {}: entered top={top} bottom={bottom} finished={} in_flight={} never={}",
                l.slot,
                state.finished,
                state.in_flight.len(),
                state.never
            )
        } else {
            format!("breadcrumbs list #{n} slot {}: not entered ({} tracked)", l.slot, state.never)
        });
    }
    let mut lines = vec![format!(
        "breadcrumbs value={value} lane={lane} lists={} entered={entered} finished={finished} in_flight={} never_started={never} unarmed={unarmed}",
        lists.len(),
        in_flight.len()
    )];
    lines.push(format!("breadcrumbs last finished: {last_finished}"));
    for f in &in_flight {
        lines.push(format!("breadcrumbs in flight: {f}"));
    }
    if in_flight.is_empty() {
        lines.push("breadcrumbs in flight: none (stuck between commands: a wait, a barrier or a list not started)".to_owned());
    }
    lines.push(format!("breadcrumbs next not started: {next}"));
    lines.extend(per);
    Decoded { lines, last_finished, in_flight, next, never }
}

impl CrumbSet {
    /// The decoded markers of the submission at `value`, logged and returned as file lines.
    pub(super) fn report(&self, value: u64, label: &dyn Fn(u64) -> String) -> Vec<String> {
        let d = super::crumbs_peek::with_live(|peek| decode_all(value, self.lane, &self.lists, &|slot| self.marks.read(slot), label, peek));
        let shown: Vec<&str> = d.in_flight.iter().take(LOGGED).map(String::as_str).collect();
        tracing::warn!(
            wanted = value,
            lane = self.lane,
            in_flight = shown.join(" | "),
            in_flight_total = d.in_flight.len(),
            last_finished = d.last_finished.as_str(),
            next = d.next.as_str(),
            never_started = d.never,
            "breadcrumbs: the GPU is stuck in"
        );
        d.lines
    }
}

/// The async compute lane's last submission, for a graphics report (the graphics lane may be
/// waiting on it through a semaphore).
static COMPUTE_LAST: parking_lot::Mutex<Option<(u64, Arc<super::Stuck>, Arc<Timeline>)>> = parking_lot::Mutex::new(None);

/// Keeps the compute lane's last submission.
pub(super) fn note_compute(value: u64, stuck: &Arc<super::Stuck>, timeline: &Arc<Timeline>) {
    *COMPUTE_LAST.lock() = Some((value, Arc::clone(stuck), Arc::clone(timeline)));
}

/// The compute lane's markers when its last submission has not finished either.
pub(super) fn compute_lane(label: &dyn Fn(u64) -> String) -> Vec<String> {
    let last = COMPUTE_LAST.lock().clone();
    let Some((value, stuck, timeline)) = last else { return Vec::new() };
    if timeline.value().is_ok_and(|at| at >= value) {
        return Vec::new();
    }
    stuck.crumbs.as_ref().map_or_else(Vec::new, |c| c.report(value, label))
}

#[cfg(test)]
#[path = "crumbs_tests.rs"]
mod tests;
