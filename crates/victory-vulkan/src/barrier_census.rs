//! What the recorded barriers are, counted: by kind, by stage scope and per frame
//! (`barrier_*` fields of `VICTORY_GPU_STATS`, `gpu-stats-*.json`; the report's `barriers` lines).
//!
//! GPU timestamps charge an interval to the pipeline bound at its start, so a drain between two
//! kernels is booked to the first kernel and never shows as idle (and every timestamp mark is itself
//! an `ALL_COMMANDS` drain, see [`crate::timestamps`]). This is the other half: how many
//! `vkCmdPipelineBarrier2` calls the recorder made, what each one waits for and what it makes
//! visible, so a run can say "1,900 barriers a frame, 1,190 of them `ALL_COMMANDS` drains" and an
//! A/B can say which switch took them away. Pure counters: no device, no cost beyond a few relaxed
//! adds per call.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk::{self, PipelineStageFlags2 as S};

/// Coarse class of a stage mask: what the GPU has to be idle in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// No stage (execution-free).
    None = 0,
    /// `ALL_COMMANDS` (or any mask naming it): a full drain.
    All = 1,
    /// Compute shader (with indirect-argument fetch).
    Compute = 2,
    /// Graphics stages (including `ALL_GRAPHICS`, attachment output, indirect draws).
    Graphics = 3,
    /// Copies and clears.
    Transfer = 4,
    /// More than one of the above, or a stage with no class here.
    Mixed = 5,
}

const CLASSES: usize = 6;
const NAMES: [&str; CLASSES] = ["none", "all", "compute", "graphics", "transfer", "mixed"];

/// The class of a stage mask.
pub fn class(stages: S) -> Class {
    use crate::frame_graph::stages::{GRAPHICS, TRANSFER};
    if stages.is_empty() {
        return Class::None;
    }
    if stages.contains(S::ALL_COMMANDS) {
        return Class::All;
    }
    let compute = stages.contains(S::COMPUTE_SHADER);
    let graphics = stages.intersects(GRAPHICS & !S::DRAW_INDIRECT) || stages == S::DRAW_INDIRECT;
    let transfer = stages.intersects(TRANSFER);
    let others = stages & !(GRAPHICS | TRANSFER | S::COMPUTE_SHADER);
    match (compute, graphics, transfer, others.is_empty()) {
        (true, false, false, true) => Class::Compute,
        (false, true, false, true) => Class::Graphics,
        (false, false, true, true) => Class::Transfer,
        _ => Class::Mixed,
    }
}

static CALLS: AtomicU64 = AtomicU64::new(0);
static MEMORY: AtomicU64 = AtomicU64::new(0);
static IMAGES: AtomicU64 = AtomicU64::new(0);
static DRAINS: AtomicU64 = AtomicU64::new(0);
static IMAGE_ONLY: AtomicU64 = AtomicU64::new(0);
static MEM_PAIRS: [AtomicU64; CLASSES * CLASSES] = [const { AtomicU64::new(0) }; CLASSES * CLASSES];
static IMG_TO_GENERAL: AtomicU64 = AtomicU64::new(0);
static IMG_TO_ATTACHMENT: AtomicU64 = AtomicU64::new(0);
static IMG_SAME_LAYOUT: AtomicU64 = AtomicU64::new(0);
static IMG_SAME_LAYOUT_DROPPED: AtomicU64 = AtomicU64::new(0);
static IMG_SAME_LAYOUT_FOLDED: AtomicU64 = AtomicU64::new(0);
static NULL_KEPT_PASS: AtomicU64 = AtomicU64::new(0);
static NULL_HELD: AtomicU64 = AtomicU64::new(0);
static R2R_DROPPED: AtomicU64 = AtomicU64::new(0);
static SAME_TARGET_MERGED: AtomicU64 = AtomicU64::new(0);
static SAME_TARGET_HELD: AtomicU64 = AtomicU64::new(0);
static EMPTY_SEEN: AtomicU64 = AtomicU64::new(0);
static EMPTY_SKIPPED: AtomicU64 = AtomicU64::new(0);
static IMG_OTHER: AtomicU64 = AtomicU64::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);
static FRAME_NOW: AtomicU64 = AtomicU64::new(0);
static FRAME_LAST: AtomicU64 = AtomicU64::new(0);
static FRAME_MAX: AtomicU64 = AtomicU64::new(0);
static CLAMP_PRE_FULL: AtomicU64 = AtomicU64::new(0);
static CLAMP_PRE_SCOPED: AtomicU64 = AtomicU64::new(0);
static CLAMP_PRE_NONE: AtomicU64 = AtomicU64::new(0);
static CLAMP_POST: AtomicU64 = AtomicU64::new(0);
static PASS_CLOSE: [AtomicU64; Close::COUNT] = [const { AtomicU64::new(0) }; Close::COUNT];
static TS_MARKS: AtomicU64 = AtomicU64::new(0);
static TITLE: [AtomicU64; Fate::COUNT] = [const { AtomicU64::new(0) }; Fate::COUNT];

/// What became of a barrier command the title made (`Command::Barrier` of a stream being recorded).
#[derive(Clone, Copy, Debug)]
pub enum Fate {
    /// Reached the recorder.
    Seen = 0,
    /// Left out by `VICTORY_BARRIER_RANGES`.
    Ranges = 1,
    /// Every entry left out by `VICTORY_BARRIER_ELIDE`.
    Elided = 2,
    /// Nothing had run since the last barrier: narrowed to nothing.
    Narrowed = 3,
    /// Handed to the pending set (it may still merge with its neighbours into one call).
    Recorded = 4,
}

impl Fate {
    const COUNT: usize = 5;
    const NAMES: [&'static str; Self::COUNT] = ["seen", "ranges", "elided", "narrowed", "recorded"];
}

/// Counts what became of one title barrier command.
pub fn title(fate: Fate) {
    TITLE[fate as usize].fetch_add(1, Relaxed);
}

/// Why a render pass was ended early (and so reopened, with a layout round trip, later).
#[derive(Clone, Copy, Debug)]
pub enum Close {
    /// A title barrier arrived inside the pass.
    Barrier = 0,
    /// A dispatch or copy inside the pass (`VICTORY_DISPATCH_REOPEN`).
    Dispatch = 1,
    /// The indirect clamp's batch needs the pass closed.
    Clamp = 2,
    /// A clear that is not a load op.
    Clear = 3,
}

impl Close {
    const COUNT: usize = 4;
    const NAMES: [&'static str; Self::COUNT] = ["barrier", "dispatch", "clamp", "clear"];
}

/// Counts one `vkCmdPipelineBarrier2` call.
pub fn call(memory: &[vk::MemoryBarrier2<'_>], images: &[vk::ImageMemoryBarrier2<'_>]) {
    CALLS.fetch_add(1, Relaxed);
    FRAME_NOW.fetch_add(1, Relaxed);
    MEMORY.fetch_add(memory.len() as u64, Relaxed);
    IMAGES.fetch_add(images.len() as u64, Relaxed);
    if memory.is_empty() {
        IMAGE_ONLY.fetch_add(1, Relaxed);
    }
    let mut drain = false;
    for m in memory {
        let (s, d) = (class(m.src_stage_mask), class(m.dst_stage_mask));
        MEM_PAIRS[s as usize * CLASSES + d as usize].fetch_add(1, Relaxed);
        drain |= s == Class::All || d == Class::All;
    }
    for i in images {
        let counter = if i.old_layout == i.new_layout {
            &IMG_SAME_LAYOUT
        } else if i.new_layout == vk::ImageLayout::GENERAL {
            &IMG_TO_GENERAL
        } else if matches!(
            i.new_layout,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL | vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        ) {
            &IMG_TO_ATTACHMENT
        } else {
            &IMG_OTHER
        };
        counter.fetch_add(1, Relaxed);
        drain |= class(i.src_stage_mask) == Class::All || class(i.dst_stage_mask) == Class::All;
    }
    if drain {
        DRAINS.fetch_add(1, Relaxed);
    }
}

/// The clamp recorded the drain in front of a batch (`None`: none was needed).
pub fn clamp_pre(barrier: Option<&crate::command::Barrier>) {
    let counter = match barrier {
        None => &CLAMP_PRE_NONE,
        Some(crate::command::Barrier::MemoryScoped { src_stage, .. }) if !src_stage.contains(S::ALL_COMMANDS) => {
            &CLAMP_PRE_SCOPED
        }
        Some(_) => &CLAMP_PRE_FULL,
    };
    counter.fetch_add(1, Relaxed);
}

/// The clamp recorded the barrier behind a batch.
pub fn clamp_post() {
    CLAMP_POST.fetch_add(1, Relaxed);
}

/// A render pass was ended early.
pub fn pass_closed(why: Close) {
    PASS_CLOSE[why as usize].fetch_add(1, Relaxed);
}

/// A timestamp mark was written. It waits for earlier work; no later command waits for it (gate G22).
pub fn timestamp_mark() {
    TS_MARKS.fetch_add(1, Relaxed);
}

/// The title presented a frame: closes the per-frame count.
pub fn frame() {
    FRAMES.fetch_add(1, Relaxed);
    let n = FRAME_NOW.swap(0, Relaxed);
    FRAME_LAST.store(n, Relaxed);
    FRAME_MAX.fetch_max(n, Relaxed);
}

/// A dispatch that is dropped for its null pipeline: whether an open pass went on over it, and whether
/// barriers wait on across it.
pub fn null_work(in_pass: bool, waiting: bool) {
    NULL_KEPT_PASS.fetch_add(u64::from(in_pass), Relaxed);
    NULL_HELD.fetch_add(u64::from(waiting), Relaxed);
}

/// Counts same-layout image barriers folded into global ones.
pub fn note_same_layout_folded(n: usize) {
    IMG_SAME_LAYOUT_FOLDED.fetch_add(n as u64, Relaxed);
}

/// Counts same-layout image barriers dropped because they were no-ops or covered by a memory barrier.
pub fn note_same_layout_dropped(n: usize) {
    IMG_SAME_LAYOUT_DROPPED.fetch_add(n as u64, Relaxed);
}

/// Counts enhanced memory barriers dropped as redundant pure read-to-read barriers.
pub fn note_r2r_dropped() {
    R2R_DROPPED.fetch_add(1, Relaxed);
}

/// Counts adjacent `EndRendering` + `BeginTarget` pairs merged on identical targets; `held`: over
/// barriers that wait for the pass's close (`VICTORY_MERGE_HELD_BARRIER`).
pub fn note_same_target_merged(held: bool) {
    SAME_TARGET_MERGED.fetch_add(1, Relaxed);
    SAME_TARGET_HELD.fetch_add(u64::from(held), Relaxed);
}

/// Counts a pass nothing is recorded in; `skipped`: it was not opened (`VICTORY_PASS_SKIP_EMPTY`).
pub fn note_empty_pass(skipped: bool) {
    EMPTY_SEEN.fetch_add(1, Relaxed);
    EMPTY_SKIPPED.fetch_add(u64::from(skipped), Relaxed);
}

/// The counters as `(name, value)` fields of the stats file.
pub fn fields() -> Vec<(String, u64)> {
    let mut out: Vec<(String, u64)> = [
        ("barrier_frames", &FRAMES),
        ("barrier_calls", &CALLS),
        ("barrier_memory_entries", &MEMORY),
        ("barrier_image_entries", &IMAGES),
        ("barrier_image_only_calls", &IMAGE_ONLY),
        ("barrier_drain_calls", &DRAINS),
        ("barrier_per_frame_last", &FRAME_LAST),
        ("barrier_per_frame_max", &FRAME_MAX),
        ("barrier_image_to_general", &IMG_TO_GENERAL),
        ("barrier_image_to_attachment", &IMG_TO_ATTACHMENT),
        ("barrier_image_same_layout", &IMG_SAME_LAYOUT),
        ("barrier_image_same_layout_dropped", &IMG_SAME_LAYOUT_DROPPED),
        ("barrier_image_same_layout_folded", &IMG_SAME_LAYOUT_FOLDED),
        ("barrier_null_work_kept_pass", &NULL_KEPT_PASS),
        ("barrier_null_work_held", &NULL_HELD),
        ("barrier_r2r_dropped", &R2R_DROPPED),
        ("barrier_same_target_merged", &SAME_TARGET_MERGED),
        ("barrier_same_target_merged_held", &SAME_TARGET_HELD),
        ("barrier_empty_pass_seen", &EMPTY_SEEN),
        ("barrier_empty_pass_skipped", &EMPTY_SKIPPED),
        ("barrier_image_other", &IMG_OTHER),
        ("barrier_clamp_pre_full", &CLAMP_PRE_FULL),
        ("barrier_clamp_pre_scoped", &CLAMP_PRE_SCOPED),
        ("barrier_clamp_pre_none", &CLAMP_PRE_NONE),
        ("barrier_clamp_post", &CLAMP_POST),
        ("barrier_timestamp_marks", &TS_MARKS),
    ]
    .into_iter()
    .map(|(n, c)| (n.to_owned(), c.load(Relaxed)))
    .collect();
    for (i, name) in Close::NAMES.iter().enumerate() {
        out.push((format!("barrier_pass_closed_{name}"), PASS_CLOSE[i].load(Relaxed)));
    }
    for s in 0..CLASSES {
        for d in 0..CLASSES {
            let n = MEM_PAIRS[s * CLASSES + d].load(Relaxed);
            if n > 0 {
                out.push((format!("barrier_mem_{}_to_{}", NAMES[s], NAMES[d]), n));
            }
        }
    }
    for (i, name) in Fate::NAMES.iter().enumerate() {
        out.push((format!("barrier_title_{name}"), TITLE[i].load(Relaxed)));
    }
    out.extend(crate::barrier_ranges::fields());
    out.extend(crate::barrier_ask::fields());
    out.extend(crate::title_barrier::fields());
    out.extend(crate::command::barrier_tight::fields());
    out.extend(crate::command::same_layout_v2::fields());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_masks_fall_into_the_class_a_drain_is_judged_by() {
        assert_eq!(class(S::NONE), Class::None);
        assert_eq!(class(S::ALL_COMMANDS), Class::All);
        assert_eq!(class(S::ALL_COMMANDS | S::COMPUTE_SHADER), Class::All);
        assert_eq!(class(S::COMPUTE_SHADER), Class::Compute);
        assert_eq!(class(S::COMPUTE_SHADER | S::DRAW_INDIRECT), Class::Compute, "indirect fetch belongs to the dispatch");
        assert_eq!(class(S::ALL_GRAPHICS), Class::Graphics);
        assert_eq!(class(S::VERTEX_SHADER | S::FRAGMENT_SHADER), Class::Graphics);
        assert_eq!(class(S::DRAW_INDIRECT), Class::Graphics);
        assert_eq!(class(S::ALL_TRANSFER), Class::Transfer);
        assert_eq!(class(S::COMPUTE_SHADER | S::ALL_TRANSFER), Class::Mixed);
        assert_eq!(class(S::HOST), Class::Mixed);
    }

    #[test]
    fn a_frame_closes_the_per_frame_count_and_keeps_the_largest() {
        let m = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::ALL_COMMANDS)
            .dst_stage_mask(S::COMPUTE_SHADER)];
        frame();
        let before = FRAME_MAX.load(Relaxed);
        for _ in 0..3 {
            call(&m, &[]);
        }
        frame();
        assert_eq!(FRAME_LAST.load(Relaxed), 3);
        assert!(FRAME_MAX.load(Relaxed) >= before.max(3));
        let f = fields();
        assert!(f.iter().any(|(n, v)| n == "barrier_mem_all_to_compute" && *v >= 3));
        assert!(f.iter().any(|(n, v)| n == "barrier_drain_calls" && *v >= 3));
    }
}
