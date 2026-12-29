//! Per-stream tracker for `VICTORY_BARRIER_SAME_LAYOUT_V2`: elides redundant
//! `BeginTarget` open barriers under `VICTORY_ATTACHMENTS_GENERAL` when a
//! flushed close barrier (or flushed global memory barrier) in this same
//! command buffer already established the exact required dependency with no
//! intervening conflicting write.

use std::sync::atomic::Ordering::Relaxed;

use ash::vk::{self, AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
use smallvec::SmallVec;

use super::Barrier;
use super::same_layout_v2::{
    is_attachment_layout, mem_covers, note_open_elided, note_open_narrowed_mem,
};
use crate::frame_graph::stages::{expand_stages, logically_earlier};
use crate::stream::Command;
use crate::target_layout::{HandleMap, TargetWriter};

const CLOSE_DST_STAGES: S = S::from_raw(
    S::ALL_GRAPHICS.as_raw() | S::COMPUTE_SHADER.as_raw() | S::ALL_TRANSFER.as_raw(),
);

#[derive(Clone, Copy, Debug)]
struct ClosedEntry {
    writer: TargetWriter,
    aspect: vk::ImageAspectFlags,
}

/// Per-stream tracker that elides redundant `BeginTarget` open barriers.
#[derive(Default)]
pub(crate) struct OpenTracker {
    active: bool,
    closed_att: HandleMap<ClosedEntry>,
    flushed_mem: SmallVec<[(S, S, A, A); 8]>,
}

impl OpenTracker {
    /// Creates a tracker; only active when `active` is true.
    pub(crate) fn new(active: bool) -> Self {
        Self {
            active,
            closed_att: HandleMap::default(),
            flushed_mem: SmallVec::new(),
        }
    }

    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        self.active
    }

    /// Drains any barriers that `PendingBarriers` actually flushed to the GPU
    /// since the last sync.
    pub(crate) fn sync_from(&mut self, pending: &mut crate::stream_opt::PendingBarriers) {
        if !self.active {
            return;
        }
        let mut drained: SmallVec<[Barrier; 8]> = pending.take_flushed().collect();
        for b in drained.drain(..) {
            self.note_flushed(&b);
        }
    }

    /// Records a single barrier that has already been emitted to the GPU command buffer.
    pub(crate) fn note_flushed(&mut self, b: &Barrier) {
        if !self.active {
            return;
        }
        match *b {
            Barrier::Memory { src_access, dst_access } => {
                self.push_mem(S::ALL_COMMANDS, S::ALL_COMMANDS, src_access, dst_access);
            }
            Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                self.push_mem(src_stage, dst_stage, src_access, dst_access);
            }
            Barrier::Image {
                image,
                aspect,
                src,
                dst,
                src_access,
                dst_access,
                ..
            } => {
                if !dst.contains(CLOSE_DST_STAGES) {
                    return;
                }
                let raw = vk::Handle::as_raw(image);
                let color_ok = src.contains(S::COLOR_ATTACHMENT_OUTPUT)
                    && src_access.contains(A::COLOR_ATTACHMENT_WRITE)
                    && dst_access.contains(A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE)
                    && aspect.contains(vk::ImageAspectFlags::COLOR);
                let depth_ok = src.contains(S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS)
                    && src_access.contains(A::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    && dst_access.contains(
                        A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    )
                    && aspect.intersects(
                        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                    );
                if color_ok {
                    self.closed_att.insert(raw, ClosedEntry { writer: TargetWriter::COLOR, aspect });
                } else if depth_ok {
                    self.closed_att
                        .insert(raw, ClosedEntry { writer: TargetWriter::DEPTH_STENCIL, aspect });
                }
            }
        }
    }

    fn push_mem(&mut self, src_s: S, dst_s: S, src_a: A, dst_a: A) {
        if src_s.is_empty() || dst_s.is_empty() {
            return;
        }
        let cap = if super::record_slim_v2::enabled() { 16 } else { 8 };
        if self.flushed_mem.len() >= cap {
            self.flushed_mem.remove(0);
        }
        self.flushed_mem.push((src_s, dst_s, src_a, dst_a));
    }

    /// Invalidates `flushed_mem` entries whose `src_stage` can observe `stages`.
    pub(crate) fn note_stages(&mut self, stages: S) {
        if !self.active || self.flushed_mem.is_empty() || stages.is_empty() {
            return;
        }
        if stages.contains(S::ALL_COMMANDS) {
            self.flushed_mem.clear();
            return;
        }
        let Some(exp) = expand_stages(stages) else {
            self.flushed_mem.clear();
            return;
        };
        self.flushed_mem.retain(|entry| match expand_stages(entry.0) {
            Some(es) => !logically_earlier(es).intersects(exp),
            None => false,
        });
    }

    /// Invalidates tracked state after a command executes.
    pub(crate) fn note_command(&mut self, command: &Command) {
        if !self.active || (self.flushed_mem.is_empty() && self.closed_att.is_empty()) {
            return;
        }
        let stages = crate::frame_graph::stages::work_stages(command);
        self.note_stages(stages);
        match command {
            Command::ClearTarget { image, .. } => {
                self.closed_att.remove(&vk::Handle::as_raw(*image));
            }
            Command::CopyImageRegion(r) => {
                self.closed_att.remove(&vk::Handle::as_raw(r.to));
            }
            Command::CopyDepthFromImage(r) => {
                self.closed_att.remove(&vk::Handle::as_raw(r.dst_image));
            }
            Command::CopyImageToBuffer(r) => {
                self.closed_att.remove(&vk::Handle::as_raw(r.image));
            }
            Command::CopyBufferToImage { .. }
            | Command::CopyImage { .. }
            | Command::ClearColorImage { .. }
            | Command::Accel(_)
            | Command::Ambient(_)
            | Command::BeginRendering { .. }
            | Command::BeginConditional { .. }
            | Command::EndConditional => {
                self.closed_att.clear();
            }
            _ => {}
        }
    }

    /// Marks the attachments of a `BeginTarget` as about to be written again.
    pub(crate) fn note_begin_target(
        &mut self,
        color: &[(vk::Image, vk::ImageView, vk::Format)],
        depth: Option<(vk::Image, vk::ImageView, vk::Format)>,
    ) {
        if !self.active {
            return;
        }
        for (image, ..) in color.iter().chain(depth.iter()) {
            self.closed_att.remove(&vk::Handle::as_raw(*image));
        }
    }

    /// Filters `open_barriers` produced by `stream_opt::begin_target_barriers`,
    /// removing any entry whose required `(src, src_access -> dst, dst_access)`
    /// dependency is already satisfied by `closed_att` or `flushed_mem`.
    pub(crate) fn filter_open(&mut self, open_barriers: &mut Vec<Barrier>) {
        if !self.active || open_barriers.is_empty() {
            return;
        }
        let closed_att = &self.closed_att;
        let flushed_mem = &self.flushed_mem;
        open_barriers.retain(|b| {
            let Barrier::Image {
                image,
                aspect,
                from,
                to,
                src,
                dst,
                src_access,
                dst_access,
            } = *b
            else {
                return true;
            };
            // Only elide attachment opens whose driver layout is already GENERAL.
            if from != L::GENERAL || !is_attachment_layout(to) {
                return true;
            }
            let (state_layout, writer) = crate::target_layout::state_of(image);
            if state_layout != L::GENERAL {
                return true;
            }
            let closed_matches = closed_att.get(&vk::Handle::as_raw(image)).is_some_and(|e| {
                e.aspect == aspect
                    && e.writer == writer
                    && (writer == TargetWriter::COLOR || writer == TargetWriter::DEPTH_STENCIL)
            });
            if closed_matches {
                note_open_elided(Relaxed);
                return false;
            }
            let mem_matches = flushed_mem.iter().any(|&(ms, md, msa, mda)| {
                mem_covers(ms, md, msa, mda, src, dst, src_access, dst_access)
            });
            if mem_matches {
                note_open_narrowed_mem(Relaxed);
                return false;
            }
            true
        });
    }
}
