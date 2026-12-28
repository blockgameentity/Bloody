//! What a clamp batch has to wait for: [`Since`] by stage, and by address where the recorder knows
//! what a dispatch wrote.
//!
//! [`Since`] alone made nearly every batch drain (393,769 of 401,124 in `w241`): it starts with every
//! stage that can write, no title barrier names `TRANSFER` next to `ALL_SHADING`, and the batch's
//! own drain was never fed back, so the same work from before the stream was waited for again in
//! front of each batch. And any dispatch since the last covering barrier counted, although the
//! recorder says for most of them which buffers they write ([`super::precise`]).

use ash::vk::{self, AccessFlags2 as A, Handle as _, PipelineStageFlags2 as S};

use super::null_skip::{self, Null};
use super::precise::{DispatchHint, Record, WriteSet, Writers};
use super::scope::{Since, covers_clamp_read, writers};
use super::{switches, writes};
use crate::command::Barrier;
use crate::stream::Command;
use crate::title_barrier::columns;
use crate::title_barrier::entry::Step;

/// Work a batch's read of its records may not be ordered after yet.
pub(crate) struct Ahead {
    /// By stage: everything not in `ranged`.
    since: Since,
    /// Dispatches with a known write set.
    ranged: Writers,
    hint: Option<DispatchHint>,
    pipeline: u64,
    gfx_pipeline: u64,
    /// Single-entry caches avoiding repeated `writes::BOOK` read-lock + hash lookups inside a stream.
    last_cs_write: (u64, bool),
    last_gfx_write: (u64, bool),
    null: Null,
    once: bool,
    ranges: bool,
    tight: bool,
    /// Tracks what `since` would hold without `tight`, solely to count exact drains saved.
    shadow_since: Since,
}

/// Commands that never write title buffer memory (image-only ops, pass edges, non-copy queries).
/// `CopyDepthFromImage`'s `Stencil8` mode bounces through a private internal staging buffer
/// bracketed by its own `BufferMemoryBarrier2`s, never a title buffer.
pub(crate) fn no_buffer_write(command: &Command) -> bool {
    matches!(
        command,
        Command::BeginTarget { .. }
            | Command::BeginRendering { .. }
            | Command::EndRendering
            | Command::ClearTarget { .. }
            | Command::CopyImageRegion(_)
            | Command::CopyDepthFromImage(_)
            | Command::CopyBufferToImage { .. }
            | Command::CopyImage { .. }
            | Command::ClearColorImage { .. }
            | Command::BeginQuery { .. }
            | Command::EndQuery { .. }
            | Command::ResetQueries { .. }
            | Command::WriteTimestamp { .. }
    )
}

/// Strict subset of `copy_memory::record_run`'s post-run barrier (`ALL_TRANSFER -> gpu`).
pub(crate) const COPY_POST: Barrier = Barrier::MemoryScoped {
    src_stage: S::ALL_TRANSFER,
    dst_stage: S::COMPUTE_SHADER,
    src_access: A::TRANSFER_WRITE,
    dst_access: A::from_raw(A::MEMORY_READ.as_raw() | A::MEMORY_WRITE.as_raw()),
};

impl Ahead {
    /// Nothing is known: earlier submissions may be running.
    pub fn new() -> Ahead {
        Ahead::with_tight(switches::pre_once(), switches::pre_ranges(), switches::pre_tight())
    }

    #[allow(dead_code)]
    pub fn with(once: bool, ranges: bool) -> Ahead {
        Ahead::with_tight(once, ranges, false)
    }

    pub fn with_tight(once: bool, ranges: bool, tight: bool) -> Ahead {
        let since = Since::new();
        Ahead {
            since,
            ranged: Writers::default(),
            hint: None,
            pipeline: 0,
            gfx_pipeline: 0,
            last_cs_write: (0, true),
            last_gfx_write: (0, true),
            null: Null::default(),
            once,
            ranges,
            tight,
            shadow_since: since,
        }
    }

    /// What the lists before did, on top of "anything may have run".
    pub fn enter(&mut self, steps: &[Step]) {
        for step in steps {
            match step {
                Step::Barrier(b) => self.barrier(b),
                Step::Work(cols) => {
                    let s = writers(columns::stages_of(*cols));
                    self.since.add(s);
                    if self.tight {
                        self.shadow_since.add(s);
                    }
                }
            }
        }
    }

    #[inline]
    fn fallback_work(&mut self, command: &Command) {
        if self.tight {
            if no_buffer_write(command) {
                super::log::PRE_TIGHT_SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.shadow_since.work(command);
                return;
            }
            self.shadow_since.work(command);
        }
        self.since.work(command);
    }

    /// A command was recorded.
    pub fn work(&mut self, command: &Command) {
        let hint = match command {
            Command::DispatchHint(h) => {
                self.hint = Some(h.clone());
                None
            }
            Command::Dispatch { .. } | Command::DispatchIndirect { .. } => self.hint.take(),
            _ => None,
        };
        self.work_hinted(command, hint.as_ref());
    }

    /// [`Self::work`] with the hint in front of a dispatch given (hints themselves say nothing here).
    pub(super) fn work_hinted(&mut self, command: &Command, hint: Option<&DispatchHint>) {
        if !self.ranges {
            return self.fallback_work(command);
        }
        self.null.note(command);
        match command {
            Command::BindPipeline { point: vk::PipelineBindPoint::COMPUTE, pipeline, .. } => {
                self.pipeline = pipeline.as_raw();
            }
            Command::BindPipeline { point: vk::PipelineBindPoint::GRAPHICS, pipeline, .. } => {
                self.gfx_pipeline = pipeline.as_raw();
            }
            Command::DispatchHint(_) => {}
            Command::Dispatch { .. } | Command::DispatchIndirect { .. } => {
                if null_skip::enabled() && self.null.compute() {
                    return;
                }
                let may = if self.last_cs_write.0 == self.pipeline {
                    self.last_cs_write.1
                } else {
                    let w = writes::of(self.pipeline).any();
                    self.last_cs_write = (self.pipeline, w);
                    w
                };
                match hint.map(|h| &h.writes) {
                    Some(WriteSet::Known(_) | WriteSet::Heap(_) | WriteSet::Deep(_)) => {
                        self.ranged.note(may, hint);
                    }
                    _ if may => {
                        self.since.work(command);
                        if self.tight {
                            self.shadow_since.work(command);
                        }
                    }
                    _ => {}
                }
            }
            c if crate::stream_opt::is_draw(c) => {
                if null_skip::enabled() && self.null.graphics() {
                    return;
                }
                let may = if self.last_gfx_write.0 == self.gfx_pipeline {
                    self.last_gfx_write.1
                } else {
                    let w = writes::of(self.gfx_pipeline).any();
                    self.last_gfx_write = (self.gfx_pipeline, w);
                    w
                };
                if may {
                    self.since.work(c);
                    if self.tight {
                        self.shadow_since.work(c);
                    }
                }
            }
            _ => self.fallback_work(command),
        }
    }

    #[allow(dead_code)]
    pub fn work_with(&mut self, command: &Command, may_write: &dyn Fn(u64) -> bool) {
        if !self.ranges {
            return self.fallback_work(command);
        }
        self.null.note(command);
        match command {
            Command::BindPipeline { point: vk::PipelineBindPoint::COMPUTE, pipeline, .. } => {
                self.pipeline = pipeline.as_raw();
            }
            Command::BindPipeline { point: vk::PipelineBindPoint::GRAPHICS, pipeline, .. } => {
                self.gfx_pipeline = pipeline.as_raw();
            }
            Command::DispatchHint(h) => self.hint = Some(h.clone()),
            Command::Dispatch { .. } | Command::DispatchIndirect { .. } => {
                let hint = self.hint.take();
                if null_skip::enabled() && self.null.compute() {
                    return;
                }
                match hint.as_ref().map(|h| &h.writes) {
                    Some(WriteSet::Known(_) | WriteSet::Heap(_) | WriteSet::Deep(_)) => {
                        self.ranged.note(may_write(self.pipeline), hint.as_ref());
                    }
                    _ if may_write(self.pipeline) => {
                        self.since.work(command);
                        if self.tight {
                            self.shadow_since.work(command);
                        }
                    }
                    _ => {}
                }
            }
            c if crate::stream_opt::is_draw(c) => {
                if (null_skip::enabled() && self.null.graphics()) || !may_write(self.gfx_pipeline) {
                    return;
                }
                self.since.work(c);
                if self.tight {
                    self.shadow_since.work(c);
                }
            }
            _ => self.fallback_work(command),
        }
    }

    /// A barrier with this effect was recorded.
    pub fn barrier(&mut self, barrier: &Barrier) {
        self.since.barrier(barrier);
        if self.tight {
            self.shadow_since.barrier(barrier);
        }
        if !self.ranged.is_empty() && covers_clamp_read(barrier) {
            let mut compute = Since::only(S::COMPUTE_SHADER);
            compute.barrier(barrier);
            if compute.stages().is_empty() {
                self.ranged.clear();
            }
        }
    }

    /// `copy_memory::record_run` just recorded its post-run barrier (`ALL_TRANSFER -> gpu`).
    pub fn copy_post(&mut self) {
        if !self.tight {
            return;
        }
        let before = self.since.stages();
        self.since.barrier(&COPY_POST);
        if self.since.stages() != before {
            super::log::PRE_TIGHT_COPY_NOTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The drain in front of a batch that reads `records` (`None`: not known where they lie), given
    /// whether the ring lapped, and what it orders from here on.
    pub fn drain(&mut self, records: Option<&[Record]>, wrapped: bool) -> Option<Barrier> {
        let written = !self.ranged.is_empty()
            && match records {
                Some(r) => self.ranged.may_hold_all(r),
                None => self.ranged.may_hold(None),
            };
        if !written && !self.ranged.is_empty() {
            super::log::PRE_RANGE_FREE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let maybe_pre = if wrapped {
            self.since.barrier_for_batch(true)
        } else {
            let mut since = self.since;
            if written {
                since.add(S::COMPUTE_SHADER);
            }
            since.barrier_for_batch(false)
        };
        let Some(pre) = maybe_pre else {
            if self.tight && !self.shadow_since.stages().is_empty() {
                super::log::PRE_TIGHT_ELIDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if self.once {
                    self.shadow_since = Since::only(S::empty());
                }
            }
            return None;
        };
        if self.once {
            let compute = matches!(pre, Barrier::MemoryScoped { src_stage, .. }
                if src_stage.intersects(S::COMPUTE_SHADER | S::ALL_COMMANDS));
            self.since = Since::only(S::empty());
            if self.tight {
                self.shadow_since = Since::only(S::empty());
            }
            if compute {
                self.ranged.clear();
            }
        }
        Some(pre)
    }
}

/// The barrier behind a batch: its records are read as indirect commands.
pub(crate) const POST: Barrier = Barrier::MemoryScoped {
    src_stage: S::COMPUTE_SHADER,
    dst_stage: S::DRAW_INDIRECT,
    src_access: A::SHADER_STORAGE_WRITE,
    dst_access: A::INDIRECT_COMMAND_READ,
};
