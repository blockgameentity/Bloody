//! Cross-batch and intra-pass deduplication of clamped indirect argument ranges
//! (`VICTORY_CLAMP_DEDUP`, default on, `=0` disables).
//!
//! When an indirect command reads the same `(kind, buffer, offset, records, words, count)`
//! range (or an aligned sub-range of an uncounted group) as an earlier clamp copy and no
//! command in between may have written it, the command reuses the earlier ring copy instead
//! of dispatching the clamp shader again.

use ash::vk;
use ash::vk::Handle as _;

use super::dedup_soa::SoaCache;
use super::null_skip::{self, Null};
use super::precise::{DispatchHint, Record, WriteSet, overlap};
use super::{Group, Kind, blood, switches, writes};
use crate::stream::Command;

/// Maximum cached entries retained per stream replay.
const MAX_ENTRIES: usize = 128;

/// Monotonic generation + byte offset of the scratch ring allocator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RingCursor {
    pub(crate) offset: u64,
    pub(crate) epoch: u64,
}

impl RingCursor {
    /// Whether an entry at `(entry_epoch, entry_offset)` remains safe from overwrite if
    /// `reserve` more bytes are allocated next, keeping `margin` bytes of wrap headroom.
    #[inline]
    pub(crate) fn is_live(
        self,
        entry_epoch: u64,
        entry_offset: u64,
        ring_bytes: u64,
        reserve: u64,
        margin: u64,
    ) -> bool {
        if self.epoch == entry_epoch {
            if self.offset.saturating_add(reserve) <= ring_bytes {
                true
            } else {
                reserve.saturating_add(margin) <= entry_offset
            }
        } else if self.epoch == entry_epoch.wrapping_add(1) {
            self.offset.saturating_add(reserve).saturating_add(margin) <= entry_offset
        } else {
            false
        }
    }
}

/// A reusable ring copy found in [`Cache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Hit {
    /// Absolute offset of the first record in the scratch ring.
    pub(crate) abs_dst: u64,
    /// Absolute offset of the clamped count word in the scratch ring, if counted.
    pub(crate) abs_count_dst: Option<u64>,
    pub(crate) epoch: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Entry {
    kind: Kind,
    src: vk::Buffer,
    src_offset: u64,
    records: u32,
    words: u32,
    count: Option<(vk::Buffer, u64)>,
    /// Title VA range of the records; `None` if unknown or if `count.is_some()`.
    record: Option<Record>,
    abs_dst: u64,
    abs_count_dst: Option<u64>,
    epoch: u64,
}

/// Conservative per-stream cache of already-clamped indirect groups.
pub(crate) struct Cache {
    entries: Vec<Entry>,
    soa: Option<Box<SoaCache>>,
    use_blood: bool,
    hint: Option<DispatchHint>,
    pipeline: u64,
    gfx_pipeline: u64,
    last_cs_write: (u64, bool),
    last_gfx_write: (u64, bool),
    null: Null,
    in_conditional: bool,
    skip_null: bool,
    through_null: bool,
}

impl Cache {
    pub(crate) fn new() -> Self {
        Cache {
            entries: Vec::new(),
            soa: None,
            use_blood: blood::enabled(),
            hint: None,
            pipeline: 0,
            gfx_pipeline: 0,
            last_cs_write: (0, true),
            last_gfx_write: (0, true),
            null: Null::default(),
            in_conditional: false,
            skip_null: null_skip::enabled(),
            through_null: switches::through_null(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        if self.use_blood {
            self.soa.as_ref().is_none_or(|s| s.is_empty())
        } else {
            self.entries.is_empty()
        }
    }

    pub(crate) fn clear(&mut self) {
        if let Some(soa) = &mut self.soa {
            soa.clear();
        }
        self.entries.clear();
    }

    /// Blood-accelerated lookup with inline [`RingCursor::is_live`] check (no closure callback).
    pub(crate) fn lookup_cursor(
        &self,
        kind: Kind,
        group: &Group,
        cur: RingCursor,
        ring_bytes: u64,
        reserve: u64,
        margin: u64,
    ) -> Option<Hit> {
        if self.use_blood {
            if self.in_conditional || group.src == vk::Buffer::null() || group.records == 0 || group.words == 0 {
                return None;
            }
            return self.soa.as_ref()?.lookup(kind, group, cur.offset, cur.epoch, ring_bytes, reserve, margin);
        }
        self.lookup(kind, group, |eepoch, edst| cur.is_live(eepoch, edst, ring_bytes, reserve, margin))
    }

    /// Looks up `group` (of `kind`), returning the most recent live cached copy.
    /// `is_live(epoch, abs_dst)` must confirm the ring slot cannot be overwritten.
    pub(crate) fn lookup(
        &self,
        kind: Kind,
        group: &Group,
        mut is_live: impl FnMut(u64, u64) -> bool,
    ) -> Option<Hit> {
        if self.in_conditional || group.src == vk::Buffer::null() || group.records == 0 || group.words == 0 {
            return None;
        }
        if self.use_blood {
            // In unit tests, `entries` mirrors `soa` so closure-based `lookup()` tests run;
            // production replays call `lookup_cursor()` directly on the Blood SoA cache.
            let _ = &mut is_live;
            let mut hit = None;
            for e in self.entries.iter().rev() {
                if e.kind != kind || e.src != group.src || e.words != group.words || e.count != group.count {
                    continue;
                }
                if group.count.is_some() {
                    if e.src_offset == group.src_offset && e.records == group.records && is_live(e.epoch, e.abs_dst) {
                        hit = Some(Hit { abs_dst: e.abs_dst, abs_count_dst: e.abs_count_dst, epoch: e.epoch });
                        break;
                    }
                } else {
                    let rec_bytes = u64::from(group.words) * 4;
                    let g_end = group.src_offset.saturating_add(u64::from(group.records).saturating_mul(rec_bytes));
                    let e_end = e.src_offset.saturating_add(u64::from(e.records).saturating_mul(rec_bytes));
                    if group.src_offset >= e.src_offset
                        && g_end <= e_end
                        && (group.src_offset - e.src_offset).is_multiple_of(rec_bytes)
                        && is_live(e.epoch, e.abs_dst)
                    {
                        hit = Some(Hit {
                            abs_dst: e.abs_dst + (group.src_offset - e.src_offset),
                            abs_count_dst: None,
                            epoch: e.epoch,
                        });
                        break;
                    }
                }
            }
            return hit;
        }
        let rec_bytes = u64::from(group.words) * 4;
        let g_end = group.src_offset.saturating_add(u64::from(group.records).saturating_mul(rec_bytes));
        for e in self.entries.iter().rev() {
            if e.kind != kind || e.src != group.src || e.words != group.words || e.count != group.count {
                continue;
            }
            if group.count.is_some() {
                if e.src_offset == group.src_offset && e.records == group.records && is_live(e.epoch, e.abs_dst) {
                    return Some(Hit {
                        abs_dst: e.abs_dst,
                        abs_count_dst: e.abs_count_dst,
                        epoch: e.epoch,
                    });
                }
            } else {
                let e_end = e.src_offset.saturating_add(u64::from(e.records).saturating_mul(rec_bytes));
                if group.src_offset >= e.src_offset
                    && g_end <= e_end
                    && (group.src_offset - e.src_offset).is_multiple_of(rec_bytes)
                    && is_live(e.epoch, e.abs_dst)
                {
                    let delta = group.src_offset - e.src_offset;
                    return Some(Hit {
                        abs_dst: e.abs_dst + delta,
                        abs_count_dst: None,
                        epoch: e.epoch,
                    });
                }
            }
        }
        None
    }

    /// Records a newly-clamped group copy for possible later reuse.
    pub(crate) fn insert(
        &mut self,
        kind: Kind,
        group: &Group,
        abs_dst: u64,
        abs_count_dst: Option<u64>,
        epoch: u64,
    ) {
        if self.in_conditional || group.src == vk::Buffer::null() || group.records == 0 || group.words == 0 {
            return;
        }
        if self.use_blood {
            self.soa.get_or_insert_with(SoaCache::new_boxed).insert(kind, group, abs_dst, abs_count_dst, epoch);
            #[cfg(not(test))]
            return;
        }
        // A DispatchHint carries only the records range, never the count buffer address.
        let record = if group.count.is_some() { None } else { group.record };
        self.entries.retain(|e| {
            !(e.kind == kind
                && e.src == group.src
                && e.src_offset == group.src_offset
                && e.records == group.records
                && e.words == group.words
                && e.count == group.count)
        });
        if self.entries.len() >= MAX_ENTRIES {
            self.entries.remove(0);
        }
        self.entries.push(Entry {
            kind,
            src: group.src,
            src_offset: group.src_offset,
            records: group.records,
            words: group.words,
            count: group.count,
            record,
            abs_dst,
            abs_count_dst,
            epoch,
        });
    }

    /// Notes a command executed between clamp batches, invalidating entries it may overwrite.
    pub(crate) fn note_work(&mut self, command: &Command) {
        self.note_work_inner(command, None);
    }

    /// [`Self::note_work`] with an explicit `may_write(pipeline)` oracle (for tests).
    #[cfg(test)]
    pub(crate) fn note_work_with(&mut self, command: &Command, may_write: &dyn Fn(u64) -> bool) {
        self.note_work_inner(command, Some(may_write));
    }

    fn note_work_inner(&mut self, command: &Command, oracle: Option<&dyn Fn(u64) -> bool>) {
        let hint = match command {
            Command::DispatchHint(h) => {
                self.hint = Some(h.clone());
                None
            }
            Command::BeginConditional { .. } | Command::EndConditional => {
                self.hint = None;
                None
            }
            Command::Dispatch { .. } | Command::DispatchIndirect { .. } => self.hint.take(),
            _ => None,
        };
        self.note_hinted(command, hint.as_ref(), oracle);
    }

    /// [`Self::note_work`] with the hint in front of a dispatch given (one a conditional edge does not part from it).
    pub(super) fn note_hinted(&mut self, command: &Command, h: Option<&DispatchHint>, oracle: Option<&dyn Fn(u64) -> bool>) {
        self.null.note(command);
        match command {
            Command::BindPipeline { point: vk::PipelineBindPoint::COMPUTE, pipeline, .. } => {
                self.pipeline = pipeline.as_raw();
            }
            Command::BindPipeline { point: vk::PipelineBindPoint::GRAPHICS, pipeline, .. } => {
                self.gfx_pipeline = pipeline.as_raw();
            }
            Command::DispatchHint(_) => {}
            Command::BeginConditional { .. } => {
                self.in_conditional = true;
                self.clear();
            }
            Command::EndConditional => {
                self.in_conditional = false;
                self.clear();
            }
            Command::Dispatch { .. } | Command::DispatchIndirect { .. } => {
                if self.through_null && self.skip_null && self.null.compute() {
                    return;
                }
                if self.is_empty() {
                    return;
                }
                let may = match oracle {
                    Some(f) => f(self.pipeline),
                    None => {
                        if self.last_cs_write.0 == self.pipeline {
                            self.last_cs_write.1
                        } else {
                            let w = writes::of(self.pipeline).any();
                            self.last_cs_write = (self.pipeline, w);
                            w
                        }
                    }
                };
                if !may {
                    return;
                }
                match h.map(|h| &h.writes) {
                    Some(WriteSet::Known(ranges) | WriteSet::Deep(ranges)) => {
                        if self.use_blood {
                            if let Some(soa) = &mut self.soa {
                                soa.invalidate(ranges, false);
                            }
                            #[cfg(not(test))]
                            return;
                        }
                        self.entries.retain(|e| {
                            let Some(rec) = e.record else { return false };
                            !ranges.iter().any(|&w| overlap(w, rec.at))
                        });
                    }
                    Some(WriteSet::Heap(ranges)) => {
                        if self.use_blood {
                            if let Some(soa) = &mut self.soa {
                                soa.invalidate(ranges, true);
                            }
                            #[cfg(not(test))]
                            return;
                        }
                        self.entries.retain(|e| {
                            let Some(rec) = e.record else { return false };
                            !rec.in_uav && !ranges.iter().any(|&w| overlap(w, rec.at))
                        });
                    }
                    _ => self.clear(),
                }
            }
            c if crate::stream_opt::is_draw(c) => {
                if self.skip_null && self.null.graphics() {
                    return;
                }
                if self.is_empty() {
                    return;
                }
                let may = match oracle {
                    Some(f) => f(self.gfx_pipeline),
                    None => {
                        if self.last_gfx_write.0 == self.gfx_pipeline {
                            self.last_gfx_write.1
                        } else {
                            let w = writes::of(self.gfx_pipeline).any();
                            self.last_gfx_write = (self.gfx_pipeline, w);
                            w
                        }
                    }
                };
                if may {
                    self.clear();
                }
            }
            // Commands that never write buffer memory (mirrors `hoist::merge`).
            Command::Barrier(_)
            | Command::BeginTarget { .. }
            | Command::EndRendering
            | Command::ClearTarget { .. }
            | Command::BeginQuery { .. }
            | Command::EndQuery { .. }
            | Command::CopyImageRegion(_)
            | Command::CopyDepthFromImage(_)
            | Command::BindDescriptorSets { .. }
            | Command::PushDescriptorBuffer { .. }
            | Command::PushConstants { .. } => {}
            Command::CopyBufferToImage { .. }
            | Command::CopyImage { .. }
            | Command::ClearColorImage { .. }
            | Command::BeginRendering { .. }
                if super::switches::pre_tight() => {}
            c if crate::stream_opt::is_pure_state(c) => {}
            _ => {
                self.clear();
                self.hint = None;
            }
        }
    }
}

/// Exact/aligned-subrange match helper for intra-pass deduplication against a group
/// being emitted earlier in the same pass.
pub(crate) fn match_group(
    earlier_kind: Kind,
    earlier: &Group,
    kind: Kind,
    group: &Group,
) -> Option<u64> {
    if earlier_kind != kind
        || earlier.src != group.src
        || earlier.words != group.words
        || earlier.count != group.count
        || group.src == vk::Buffer::null()
        || group.records == 0
        || group.words == 0
    {
        return None;
    }
    if group.count.is_some() {
        (earlier.src_offset == group.src_offset && earlier.records == group.records).then_some(0)
    } else {
        let rec_bytes = u64::from(group.words) * 4;
        let e_end = earlier.src_offset.saturating_add(u64::from(earlier.records).saturating_mul(rec_bytes));
        let g_end = group.src_offset.saturating_add(u64::from(group.records).saturating_mul(rec_bytes));
        (group.src_offset >= earlier.src_offset
            && g_end <= e_end
            && (group.src_offset - earlier.src_offset).is_multiple_of(rec_bytes))
            .then_some(group.src_offset - earlier.src_offset)
    }
}
