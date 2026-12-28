//! Extended command-buffer state-cache deduplication (`VICTORY_CMD_STATE_DEDUP_EXT=1`, default OFF).
//!
//! Adds four orthogonal caches that the baseline [`super::StateCache`] misses:
//! - **Per-slot descriptor sets** (`DescSlots`): eliminates redundant interleaved
//!   `vkCmdBindDescriptorSets` calls (e.g. `first_set=0`, then `first_set=1`, then
//!   identical `first_set=0` again) while invalidating all slots on layout change.
//! - **Vertex buffer slots** (`VertexBufCache`): skips redundant `vkCmdBindVertexBuffers`.
//! - **Index buffer** (`IndexBufCache`): skips redundant `vkCmdBindIndexBuffer[2]`.
//! - **Dynamic vertex input** (`VertexInputCache`): skips redundant `vkCmdSetVertexInputEXT`.
//!
//! Note: `DescSlots` shares the invalidation points of `StateCache::desc_sets`
//! (`reset`, `invalidate_graphics`, `invalidate_after_barrier`, `invalidate_desc_sets`).

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use ash::vk;
use smallvec::SmallVec;

use super::{MAX_DYN_OFFSETS, MAX_SETS};

const MAX_VB_SLOTS: usize = 16;

/// `VICTORY_CMD_STATE_DEDUP_EXT` enables extended state-cache dedup (default ON; `0|off|false` disables).
#[inline]
pub(crate) fn ext_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_ext_enabled(&ON),
    }
}

#[cold]
fn init_ext_enabled(slot: &AtomicU8) -> bool {
    let on = ext_enabled_with(std::env::var("VICTORY_CMD_STATE_DEDUP_EXT").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

pub(crate) fn ext_enabled_with(val: Option<&str>) -> bool {
    !matches!(val.map(str::trim), Some("0" | "off" | "false"))
}

#[derive(Clone, Copy)]
struct DescSlot {
    set: vk::DescriptorSet,
    dyn_count: u8,
    dyn_offsets: [u32; MAX_DYN_OFFSETS],
}

impl DescSlot {
    const fn empty() -> Self {
        Self {
            set: vk::DescriptorSet::null(),
            dyn_count: 0,
            dyn_offsets: [0; MAX_DYN_OFFSETS],
        }
    }

    fn matches(&self, set: vk::DescriptorSet, dyn_offsets: &[u32]) -> bool {
        self.set == set
            && self.dyn_count as usize == dyn_offsets.len()
            && self.dyn_offsets[..dyn_offsets.len()] == *dyn_offsets
    }

    fn store(&mut self, set: vk::DescriptorSet, dyn_offsets: &[u32]) {
        self.set = set;
        self.dyn_count = dyn_offsets.len() as u8;
        self.dyn_offsets[..dyn_offsets.len()].copy_from_slice(dyn_offsets);
    }
}

#[derive(Clone, Copy)]
pub(super) struct DescSlots {
    layout: vk::PipelineLayout,
    valid_mask: u8,
    slots: [DescSlot; MAX_SETS],
}

impl DescSlots {
    pub(super) const fn new() -> Self {
        Self {
            layout: vk::PipelineLayout::null(),
            valid_mask: 0,
            slots: [DescSlot::empty(); MAX_SETS],
        }
    }

    pub(super) fn invalidate(&mut self) {
        self.valid_mask = 0;
        self.layout = vk::PipelineLayout::null();
    }

    /// Returns `Some(true)` if the entire bind is redundant and may be skipped,
    /// `Some(false)` if handled (state updated, caller must emit), or `None`
    /// when multi-set dynamic offsets require falling back to contiguous `DescBind`.
    pub(super) fn check_and_store(
        &mut self,
        layout: vk::PipelineLayout,
        first_set: u32,
        sets: &[vk::DescriptorSet],
        dynamic_offsets: &[u32],
    ) -> Option<bool> {
        let start = first_set as usize;
        if sets.is_empty() || start.checked_add(sets.len())? > MAX_SETS {
            self.invalidate();
            return Some(false);
        }
        if self.layout != layout {
            self.layout = layout;
            self.valid_mask = 0;
        }
        if sets.len() == 1 {
            if dynamic_offsets.len() > MAX_DYN_OFFSETS {
                self.valid_mask &= !(1u8 << start);
                return Some(false);
            }
            let bit = 1u8 << start;
            if (self.valid_mask & bit) != 0 && self.slots[start].matches(sets[0], dynamic_offsets) {
                return Some(true);
            }
            self.slots[start].store(sets[0], dynamic_offsets);
            self.valid_mask |= bit;
            return Some(false);
        }
        if !dynamic_offsets.is_empty() {
            // Cannot assign flat dynamic offsets to individual sets without layout reflection.
            // Invalidate the overwritten slots and defer to contiguous range cache.
            for idx in start..start + sets.len() {
                self.valid_mask &= !(1u8 << idx);
            }
            return None;
        }
        let mut all_same = true;
        for (i, &set) in sets.iter().enumerate() {
            let idx = start + i;
            let bit = 1u8 << idx;
            if (self.valid_mask & bit) == 0 || !self.slots[idx].matches(set, &[]) {
                all_same = false;
                self.slots[idx].store(set, &[]);
                self.valid_mask |= bit;
            }
        }
        Some(all_same)
    }
}

#[derive(Clone, Copy)]
pub(super) struct VertexBufCache {
    valid_mask: u16,
    buffers: [(vk::Buffer, vk::DeviceSize); MAX_VB_SLOTS],
}

impl VertexBufCache {
    pub(super) const fn new() -> Self {
        Self {
            valid_mask: 0,
            buffers: [(vk::Buffer::null(), 0); MAX_VB_SLOTS],
        }
    }

    pub(super) fn invalidate(&mut self) {
        self.valid_mask = 0;
    }

    pub(super) fn same_or_set(&mut self, first: u32, buffers: &[(vk::Buffer, vk::DeviceSize)]) -> bool {
        let start = first as usize;
        if buffers.is_empty() || start.checked_add(buffers.len()).is_none_or(|end| end > MAX_VB_SLOTS) {
            self.invalidate();
            return false;
        }
        let mut all_same = true;
        for (i, &(buf, off)) in buffers.iter().enumerate() {
            let idx = start + i;
            let bit = 1u16 << idx;
            if (self.valid_mask & bit) == 0 || self.buffers[idx] != (buf, off) {
                all_same = false;
                self.buffers[idx] = (buf, off);
                self.valid_mask |= bit;
            }
        }
        all_same
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct IndexBind {
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    index_type: vk::IndexType,
    size: vk::DeviceSize,
}

#[derive(Clone, Copy)]
pub(super) struct IndexBufCache {
    current: Option<IndexBind>,
}

impl IndexBufCache {
    pub(super) const fn new() -> Self {
        Self { current: None }
    }

    pub(super) fn invalidate(&mut self) {
        self.current = None;
    }

    pub(super) fn same_or_set(
        &mut self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        index_type: vk::IndexType,
        size: vk::DeviceSize,
    ) -> bool {
        let next = IndexBind {
            buffer,
            offset,
            index_type,
            size,
        };
        if self.current == Some(next) {
            return true;
        }
        self.current = Some(next);
        false
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ViBinding {
    binding: u32,
    stride: u32,
    input_rate: vk::VertexInputRate,
    divisor: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ViAttr {
    location: u32,
    binding: u32,
    format: vk::Format,
    offset: u32,
}

#[derive(Clone)]
pub(super) struct VertexInputCache {
    valid: bool,
    bindings: SmallVec<[ViBinding; 8]>,
    attrs: SmallVec<[ViAttr; 16]>,
}

impl VertexInputCache {
    pub(super) fn new() -> Self {
        Self {
            valid: false,
            bindings: SmallVec::new(),
            attrs: SmallVec::new(),
        }
    }

    pub(super) fn invalidate(&mut self) {
        self.valid = false;
    }

    pub(super) fn same_or_set(
        &mut self,
        bindings: &[vk::VertexInputBindingDescription2EXT<'_>],
        attrs: &[vk::VertexInputAttributeDescription2EXT<'_>],
    ) -> bool {
        if bindings.iter().any(|b| !b.p_next.is_null()) || attrs.iter().any(|a| !a.p_next.is_null()) {
            self.valid = false;
            return false;
        }
        if self.valid
            && self.bindings.len() == bindings.len()
            && self.attrs.len() == attrs.len()
            && self.bindings.iter().zip(bindings).all(|(c, b)| {
                c.binding == b.binding
                    && c.stride == b.stride
                    && c.input_rate == b.input_rate
                    && c.divisor == b.divisor
            })
            && self.attrs.iter().zip(attrs).all(|(c, a)| {
                c.location == a.location
                    && c.binding == a.binding
                    && c.format == a.format
                    && c.offset == a.offset
            })
        {
            return true;
        }
        self.bindings.clear();
        self.bindings.extend(bindings.iter().map(|b| ViBinding {
            binding: b.binding,
            stride: b.stride,
            input_rate: b.input_rate,
            divisor: b.divisor,
        }));
        self.attrs.clear();
        self.attrs.extend(attrs.iter().map(|a| ViAttr {
            location: a.location,
            binding: a.binding,
            format: a.format,
            offset: a.offset,
        }));
        self.valid = true;
        false
    }
}

/// Extended per-command-buffer state cache (`VICTORY_CMD_STATE_DEDUP_EXT`).
/// Lazily boxed inside [`super::StateCache`] so default-OFF pays zero bytes of
/// allocation or reset work.
#[derive(Clone)]
pub(super) struct StateCacheExt {
    pub(super) desc_slots: [DescSlots; 2],
    pub(super) vb: VertexBufCache,
    pub(super) ib: IndexBufCache,
    pub(super) vi: VertexInputCache,
}

impl StateCacheExt {
    pub(super) fn new() -> Self {
        Self {
            desc_slots: [DescSlots::new(); 2],
            vb: VertexBufCache::new(),
            ib: IndexBufCache::new(),
            vi: VertexInputCache::new(),
        }
    }

    pub(super) fn reset(&mut self) {
        self.desc_slots[0].invalidate();
        self.desc_slots[1].invalidate();
        self.vb.invalidate();
        self.ib.invalidate();
        self.vi.invalidate();
    }

    pub(super) fn invalidate_graphics(&mut self) {
        self.desc_slots[0].invalidate();
        self.vb.invalidate();
        self.ib.invalidate();
        self.vi.invalidate();
    }

    pub(super) fn invalidate_after_barrier(&mut self) {
        self.desc_slots[0].invalidate();
        self.desc_slots[1].invalidate();
    }

    pub(super) fn invalidate_desc_sets(&mut self, point: vk::PipelineBindPoint) {
        match point {
            vk::PipelineBindPoint::GRAPHICS => self.desc_slots[0].invalidate(),
            vk::PipelineBindPoint::COMPUTE => self.desc_slots[1].invalidate(),
            _ => {
                self.desc_slots[0].invalidate();
                self.desc_slots[1].invalidate();
            }
        }
    }
}

impl super::StateCache {
    #[inline]
    fn ext_mut(&mut self) -> &mut StateCacheExt {
        self.ext.get_or_insert_with(|| Box::new(StateCacheExt::new()))
    }

    /// Extended per-slot descriptor-set dedup; falls back to contiguous `DescBind`
    /// only for multi-set binds with non-empty `dynamic_offsets`.
    pub(crate) fn same_or_set_desc_sets_ext(
        &mut self,
        point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        first_set: u32,
        sets: &[vk::DescriptorSet],
        dynamic_offsets: &[u32],
    ) -> bool {
        let idx = match point {
            vk::PipelineBindPoint::GRAPHICS => 0,
            vk::PipelineBindPoint::COMPUTE => 1,
            _ => return false,
        };
        let ext_res = self.ext_mut().desc_slots[idx].check_and_store(
            layout,
            first_set,
            sets,
            dynamic_offsets,
        );
        match ext_res {
            Some(skip) => {
                if !skip {
                    self.desc_sets[idx].valid = false;
                }
                skip
            }
            None => self.desc_sets[idx].check_and_store(layout, first_set, sets, dynamic_offsets),
        }
    }

    pub(crate) fn same_or_set_vertex_buffers(
        &mut self,
        first: u32,
        buffers: &[(vk::Buffer, vk::DeviceSize)],
    ) -> bool {
        self.ext_mut().vb.same_or_set(first, buffers)
    }

    pub(crate) fn invalidate_vertex_buffers(&mut self) {
        if let Some(ext) = self.ext.as_mut() {
            ext.vb.invalidate();
        }
    }

    pub(crate) fn same_or_set_index_buffer(
        &mut self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        index_type: vk::IndexType,
        size: vk::DeviceSize,
    ) -> bool {
        self.ext_mut().ib.same_or_set(buffer, offset, index_type, size)
    }

    pub(crate) fn same_or_set_vertex_input(
        &mut self,
        bindings: &[vk::VertexInputBindingDescription2EXT<'_>],
        attrs: &[vk::VertexInputAttributeDescription2EXT<'_>],
    ) -> bool {
        self.ext_mut().vi.same_or_set(bindings, attrs)
    }
}
