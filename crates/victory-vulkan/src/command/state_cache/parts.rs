//! The parts of the cache: stencil, descriptor sets, push constants.

use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct StencilOpState {
    pub(super) fail: vk::StencilOp,
    pub(super) pass: vk::StencilOp,
    pub(super) depth_fail: vk::StencilOp,
    pub(super) compare: vk::CompareOp,
}

#[derive(Clone, Copy)]
pub(super) struct DescBind {
    pub(super) valid: bool,
    pub(super) layout: vk::PipelineLayout,
    pub(super) first_set: u32,
    pub(super) set_count: u8,
    pub(super) dyn_count: u8,
    pub(super) sets: [vk::DescriptorSet; MAX_SETS],
    pub(super) dyn_offsets: [u32; MAX_DYN_OFFSETS],
}

impl Default for DescBind {
    fn default() -> Self {
        Self {
            valid: false,
            layout: vk::PipelineLayout::null(),
            first_set: 0,
            set_count: 0,
            dyn_count: 0,
            sets: [vk::DescriptorSet::null(); MAX_SETS],
            dyn_offsets: [0; MAX_DYN_OFFSETS],
        }
    }
}

impl DescBind {
    pub(super) fn check_and_store(
        &mut self,
        layout: vk::PipelineLayout,
        first_set: u32,
        sets: &[vk::DescriptorSet],
        dyn_offsets: &[u32],
    ) -> bool {
        if sets.len() > MAX_SETS || dyn_offsets.len() > MAX_DYN_OFFSETS {
            self.valid = false;
            return false;
        }
        let n = sets.len();
        let d = dyn_offsets.len();
        if self.valid
            && self.layout == layout
            && self.first_set == first_set
            && self.set_count as usize == n
            && self.dyn_count as usize == d
            && self.sets[..n] == *sets
            && self.dyn_offsets[..d] == *dyn_offsets
        {
            return true;
        }
        self.valid = true;
        self.layout = layout;
        self.first_set = first_set;
        self.set_count = n as u8;
        self.dyn_count = d as u8;
        self.sets[..n].copy_from_slice(sets);
        self.dyn_offsets[..d].copy_from_slice(dyn_offsets);
        false
    }
}

#[derive(Clone, Copy)]
pub(super) struct PushCache {
    pub(super) layout: vk::PipelineLayout,
    pub(super) stages: vk::ShaderStageFlags,
    pub(super) valid_words: u64,
    pub(super) bytes: [u8; PUSH_BUF_BYTES],
}

impl Default for PushCache {
    fn default() -> Self {
        Self {
            layout: vk::PipelineLayout::null(),
            stages: vk::ShaderStageFlags::empty(),
            valid_words: 0,
            bytes: [0u8; PUSH_BUF_BYTES],
        }
    }
}

impl PushCache {
    #[inline]
    pub(super) fn clear(&mut self) {
        self.valid_words = 0;
    }

    #[inline]
    pub(super) fn word_mask(offset: usize, len: usize) -> Option<u64> {
        if len == 0 || !offset.is_multiple_of(4) || !len.is_multiple_of(4) {
            return None;
        }
        let end = offset.checked_add(len)?;
        if end > PUSH_BUF_BYTES {
            return None;
        }
        let first_word = offset / 4;
        let words = len / 4;
        if words == 64 {
            Some(u64::MAX)
        } else {
            Some(((1u64 << words) - 1) << first_word)
        }
    }

    /// Returns `true` if the exact push was already issued and can be skipped.
    pub(super) fn check_and_store(
        &mut self,
        layout: vk::PipelineLayout,
        stages: vk::ShaderStageFlags,
        offset: u32,
        data: &[u8],
    ) -> bool {
        let off = offset as usize;
        let Some(mask) = Self::word_mask(off, data.len()) else {
            self.clear();
            return false;
        };
        let end = off + data.len();
        if self.layout == layout && self.stages == stages {
            if (self.valid_words & mask) == mask && self.bytes[off..end] == *data {
                return true;
            }
            self.bytes[off..end].copy_from_slice(data);
            self.valid_words |= mask;
            false
        } else {
            self.layout = layout;
            self.stages = stages;
            self.bytes[off..end].copy_from_slice(data);
            self.valid_words = mask;
            false
        }
    }

    pub(super) fn invalidate_range(&mut self, offset: u32, len: usize) {
        match Self::word_mask(offset as usize, len) {
            Some(mask) => self.valid_words &= !mask,
            None => self.clear(),
        }
    }
}
