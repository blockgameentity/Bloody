//! Compact snapshot of active inline 32-bit root constants.

use smallvec::SmallVec;

use super::MAX_CONSTANTS;

/// Compact snapshot of active inline 32-bit root constants (only active words are copied).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::list::roots) struct ConstantSnapshot {
    /// `(root_slot, start_in_words, len)`.
    slots: SmallVec<[(u32, u16, u8); 4]>,
    words: SmallVec<[u32; 16]>,
}

impl ConstantSnapshot {
    #[inline]
    pub(in crate::list::roots) fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub(in crate::list::roots) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[inline]
    pub(in crate::list::roots) fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub(in crate::list::roots) fn raw_words(&self) -> &[u32] {
        &self.words
    }

    #[inline]
    pub(in crate::list::roots) fn push(&mut self, slot: u32, words: &[u32]) {
        let len = words.len().min(MAX_CONSTANTS);
        if len == 0 {
            return;
        }
        let start = self.words.len() as u16;
        self.words.extend_from_slice(&words[..len]);
        self.slots.push((slot, start, len as u8));
    }

    #[inline]
    pub(in crate::list::roots) fn iter(&self) -> impl Iterator<Item = (u32, &[u32])> {
        self.slots.iter().map(|&(slot, start, len)| {
            let s = usize::from(start);
            (slot, &self.words[s..s + usize::from(len)])
        })
    }

    #[inline]
    pub(in crate::list::roots) fn find(&self, target: u32) -> Option<&[u32]> {
        self.slots.iter().find(|&&(slot, _, _)| slot == target).map(|&(_, start, len)| {
            let s = usize::from(start);
            &self.words[s..s + usize::from(len)]
        })
    }
}
