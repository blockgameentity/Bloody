//! Open-addressed constant interning cache for [`super::Builder`].

use crate::module::Id;

/// A table this many quarters full grows before the next insert.
const LOAD_QUARTERS: usize = 3;

/// `(type, literal words)` to the id that declares it.
///
/// Linear probing over a `Vec<Option<Slot>>`: the key is at most three words
/// after the type, so the whole probe is a handful of loads, and a scalar
/// constant's key never allocates.
#[derive(Default)]
pub(super) struct ConstantCache {
    slots: Vec<Option<Slot>>,
    len: usize,
    mask: usize,
}

#[derive(Clone)]
struct Slot {
    key: ConstantKey,
    tag: u32,
    value: Id,
}

impl ConstantCache {
    pub(super) fn get(&self, key: &ConstantKey, hash: u32) -> Option<Id> {
        let mut index = hash as usize & self.mask;
        for _ in 0..self.slots.len() {
            let slot = self.slots[index].as_ref()?;
            if slot.tag == hash && slot.key == *key {
                return Some(slot.value);
            }
            index = (index + 1) & self.mask;
        }
        None
    }

    pub(super) fn insert(&mut self, key: ConstantKey, hash: u32, id: Id) {
        if (self.len + 1) * 4 > self.slots.len() * LOAD_QUARTERS {
            self.grow();
        }
        let mut index = hash as usize & self.mask;
        loop {
            let slot = &mut self.slots[index];
            if slot.is_none() {
                *slot = Some(Slot {
                    key,
                    tag: hash,
                    value: id,
                });
                self.len += 1;
                return;
            }
            index = (index + 1) & self.mask;
        }
    }

    fn grow(&mut self) {
        let capacity = (self.slots.len() * 2).max(16);
        let mask = capacity - 1;
        let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(capacity).collect();
        for slot in std::mem::take(&mut self.slots).into_iter().flatten() {
            let mut index = slot.tag as usize & mask;
            while slots[index].is_some() {
                index = (index + 1) & mask;
            }
            slots[index] = Some(slot);
        }
        self.slots = slots;
        self.mask = mask;
    }
}

/// The hash a key is looked up by: the type and the literal words, in order.
#[inline]
pub(super) fn hash_of(key: &ConstantKey) -> u32 {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = rustc_hash::FxBuildHasher.build_hasher();
    hasher.write_u32(key.words[0]);
    hasher.write_u32(key.words[1]);
    hasher.write_u32(key.words[2]);
    hasher.write_u32(key.words[3]);
    match &key.extra {
        Some(extra) => {
            for &word in extra.iter() {
                hasher.write_u32(word);
            }
        }
        None => hasher.write_u8(0xFF),
    }
    hasher.finish() as u32
}

/// A constant's identity: its type and its literal words.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct ConstantKey {
    words: [u32; 4],
    extra: Option<Box<[u32]>>,
}

impl ConstantKey {
    pub(super) fn new(ty: Id, words: &[u32]) -> ConstantKey {
        let mut key = ConstantKey {
            words: [ty.0, 0, 0, words.len() as u32],
            extra: None,
        };
        let inline = words.len().min(2);
        key.words[1..1 + inline].copy_from_slice(&words[..inline]);
        if words.len() > inline {
            key.extra = Some(words[inline..].into());
        }
        key
    }
}
