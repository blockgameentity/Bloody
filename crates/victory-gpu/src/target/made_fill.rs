//! The record of what an image is filled from, made before the upload reads the memory.
//!
//! It used to be made after the upload, with a hash taken then. Two ways a reported write
//! (`memory_changed`) was lost, for committed textures and placed ones of any size:
//!
//! * a new image had no record during its upload, so a write in that time marked nothing;
//! * an image remade in place had one and was marked, but the hash was then taken of the *new*
//!   bytes, so `same_content` called the mark a rewrite of the same bytes and dropped it.
//!
//! Now [`filling`] hashes the span and inserts the record, then the upload reads, then
//! [`Fill::done`]. A write before the hash is in the image and the hash; one between hash and read
//! costs a remake too many; one after the read marks the record and does not match the hash. The span
//! is hashed once per upload, as before, by the same thread, with no lock held. A fill dropped without
//! `done` failed: whatever the image holds, the record has no hash, so any mark makes it again.
//!
//! An image reused from another key is not hashed at all: the memory of now says nothing about it.
//! Its next mark costs a remake (`dirty.unhashed`).
//!
//! `VICTORY_PLACED_VOLATILE_ORDERED=0` = the old order. A write and its undoing, both inside one
//! upload, cannot be seen by a hash. A mapped texture's shadow (`mapped::Upload`) is copied in
//! [`filling`] too and kept by [`Fill::done`]; [`Fill::copy`] hands it to the upload.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{BY_KEY, MadeRecord, PhysKey, insert_made, insert_made_with, key_shard_idx, note_shown};
use crate::pipeline::placed_volatile::ordered;
use crate::resource::ResourceDesc;
use crate::target::phys_cache::{self, TrackedImage};
use crate::target::{content_hash, dirty, mapped};

/// An upload into `key`'s image that has begun.
#[must_use]
pub(in crate::target) struct Fill {
    key: usize,
    /// Never used twice; `0` = no record to settle.
    token: u64,
    /// `None` when there is no record to settle.
    mapped: Option<mapped::Upload>,
    /// No other upload into the image was running when this one began.
    alone: bool,
}

impl Fill {
    /// The bytes to upload instead of reading the memory again: a mapped texture's, when they are `needed` packed bytes.
    pub(in crate::target) fn copy(&self, needed: u64) -> Option<&[u8]> {
        self.mapped.as_ref()?.copy(needed)
    }

    /// Everything that reads the memory is issued.
    pub(in crate::target) fn done(mut self) {
        if self.settle(true)
            && let Some(upload) = self.mapped.take()
        {
            upload.end(self.alone);
        }
    }

    /// Whether the record was still this fill's.
    fn settle(&mut self, filled: bool) -> bool {
        let token = std::mem::take(&mut self.token);
        if token == 0 {
            return false;
        }
        let mut guard = BY_KEY[key_shard_idx(self.key)].map.write();
        // Retired meanwhile, or another thread began to fill it since: not this fill's record.
        let Some(r) = guard.as_mut().and_then(|m| m.get_mut(&self.key)).filter(|r| r.filling == token) else {
            return false;
        };
        r.filling = 0;
        if !filled {
            r.hash = None;
        }
        true
    }
}

impl Drop for Fill {
    fn drop(&mut self) {
        self.settle(false);
    }
}

/// Call before anything reads `start..start + len` into `key`'s image, with no lock held.
pub(in crate::target) fn filling(
    key: usize,
    start: u64,
    len: u64,
    desc: &ResourceDesc,
    phys: Option<&PhysKey>,
    is_placed: bool,
) -> Fill {
    crate::list::bake_witness::filling(key, start, start.saturating_add(len), desc);
    if desc.gpu_writable() || !ordered() {
        return Fill { key, token: 0, mapped: None, alone: true };
    }
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let token = NEXT.fetch_add(1, Ordering::Relaxed);
    let end = start.saturating_add(len);
    let hash = content_hash::of(start, end);
    let upload = mapped::Upload::begin(key, start, len, desc);
    let mut alone = true;
    insert_made_with(key, start, end, phys.cloned(), is_placed, false, |prev| {
        // Two uploads of different bytes at once: which one the image ends up with is not known.
        alone = prev.is_none_or(|r| r.filling == 0);
        let other = prev.is_some_and(|r| r.filling != 0 && r.hash != hash);
        (if other { None } else { hash }, token)
    });
    Fill { key, token, mapped: Some(upload), alone }
}

/// Whether `key`'s image is being filled now.
pub(super) fn running(key: usize) -> bool {
    BY_KEY[key_shard_idx(key)].map.read().as_ref().and_then(|m| m.get(&key)).is_some_and(|r| r.filling != 0)
}

/// Notes that the image for `key` was filled from `start..start + len` (a [`filling`] that is done),
/// optionally backed by `phys` in `phys_cache`.
pub(in crate::target) fn filled_with_phys(
    key: usize,
    start: u64,
    len: u64,
    desc: &ResourceDesc,
    phys: Option<PhysKey>,
    is_placed: bool,
) {
    if note_shown(key, start, len, desc, is_placed) && !ordered() {
        hash_now(key, start, len, phys, is_placed);
    }
}

/// The old order: the memory as it is after the upload.
fn hash_now(key: usize, start: u64, len: u64, phys: Option<PhysKey>, is_placed: bool) {
    let end = start.saturating_add(len);
    insert_made(key, start, end, phys, is_placed, false, content_hash::of(start, end));
}

/// Notes that `key` shows an image that was there already, over memory `start..start + len`.
/// `cached`: whether the physical cache still hands that image out, asked once the record is in.
pub(in crate::target) fn reused_with_phys(
    key: usize,
    start: u64,
    len: u64,
    desc: &ResourceDesc,
    phys: Option<PhysKey>,
    is_placed: bool,
    cached: impl FnOnce() -> bool,
) {
    if !note_shown(key, start, len, desc, is_placed) {
        return;
    }
    if !ordered() {
        return hash_now(key, start, len, phys, is_placed);
    }
    // Without `phys` the image was the key's own: whoever filled it keeps its shadow.
    if phys.is_some() {
        mapped::reused(key, start, len, desc);
    }
    let end = start.saturating_add(len);
    let same = |r: &&MadeRecord| r.start == start && r.end == end && !r.writable;
    insert_made_with(key, start, end, phys, is_placed, false, |prev| {
        // The key's own image, found again: what is known of it stands.
        prev.filter(same).map_or((None, 0), |r| (r.hash, r.filling))
    });
    // A write reported between the cache's answer and the record took the image out of the cache and
    // found no record to mark.
    if !cached() {
        dirty::mark_at([key], crate::frame::current(), dirty::now_ms());
    }
}

/// Call after `tracked` was put in the physical cache under `phys` for `key`: a write reported during
/// the upload emptied the cache before that, and the next address would be handed the old bytes.
pub(in crate::target) fn detach_if_rewritten(key: usize, phys: &PhysKey, tracked: &Arc<TrackedImage>) {
    if rewritten(key) {
        phys_cache::drop_image(phys, tracked);
    }
}

fn rewritten(key: usize) -> bool {
    ordered() && (dirty::is_dirty(key) || super::span_of_made(key).is_none())
}

/// A whole upload in one step.
#[cfg(test)]
pub(in crate::target) fn uploaded_with_phys(
    key: usize,
    start: u64,
    len: u64,
    desc: &ResourceDesc,
    phys: Option<PhysKey>,
    is_placed: bool,
) {
    filling(key, start, len, desc, phys.as_ref(), is_placed).done();
    filled_with_phys(key, start, len, desc, phys, is_placed);
}

#[cfg(test)]
#[path = "made_fill_tests.rs"]
mod tests;
