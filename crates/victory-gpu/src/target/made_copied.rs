//! A texture the GPU copies into (`CopyTextureRegion`, `CopyResource`) and the memory its image was made from.
//!
//! On the console such a copy writes the texture's memory. Here it writes the image only, the memory keeps what it held (often zeros),
//! so an image made again from memory loses the copy. The title bakes ped skin this way: compress into a scratch texture, copy the levels
//! into a BC texture. Its memory is mapped shortly before, which marks the image (`dirty.cause.remap`), and a mark is judged 40 ms late or
//! later: after the copy.
//!
//! [`before`] settles that debt when a copy is recorded: what happened to the memory until then is older than the copy.
//! * The first copy into an image whose memory changed: the image is made again *before* the copy (the levels it does not write need it).
//! * A later copy: the image holds copies already and stays; the memory as it is now becomes what it is compared with.
//!
//! A change after the last copy is judged as ever: other bytes make the image again (`copied.remade_after` counts those: the copy is lost).
//! `VICTORY_COPY_SETTLE=0` = old (it counts and logs what it loses). Runtime, no warm. Counters `copied.*`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{BY_KEY, key_shard_idx};
use crate::target::{content_hash, dirty};

static REMADE_BEFORE: AtomicU64 = AtomicU64::new(0);
static KEPT: AtomicU64 = AtomicU64::new(0);
static REMADE_AFTER: AtomicU64 = AtomicU64::new(0);

pub(in crate::target) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::counters::register_provider(|out| {
            for (name, n) in [("remade_before", &REMADE_BEFORE), ("kept", &KEPT), ("remade_after", &REMADE_AFTER)] {
                out.push((format!("copied.{name}"), n.load(Relaxed)));
            }
        });
        std::env::var_os("VICTORY_COPY_SETTLE").is_none_or(|v| v != "0")
    })
}

/// Only notes the copy. All the old order (`=0`) does, so `remade_after` and its log line say what that order loses.
pub(in crate::target) fn note_only(key: usize) {
    let mut shard = BY_KEY[key_shard_idx(key)].map.write();
    if let Some(r) = shard.as_mut().and_then(|m| m.get_mut(&key)).filter(|r| !r.writable) {
        r.copied = true;
    }
}

/// Whether `key`'s image holds what its memory does not (GPU writes or a copy): evicting it would lose that.
pub(in crate::target) fn must_stay(key: usize) -> bool {
    crate::hazard::gpu_written(key) || (enabled() && is_copied(key))
}

/// Whether a copy was recorded into the image `key` has now.
fn is_copied(key: usize) -> bool {
    BY_KEY[key_shard_idx(key)].map.read().as_ref().and_then(|m| m.get(&key)).is_some_and(|r| r.copied)
}

/// Settles what `key`'s memory went through before the copy that is about to be recorded; `remake` makes the image again from memory.
/// Either way the image counts as holding a copy from here on.
pub(in crate::target) fn settle(key: usize, remake: impl FnOnce()) {
    if before(key) {
        remake();
        // The new record knows of no copy. Without this the next one would count as the first and undo this one.
        note_only(key);
        // A write during the remake is older than the copy too.
        before(key);
    }
}

/// A copy into `key`'s image is about to be recorded. `true`: the image is older than its memory and holds no copy yet, make it again first.
/// The caller holds the texture's claim, so no upload is running.
fn before(key: usize) -> bool {
    // A texture the GPU draws or stores into has no memory to be older than.
    let record = BY_KEY[key_shard_idx(key)].map.read().as_ref().and_then(|m| m.get(&key)).filter(|r| !r.writable).map(|r| (r.start, r.end, r.hash, r.copied));
    let Some((start, end, then, copied)) = record else { return false };
    let marked = dirty::is_dirty(key);
    let first = !copied;
    let mut hash = then;
    if marked || then.is_none() {
        // The mark goes before the memory is read: a write from here on marks again.
        dirty::forget(key);
        hash = content_hash::of(start, end);
        if marked && first && (hash.is_none() || hash != then) {
            REMADE_BEFORE.fetch_add(1, Relaxed);
            return true;
        }
        if marked && hash != then {
            KEPT.fetch_add(1, Relaxed);
        }
    }
    let mut shard = BY_KEY[key_shard_idx(key)].map.write();
    if let Some(r) = shard.as_mut().and_then(|m| m.get_mut(&key)).filter(|r| r.start == start && r.end == end && !r.writable) {
        r.copied = true;
        r.hash = hash;
    }
    false
}

/// `key`'s image is about to be made again because its memory changed.
pub(super) fn note_stale(key: usize) {
    if is_copied(key) {
        let n = REMADE_AFTER.fetch_add(1, Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() {
            let span = super::span_of_made(key).unwrap_or_default();
            tracing::warn!(
                key = format_args!("{key:#x}"),
                memory = format_args!("{:#x}..{:#x}", span.0, span.1),
                frame = crate::frame::current(),
                n,
                "a texture the GPU copied into is made again from memory: the copy is lost"
            );
        }
    }
}

#[cfg(test)]
#[path = "made_copied_tests.rs"]
mod tests;
