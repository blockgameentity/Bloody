//! Which bytes an image shows, for the images several addresses share (`phys_cache`).
//!
//! `pipeline::placed_volatile` keeps the hash of the memory a small texture's image was filled from
//! by address. A second address over the same pages is handed the same image without an upload, maybe
//! long after the CPU rewrote the pages: hashing the memory at that moment says nothing about the
//! image. So the hash also travels with the image ([`note`], [`of`]), and an image found to be of
//! old bytes is taken out of the cache ([`unshare`]), else the remake would be handed it again.

use std::sync::atomic::Ordering::{Acquire, Release};

use super::{TARGETS, made, phys_cache};

/// The image of `key` was filled from memory that hashed to `hash` before the upload read it.
pub(crate) fn note(key: usize, hash: u64) {
    TARGETS.with_ref(key, |t| t._tracked.bytes.store(hash, Release));
}

/// The hash noted for the image of `key`; `None` when nobody noted one.
pub(crate) fn of(key: usize) -> Option<u64> {
    TARGETS.with_ref(key, |t| t._tracked.bytes.load(Acquire)).filter(|&h| h != 0)
}

/// `key`'s image shows old bytes: no other address may be handed it. Call before retiring it.
pub(crate) fn unshare(key: usize) {
    let Some(phys) = made::phys_of_made(key) else { return };
    let Some(image) = TARGETS.with_ref(key, |t| std::sync::Arc::clone(&t._tracked)) else { return };
    phys_cache::drop_image(&phys, &image);
}
