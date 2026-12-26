//! Which bytes an image shows, for the images several addresses share (`phys_cache`).
//!
//! `pipeline::placed_volatile` keeps the hash of the memory a small texture's image was filled from
//! by address. A second address over the same pages is handed the same image without an upload, maybe
//! long after the CPU rewrote the pages: hashing the memory at that moment says nothing about the
//! image. So the hash also travels with the image ([`note`], [`of`]), and an image found to be of
//! old bytes is taken out of the cache ([`unshare`]), else the remake would be handed it again.
//! An image about to be written again has no known bytes until the writer notes them ([`take`]).

use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};

use super::{TARGETS, made, phys_cache};

/// The image of `key` was filled from memory that hashed to `hash` before the upload read it.
pub(crate) fn note(key: usize, hash: u64) {
    #[cfg(test)]
    if let Some(image) = fake::held(key) {
        image.set(hash);
        return;
    }
    TARGETS.with_ref(key, |t| t._tracked.bytes.store(hash, Release));
}

/// The hash noted for the image of `key`; `None` when nobody noted one.
pub(crate) fn of(key: usize) -> Option<u64> {
    #[cfg(test)]
    if let Some(image) = fake::held(key) {
        return Some(image.get()).filter(|&h| h != 0);
    }
    TARGETS.with_ref(key, |t| t._tracked.bytes.load(Acquire)).filter(|&h| h != 0)
}

/// [`of`], and the hash is forgotten: the image of `key` is about to be written again.
pub(super) fn take(key: usize) -> Option<u64> {
    #[cfg(test)]
    if let Some(image) = fake::held(key) {
        return Some(image.replace(0)).filter(|&h| h != 0);
    }
    TARGETS.with_ref(key, |t| t._tracked.bytes.swap(0, AcqRel)).filter(|&h| h != 0)
}

/// `key`'s image shows old bytes: no other address may be handed it. Call before retiring it.
pub(crate) fn unshare(key: usize) {
    #[cfg(test)]
    if let Some(image) = fake::held(key) {
        fake::uncache(&image);
        return;
    }
    let Some(phys) = made::phys_of_made(key) else { return };
    let Some(image) = TARGETS.with_ref(key, |t| std::sync::Arc::clone(&t._tracked)) else { return };
    phys_cache::drop_image(&phys, &image);
}

/// Images without a device, for the tests of who calls the functions above: this thread's keys, and
/// the one image the physical cache would hand to the next address.
#[cfg(test)]
pub(crate) mod fake {
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    /// The hash noted for it, `0` = none.
    pub(crate) type Image = Rc<Cell<u64>>;

    thread_local! {
        static HELD: RefCell<Vec<(usize, Image)>> = const { RefCell::new(Vec::new()) };
        static CACHED: RefCell<Option<Image>> = const { RefCell::new(None) };
    }

    /// `key` has `image` now.
    pub(crate) fn hold(key: usize, image: &Image) {
        release(key);
        HELD.with(|h| h.borrow_mut().push((key, Rc::clone(image))));
    }

    pub(crate) fn release(key: usize) {
        HELD.with(|h| h.borrow_mut().retain(|e| e.0 != key));
    }

    pub(super) fn held(key: usize) -> Option<Image> {
        HELD.with(|h| h.borrow().iter().find(|e| e.0 == key).map(|e| Rc::clone(&e.1)))
    }

    pub(crate) fn cache(image: Option<&Image>) {
        CACHED.with(|c| *c.borrow_mut() = image.cloned());
    }

    pub(crate) fn cached() -> Option<Image> {
        CACHED.with(|c| c.borrow().clone())
    }

    pub(super) fn uncache(image: &Image) {
        CACHED.with(|c| {
            let _ = c.borrow_mut().take_if(|i| Rc::ptr_eq(i, image));
        });
    }
}
