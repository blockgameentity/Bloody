//! A resource kept whole past its last reference while a thread still reads it.
//!
//! A stamp looks a texture view up and then makes the image: milliseconds, too long for the lock of the views
//! (`descriptor::live`). So the lookup takes a [`Pin`] under that lock, and the last release leaves the `Box` alone
//! while one is held. Nothing ever waits for a pin.
//!
//! * [`Pins`] starts at 1, the resource's own share. A pin is one more, taken only under the shared lock of the views
//!   with the view's entry live, or while the caller has the resource whole anyway ([`Pin::named`]). The last release
//!   ([`let_go`]) first calls `descriptor::forget`, which takes that lock alone: from there no new pin from a view.
//!   Then it gives up the own share. Whoever takes the count to 0 has the `Box`.
//! * That is nearly always the release, which frees at once. A last [`Pin`] only queues the resource ([`DEFERRED`]),
//!   and the next release of any resource frees it ([`free_deferred`]): the memory goes back through the title's own
//!   allocator, which must run neither on a worker of ours nor under the locks a stamp's caller holds.
//! * Until the free, no new resource has this address, which is the key of everything kept about it. What a pinned
//!   stamp put in after the release retired the key is retired again before the free.
//!
//! Lock order: the lock of the views and [`DEFERRED`] are leaves, never held together or while anything is freed.
//! Taking a pin is one atomic add; dropping one is an atomic subtract, and the lock of `DEFERRED` only when the
//! release came first. A release inside a stamp (this thread holds the pin) therefore finds no lock of its own and
//! waits for nothing but `prep::dying`, which passes over this thread's claims and is bounded; past its bound the pin
//! still keeps the `Box`.
//!
//! Not covered: the *title's* memory behind a resource made at an address. It may be unmapped once `Release` returned,
//! as for a placed view; `prep::dying` waits for a maker reading it, as before.
//!
//! Counters: `resource.free_deferred`, releases that found a pin; `resource.live`, resources that exist now, and
//! `resource.live_bytes`, what their boxes take of our heap.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use parking_lot::Mutex;

use super::{BUFFER, Resource, ResourceDesc, resource};
use crate::object::{self, This};

/// The shares in a resource's `Box`: the resource's own and one a [`Pin`].
pub(super) struct Pins(AtomicU32);

impl Pins {
    pub(super) fn new() -> Self {
        if LIVE.fetch_add(1, Ordering::Relaxed) == 0 {
            crate::counters::register_provider(fields);
        }
        Pins(AtomicU32::new(1))
    }

    /// Gives a share up; `true`: it was the last, and the `Box` is the caller's.
    fn give_up(&self) -> bool {
        self.0.fetch_sub(1, Ordering::AcqRel) == 1
    }
}

impl Drop for Pins {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Resources that exist now.
static LIVE: AtomicU64 = AtomicU64::new(0);

/// A resource that is not freed while this lives, released or not.
pub(crate) struct Pin(This);

// SAFETY: a pin reads the resource, whose fields never change and whose counts are atomic, and its drop is an atomic
// subtract and a push behind a lock: any thread may do either.
unsafe impl Send for Pin {}

impl Pin {
    /// Pins `this`; `None` for null and for a buffer. Only under the lock of the views, with an entry that names
    /// `this` live (`descriptor::live`).
    pub(crate) fn texture(this: This) -> Option<Pin> {
        if this.is_null() {
            return None;
        }
        let r = resource(this);
        if r.desc.dimension == BUFFER {
            return None;
        }
        // Relaxed: `forget` takes the lock this is called under before the own share goes.
        r.pins.0.fetch_add(1, Ordering::Relaxed);
        Some(Pin(this))
    }

    /// Pins `this`, a buffer too; `None` for null. Only while the caller has it whole: during the title's call that
    /// names it, or under another pin.
    pub(crate) fn named(this: This) -> Option<Pin> {
        if this.is_null() {
            return None;
        }
        // Relaxed: a later release is ordered after the call by the title, as its own references are.
        resource(this).pins.0.fetch_add(1, Ordering::Relaxed);
        Some(Pin(this))
    }

    /// The title let go of its last reference.
    pub(crate) fn released(&self) -> bool {
        !object::referenced(self.0)
    }

    /// [`super::texture_memory`]. The pin does not keep memory the title mapped itself (above).
    pub(crate) fn texture_memory(&self) -> Option<(*const u8, ResourceDesc)> {
        super::texture_memory(self.0)
    }

    pub(crate) fn desc(&self) -> ResourceDesc {
        resource(self.0).desc
    }
}

impl Drop for Pin {
    fn drop(&mut self) {
        if resource(self.0).pins.give_up() {
            let mut gone = DEFERRED.lock();
            gone.push(self.0 as usize);
            WAITING.store(gone.len(), Ordering::Release);
        }
    }
}

/// Resources whose last pin went after their last reference, and how many.
static DEFERRED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static WAITING: AtomicUsize = AtomicUsize::new(0);
static FOUND_PINNED: AtomicU64 = AtomicU64::new(0);

/// `Release` of a resource.
pub(super) fn release(this: This) -> u32 {
    let left = object::release_boxed_after::<Resource>(this, let_go);
    free_deferred();
    left
}

/// The last reference went: what names the resource lets go of it, before it is an exclusive `Box` again (not `Drop`:
/// `descriptor::live` reads a resource under the lock `forget` takes). `false`: a pin is held, its holder queues it.
fn let_go(this: This) -> bool {
    let key = this as usize;
    // First: a pin taken and dropped after the image was retired could leave another image behind.
    crate::descriptor::forget(key);
    retire(key);
    let free = resource(this).pins.give_up();
    if !free {
        FOUND_PINNED.fetch_add(1, Ordering::Relaxed);
        crate::counters::register_provider(fields);
    }
    free
}

/// Drops what is kept under `key`. A `tex-prep` worker making this texture finishes first, and none starts.
fn retire(key: usize) {
    crate::target::prep::dying(key);
    crate::target::retire_resource(key);
    crate::target::prep::dead(key);
}

/// Frees what the last pins left. On a thread that releases a resource, with no lock held.
fn free_deferred() {
    if WAITING.load(Ordering::Acquire) == 0 {
        return;
    }
    let gone = {
        let mut gone = DEFERRED.lock();
        WAITING.store(0, Ordering::Relaxed);
        std::mem::take(&mut *gone)
    };
    for key in gone {
        retire(key);
        // Slots the stamp noted after the release had retired their image, which `retire` finds only by the image.
        crate::pipeline::vulkan::forget_texture_slots(key);
        // SAFETY: a boxed resource with no reference and no share left, taken off the list by this thread alone.
        drop(unsafe { Box::from_raw(key as *mut Resource) });
    }
}

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("resource.free_deferred".to_owned(), FOUND_PINNED.load(Ordering::Relaxed)));
    let live = LIVE.load(Ordering::Relaxed);
    out.push(("resource.live".to_owned(), live));
    out.push(("resource.live_bytes".to_owned(), live * size_of::<Resource>() as u64));
}

#[cfg(test)]
static FREED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

#[cfg(test)]
impl Drop for Resource {
    fn drop(&mut self) {
        FREED.lock().push(std::ptr::from_ref::<Resource>(self) as usize);
    }
}

/// How many resources at `key` were freed so far.
#[cfg(test)]
pub(crate) fn test_freed(key: usize) -> usize {
    FREED.lock().iter().filter(|&&k| k == key).count()
}

#[cfg(test)]
#[path = "pin_tests.rs"]
mod tests;
