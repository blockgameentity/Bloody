//! Memory the pointer guard's table lists, which its last owner may not simply free.
//!
//! While the table lists a range, a shader that holds a stale address inside it is let through. So the order is: take
//! the range out of the table, publish the table without it, wait for every submission that may have read the old
//! one, free. `victory_gpu::remap` does that for what is retired to it, but the memory is reference-counted, and a
//! retired entry that finds another owner (a detile's pin, a lookup's clone, a shadow's reader) only gives up its own
//! count. If that other owner then lets go last, its plain drop used to free the memory at once, still listed, under
//! the shaders running at that moment (`READ_INVALID` inside an import, Xid 13: `w193-hair`, probably `w266-async`).
//!
//! [`Guarded`] closes that for every owner: dropped while still listed, the memory goes to the hook
//! ([`set_orphan_hook`]), which waits as for any retire. Without a hook (tests, replay) a drop frees, as before.

use std::ops::Deref;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Something listed in the guard's table; dropping it frees it.
pub trait Listed: Send {
    /// Takes the range out of the table (marks it dirty) and frees nothing.
    fn unlist(&self);
}

/// Takes what was dropped while listed, to be unlisted and freed once the GPU is past it.
pub type OrphanHook = fn(Box<dyn Listed>);

static HOOK: OnceLock<OrphanHook> = OnceLock::new();

/// Sets who waits for memory dropped while listed (the first call counts).
pub fn set_orphan_hook(hook: OrphanHook) {
    let _ = HOOK.set(hook);
}

/// A [`Listed`] thing that is freed by its drop only once it was unlisted.
pub(crate) struct Guarded<T: Listed + 'static> {
    /// `None` only inside `drop`.
    thing: Option<T>,
    unlisted: AtomicBool,
}

impl<T: Listed + 'static> Guarded<T> {
    pub(crate) fn new(thing: T) -> Self {
        Self { thing: Some(thing), unlisted: AtomicBool::new(false) }
    }

    /// Takes the range out of the table: from here on a drop frees.
    pub(crate) fn unlist(&self) {
        self.deref().unlist();
        self.unlisted.store(true, Relaxed);
    }

    fn drop_with(&mut self, hook: Option<OrphanHook>) {
        let Some(thing) = self.thing.take() else { return };
        match hook {
            Some(hook) if !*self.unlisted.get_mut() => hook(Box::new(thing)),
            _ => drop(thing),
        }
    }
}

impl<T: Listed + 'static> Deref for Guarded<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.thing.as_ref().expect("only taken by drop")
    }
}

impl<T: Listed + 'static> Drop for Guarded<T> {
    fn drop(&mut self) {
        self.drop_with(HOOK.get().copied());
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::Arc;

    use parking_lot::Mutex;

    use super::*;

    struct Memory(Arc<Mutex<Vec<&'static str>>>);
    impl Listed for Memory {
        fn unlist(&self) {
            self.0.lock().push("unlist");
        }
    }
    impl Drop for Memory {
        fn drop(&mut self) {
            self.0.lock().push("free");
        }
    }

    thread_local! { static WAITING: RefCell<Vec<Box<dyn Listed>>> = const { RefCell::new(Vec::new()) }; }
    fn wait(thing: Box<dyn Listed>) {
        WAITING.with(|w| w.borrow_mut().push(thing));
    }

    #[test]
    fn dropped_while_listed_it_is_handed_over_and_not_freed() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut g = Guarded::new(Memory(Arc::clone(&log)));
        g.drop_with(Some(wait));
        drop(g);
        assert!(log.lock().is_empty(), "still listed: neither unlisted nor freed here");
        let thing = WAITING.with(|w| w.borrow_mut().pop()).expect("handed over");
        thing.unlist();
        drop(thing);
        assert_eq!(*log.lock(), ["unlist", "free"]);
    }

    #[test]
    fn dropped_after_it_was_unlisted_or_without_a_hook_it_is_freed() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut g = Guarded::new(Memory(Arc::clone(&log)));
        g.unlist();
        g.drop_with(Some(wait));
        assert_eq!(*log.lock(), ["unlist", "free"]);
        log.lock().clear();
        Guarded::new(Memory(Arc::clone(&log))).drop_with(None);
        assert_eq!(*log.lock(), ["free"]);
    }
}
