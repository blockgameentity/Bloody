//! A fast-linked pipeline that its optimised relink replaced is destroyed once nothing can name it.
//!
//! `Slot::current` binds the relink as soon as it exists, but the fast link stayed in the slot for
//! the run ("lists already recorded name it"). Every kept pipeline is host memory in the NVIDIA
//! driver (about 1.1 bytes per byte of its binary, `pipelines.live.*`), and a run with relinks has
//! one dead fast link per relink.
//!
//! Lists the title recorded before the relink name the old handle by value, and one that was
//! recorded may be submitted later (or again: `ExecuteCommandLists` does not consume a list). So
//! the destroy goes through the retire queue of title memory (`crate::remap::retire`: held until
//! the graphics queue is [`crate::remap::MARGIN`] submissions past the issue point and async
//! compute has drained) and a bind of the old handle after that binds the relink
//! (`victory_vulkan::pipeline_live::redirect`, in `CommandBuffer::bind_pipeline`).
//!
//! `VICTORY_PIPELINE_RETIRE_FAST=1` turns it on (default off: CPU-proved only). It does nothing
//! without relinks (`VICTORY_GPL_RELINK=1`; the binary store runs off it by default).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_vulkan::pipeline::Pipeline;

/// Whether superseded fast links are destroyed (`VICTORY_PIPELINE_RETIRE_FAST=1`).
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PIPELINE_RETIRE_FAST").is_ok_and(|v| v.trim() == "1"))
}

static RETIRED: AtomicU64 = AtomicU64::new(0);
static DESTROYED: AtomicU64 = AtomicU64::new(0);

/// `pipelines.superseded.{retired_fast,destroyed_fast}` (the redirect counters are in
/// `victory_vulkan::pipeline_live::counts`).
pub(crate) fn counts() -> Vec<(String, u64)> {
    vec![
        ("pipelines.superseded.retired_fast".to_owned(), RETIRED.load(Relaxed)),
        ("pipelines.superseded.destroyed_fast".to_owned(), DESTROYED.load(Relaxed)),
    ]
}

/// What a replaced pipeline needs: a raw handle and a destroy. `Pipeline` is the real one.
pub(super) trait Doomed: Send + Sync + 'static {
    fn raw(&self) -> u64;
    fn destroy(&self);
}

impl Doomed for Pipeline {
    fn raw(&self) -> u64 {
        victory_vulkan::stream::handles::pipeline_raw(self.handle())
    }

    fn destroy(&self) {
        self.destroy_early();
    }
}

/// Destroys the pipeline when it is dropped, whoever else holds the `Arc`.
struct Doom<P: Doomed>(Arc<P>);

impl<P: Doomed> Drop for Doom<P> {
    fn drop(&mut self) {
        DESTROYED.fetch_add(1, Relaxed);
        self.0.destroy();
    }
}

/// `better` replaced `fast`. When on: binds of `fast`'s handle are redirected to `better` from
/// now on, and `retire` is given the guard that destroys `fast` (the caller's retire queue holds
/// it until no submission can name the handle). `on` is [`enabled`], passed for the tests.
pub(super) fn replaced<P: Doomed>(on: bool, fast: &Arc<P>, better: &Arc<P>, retire: impl FnOnce(Box<dyn Send>)) -> bool {
    if !on || Arc::ptr_eq(fast, better) || fast.raw() == better.raw() {
        return false;
    }
    // The redirect first: from here a bind of the old handle never reaches the driver.
    victory_vulkan::pipeline_live::supersede(fast.raw(), better.raw());
    RETIRED.fetch_add(1, Relaxed);
    retire(Box::new(Doom(Arc::clone(fast))));
    true
}

/// [`replaced`] for the run: the retire queue of title memory.
pub(super) fn fast_link_replaced(fast: &Arc<Pipeline>, better: &Arc<Pipeline>) {
    replaced(enabled(), fast, better, crate::remap::retire);
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU64};

    struct Fake {
        raw: u64,
        destroyed: AtomicBool,
    }

    impl Fake {
        fn new(raw: u64) -> Arc<Fake> {
            Arc::new(Fake { raw, destroyed: AtomicBool::new(false) })
        }
    }

    impl Doomed for Fake {
        fn raw(&self) -> u64 {
            self.raw
        }

        fn destroy(&self) {
            assert!(!self.destroyed.swap(true, Relaxed), "destroyed twice");
        }
    }

    static SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn off_changes_nothing() {
        let _s = SERIAL.lock();
        let (fast, better) = (Fake::new(0x500), Fake::new(0x501));
        let queued = AtomicU64::new(0);
        assert!(!replaced(false, &fast, &better, |_| _ = queued.fetch_add(1, Relaxed)));
        assert_eq!(queued.load(Relaxed), 0);
        assert_eq!(victory_vulkan::pipeline_live::redirect(ash::vk::Handle::from_raw(0x500)), ash::vk::Handle::from_raw(0x500));
    }

    #[test]
    fn the_destroy_waits_in_the_queue_and_the_redirect_is_there_before_it() {
        let _s = SERIAL.lock();
        let (fast, better) = (Fake::new(0x600), Fake::new(0x601));
        let held: Mutex<Vec<Box<dyn Send>>> = Mutex::new(Vec::new());
        assert!(replaced(true, &fast, &better, |g| held.lock().push(g)));
        assert!(!fast.destroyed.load(Relaxed), "queued, not destroyed: a list may still name it");
        assert_eq!(
            victory_vulkan::pipeline_live::redirect(ash::vk::Handle::from_raw(0x600)),
            ash::vk::Handle::from_raw(0x601),
            "a bind of the old handle gets the relink"
        );
        // The slot still holds its Arc: the queue's guard, not the last owner, destroys.
        held.lock().clear();
        assert!(fast.destroyed.load(Relaxed), "released by the queue: destroyed");
        assert!(!better.destroyed.load(Relaxed));
    }

    #[test]
    fn the_same_pipeline_or_the_same_handle_is_not_a_replacement() {
        let _s = SERIAL.lock();
        let a = Fake::new(0x700);
        let same_handle = Fake::new(0x700);
        assert!(!replaced(true, &a, &a, |_| panic!("not queued")));
        assert!(!replaced(true, &a, &same_handle, |_| panic!("not queued")));
    }
}
