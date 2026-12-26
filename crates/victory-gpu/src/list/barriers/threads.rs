//! `DispatchX` with its thread-dimensions flag: the counts are threads, not groups (the console's dispatch initiator bit "use thread dimensions").
//!
//! The title's only such calls in the runs read so far (w300..w383) are four kernels of the ray-tracing structure builder (`2f759c98 f8096ded abd8d8d7
//! 9ff3f2c3`), which a switch leaves out. A program that runs gets the same work in groups where the counts are whole groups. A last
//! group in part cannot be asked for in Vulkan, and run whole it writes past its threads (the builder's kernels stored over the structures
//! after their own), so such a call is not recorded: it is counted as lost and named in the log.
//! `VICTORY_THREAD_DIMENSIONS=0` (runtime, no warm): none is recorded, as before.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::super::record_call;
use crate::compute_hooks::Switch;
use crate::object::This;
use crate::work_books::{ThreadDims, thread_dimensions};

/// The flag.
pub(super) const THREAD_DIMENSIONS: u32 = 0x20;

pub(in crate::list) static ON: Switch = Switch::new("VICTORY_THREAD_DIMENSIONS", None);

/// The groups of `size` threads that are exactly `threads`.
fn groups(threads: [u32; 3], size: [u32; 3]) -> Option<[u32; 3]> {
    (0..3).all(|i| size[i] != 0 && threads[i].is_multiple_of(size[i])).then(|| std::array::from_fn(|i| threads[i] / size[i]))
}

/// The call on `this`, counted in threads.
pub(super) fn dispatch(this: This, threads: [u32; 3], flags: u32) {
    let list = this as usize;
    if crate::taint::dead::policy_bound(list) {
        thread_dimensions(ThreadDims::Policy);
        return;
    }
    let hash = crate::taint::dead::bound_hash(list);
    let size = hash.as_deref().and_then(crate::pipeline::compute::threads);
    if ON.on()
        && let Some([x, y, z]) = size.and_then(|size| groups(threads, size))
    {
        thread_dimensions(ThreadDims::Run);
        record_call::dispatch(this, x, y, z);
        return;
    }
    thread_dimensions(ThreadDims::Lost);
    static LOST: AtomicU64 = AtomicU64::new(0);
    let n = LOST.fetch_add(1, Relaxed) + 1;
    if n <= 32 || n.is_power_of_two() {
        let shader = hash.as_deref().map_or_else(|| "none".to_owned(), victory_shaders::names::label);
        tracing::warn!(n, ?threads, group = ?size, flags = format_args!("{flags:#x}"), shader, "a DispatchX in thread dimensions is lost");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_whole_groups_are_the_same_work() {
        assert_eq!(groups([128, 8, 1], [64, 8, 1]), Some([2, 1, 1]));
        assert_eq!(groups([0, 1, 1], [64, 1, 1]), Some([0, 1, 1]));
        assert_eq!(groups([74, 1, 1], [64, 1, 1]), None, "a last group in part");
        assert_eq!(groups([64, 1, 1], [0, 1, 1]), None);
    }
}
