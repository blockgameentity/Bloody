//! A pipeline bind names the parameter slice in force instead of writing a new one.
//!
//! `SetPipelineState` pushes `BindDescriptorSets` beside its `BindPipeline` and used to publish the list's root arguments for
//! it whenever they were dirty: the resolved words, a 1 KiB ring slice and the list's slice history. Nothing reads that slice.
//! Every draw, dispatch and pass opening flushes the dirty roots itself (`state::flush_roots_cmd`) and pushes the sets of the
//! slice it wrote after this bind's, so the bind's slice is only one more lap of the ring for the next writers to wait on.
//!
//! `VICTORY_BIND_PUBLISH_LAZY` (default on, `=0` = publish at the bind): the roots stay dirty for that flush. The sets the
//! bind pushes name the list's last slice, or before its first one the last slice of any list: a valid offset, and one no
//! draw reads, since a list without a slice of its own always publishes at its flush.

use std::sync::LazyLock;

use super::store::ListMeta;
use crate::sharded::Sharded;

static KEPT: Sharded = Sharded::new();

#[cfg(test)]
thread_local! {
    pub(in crate::list) static TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: LazyLock<bool> = LazyLock::new(|| {
        crate::counters::register_provider(fields);
        std::env::var_os("VICTORY_BIND_PUBLISH_LAZY").is_none_or(|v| v != "0")
    });
    *ON
}

/// The offset a bind of `list` names at bind point `w`, nothing written.
pub(super) fn offset(list: crate::list::This, compute: bool, w: usize) -> u32 {
    let id = list as usize;
    let mine = super::LAST_LIST.with(|last| {
        let last = last.borrow();
        let (key, meta) = last.as_ref()?;
        if *key != id {
            return None;
        }
        settled(meta, w)
    });
    mine.unwrap_or_else(|| {
        KEPT.add(1);
        super::offset_for(list, compute)
    })
}

/// The slice of a list whose roots have not changed since it was written (a dropped list's metadata is never clean).
#[inline]
fn settled(meta: &ListMeta, w: usize) -> Option<u32> {
    if !meta.clean[w].load(std::sync::atomic::Ordering::Acquire) {
        return None;
    }
    meta.offset(w)
}

/// `roots.bind_kept`: pipeline binds that would have written a slice, or looked their list up to find they need not.
fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("roots.bind_kept".into(), KEPT.get()));
}

#[cfg(test)]
#[path = "bind_lazy_tests.rs"]
mod tests;
