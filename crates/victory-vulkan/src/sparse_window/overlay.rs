//! A promoted tile temporarily replaces a live host import at the same sparse
//! address. The import is still cached by the GPU resource table. Restore its
//! exact offset on demotion, including when promotion has yet to flush.
//! Only aligned host cores are reusable. Edge slots hold one-time copies.

use std::sync::atomic::Ordering::{Relaxed, Release};
use ash::vk::{self, Handle};
use super::{COUNT, DEFERRED};
use super::books::Books;
use super::order::Mark;
use super::pending::{PendingBind, PendingQueue};

/// Queues an unbind of `va..va+len` owned by `memory` once the title GPU lanes pass `mark`.
pub fn enqueue_unbind_after(va: u64, len: u64, memory: vk::DeviceMemory, mark: Mark) {
    end_tile(va, len, memory, mark, false);
}

/// A host import covered by a tile remains valid until remap or release.
pub fn demote_tile(va: u64, len: u64, memory: vk::DeviceMemory, mark: Mark) {
    end_tile(va, len, memory, mark, true);
}

fn end_tile(va: u64, len: u64, memory: vk::DeviceMemory, mark: Mark, restore: bool) {
    let Some(Some(w)) = super::WINDOW.get() else { return };
    let Some(off) = w.geometry.offset(va, len) else { return };
    {
        let mut st = w.inner.lock();
        if super::tiles_requested() {
            st.end_tile(off, len, memory.as_raw(), mark, restore);
        } else {
            st.push_unbind_after(off, len, memory.as_raw(), mark);
        }
        w.pending_hint.store(true, Release);
    }
    // A demotion may have queued the import below it.
    super::ahead::queued(restore);
    COUNT[DEFERRED].fetch_add(1, Relaxed);
}

/// A remap invalidates an old host binding even if its physical chunk stays alive.
pub fn forget_host(va: u64, len: u64) {
    let Some(Some(w)) = super::WINDOW.get() else { return };
    let Some((off, bytes)) = w.geometry.page_covering(va, len) else { return };
    w.inner.lock().overlay.hosts.remove_range(off..off + bytes);
}

#[derive(Default)]
pub(super) struct Overlay {
    pub(super) hosts: Books,
    tiles: Books,
}

impl PendingQueue {
    pub(super) fn push_import(&mut self, req: PendingBind, core: bool) {
        let span = req.off..req.off + req.len;
        if core {
            self.overlay.hosts.bind(req.off, req.len, req.owner, req.memory_offset);
        } else {
            self.overlay.hosts.remove_range(span.clone());
        }
        // A stamp can finish importing after the worker has promoted its page.
        // Keep the new backing for later without overwriting the resident tile.
        let gaps = self.overlay.tiles.gaps(span);
        for gap in gaps {
            self.push_bind(PendingBind {
                off: gap.start,
                len: gap.end - gap.start,
                memory_offset: req.memory_offset + (gap.start - req.off),
                ..req
            });
        }
    }

    pub(super) fn push_tile(&mut self, req: PendingBind) {
        self.overlay.tiles.bind(req.off, req.len, req.owner, req.memory_offset);
        self.push_bind(req);
    }

    pub(super) fn end_tile(&mut self, off: u64, len: u64, owner: u64, mark: Mark, restore: bool) {
        for range in self.overlay.tiles.release(off, len, owner) {
            self.push_unbind_after(range.start, range.end - range.start, owner, mark);
            if restore {
                // push_bind cancels the deferred unbind for the covered part.
                // prepare_flush orders the replacement after in-flight users.
                for (span, host, offset) in self.overlay.hosts.bindings(range) {
                    self.push_bind(PendingBind {
                        off: span.start,
                        len: span.end - span.start,
                        owner: host,
                        memory_offset: offset,
                        typed: true,
                    });
                }
            } else {
                self.overlay.hosts.remove_range(range);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: u64 = 65536;
    fn bind(page: u64, count: u64, owner: u64, offset: u64) -> PendingBind {
        PendingBind { off: page * P, len: count * P, owner, memory_offset: offset * P, typed: true }
    }
    fn flush(q: &mut PendingQueue) {
        let plan = q.prepare_flush(Some([10, 0]), Some([11, 0]));
        q.commit_flush(&plan);
    }

    #[test]
    fn demotion_restores_middle_of_import_before_and_after_promotion_flush() {
        for submitted in [false, true] {
            let mut q = PendingQueue::default();
            q.push_import(bind(1, 4, 7, 10), true);
            flush(&mut q);
            q.push_tile(bind(3, 1, 8, 0));
            if submitted {
                flush(&mut q);
            }
            q.end_tile(3 * P, P, 8, [9, 0], true);
            let plan = q.prepare_flush(Some([8, 0]), Some([11, 0]));
            assert_eq!(plan.hazard, submitted);
            if submitted {
                assert_eq!(plan.mark, Some([11, 0]));
            }
            q.commit_flush(&plan);
            flush(&mut q);
            assert!(q.books.is_bound(P, 4 * P, 7, 10 * P));
        }
    }

    #[test]
    fn racing_host_import_binds_only_gaps_and_becomes_the_new_fallback() {
        let mut q = PendingQueue::default();
        q.push_tile(bind(2, 1, 8, 5));
        q.push_import(bind(1, 3, 9, 12), true);
        flush(&mut q);
        assert!(q.books.is_bound(P, P, 9, 12 * P));
        assert!(q.books.is_bound(2 * P, P, 8, 5 * P));
        assert!(q.books.is_bound(3 * P, P, 9, 14 * P));
        q.end_tile(2 * P, P, 8, [9, 0], true);
        flush(&mut q);
        assert!(q.books.is_bound(P, 3 * P, 9, 12 * P));
    }

    #[test]
    fn remapped_released_and_edge_pages_are_never_resurrected() {
        for reason in 0..3 {
            let mut q = PendingQueue::default();
            q.push_import(bind(0, 1, 7, 2), reason != 2);
            flush(&mut q);
            q.push_tile(bind(0, 1, 8, 3));
            flush(&mut q);
            if reason == 1 {
                q.overlay.hosts.release_all(7);
            }
            q.end_tile(0, P, 8, [9, 0], reason != 0);
            flush(&mut q);
            assert_eq!(q.books.bound_bytes(), 0);
        }
    }
}
