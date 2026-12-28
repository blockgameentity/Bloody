//! `VICTORY_CLAMP_LAZY_POST=1` (default off, runtime, no warm): defers the clamp's
//! `POST` barrier (`COMPUTE_SHADER(SHADER_STORAGE_WRITE) -> DRAW_INDIRECT(INDIRECT_COMMAND_READ)`)
//! until a redirected indirect consumer or a render-pass open actually needs it.
//!
//! Why this is sound:
//! * The clamp pass writes only to the private scratch ring (`res.ring`), never to title memory.
//! * The only GPU reader of that ring is a redirected indirect draw/dispatch inside the same stream.
//! * Therefore:
//!   - Consecutive clamp passes before the next redirected consumer share **one** `POST` barrier
//!     ([`super::log::POST_COALESCED`]).
//!   - A title barrier emitted after the clamp pass whose scope already subsumes `POST` satisfies
//!     it directly ([`super::log::POST_ELIDED`]).
//!   - At a render-pass open (`BeginTarget`, `BeginRendering`, reopen), a pending `POST` is merged
//!     into the pass-opening barrier batch (`front` / `pending`), avoiding both pass splits and
//!     separate `vkCmdPipelineBarrier2` calls ([`super::log::POST_MERGED`]).
//!   - A pending `POST` remaining at stream end (e.g. a batch with no redirected consumer) is
//!     dropped ([`super::log::POST_ELIDED`]).

use std::sync::atomic::Ordering::Relaxed;

use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

use super::log::{POST_COALESCED, POST_DEFERRED, POST_ELIDED, POST_MERGED};
use crate::command::Barrier;

/// Whether `barrier` orders everything `POST` (`COMPUTE_SHADER(SHADER_STORAGE_WRITE) ->
/// DRAW_INDIRECT(INDIRECT_COMMAND_READ)`) orders.
#[inline]
pub(crate) fn subsumes_post(barrier: &Barrier) -> bool {
    let (src_stage, dst_stage, src_access, dst_access) = match *barrier {
        Barrier::Memory { src_access, dst_access } => {
            (S::ALL_COMMANDS, S::ALL_COMMANDS, src_access, dst_access)
        }
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
            (src_stage, dst_stage, src_access, dst_access)
        }
        Barrier::Image { .. } => return false,
    };
    let src_s_ok = src_stage.intersects(S::COMPUTE_SHADER | S::ALL_COMMANDS);
    let dst_s_ok = dst_stage.intersects(S::DRAW_INDIRECT | S::ALL_GRAPHICS | S::ALL_COMMANDS);
    let src_a_ok = src_access.intersects(A::SHADER_STORAGE_WRITE | A::SHADER_WRITE | A::MEMORY_WRITE);
    let dst_a_ok = dst_access.intersects(A::INDIRECT_COMMAND_READ | A::MEMORY_READ);
    src_s_ok && dst_s_ok && src_a_ok && dst_a_ok
}

/// Tracks a deferred `POST` barrier across a single stream's replay.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LazyPost {
    enabled: bool,
    pending: bool,
}

impl LazyPost {
    pub(crate) fn new(enabled: bool) -> Self {
        Self { enabled, pending: false }
    }

    #[inline]
    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn is_pending(&self) -> bool {
        self.pending
    }

    /// Called when a clamp pass finishes recording.
    /// Returns `true` when the caller must emit `POST` immediately (switch off).
    #[inline]
    pub(crate) fn on_clamp_pass(&mut self) -> bool {
        if !self.enabled {
            return true;
        }
        if self.pending {
            POST_COALESCED.fetch_add(1, Relaxed);
        } else {
            self.pending = true;
            POST_DEFERRED.fetch_add(1, Relaxed);
        }
        false
    }

    /// Called when a barrier that will execute after the clamp pass is queued.
    /// If any barrier in `barriers` already subsumes `POST`, the deferred `POST` is elided.
    #[inline]
    pub(crate) fn on_barriers(&mut self, barriers: &[Barrier]) {
        if !self.pending {
            return;
        }
        if barriers.iter().any(subsumes_post) {
            self.pending = false;
            POST_ELIDED.fetch_add(1, Relaxed);
        }
    }

    /// Takes a pending `POST` so the caller emits it into `batch` (`merged` = whether `batch`
    /// already held at least one barrier, meaning zero extra `vkCmdPipelineBarrier2` calls).
    #[inline]
    pub(crate) fn take_for(&mut self, merged: bool) -> bool {
        if !self.pending {
            return false;
        }
        self.pending = false;
        if merged {
            POST_MERGED.fetch_add(1, Relaxed);
        }
        true
    }

    /// Records that a previously taken `POST` was in fact merged into a
    /// pass-opening attachment barrier (`BeginTarget` `merge_front`).
    #[inline]
    pub(crate) fn record_merged(&self) {
        POST_MERGED.fetch_add(1, Relaxed);
    }

    /// Called at stream end: any unconsumed `POST` has no redirected reader in this stream.
    #[inline]
    pub(crate) fn finish(&mut self) {
        if self.pending {
            self.pending = false;
            POST_ELIDED.fetch_add(1, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cs_to_cs() -> Barrier {
        Barrier::MemoryScoped {
            src_stage: S::COMPUTE_SHADER,
            dst_stage: S::COMPUTE_SHADER,
            src_access: A::SHADER_STORAGE_WRITE,
            dst_access: A::SHADER_STORAGE_READ,
        }
    }

    fn cs_to_all() -> Barrier {
        Barrier::MemoryScoped {
            src_stage: S::COMPUTE_SHADER,
            dst_stage: S::ALL_COMMANDS,
            src_access: A::SHADER_STORAGE_WRITE,
            dst_access: A::MEMORY_READ,
        }
    }

    fn full_mem() -> Barrier {
        Barrier::Memory {
            src_access: A::MEMORY_WRITE,
            dst_access: A::MEMORY_READ,
        }
    }

    #[test]
    fn disabled_mode_always_emits_immediately() {
        let mut lp = LazyPost::new(false);
        assert!(lp.on_clamp_pass());
        assert!(!lp.is_pending());
        assert!(!lp.take_for(false));
    }

    #[test]
    fn consecutive_clamp_passes_coalesce_to_one_post() {
        let mut lp = LazyPost::new(true);
        let d0 = POST_DEFERRED.load(Relaxed);
        let c0 = POST_COALESCED.load(Relaxed);
        assert!(!lp.on_clamp_pass());
        assert!(lp.is_pending());
        assert!(!lp.on_clamp_pass());
        assert!(!lp.on_clamp_pass());
        assert!(lp.take_for(true));
        assert!(!lp.is_pending());
        assert!(!lp.take_for(false));
        assert_eq!(POST_DEFERRED.load(Relaxed) - d0, 1);
        assert_eq!(POST_COALESCED.load(Relaxed) - c0, 2);
    }

    #[test]
    fn only_subsuming_barriers_elide_pending_post() {
        let mut lp = LazyPost::new(true);
        assert!(!lp.on_clamp_pass());
        // Weaker COMPUTE -> COMPUTE does NOT order DRAW_INDIRECT.
        lp.on_barriers(&[cs_to_cs()]);
        assert!(lp.is_pending());
        // COMPUTE -> ALL_COMMANDS / MEMORY_READ DOES subsume POST.
        let e0 = POST_ELIDED.load(Relaxed);
        lp.on_barriers(&[cs_to_all()]);
        assert!(!lp.is_pending());
        assert_eq!(POST_ELIDED.load(Relaxed) - e0, 1);

        // Full memory barrier also subsumes POST.
        assert!(!lp.on_clamp_pass());
        lp.on_barriers(&[full_mem()]);
        assert!(!lp.is_pending());
    }

    #[test]
    fn unused_post_at_stream_end_is_elided() {
        let mut lp = LazyPost::new(true);
        let e0 = POST_ELIDED.load(Relaxed);
        assert!(!lp.on_clamp_pass());
        lp.finish();
        assert!(!lp.is_pending());
        assert_eq!(POST_ELIDED.load(Relaxed) - e0, 1);
    }

    /// Simulates a 35-clamp-pass frame (matching `blood-v4-main`'s 34.7 clamp dispatches/f):
    /// - 12 passes followed by another clamp pass before first redirected consumer
    /// - 10 passes followed by a subsuming title barrier before consumer
    /// - 8 passes consumed at a `BeginTarget` pass open (merged into pass-open barrier)
    /// - 5 standalone passes with their own `POST`
    #[test]
    fn simulated_frame_counts_exact_post_barrier_reduction() {
        enum Ev {
            Clamp,
            SubsumingBarrier,
            PassOpenWithBarriers,
            RedirectedDispatch,
        }
        let mut frame = Vec::new();
        // 12 pairs of consecutive clamps before consumer
        for _ in 0..6 {
            frame.extend([Ev::Clamp, Ev::Clamp, Ev::RedirectedDispatch]);
        }
        // 10 clamps before subsuming title barriers
        for _ in 0..10 {
            frame.extend([Ev::Clamp, Ev::SubsumingBarrier, Ev::RedirectedDispatch]);
        }
        // 8 clamps merged into pass-open barriers
        for _ in 0..8 {
            frame.extend([Ev::Clamp, Ev::PassOpenWithBarriers]);
        }
        // 5 standalone clamps
        for _ in 0..5 {
            frame.extend([Ev::Clamp, Ev::RedirectedDispatch]);
        }

        let simulate = |lazy: bool| -> (u32, u32) {
            let mut lp = LazyPost::new(lazy);
            let mut post_emitted = 0u32;
            let mut extra_barrier_calls = 0u32;
            for ev in &frame {
                match ev {
                    Ev::Clamp => {
                        if lp.on_clamp_pass() {
                            post_emitted += 1;
                            extra_barrier_calls += 1;
                        }
                    }
                    Ev::SubsumingBarrier => lp.on_barriers(&[cs_to_all()]),
                    Ev::PassOpenWithBarriers => {
                        if lp.take_for(true) {
                            post_emitted += 1;
                            // Merged into existing pass-open barrier: 0 extra calls!
                        }
                    }
                    Ev::RedirectedDispatch => {
                        if lp.take_for(false) {
                            post_emitted += 1;
                            extra_barrier_calls += 1;
                        }
                    }
                }
            }
            lp.finish();
            (post_emitted, extra_barrier_calls)
        };

        let (before_posts, before_calls) = simulate(false);
        let (after_posts, after_calls) = simulate(true);
        assert_eq!((before_posts, before_calls), (35, 35));
        assert_eq!((after_posts, after_calls), (19, 11));
    }
}
