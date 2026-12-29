//! Redundant vertex and index buffer binds in one command buffer
//! (`VICTORY_STREAM_BIND_DEDUP`, default on; `=0` records every bind).
//!
//! `command::state_cache` covers pipelines, dynamic state, push constants and
//! descriptor sets; buffer bindings are command buffer state too, and outlive
//! pass boundaries and pipeline binds. Only `Stream::record_with` binds them on
//! the buffers it records (no `raw()` helper does), so what a stream bound last
//! is what is bound.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use ash::vk;

use crate::dynamic::{DynamicState, VertexBuffer};
use crate::stream::Command;

/// Vertex bindings tracked; a bind past them is always recorded.
const SLOTS: usize = 32;

/// `VICTORY_STREAM_BIND_DEDUP=0` turns the elision off.
pub(crate) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let on = !std::env::var_os("VICTORY_STREAM_BIND_DEDUP").is_some_and(|v| v == "0");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

/// The buffers bound so far on one command buffer.
pub(crate) struct BoundBuffers {
    on: bool,
    vertex: [Option<(vk::Buffer, vk::DeviceSize)>; SLOTS],
    vertex2: [Option<VertexBuffer>; SLOTS],
    index: Option<(vk::Buffer, vk::DeviceSize, vk::IndexType, vk::DeviceSize)>,
    skipped: u64,
}

impl BoundBuffers {
    pub(crate) fn new(on: bool) -> Self {
        BoundBuffers {
            on,
            vertex: [None; SLOTS],
            vertex2: [None; SLOTS],
            index: None,
            skipped: 0,
        }
    }

    /// Whether `command` would bind what is bound already. Otherwise notes what
    /// it binds; the caller then records it.
    pub(crate) fn redundant(&mut self, command: &Command) -> bool {
        if !self.on {
            return false;
        }
        let same = match command {
            Command::BindVertexBuffers { first, buffers } => {
                self.vertex_same(*first as usize, buffers)
            }
            Command::BindIndexBuffer { buffer, offset, index_type, size } => {
                let next = Some((*buffer, *offset, *index_type, *size));
                std::mem::replace(&mut self.index, next) == next
            }
            Command::Dynamic(DynamicState::BindVertexBuffers2 { first, buffers }) => {
                if crate::command::barrier_narrow_v3::enabled()
                    && crate::command::barrier_narrow_v3::vb2_dedup_enabled()
                {
                    let dup = self.vertex2_same(*first as usize, buffers);
                    if dup {
                        crate::command::barrier_narrow_v3::note_vb2_deduped();
                    }
                    dup
                } else {
                    self.vertex = [None; SLOTS];
                    self.vertex2 = [None; SLOTS];
                    false
                }
            }
            Command::BindPipeline { point: vk::PipelineBindPoint::GRAPHICS, .. }
            | Command::Dynamic(DynamicState::VertexInput { .. }) => {
                // Static-stride pipelines and `vkCmdSetVertexInputEXT` can disturb
                // dynamic strides bound via `vkCmdBindVertexBuffers2`.
                self.vertex2 = [None; SLOTS];
                false
            }
            Command::CopyDepthFromImage(_) => {
                // Out-of-band fullscreen pipeline bind disturbs vertex bindings/strides.
                self.vertex = [None; SLOTS];
                self.vertex2 = [None; SLOTS];
                false
            }
            _ => false,
        };
        self.skipped += u64::from(same);
        same
    }

    fn vertex_same(&mut self, first: usize, buffers: &[(vk::Buffer, vk::DeviceSize)]) -> bool {
        let Some(end) = first.checked_add(buffers.len()) else {
            self.vertex = [None; SLOTS];
            self.vertex2 = [None; SLOTS];
            return false;
        };
        let Some(slots) = self.vertex.get_mut(first..end) else {
            self.vertex = [None; SLOTS];
            self.vertex2 = [None; SLOTS];
            return false;
        };
        if let Some(slots2) = self.vertex2.get_mut(first..end) {
            slots2.fill(None);
        }
        let mut same = !buffers.is_empty();
        for (slot, &bound) in slots.iter_mut().zip(buffers) {
            same &= slot.replace(bound) == Some(bound);
        }
        same
    }

    fn vertex2_same(&mut self, first: usize, buffers: &[VertexBuffer]) -> bool {
        let Some(end) = first.checked_add(buffers.len()) else {
            self.vertex = [None; SLOTS];
            self.vertex2 = [None; SLOTS];
            return false;
        };
        let Some(slots2) = self.vertex2.get_mut(first..end) else {
            self.vertex = [None; SLOTS];
            self.vertex2 = [None; SLOTS];
            return false;
        };
        if let Some(slots1) = self.vertex.get_mut(first..end) {
            slots1.fill(None);
        }
        let mut same = !buffers.is_empty();
        for (slot, &bound) in slots2.iter_mut().zip(buffers) {
            same &= slot.replace(bound) == Some(bound);
        }
        same
    }

    #[cfg(test)]
    pub(crate) fn skipped(&self) -> u64 {
        self.skipped
    }
}

impl Drop for BoundBuffers {
    /// Adds this command buffer's skips to the run's total, logged each time it
    /// passes a power of two: how often the title rebinds is a live number.
    fn drop(&mut self) {
        static TOTAL: AtomicU64 = AtomicU64::new(0);
        if self.skipped == 0 {
            return;
        }
        let before = TOTAL.fetch_add(self.skipped, Relaxed);
        let after = before + self.skipped;
        if before == 0 || after.ilog2() != before.ilog2() {
            tracing::info!(total = after, "redundant vertex/index buffer binds skipped");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle as _;

    fn vertex(first: u32, buffers: &[(u64, u64)]) -> Command {
        Command::BindVertexBuffers {
            first,
            buffers: buffers.iter().map(|&(b, o)| (vk::Buffer::from_raw(b), o)).collect(),
        }
    }

    fn index(buffer: u64, offset: u64, index_type: vk::IndexType, size: u64) -> Command {
        Command::BindIndexBuffer { buffer: vk::Buffer::from_raw(buffer), offset, index_type, size }
    }

    #[test]
    fn a_repeated_vertex_bind_is_redundant_slot_by_slot() {
        let mut bound = BoundBuffers::new(true);
        assert!(!bound.redundant(&vertex(0, &[(1, 0), (2, 16)])));
        assert!(bound.redundant(&vertex(0, &[(1, 0), (2, 16)])));
        assert!(bound.redundant(&vertex(1, &[(2, 16)])), "a sub-range of what is bound");
        assert!(!bound.redundant(&vertex(1, &[(2, 32)])), "another offset");
        assert!(!bound.redundant(&vertex(0, &[(1, 0), (2, 16)])), "slot 1 moved since");
        assert!(!bound.redundant(&vertex(2, &[(1, 0)])), "same buffer, a slot never bound");
        assert!(!bound.redundant(&vertex(1, &[(2, 16), (1, 0), (3, 0)])), "partly new");
        assert!(bound.redundant(&vertex(0, &[(1, 0), (2, 16), (1, 0), (3, 0)])));
        assert_eq!(bound.skipped(), 3);
    }

    #[test]
    fn empty_and_out_of_range_vertex_binds_are_never_skipped() {
        let mut bound = BoundBuffers::new(true);
        assert!(!bound.redundant(&vertex(0, &[])));
        assert!(!bound.redundant(&vertex(0, &[(1, 0)])));
        let far = vertex(SLOTS as u32, &[(1, 0)]);
        assert!(!bound.redundant(&far));
        assert!(!bound.redundant(&far));
        assert!(!bound.redundant(&vertex(0, &[(1, 0)])), "what an untracked bind overlaps is unknown");
        assert!(!bound.redundant(&vertex(u32::MAX, &[(1, 0)])));
    }

    #[test]
    fn an_index_bind_is_redundant_only_when_all_four_fields_match() {
        let mut bound = BoundBuffers::new(true);
        let base = index(1, 0, vk::IndexType::UINT16, 64);
        assert!(!bound.redundant(&base));
        assert!(bound.redundant(&base));
        for other in [
            index(2, 0, vk::IndexType::UINT16, 64),
            index(1, 4, vk::IndexType::UINT16, 64),
            index(1, 0, vk::IndexType::UINT32, 64),
            index(1, 0, vk::IndexType::UINT16, 128),
        ] {
            assert!(!bound.redundant(&other));
            assert!(!bound.redundant(&base));
        }
    }

    #[test]
    fn a_dynamic_vertex_bind_forgets_the_vertex_slots_and_not_the_index() {
        let mut bound = BoundBuffers::new(true);
        let ib = index(1, 0, vk::IndexType::UINT32, 0);
        assert!(!bound.redundant(&vertex(0, &[(1, 0)])));
        assert!(!bound.redundant(&ib));
        let dynamic = Command::Dynamic(DynamicState::BindVertexBuffers2 { first: 0, buffers: Vec::new() });
        assert!(!bound.redundant(&dynamic));
        assert!(!bound.redundant(&vertex(0, &[(1, 0)])));
        assert!(bound.redundant(&ib));
    }

    #[test]
    fn switched_off_nothing_is_redundant() {
        let mut bound = BoundBuffers::new(false);
        for _ in 0..2 {
            assert!(!bound.redundant(&vertex(0, &[(1, 0)])));
            assert!(!bound.redundant(&index(1, 0, vk::IndexType::UINT16, 0)));
        }
        assert_eq!(bound.skipped(), 0);
    }
}
