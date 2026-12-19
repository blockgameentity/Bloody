//! A second queue of the dedicated transfer family for VRAM-tile copies (`vram-promote`).
//!
//! The tile copies (64 KiB tiles, ~8 per batch) used to share [`super::Device::transfer_queue`] with the
//! texture staging ring and the device-heap copies. A queue is FIFO, so a 512 KB tile batch waited behind
//! every texture upload already submitted: w107 measured ~25 ms of fence wait per batch (24,029 tiles in
//! 3,050 batches = 76.7 s of `phase.upload_wall_us`) for a copy that takes microseconds. A second queue of
//! the same family is its own hardware channel, so its copies do not wait behind that backlog.
//!
//! `VICTORY_TILE_COPY_QUEUE=0` = the old shared queue. Needs a dedicated transfer family with two queues
//! (RTX 4090: family 1, 2 queues); anything else keeps the shared queue.

use ash::vk;
use parking_lot::Mutex;

/// The tile-copy queue and the lock that externally synchronises it.
pub(super) struct TileLane {
    pub(super) queue: vk::Queue,
    pub(super) access: Mutex<()>,
}

/// Whether `VICTORY_TILE_COPY_QUEUE` allows the lane (default on).
pub(super) fn enabled() -> bool {
    std::env::var("VICTORY_TILE_COPY_QUEUE").map_or(true, |v| v.trim() != "0")
}

/// Whether the transfer plan's family can give a second queue (index 1) to the tile copies.
pub(super) fn wanted(
    families: &[vk::QueueFamilyProperties],
    transfer: Option<super::queue::TransferPlan>,
) -> bool {
    transfer.is_some_and(|t| {
        t.dedicated_family && families.get(t.family as usize).is_some_and(|f| f.queue_count >= 2)
    })
}

impl super::Device {
    /// `(family, queue, lock)` of the tile-copy queue, when the device made one.
    pub fn tile_copy_lane(&self) -> Option<(u32, vk::Queue, &Mutex<()>)> {
        let t = self.transfer.as_ref()?;
        let lane = t.tile.as_ref()?;
        Some((t.family, lane.queue, &lane.access))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::queue::TransferPlan;

    fn qf(flags: vk::QueueFlags, count: u32) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties::default().queue_flags(flags).queue_count(count)
    }

    #[test]
    fn a_second_queue_needs_a_dedicated_transfer_family_with_two_queues() {
        let all = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
        let xfer = vk::QueueFlags::TRANSFER;
        let ded = Some(TransferPlan { family: 1, queue_index: 0, dedicated_family: true });
        assert!(wanted(&[qf(all, 16), qf(xfer, 2)], ded));
        assert!(!wanted(&[qf(all, 16), qf(xfer, 1)], ded), "one queue: the lane would share it");
        let shared = Some(TransferPlan { family: 0, queue_index: 1, dedicated_family: false });
        assert!(!wanted(&[qf(all, 4)], shared), "a graphics-family queue is not the copy engine");
        assert!(!wanted(&[qf(all, 16)], None));
        assert!(!wanted(&[qf(all, 16)], ded), "plan names a family the adapter does not have");
    }
}
