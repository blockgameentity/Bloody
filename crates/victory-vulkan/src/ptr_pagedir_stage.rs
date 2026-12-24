//! `VICTORY_PTR_PAGEDIR` on a discrete GPU: the directory the shaders read lives in plain
//! device-local memory, and the host's changes reach it as copies recorded at the head of each
//! title submission.
//!
//! The host keeps the authoritative words in a mapped *mirror* (system RAM, `Class::Readback`:
//! coherent and cached, never the BAR type) and writes a changed word there in place
//! ([`super::PageDir::update`]). Every changed word range is queued for **each** title queue
//! ([`Pending`]); the first command buffer of that queue's next submission copies the queued
//! ranges, mirror -> device, between two barriers ([`record_copies`]):
//!
//! 1. `ALL_COMMANDS -> COPY` (`TRANSFER_WRITE` on both sides): the copy waits for the queue's
//!    earlier commands, which may still read the old words (write after read), and for the
//!    previous copy (write after write);
//! 2. the copy, one region per range (only the changed words);
//! 3. `COPY -> ALL_COMMANDS` (`TRANSFER_WRITE -> MEMORY_READ`): every later command of the
//!    queue, the submission's own streams first, reads the new words.
//!
//! That is the guard table's rule (`sanitize::flush_if_dirty`, before each submission): what
//! the host published before a submission is what that submission reads. A submission already
//! in flight is not promised the update either way (host writes after `vkQueueSubmit` are not
//! visible to it in the upload-memory form). The device buffer is never read before its queue
//! copied it: the full range is queued for both queues at open, and every submission that can
//! run a guarded shader goes through `victory-gpu`'s `Recorder::execute_streams_with_waits`,
//! which records the prologue into slot 0.
//!
//! Two queues (graphics, async compute) each get their own queue of ranges. Both copy from the
//! one mirror, which always holds the newest words, so a copy that runs late writes words at
//! least as new as the ones it was queued for; a word written by both queues at once is the
//! same value or the newer one (aligned 4-byte words, never torn).
//!
//! UMA (the Steam Deck: `DEVICE_LOCAL | HOST_VISIBLE` is the only memory) and any device where
//! the device-local buffer cannot be made keep the in-place form (`Placement::Host`): the
//! shaders read the mapped words directly, nothing is copied.

use std::ops::Range;

use ash::vk;

use crate::command::Barrier;

/// Title queues with their own range queue: 0 graphics, 1 async compute.
pub const QUEUES: usize = 2;

/// Past this many disjoint ranges a queue's list collapses to one covering range (a copy of a
/// few MiB at worst, instead of an unbounded list on a queue that never submits).
pub const MAX_RANGES: usize = 1024;

/// Where the shaders read the directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// The mapped upload buffer itself (UMA, or the fallback).
    Host,
    /// Device-local memory, updated by staged copies.
    Staged,
}

/// `VICTORY_PTR_PAGEDIR_PLACE=host|device` (runtime only, the shader is the same); unset =
/// device-local on a discrete GPU, in place on UMA.
pub fn placement(uma: bool) -> Placement {
    match std::env::var("VICTORY_PTR_PAGEDIR_PLACE").as_deref() {
        Ok("host") => Placement::Host,
        Ok("device") => Placement::Staged,
        _ if uma => Placement::Host,
        _ => Placement::Staged,
    }
}

/// Word ranges each queue still has to copy.
#[derive(Debug, Default)]
pub struct Pending {
    queues: [Vec<Range<usize>>; QUEUES],
}

impl Pending {
    /// Queues `range` (directory words) for every queue.
    pub fn add(&mut self, range: Range<usize>) {
        if range.is_empty() {
            return;
        }
        for list in &mut self.queues {
            insert(list, range.clone());
        }
    }

    /// Takes queue `queue`'s ranges (sorted, disjoint, not touching).
    pub fn take(&mut self, queue: usize) -> Vec<Range<usize>> {
        self.queues.get_mut(queue).map(std::mem::take).unwrap_or_default()
    }

    /// Whether queue `queue` has nothing to copy.
    pub fn is_empty(&self, queue: usize) -> bool {
        self.queues.get(queue).is_none_or(Vec::is_empty)
    }
}

/// Inserts `r` into the sorted, merged `list`, merging overlapping and touching ranges.
fn insert(list: &mut Vec<Range<usize>>, r: Range<usize>) {
    let first = list.partition_point(|x| x.end < r.start);
    let last = first + list[first..].partition_point(|x| x.start <= r.end);
    if first == last {
        list.insert(first, r);
    } else {
        let start = list[first].start.min(r.start);
        let end = list[last - 1].end.max(r.end);
        list[first] = start..end;
        if last - first > 1 {
            list.drain(first + 1..last);
        }
    }
    if list.len() > MAX_RANGES {
        let all = list[0].start..list[list.len() - 1].end;
        list.clear();
        list.push(all);
    }
}

/// The copy regions of `ranges` (words): the same byte offset in mirror and device buffer.
pub fn regions(ranges: &[Range<usize>]) -> Vec<vk::BufferCopy> {
    ranges
        .iter()
        .filter(|r| !r.is_empty())
        .map(|r| vk::BufferCopy { src_offset: 4 * r.start as u64, dst_offset: 4 * r.start as u64, size: 4 * r.len() as u64 })
        .collect()
}

/// The barrier before the copy: earlier commands' reads and the previous copy's writes.
pub const BEFORE: Barrier = Barrier::MemoryScoped {
    src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
    dst_stage: vk::PipelineStageFlags2::COPY,
    src_access: vk::AccessFlags2::TRANSFER_WRITE,
    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
};

/// The barrier after the copy: every later command reads the new words.
pub const AFTER: Barrier = Barrier::MemoryScoped {
    src_stage: vk::PipelineStageFlags2::COPY,
    dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
    src_access: vk::AccessFlags2::TRANSFER_WRITE,
    dst_access: vk::AccessFlags2::MEMORY_READ,
};

/// What [`record_copies`] records into (a command buffer; a log in the tests).
pub trait Record {
    fn barrier(&mut self, barrier: Barrier);
    fn copy(&mut self, regions: &[vk::BufferCopy]);
}

/// Records the update of `ranges`: nothing when there are none, else [`BEFORE`], the copies,
/// [`AFTER`]. Answers the bytes copied.
pub fn record_copies(rec: &mut impl Record, ranges: &[Range<usize>]) -> u64 {
    let mut regions: smallvec::SmallVec<[vk::BufferCopy; 16]> = smallvec::SmallVec::new();
    let mut total = 0u64;
    for r in ranges {
        if r.is_empty() {
            continue;
        }
        let size = 4 * r.len() as u64;
        regions.push(vk::BufferCopy {
            src_offset: 4 * r.start as u64,
            dst_offset: 4 * r.start as u64,
            size,
        });
        total += size;
    }
    if regions.is_empty() {
        return 0;
    }
    rec.barrier(BEFORE);
    rec.copy(&regions);
    rec.barrier(AFTER);
    total
}

/// A command buffer as a [`Record`]: mirror -> device.
pub struct Commands<'c, 'a> {
    pub commands: &'c crate::command::CommandBuffer<'a>,
    pub mirror: vk::Buffer,
    pub device: vk::Buffer,
}

impl Record for Commands<'_, '_> {
    fn barrier(&mut self, barrier: Barrier) {
        self.commands.barrier(&[barrier]);
    }
    fn copy(&mut self, regions: &[vk::BufferCopy]) {
        // SAFETY: recording is open (slot 0 of a title submission, before its streams, no pass
        // open); both buffers live for the device's life and the regions lie inside both
        // (`regions` of directory words, clipped to `PAGEDIR_WORDS`).
        unsafe {
            self.commands.device().cmd_copy_buffer(self.commands.raw(), self.mirror, self.device, regions);
        }
    }
}

#[cfg(test)]
#[path = "ptr_pagedir_stage_tests.rs"]
mod tests;
