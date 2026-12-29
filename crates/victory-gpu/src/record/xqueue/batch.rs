//! Pair adjacent backlogged submits without delaying a ready ticket.
//!
//! Two modes. `VICTORY_SUBMIT_COALESCE=1` (off): buffer-copy-only submits, with a transfer
//! dependency between them. `VICTORY_SUBMIT_MERGE` (default on): any two adjacent unissued submissions
//! of one queue and lane, when nothing sits between them in the backlog (no `Wait`, `Signal` or
//! callback: the tail of the queue's backlog is the earlier submission itself) and the earlier one
//! carries no label/value writes: the later one's lists are appended to the earlier's ticket, which
//! is then one `vkQueueSubmit` and one ring bank. Why: a submission costs a bank whatever its size;
//! w108 had 29 a frame, 15 of them one list (0.23 ms of GPU median), so a 3-bank ring covered a few
//! ms of GPU work and the title's thread stood in the slot wait with the GPU not yet dry. Command
//! buffers of one submit run in order exactly as separate submits of one queue do (no semaphore
//! between either way), so the GPU-side order is unchanged; the later submission's writes (labels,
//! timestamps) move to the merged ticket and are told when it completes, never earlier.
//! Not merged: a value-wait submission, either side with ped-skinning events (`skin_order`), tile
//! write ledgers (`tile_writes`), and anything past [`merge_max_lists`] lists (a wider submission
//! widens every ring bank, which drains the queue once).
//! No host notifications between copies. Preserve the D3D12 execution boundary
//! with a transfer dependency in its own primary command buffer.
use crate::queue_issue::Pending;
use ash::vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
use victory_vulkan::{
    command::Barrier,
    stream::{Command, Stream},
};

use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed};

#[inline]
pub(super) fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    let enabled = match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    };
    enabled
        && !crate::framecap::armed()
        && !super::dump_gate::blocks_async()
        && !crate::isolator::active()
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_SUBMIT_COALESCE").is_some_and(|v| v == "1");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// `VICTORY_SUBMIT_MERGE=0|off|false` disables merging: see the module doc.
#[inline]
pub(super) fn merge_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    let enabled = match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_merge_enabled(&ON),
    };
    enabled
        && !crate::framecap::armed()
        && !super::dump_gate::blocks_async()
        && !crate::isolator::active()
}

#[cold]
fn init_merge_enabled(slot: &AtomicU8) -> bool {
    let on = merge_setting(std::env::var("VICTORY_SUBMIT_MERGE").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

fn merge_setting(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off" | "false"))
}

/// The most lists one merged submission holds (`VICTORY_SUBMIT_MERGE_MAX_LISTS`, default 24).
#[inline]
pub(super) fn merge_max_lists() -> usize {
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.load(Relaxed);
    if n != 0 { n } else { init_merge_max_lists(&N) }
}

#[cold]
fn init_merge_max_lists(slot: &AtomicUsize) -> usize {
    let n = std::env::var("VICTORY_SUBMIT_MERGE_MAX_LISTS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(24);
    slot.store(n, Relaxed);
    n
}

/// Whether `next` may join the unissued submission `prev` (see the module doc).
pub(super) fn mergeable(prev: &Pending, next: &Pending, max_lists: usize) -> bool {
    prev.queue_kind == next.queue_kind
        && prev.ahead.is_none()
        && prev.writes.is_empty()
        && prev.skin.is_empty()
        && next.skin.is_empty()
        && prev.tile_writes.is_none()
        && next.tile_writes.is_none()
        && prev.streams.len() + next.streams.len() <= max_lists
}

/// Appends `next` to `prev`: its lists after prev's, its slices carried by the merged submission,
/// its writes done once the merged one has run. `prev` keeps its call's timeline stamps.
pub(super) fn append_merged(prev: &mut Pending, mut next: Pending) {
    prev.streams.append(&mut next.streams);
    prev.join_slices(&mut next);
    prev.lists += next.lists;
    prev.stamp_ticket = prev.stamp_ticket.max(next.stamp_ticket);
    prev.writes = next.writes;
}

pub(super) fn eligible(p: &Pending) -> bool {
    p.ahead.is_none()
        && p.enter_us.is_none()
        && p.writes.is_empty()
        && p.skin.is_empty()
        && p.tile_writes.is_none()
        && p.streams.len() == 1
        && p.lists == 1
        && (1..=64).contains(&p.streams[0].len())
        && p.streams[0]
            .commands()
            .iter()
            .all(|c| matches!(c, Command::CopyBuffer { .. }))
}

pub(super) fn append(prev: &mut Pending, mut next: Pending) {
    // A generic memory barrier at the start of a stream can be narrowed
    // away for lack of local producers. Keep explicit transfer scopes.
    let dependency = Barrier::MemoryScoped {
        src_stage: Stage::ALL_TRANSFER,
        dst_stage: Stage::ALL_TRANSFER,
        src_access: Access::TRANSFER_WRITE,
        dst_access: Access::TRANSFER_READ | Access::TRANSFER_WRITE,
    };
    prev.streams
        .push(Stream::from_commands(vec![Command::Barrier(vec![
            dependency,
        ])]));
    prev.streams.append(&mut next.streams);
    prev.join_slices(&mut next);
    prev.lists += next.lists;
    prev.stamp_ticket = prev.stamp_ticket.max(next.stamp_ticket);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_defaults_on_with_explicit_rollback() {
        assert!(merge_setting(None));
        assert!(merge_setting(Some("1")));
        for off in ["0", " off ", "false"] {
            assert!(!merge_setting(Some(off)));
        }
    }

    fn copy(offset: u64) -> Pending {
        let command = Command::CopyBuffer {
            src: ash::vk::Buffer::null(),
            dst: ash::vk::Buffer::null(),
            src_offset: offset,
            dst_offset: 0,
            size: 4,
        };
        Pending {
            streams: vec![Stream::from_commands(vec![command])],
            lists: 1,
            queue_kind: 3,
            slices: vec![(0, offset)],
            tables: None,
            heap_writes: Default::default(),
            enter_us: None,
            between_us: 0,
            planned_us: 0,
            writes: vec![],
            skin: vec![],
            tile_writes: None,
            stamp_ticket: 0,
            ahead: None,
            called: Default::default(),
        }
    }

    #[test]
    fn copies_keep_order_dependency_and_both_carriers() {
        let mut p = copy(4);
        assert!(eligible(&p));
        append(&mut p, copy(8));
        assert!(!eligible(&p));
        assert_eq!(p.lists, 2);
        assert_eq!(p.slices, [(0, 4), (0, 8)]);
        assert!(matches!(
            p.streams[0].commands(),
            [Command::CopyBuffer { src_offset: 4, .. }]
        ));
        assert!(
            matches!(p.streams[1].commands(), [Command::Barrier(b)] if matches!(b[..], [Barrier::MemoryScoped { .. }]))
        );
        assert!(matches!(
            p.streams[2].commands(),
            [Command::CopyBuffer { src_offset: 8, .. }]
        ));
    }

    #[test]
    fn the_tables_of_a_cut_submission_stay_with_its_own_lists_when_it_is_joined() {
        // A segment that reads slice 4 and carries nothing, then a whole submission; then the other way round.
        let segment = || Pending { slices: vec![], tables: Some(vec![(0, 4)]), ..copy(4) };
        let mut a = segment();
        append_merged(&mut a, copy(8));
        assert_eq!((a.slices, a.tables), (vec![(0, 8)], Some(vec![(0, 4), (0, 8)])));
        let mut b = copy(8);
        append(&mut b, segment());
        assert_eq!((b.slices, b.tables), (vec![(0, 8)], Some(vec![(0, 8), (0, 4)])));
        let mut c = copy(8);
        append(&mut c, copy(12));
        assert_eq!(c.tables, None);
    }

    fn list(n: usize, offset: u64) -> Pending {
        let mut p = copy(offset);
        p.streams = (0..n).map(|_| Stream::from_commands(vec![Command::Dispatch { x: 1, y: 1, z: 1 }])).collect();
        p.lists = n;
        p
    }

    #[test]
    fn merged_submissions_keep_list_order_slices_and_the_later_writes() {
        let mut a = list(2, 4);
        a.enter_us = Some(10);
        let mut b = list(3, 8);
        b.enter_us = Some(20);
        b.writes.push((0x40, crate::queue::Written::Value(7), 8));
        assert!(mergeable(&a, &b, 24));
        append_merged(&mut a, b);
        assert_eq!((a.streams.len(), a.lists), (5, 5));
        assert_eq!(a.slices, [(0, 4), (0, 8)]);
        assert_eq!(a.writes.len(), 1, "the later submission's write now ends the merged one");
        assert_eq!(a.enter_us, Some(10), "the merged submission keeps the earlier call's stamps");
        // Its write is now on the tail: nothing more may join it ahead of that write.
        assert!(!mergeable(&a, &list(1, 12), 24));
    }

    #[test]
    fn merging_refuses_skinning_events_tile_ledgers_other_queues_and_wide_results() {
        let a = list(2, 4);
        assert!(mergeable(&a, &list(2, 8), 4));
        assert!(!mergeable(&a, &list(3, 8), 4), "past the list cap");
        let mut other = list(1, 8);
        other.queue_kind = 9;
        assert!(!mergeable(&a, &other, 24));
        let mut skinned = list(1, 8);
        skinned.skin.push(crate::skin_order::Event::Read { start: 0, present: 0 });
        assert!(!mergeable(&a, &skinned, 24));
        let mut tiled = list(1, 8);
        tiled.tile_writes = Some(crate::phys::vram_tiles_wait::Writes::Opaque);
        assert!(!mergeable(&a, &tiled, 24));
        assert!(!mergeable(&tiled, &a, 24));
    }

    #[test]
    fn excludes_notifications_timing_and_other_work() {
        let mut p = copy(4);
        p.writes.push((0, crate::queue::Written::Value(1), 8));
        assert!(!eligible(&p));
        p.writes.clear();
        p.tile_writes = Some(crate::phys::vram_tiles_wait::Writes::Opaque);
        assert!(!eligible(&p));
        p.tile_writes = None;
        p.enter_us = Some(1);
        assert!(!eligible(&p));
        p.enter_us = None;
        p.streams[0].push(Command::Dispatch { x: 1, y: 1, z: 1 });
        assert!(!eligible(&p));
    }
}
