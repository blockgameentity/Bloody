//! Pair adjacent backlogged buffer-copy submits without delaying a ready ticket.
//! No host notifications between copies. Preserve the D3D12 execution boundary
//! with a transfer dependency in its own primary command buffer.
use crate::queue_issue::Pending;
use ash::vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
use victory_vulkan::{
    command::Barrier,
    stream::{Command, Stream},
};

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_COALESCE").is_some_and(|v| v == "1"))
        && !crate::framecap::armed()
        && !crate::frame_dump::enabled()
        && !crate::isolator::active()
}

pub(super) fn eligible(p: &Pending) -> bool {
    p.enter_us.is_none()
        && p.writes.is_empty()
        && p.skin.is_empty()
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
    prev.slices.append(&mut next.slices);
    prev.lists += next.lists;
}

#[cfg(test)]
mod tests {
    use super::*;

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
            enter_us: None,
            between_us: 0,
            writes: vec![],
            skin: vec![],
            tile_writes: None,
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
    fn excludes_notifications_timing_and_other_work() {
        let mut p = copy(4);
        p.writes.push((0, crate::queue::Written::Value(1), 8));
        assert!(!eligible(&p));
        p.writes.clear();
        p.enter_us = Some(1);
        assert!(!eligible(&p));
        p.enter_us = None;
        p.streams[0].push(Command::Dispatch { x: 1, y: 1, z: 1 });
        assert!(!eligible(&p));
    }
}
