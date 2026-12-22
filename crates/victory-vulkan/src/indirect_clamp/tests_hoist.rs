//! `indirect_clamp::hoist`: batches move only where nothing between can write their records.

use ash::vk;
use ash::vk::Handle as _;

use super::hoist::{apply, transparent};
use super::{Barriers, Kind, Plan, plan_unhoisted};
use crate::command::Barrier;
use crate::stream::Command;

fn begin() -> Command {
    Command::BeginTarget {
        color: vec![(vk::Image::from_raw(1), vk::ImageView::from_raw(2), vk::Format::R8G8B8A8_UNORM)],
        depth: None,
        extent: vk::Extent2D { width: 4, height: 4 },
        clear: [0.0; 4],
    }
}

fn mesh(offset: u64) -> Command {
    Command::DrawMeshTasksIndirect { buffer: vk::Buffer::from_raw(7), offset, count: 1 }
}

fn indexed(offset: u64) -> Command {
    Command::DrawIndexedIndirect { buffer: vk::Buffer::from_raw(7), offset, count: 1 }
}

fn draw() -> Command {
    Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }
}

fn barrier() -> Command {
    Command::Barrier(vec![Barrier::Memory {
        src_access: vk::AccessFlags2::MEMORY_WRITE,
        dst_access: vk::AccessFlags2::MEMORY_READ,
    }])
}

fn dispatch() -> Command {
    Command::Dispatch { x: 1, y: 1, z: 1 }
}

fn hoisted(commands: &[Command]) -> Plan {
    let mut plan = plan_unhoisted(commands, Barriers::Precise);
    apply(&mut plan, commands);
    plan
}

fn starts(plan: &Plan) -> Vec<(Kind, usize)> {
    plan.batches.iter().map(|b| (b.kind, b.start)).collect()
}

#[test]
fn a_batch_moves_in_front_of_the_pass_that_holds_it() {
    let cmds = [dispatch(), barrier(), begin(), draw(), mesh(0), indexed(64)];
    let p = hoisted(&cmds);
    assert_eq!(starts(&p), [(Kind::Mesh, 2), (Kind::Draw, 2)]);
    assert_eq!(p.batches_at(2).count(), 2);
    assert!(p.batch_at(4).is_none());
    assert_eq!(p.redirect(4).map(|r| r.batch), Some(0));
    assert_eq!(p.redirect(5).map(|r| r.batch), Some(1));
}

#[test]
fn a_batch_never_crosses_a_barrier_a_dispatch_or_a_copy() {
    for edge in [barrier(), dispatch(), Command::EndRendering] {
        let cmds = [begin(), draw(), edge, draw(), mesh(0)];
        let p = hoisted(&cmds);
        assert_eq!(starts(&p), [(Kind::Mesh, 3)], "just after the edge, where the pass is closed");
    }
}

#[test]
fn a_batch_is_never_placed_on_a_command_the_recorder_handles_first() {
    let clear = Command::ClearTarget {
        image: vk::Image::from_raw(1),
        format: vk::Format::R8G8B8A8_UNORM,
        value: crate::target_layout::ClearValue::Color([0.0; 4]),
        area: None,
    };
    let cmds = [begin(), barrier(), clear, draw(), mesh(0)];
    let p = hoisted(&cmds);
    assert_eq!(starts(&p), [(Kind::Mesh, 3)]);
}

/// Random streams: every batch still precedes all the draws it serves with nothing in between that
/// can write memory, the redirects are the unhoisted ones, and every batch is found where its
/// `start` says.
#[test]
fn random_streams_keep_every_record_read_after_its_last_possible_write() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let mut moved = 0u32;
    for _ in 0..4000 {
        let cmds: Vec<Command> = (0..next(24))
            .map(|i| match next(10) {
                0 => begin(),
                1 => barrier(),
                2 => dispatch(),
                3 => Command::EndRendering,
                4 | 5 => mesh(i * 12),
                6 => indexed(1024 + i * 20),
                7 => Command::SetStencilReference(1),
                8 => Command::BeginConditional { buffer: vk::Buffer::from_raw(9), offset: 0, inverted: false },
                _ => draw(),
            })
            .collect();
        let before = plan_unhoisted(&cmds, Barriers::Precise);
        let after = hoisted(&cmds);
        assert_eq!(before.batches.len(), after.batches.len());
        for i in 0..cmds.len() {
            assert_eq!(before.redirect(i), after.redirect(i));
        }
        for (b, (was, now)) in before.batches.iter().zip(&after.batches).enumerate() {
            assert!(now.start <= was.start);
            assert!(after.batches_at(now.start).any(|(i, _)| i == b));
            if now.start < was.start {
                moved += 1;
                assert!(now.kind != Kind::Dispatch);
                for (i, c) in cmds.iter().enumerate().take(was.start).skip(now.start) {
                    assert!(
                        transparent(c) || (i == now.start && matches!(c, Command::BeginTarget { .. })),
                        "batch crossed command {i}"
                    );
                }
                assert!(
                    now.start == 0 || matches!(cmds[now.start], Command::BeginTarget { .. }) || !transparent(&cmds[now.start - 1])
                        || matches!(cmds[now.start - 1], Command::ClearTarget { .. })
                );
            }
        }
    }
    assert!(moved > 100, "{moved}");
}
