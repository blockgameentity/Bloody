//! The ledger's rules one at a time; `tests_live.rs` checks them together.

use ash::vk::{self, AccessFlags2 as A, Handle as _, ImageLayout as L, PipelineStageFlags2 as S};

use super::ledger::{Ledger, Verdict};
use super::narrow::barrier_eq;
use super::tests_live::{SHADING, UAV, barrier};
use crate::command::Barrier;
use crate::frame_graph::stages::GRAPHICS;

const PIXELS: S = S::from_raw(GRAPHICS.as_raw() & !S::DRAW_INDIRECT.as_raw());

fn uav() -> Barrier {
    barrier(SHADING, UAV, SHADING, UAV)
}

/// A ledger behind `b`, flushed by a dispatch.
fn after(b: &[Barrier]) -> Ledger {
    let mut l = Ledger::new(true);
    b.iter().for_each(|b| l.issued(b));
    l.work(S::COMPUTE_SHADER);
    l
}

fn dropped(l: &mut Ledger, b: &Barrier) -> bool {
    matches!(l.judge(b, 0), Verdict::Drop)
}

fn narrowed(l: &mut Ledger, b: &Barrier) -> Barrier {
    match l.judge(b, 0) {
        Verdict::Narrow(n) => n,
        v => panic!("{v:?}"),
    }
}

#[test]
fn work_from_before_the_stream_is_waited_for_once() {
    let mut l = Ledger::new(true);
    assert!(matches!(l.judge(&uav(), 0), Verdict::Keep), "nothing is known yet");
    l.issued(&uav());
    assert!(dropped(&mut l, &uav()), "its twin of the same batch");
    l.flush();
    assert!(dropped(&mut l, &uav()), "nothing ran since");
}

/// What `DomainState` never saw: a barrier that names neither transfers nor attachments still
/// settles every shader write for the next one like it.
#[test]
fn only_the_work_since_the_last_barrier_is_waited_for() {
    let mut l = after(&[uav()]);
    let Barrier::MemoryScoped { src_stage, dst_stage, .. } = narrowed(&mut l, &uav()) else { panic!() };
    assert_eq!((src_stage, dst_stage), (S::COMPUTE_SHADER, SHADING));
}

#[test]
fn a_consumer_the_last_barrier_did_not_reach_keeps_its_barrier() {
    let mut l = after(&[uav()]);
    l.issued(&uav());
    l.flush();
    let indirect = barrier(SHADING, UAV, SHADING | S::DRAW_INDIRECT, A::SHADER_READ | A::INDIRECT_COMMAND_READ);
    let Barrier::MemoryScoped { dst_stage, .. } = narrowed(&mut l, &indirect) else { panic!() };
    assert_eq!(dst_stage, S::DRAW_INDIRECT, "the shaders were served, the indirect reads were not");
    l.issued(&indirect);
    l.flush();
    assert!(dropped(&mut l, &indirect));
}

/// A read-only barrier orders the reads before it against later writes; behind one that already
/// did it is nothing, and it makes no write visible.
#[test]
fn reads_need_no_second_barrier_but_a_write_does() {
    let read = barrier(SHADING, A::SHADER_READ, SHADING, A::SHADER_READ);
    let mut l = after(&[uav()]);
    l.issued(&read);
    l.flush();
    assert!(dropped(&mut l, &read));
    assert!(!dropped(&mut l, &uav()), "the dispatch's writes are not available yet");
}

#[test]
fn a_mask_the_model_does_not_know_stays_and_forgets() {
    let mut l = after(&[uav()]);
    l.issued(&uav());
    l.flush();
    let odd = barrier(S::VIDEO_DECODE_KHR, A::MEMORY_WRITE, SHADING, UAV);
    assert!(matches!(l.judge(&odd, 0), Verdict::Keep));
    l.issued(&odd);
    l.flush();
    assert!(!dropped(&mut l, &uav()));
}

#[test]
fn opaque_work_settles_nothing() {
    let mut l = after(&[uav()]);
    l.issued(&uav());
    l.opaque(S::ALL_TRANSFER);
    assert!(!dropped(&mut l, &uav()));
}

#[test]
fn barrier_free_copy_and_clear_commands_do_not_poison_other() {
    use crate::stream::Command;
    for cmd in [
        Command::CopyBuffer {
            src: vk::Buffer::null(),
            src_offset: 0,
            dst: vk::Buffer::null(),
            dst_offset: 0,
            size: 64,
        },
        Command::CopyBufferToImage {
            src: vk::Buffer::null(),
            src_offset: 0,
            image: vk::Image::null(),
            extent: vk::Extent2D { width: 4, height: 4 },
        },
        Command::CopyImage {
            from: vk::Image::null(),
            to: vk::Image::null(),
            extent: vk::Extent2D { width: 4, height: 4 },
        },
        Command::ClearColorImage {
            image: vk::Image::null(),
            layout: L::GENERAL,
            color: [0.0; 4],
        },
    ] {
        let mut l = Ledger::new(true);
        let full = Barrier::Memory {
            src_access: crate::command::ALL_WRITES,
            dst_access: crate::command::ALL_READS | crate::command::ALL_WRITES,
        };
        l.issued(&full);
        l.command(&cmd, false);
        let Barrier::MemoryScoped { src_stage, dst_stage, .. } = narrowed(&mut l, &full) else {
            panic!("expected {} to keep ledger narrowing intact", cmd.name());
        };
        assert_eq!(src_stage, S::ALL_TRANSFER, "{}", cmd.name());
        assert_eq!(dst_stage, S::ALL_COMMANDS, "{}", cmd.name());
        assert!(
            dropped(&mut l, &uav()),
            "{} must not reopen shader writes or poison OTHER",
            cmd.name()
        );
    }
}

fn image(from: L, to: L, src: S, src_access: A, dst: S, dst_access: A) -> Barrier {
    let (image, aspect) = (vk::Image::from_raw(7), vk::ImageAspectFlags::COLOR);
    Barrier::Image { image, aspect, from, to, src, dst, src_access, dst_access }
}

/// A pass closed and reopened with nothing in between: the pending set folds the pair into one
/// attachment-to-attachment barrier, so the close's wide destination must not count.
#[test]
fn a_close_folded_into_its_reopen_reaches_no_shader() {
    let (att, rw) = (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE);
    let wide = S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER;
    let close = image(L::COLOR_ATTACHMENT_OPTIMAL, L::GENERAL, att, A::COLOR_ATTACHMENT_WRITE, wide, UAV);
    let reopen = image(L::GENERAL, L::COLOR_ATTACHMENT_OPTIMAL, wide, A::SHADER_WRITE, att, rw);
    let sample = barrier(att, A::COLOR_ATTACHMENT_WRITE, SHADING, UAV);
    let mut l = Ledger::new(true);
    l.issued(&Barrier::Memory { src_access: crate::command::ALL_WRITES, dst_access: crate::command::ALL_READS | crate::command::ALL_WRITES });
    l.work(PIXELS);
    l.image(&close);
    let mut closed = l.clone();
    closed.flush();
    assert!(dropped(&mut closed, &sample), "a close hands the target to every shader");
    l.image(&reopen);
    l.flush();
    assert!(!dropped(&mut l, &sample), "folded, it hands it to the next pass alone");
}

#[test]
fn off_or_disabled_it_keeps_everything() {
    let mut l = Ledger::new(false);
    l.issued(&uav());
    l.flush();
    assert!(matches!(l.judge(&uav(), 0), Verdict::Keep));
    let mut l = after(&[uav()]);
    l.disable();
    assert!(matches!(l.judge(&uav(), 0), Verdict::Keep));
}

#[test]
fn a_long_stream_holds_a_bounded_number_of_epochs() {
    let mut rng = super::tests_live::Rng(77);
    let stages = [S::COMPUTE_SHADER, S::ALL_TRANSFER, SHADING, S::DRAW_INDIRECT, S::ALL_COMMANDS, PIXELS];
    let mut l = Ledger::new(true);
    let mut most = 0;
    for _ in 0..20_000 {
        let b = barrier(rng.pick(&stages), A::MEMORY_WRITE, rng.pick(&stages), A::MEMORY_READ);
        match l.judge(&b, 0) {
            Verdict::Drop => {}
            Verdict::Keep => l.issued(&b),
            Verdict::Narrow(n) => {
                assert!(!barrier_eq(&n, &b));
                l.issued(&n);
            }
        }
        let ran = rng.pick(&stages);
        l.work(ran);
        most = most.max(l.len());
    }
    assert!(most <= 64, "{most}");
}
