//! Unit and happens-before (`hb.rs`) soundness tests for Wave 17-D:
//! producer/consumer narrowing, early-clear pass hoisting, noop-close skipping,
//! trailing-pass deferral, and the multi-entry `elide.rs` covering window.

use ash::vk::{self, AccessFlags2 as A, Handle, PipelineStageFlags2 as S};

use super::hb::{ATTACHMENT, Access, Accesses, issue, issue_narrowed, lost};
use super::narrow::{
    DomainState, barrier_eq, compatible_access, covering_dst_stages, narrow_dst, narrow_src,
};
use super::{
    before_draws_with_fused_of, has_draw_after_in_pass, is_noop_barrier, is_trailing_in_pass,
};
use crate::command::Barrier;
use crate::stream::{ClearValue, Command};

fn assert_barrier_eq(actual: &Barrier, expected: &Barrier) {
    assert!(
        barrier_eq(actual, expected),
        "barrier mismatch"
    );
}

fn assert_opt_barrier_eq(actual: Option<Barrier>, expected: Option<Barrier>) {
    match (actual, expected) {
        (None, None) => {}
        (Some(a), Some(b)) => assert_barrier_eq(&a, &b),
        (a, b) => panic!("optional barrier mismatch: is_some {} vs {}", a.is_some(), b.is_some()),
    }
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u64) as usize]
    }
}

fn begin(color: u64, depth: Option<u64>) -> Command {
    Command::BeginTarget {
        color: vec![(
            vk::Image::from_raw(color),
            vk::ImageView::null(),
            vk::Format::R8G8B8A8_UNORM,
        )],
        depth: depth.map(|d| (vk::Image::from_raw(d), vk::ImageView::null(), vk::Format::D32_SFLOAT)),
        extent: vk::Extent2D { width: 4, height: 4 },
        clear: [0.0; 4],
    }
}

fn clear_color(image: u64) -> Command {
    Command::ClearTarget {
        image: vk::Image::from_raw(image),
        format: vk::Format::R8G8B8A8_UNORM,
        value: ClearValue::Color([0.0; 4]),
        area: None,
    }
}

fn draw() -> Command {
    Command::Draw {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    }
}

fn draw_indirect() -> Command {
    Command::DrawIndirect {
        buffer: vk::Buffer::null(),
        offset: 0,
        count: 1,
    }
}

fn copy_buf() -> Command {
    Command::CopyBuffer {
        src: vk::Buffer::null(),
        dst: vk::Buffer::null(),
        src_offset: 0,
        dst_offset: 0,
        size: 16,
    }
}

fn img_barrier(image: u64, from: vk::ImageLayout, to: vk::ImageLayout, src: S, dst: S) -> Barrier {
    Barrier::Image {
        image: vk::Image::from_raw(image),
        aspect: vk::ImageAspectFlags::COLOR,
        from,
        to,
        src,
        dst,
        src_access: if src.is_empty() { A::NONE } else { A::MEMORY_WRITE },
        dst_access: if dst.is_empty() { A::NONE } else { A::MEMORY_READ },
    }
}

#[test]
fn noop_and_trailing_and_has_draw_after_work() {
    let noop_mem = Barrier::MemoryScoped {
        src_stage: S::NONE,
        dst_stage: S::NONE,
        src_access: A::NONE,
        dst_access: A::NONE,
    };
    let noop_img = img_barrier(1, vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL, S::NONE, S::NONE);
    let real_img = img_barrier(
        1,
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        S::NONE,
        S::NONE,
    );
    let full_mem = Barrier::Memory {
        src_access: crate::command::ALL_WRITES,
        dst_access: crate::command::ALL_READS,
    };
    assert!(is_noop_barrier(&noop_mem));
    assert!(is_noop_barrier(&noop_img));
    assert!(!is_noop_barrier(&real_img));
    assert!(!is_noop_barrier(&full_mem));

    let cmds = vec![
        begin(ATTACHMENT, None),
        draw(),
        Command::Barrier(vec![full_mem]),
        Command::SetStencilReference(1),
        Command::EndRendering,
    ];
    assert!(is_trailing_in_pass(&cmds, 2, |_, _| true, |_| false));
    assert!(!has_draw_after_in_pass(&cmds, 2, |_, _| true, |_| false));

    let with_clear = vec![
        begin(ATTACHMENT, None),
        draw(),
        Command::Barrier(vec![full_mem]),
        clear_color(ATTACHMENT),
        Command::EndRendering,
    ];
    assert!(!is_trailing_in_pass(&with_clear, 2, |_, _| true, |_| false));
    assert!(has_draw_after_in_pass(&with_clear, 2, |_, _| true, |_| false));

    let with_draw = vec![
        begin(ATTACHMENT, None),
        draw(),
        Command::Barrier(vec![full_mem]),
        draw(),
        Command::EndRendering,
    ];
    assert!(!is_trailing_in_pass(&with_draw, 2, |_, _| true, |_| false));
    assert!(has_draw_after_in_pass(&with_draw, 2, |_, _| true, |_| false));
}

#[test]
fn before_draws_with_fused_skips_fused_clears_and_non_attachment_images() {
    let mem = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::FRAGMENT_SHADER,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::SHADER_SAMPLED_READ,
    };
    let non_att_img = img_barrier(
        ATTACHMENT + 9,
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::GENERAL,
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER,
    );
    let att_img = img_barrier(
        ATTACHMENT,
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::GENERAL,
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER,
    );
    let depth_img = img_barrier(
        ATTACHMENT + 1,
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::GENERAL,
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER,
    );

    let cmds = vec![
        begin(ATTACHMENT, Some(ATTACHMENT + 1)),
        clear_color(ATTACHMENT),
        Command::Barrier(vec![mem, non_att_img]),
        draw(),
    ];
    // Without fused_clears, ClearTarget blocks hoisting.
    assert!(before_draws_with_fused_of(&cmds, 0, &[], true, |_| false, |_, _| true).0.is_empty());
    // With fused_clears containing index 1, barrier at 2 is hoisted.
    let (found, clamp) = before_draws_with_fused_of(&cmds, 0, &[1], true, |_| false, |_, _| true);
    assert_eq!(found.as_slice(), &[2]);
    assert_eq!(clamp, None);

    // Attachment image barrier still blocks hoisting.
    let blocked_color = vec![begin(ATTACHMENT, Some(ATTACHMENT + 1)), Command::Barrier(vec![att_img]), draw()];
    assert!(before_draws_with_fused_of(&blocked_color, 0, &[], true, |_| false, |_, _| true).0.is_empty());
    let blocked_depth = vec![begin(ATTACHMENT, Some(ATTACHMENT + 1)), Command::Barrier(vec![depth_img]), draw()];
    assert!(before_draws_with_fused_of(&blocked_depth, 0, &[], true, |_| false, |_, _| true).0.is_empty());
    // Legacy mode (allow_non_att_image = false) still blocks non-attachment image barriers.
    let blocked_legacy = vec![begin(ATTACHMENT, Some(ATTACHMENT + 1)), Command::Barrier(vec![non_att_img]), draw()];
    assert!(before_draws_with_fused_of(&blocked_legacy, 0, &[], false, |_| false, |_, _| true).0.is_empty());

    // Hoisted indirect clamp behind a barrier after a fused clear.
    let clamped = vec![
        begin(ATTACHMENT, None),
        clear_color(ATTACHMENT),
        Command::Barrier(vec![mem]),
        draw_indirect(),
    ];
    let (found, clamp) = before_draws_with_fused_of(&clamped, 0, &[1], true, |i| i == 3, |_, _| true);
    assert_eq!(found.as_slice(), &[2]);
    assert_eq!(clamp, Some(3));
}

#[test]
fn narrow_src_strips_idle_domains_and_incompatible_access_bits() {
    let all_shading = Barrier::MemoryScoped {
        src_stage: S::VERTEX_ATTRIBUTE_INPUT | S::PRE_RASTERIZATION_SHADERS | S::FRAGMENT_SHADER | S::COMPUTE_SHADER,
        dst_stage: S::FRAGMENT_SHADER,
        src_access: A::VERTEX_ATTRIBUTE_READ | A::SHADER_STORAGE_WRITE | A::COLOR_ATTACHMENT_WRITE,
        dst_access: A::SHADER_SAMPLED_READ,
    };
    let narrowed = narrow_src(all_shading, DomainState::COMPUTE, false, true).expect("kept");
    assert_barrier_eq(
        &narrowed,
        &Barrier::MemoryScoped {
            src_stage: S::COMPUTE_SHADER,
            dst_stage: S::FRAGMENT_SHADER,
            src_access: A::SHADER_STORAGE_WRITE,
            dst_access: A::SHADER_SAMPLED_READ,
        },
    );

    // SYNC_COPY -> TRANSFER | COMPUTE narrowed to TRANSFER when only copy ran.
    let sync_copy = Barrier::MemoryScoped {
        src_stage: S::ALL_TRANSFER | S::COMPUTE_SHADER,
        dst_stage: S::COMPUTE_SHADER,
        src_access: A::TRANSFER_WRITE | A::SHADER_STORAGE_WRITE,
        dst_access: A::SHADER_STORAGE_READ,
    };
    assert_opt_barrier_eq(
        narrow_src(sync_copy, DomainState::TRANSFER, false, true),
        Some(Barrier::MemoryScoped {
            src_stage: S::ALL_TRANSFER,
            dst_stage: S::COMPUTE_SHADER,
            src_access: A::TRANSFER_WRITE,
            dst_access: A::SHADER_STORAGE_READ,
        }),
    );

    // Drops when src becomes empty and allow_drop == true; keeps otherwise.
    assert!(narrow_src(sync_copy, DomainState::GRAPHICS, false, true).is_none());
    assert_opt_barrier_eq(narrow_src(sync_copy, DomainState::GRAPHICS, false, false), Some(sync_copy));
    // Conditional or OTHER disables narrowing.
    assert_opt_barrier_eq(narrow_src(sync_copy, DomainState::TRANSFER, true, true), Some(sync_copy));
    assert_opt_barrier_eq(narrow_src(sync_copy, DomainState::ALL, false, true), Some(sync_copy));

    // Compatible access strips bits whose stage was removed.
    let acc = A::INDIRECT_COMMAND_READ
        | A::INDEX_READ
        | A::VERTEX_ATTRIBUTE_READ
        | A::COLOR_ATTACHMENT_WRITE
        | A::DEPTH_STENCIL_ATTACHMENT_WRITE
        | A::TRANSFER_WRITE
        | A::INPUT_ATTACHMENT_READ
        | A::CONDITIONAL_RENDERING_READ_EXT
        | A::SHADER_STORAGE_WRITE;
    assert_eq!(compatible_access(S::COMPUTE_SHADER, acc), A::SHADER_STORAGE_WRITE);
    assert_eq!(compatible_access(S::ALL_TRANSFER, acc), A::TRANSFER_WRITE);
    assert_eq!(compatible_access(S::NONE, acc), A::NONE);
}

#[test]
fn narrow_dst_uses_covering_barrier_without_widening_it() {
    let b = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::SHADER_SAMPLED_READ | A::COLOR_ATTACHMENT_READ | A::SHADER_STORAGE_READ,
    };
    let k = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
    };
    // Dispatch between b and K contains b's source domain (COMPUTE), so dst narrows to COMPUTE.
    let cmds = vec![
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::Barrier(vec![b]),
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::Barrier(vec![k]),
    ];
    let used = covering_dst_stages(&cmds, 1, &b, |_, _| true, |_| false, None).expect("covered");
    let (narrowed, was_narrowed) = narrow_dst(b, used, true);
    assert!(was_narrowed);
    assert_opt_barrier_eq(
        narrowed,
        Some(Barrier::MemoryScoped {
            src_stage: S::COMPUTE_SHADER,
            dst_stage: S::COMPUTE_SHADER | S::DRAW_INDIRECT,
            src_access: A::SHADER_STORAGE_WRITE,
            dst_access: A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ,
        }),
    );

    // If b has GRAPHICS in src_stage and only COMPUTE ran before K, must NOT narrow (would widen K).
    let wide_src = Barrier::MemoryScoped {
        src_stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER,
        dst_stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::SHADER_STORAGE_READ,
    };
    let wide_k = Barrier::MemoryScoped {
        src_stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER,
        dst_stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
    };
    let cmds_no_gfx = vec![
        Command::Barrier(vec![wide_src]),
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::Barrier(vec![wide_k]),
    ];
    assert_eq!(covering_dst_stages(&cmds_no_gfx, 0, &wide_src, |_, _| true, |_| false, None), None);

    // Conditional or Image barrier between b and K aborts narrowing.
    let cmds_cond = vec![
        Command::Barrier(vec![b]),
        Command::BeginConditional { buffer: vk::Buffer::null(), offset: 0, inverted: false },
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::Barrier(vec![k]),
    ];
    assert_eq!(covering_dst_stages(&cmds_cond, 0, &b, |_, _| true, |_| false, None), None);
}

#[test]
fn elide_window_drops_covered_barrier_beyond_single_slot() {
    let b_compute = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::FRAGMENT_SHADER,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::SHADER_SAMPLED_READ,
    };
    let b_transfer_a = Barrier::MemoryScoped {
        src_stage: S::ALL_TRANSFER,
        dst_stage: S::VERTEX_SHADER,
        src_access: A::TRANSFER_WRITE,
        dst_access: A::VERTEX_ATTRIBUTE_READ,
    };
    let b_transfer_b = Barrier::MemoryScoped {
        src_stage: S::ALL_TRANSFER,
        dst_stage: S::INDEX_INPUT,
        src_access: A::TRANSFER_WRITE,
        dst_access: A::INDEX_READ,
    };
    let cmds = vec![
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::Barrier(vec![b_compute]),
        Command::Barrier(vec![b_transfer_a]),
        Command::Barrier(vec![b_transfer_b]),
        Command::Barrier(vec![b_compute]),
    ];
    let plan = crate::frame_graph::elide::plan(&cmds);
    // Second b_compute (cmd 4) is covered by cmd 1 even with 2 unrelated barriers in between.
    assert!(!plan.keeps(4, 0), "expected multi-entry window to elide cmd 4: {plan:?}");
}

fn rand_stream(rng: &mut Rng) -> (Vec<Command>, Accesses) {
    let mut commands = Vec::new();
    let mut accesses = Accesses::new();
    let mut targeted = false;
    let stages = [
        S::COMPUTE_SHADER,
        S::ALL_GRAPHICS,
        S::FRAGMENT_SHADER,
        S::VERTEX_SHADER,
        S::ALL_TRANSFER,
        S::DRAW_INDIRECT,
        S::ALL_GRAPHICS | S::COMPUTE_SHADER,
        S::ALL_TRANSFER | S::COMPUTE_SHADER,
        S::ALL_COMMANDS,
    ];
    let add_buf = |rng: &mut Rng, at: usize, stage: S, r: A, w: A, acc: &mut Accesses| {
        let entries: Vec<Access> = (0..1 + rng.below(2))
            .map(|_| {
                let write = rng.below(2) == 0;
                Access { res: rng.below(3), write, stage, access: if write { w } else { r } }
            })
            .collect();
        acc.insert(at, entries);
    };
    for _ in 0..8 + rng.below(24) {
        let at = commands.len();
        match rng.below(11) {
            0 => {
                commands.push(Command::Dispatch { x: 1, y: 1, z: 1 });
                add_buf(rng, at, S::COMPUTE_SHADER, A::SHADER_STORAGE_READ, A::SHADER_STORAGE_WRITE, &mut accesses);
            }
            1 => {
                commands.push(Command::EndRendering);
                commands.push(begin(ATTACHMENT + rng.below(2), None));
                targeted = true;
            }
            2 if targeted => {
                commands.push(draw());
                add_buf(rng, at, S::FRAGMENT_SHADER, A::SHADER_SAMPLED_READ, A::SHADER_STORAGE_WRITE, &mut accesses);
            }
            3 if targeted => {
                commands.push(draw_indirect());
                let entries = vec![
                    Access {
                        res: rng.below(3),
                        write: false,
                        stage: S::DRAW_INDIRECT,
                        access: A::INDIRECT_COMMAND_READ,
                    },
                    Access {
                        res: rng.below(3),
                        write: true,
                        stage: S::FRAGMENT_SHADER,
                        access: A::SHADER_STORAGE_WRITE,
                    },
                ];
                accesses.insert(at, entries);
            }
            4 if targeted => {
                commands.push(clear_color(ATTACHMENT + rng.below(2)));
            }
            5 => {
                commands.push(copy_buf());
                add_buf(rng, at, S::ALL_TRANSFER, A::TRANSFER_READ, A::TRANSFER_WRITE, &mut accesses);
            }
            6 => {
                commands.push(Command::EndRendering);
                targeted = false;
            }
            7 => commands.push(Command::SetStencilReference(rng.below(4) as u32)),
            8 if rng.below(4) == 0 => {
                commands.push(Command::Barrier(vec![img_barrier(
                    ATTACHMENT + 50,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                    rng.pick(&[S::COMPUTE_SHADER, S::ALL_TRANSFER, S::FRAGMENT_SHADER]),
                    rng.pick(&[S::COMPUTE_SHADER, S::ALL_TRANSFER, S::FRAGMENT_SHADER]),
                )]));
            }
            _ => {
                let b = if rng.below(6) == 0 {
                    Barrier::Memory {
                        src_access: crate::command::ALL_WRITES,
                        dst_access: crate::command::ALL_READS | crate::command::ALL_WRITES,
                    }
                } else {
                    Barrier::MemoryScoped {
                        src_stage: rng.pick(&stages) | if rng.below(3) == 0 { rng.pick(&stages) } else { S::NONE },
                        dst_stage: rng.pick(&stages) | if rng.below(2) == 0 { rng.pick(&stages) } else { S::NONE },
                        src_access: rng.pick(&[A::MEMORY_WRITE, A::SHADER_STORAGE_WRITE, A::TRANSFER_WRITE]),
                        dst_access: rng.pick(&[
                            A::MEMORY_READ | A::MEMORY_WRITE,
                            A::SHADER_READ | A::SHADER_WRITE,
                            A::SHADER_READ,
                            A::INDIRECT_COMMAND_READ,
                        ]),
                    }
                };
                commands.push(Command::Barrier(vec![b]));
            }
        }
    }
    (commands, accesses)
}

fn fmt_cmd(c: &Command) -> String {
    match c {
        Command::Dispatch { .. } => "dispatch".to_string(),
        Command::Draw { .. } => "draw".to_string(),
        Command::DrawIndirect { .. } => "draw_indirect".to_string(),
        Command::CopyBuffer { .. } => "copy".to_string(),
        Command::BeginTarget { color, depth, .. } => {
            format!("begin(c={}, d={})", color.len(), depth.is_some())
        }
        Command::ClearTarget { image, .. } => format!("clear(0x{:x})", image.as_raw()),
        Command::EndRendering => "end".to_string(),
        Command::SetStencilReference(_) => "state".to_string(),
        Command::Barrier(bs) => {
            let parts: Vec<String> = bs
                .iter()
                .map(|b| match *b {
                    Barrier::Memory { src_access, dst_access } => {
                        format!("Mem({src_access:?}->{dst_access:?})")
                    }
                    Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => {
                        format!("Scoped({src_stage:?}->{dst_stage:?}, {src_access:?}->{dst_access:?})")
                    }
                    Barrier::Image { image, src, dst, .. } => {
                        format!("Img(0x{:x}, {src:?}->{dst:?})", image.as_raw())
                    }
                })
                .collect();
            format!("barrier [{}]", parts.join(", "))
        }
        _ => "other".to_string(),
    }
}

#[test]
fn narrow_src_preserves_chained_availability_to_visibility_barrier() {
    // Regression for fuzz case 146: a partial barrier (16) chains a transfer
    // write's availability into COMPUTE | ALL_GRAPHICS, so the following barrier
    // (19) naming COMPUTE | ALL_GRAPHICS must NOT be dropped by narrow_src.
    let mut domains = DomainState::EMPTY;
    domains.note_command(&copy_buf());
    assert_eq!(domains, DomainState::TRANSFER);
    let first = Barrier::MemoryScoped {
        src_stage: S::FRAGMENT_SHADER | S::ALL_COMMANDS,
        dst_stage: S::COMPUTE_SHADER | S::ALL_TRANSFER | S::ALL_GRAPHICS,
        src_access: A::TRANSFER_WRITE,
        dst_access: A::INDIRECT_COMMAND_READ,
    };
    let second = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER | S::ALL_GRAPHICS,
        dst_stage: S::DRAW_INDIRECT | S::COMPUTE_SHADER | S::ALL_TRANSFER,
        src_access: A::MEMORY_WRITE,
        dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
    };
    let kept_first = narrow_src(first, domains, false, true).expect("first kept");
    domains.note_barrier(&kept_first, false);
    assert!(
        narrow_src(second, domains, false, true).is_some(),
        "second half of availability->visibility chain must not be dropped"
    );
}

#[test]
fn hb_narrow_src_dst_defer_and_elide_lose_no_orderings() {
    let mut rng = Rng(0x0017_d0ca_feba_be42);
    for case in 0..6000u64 {
        let (commands, accesses) = rand_stream(&mut rng);
        let baseline = issue(&commands, false);
        let narrowed = issue_narrowed(&commands, true, true, true, true, false);
        let dropped = lost(&baseline, &narrowed, &accesses);
        if !dropped.is_empty() {
            let only_src = !lost(&baseline, &issue_narrowed(&commands, true, false, false, false, false), &accesses).is_empty();
            let only_dst = !lost(&baseline, &issue_narrowed(&commands, false, true, false, false, false), &accesses).is_empty();
            let only_def = !lost(&baseline, &issue_narrowed(&commands, false, false, true, false, false), &accesses).is_empty();
            let only_eli = !lost(&baseline, &issue_narrowed(&commands, false, false, false, true, false), &accesses).is_empty();
            let dump: String = commands
                .iter()
                .enumerate()
                .map(|(i, c)| format!("{i}: {}", fmt_cmd(c)))
                .collect::<Vec<_>>()
                .join("\n");
            panic!(
                "case {case}: lost {dropped:?} (only_src={only_src} only_dst={only_dst} only_def={only_def} only_eli={only_eli})\n{dump}"
            );
        }
    }
}

#[test]
fn hb_early_clear_and_non_att_image_hoist_lose_no_orderings() {
    let mut rng = Rng(0x0017_d0be_ef98_7655);
    for case in 0..4000u64 {
        let (commands, accesses) = rand_stream(&mut rng);
        // Model production `BeginTarget` clear fusion in the baseline (removing
        // `ClearTarget` indices that `plan_fused_clears` already fuses into LOAD_OP_CLEAR).
        let mut fused_skip = std::collections::HashSet::new();
        for (i, c) in commands.iter().enumerate() {
            if let Command::BeginTarget { color, depth, clear, .. } = c {
                let color_from = vec![vk::ImageLayout::GENERAL; color.len()];
                let depth_from = depth.map(|_| vk::ImageLayout::GENERAL);
                for idx in crate::stream_opt::plan_fused_clears(
                    &commands, i, color, *depth, &color_from, depth_from, *clear, 0.0, true,
                )
                .skipped_indices
                {
                    fused_skip.insert(idx);
                }
            }
        }
        let mut remap = Vec::with_capacity(commands.len());
        let mut base_cmds = Vec::with_capacity(commands.len());
        for (i, c) in commands.iter().enumerate() {
            if fused_skip.contains(&i) {
                remap.push(None);
            } else {
                remap.push(Some(base_cmds.len()));
                base_cmds.push(c.clone());
            }
        }
        let baseline = issue(&base_cmds, false);
        let opt_raw = issue_narrowed(&commands, true, true, true, true, true);
        // Check orderings on the pre-fused stream indices mapped into both.
        for (i, a, j, b) in super::hb::Issued::pairs(&accesses) {
            if let (Some(bi), Some(bj)) = (remap[i], remap[j]) {
                assert!(
                    !baseline.orders(bi, a, bj, b) || opt_raw.orders(i, a, j, b),
                    "case {case}: early_clear lost ({i}, {j})"
                );
            }
        }
    }
}

#[test]
fn hb_elide_window_loses_no_orderings() {
    let mut rng = Rng(0x0017_d0fe_ed12_3499);
    for case in 0..4000u64 {
        let (commands, accesses) = rand_stream(&mut rng);
        let baseline = issue(&commands, false);
        let elided = issue_narrowed(&commands, false, false, false, true, false);
        let dropped = lost(&baseline, &elided, &accesses);
        assert!(
            dropped.is_empty(),
            "case {case}: elide lost orderings {dropped:?} (len {})",
            commands.len()
        );
    }
}

#[test]
fn image_barrier_does_not_poison_domain_state_with_other() {
    let compute_ws = crate::stream_opt::WorkStages::COMPUTE.union(crate::stream_opt::WorkStages::INDIRECT);
    let mut domains = DomainState::EMPTY;
    domains.note_command(&Command::Dispatch { x: 1, y: 1, z: 1 });
    assert_eq!(domains.to_work_stages(), compute_ws);

    // A modelled image barrier must NOT set DomainState::OTHER.
    let img = img_barrier(
        ATTACHMENT + 50,
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::GENERAL,
        S::COMPUTE_SHADER,
        S::ALL_TRANSFER,
    );
    domains.note_barrier_with(&img, false, true);
    assert_eq!(
        domains.to_work_stages(),
        compute_ws,
        "image barrier must not inflate generic barrier dirty work or poison with OTHER"
    );
    // Subsequent partial MemoryScoped naming ALL_SHADING narrows to COMPUTE.
    let all_shading = Barrier::MemoryScoped {
        src_stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER,
        dst_stage: S::FRAGMENT_SHADER,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::SHADER_SAMPLED_READ,
    };
    assert_opt_barrier_eq(
        narrow_src(all_shading, domains, false, true),
        Some(Barrier::MemoryScoped {
            src_stage: S::COMPUTE_SHADER | S::DRAW_INDIRECT,
            dst_stage: S::FRAGMENT_SHADER,
            src_access: A::SHADER_STORAGE_WRITE,
            dst_access: A::SHADER_SAMPLED_READ,
        }),
    );
    // Meanwhile TRANSFER (from the image barrier's dst) is kept in `chain` for partial barriers!
    let chain_vis = Barrier::MemoryScoped {
        src_stage: S::ALL_TRANSFER,
        dst_stage: S::FRAGMENT_SHADER,
        src_access: A::MEMORY_WRITE,
        dst_access: A::SHADER_SAMPLED_READ,
    };
    assert!(
        narrow_src(chain_vis, domains, false, true).is_some(),
        "chain dst from modelled image barrier must remain active for partial visibility barrier"
    );

    // Unmodelled / ALL_COMMANDS / RT image barriers conservatively fall back to ALL.
    for bad in [S::TOP_OF_PIPE, S::ALL_COMMANDS, S::RAY_TRACING_SHADER_KHR] {
        let mut d = DomainState::EMPTY;
        d.note_command(&Command::Dispatch { x: 1, y: 1, z: 1 });
        let b = img_barrier(ATTACHMENT + 50, vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL, bad, S::FRAGMENT_SHADER);
        d.note_barrier_with(&b, false, true);
        assert_eq!(d, DomainState::ALL, "stage {bad:?} must fall back to DomainState::ALL");
    }
}

#[test]
fn partial_barrier_separates_dirty_from_chain_and_clears_when_dirty_empties() {
    let compute_ws = crate::stream_opt::WorkStages::COMPUTE.union(crate::stream_opt::WorkStages::INDIRECT);
    let mut domains = DomainState::EMPTY;
    domains.note_command(&Command::Dispatch { x: 1, y: 1, z: 1 });
    // Clamp post-barrier: COMPUTE_SHADER -> DRAW_INDIRECT.
    let post = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::DRAW_INDIRECT,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::INDIRECT_COMMAND_READ,
    };
    domains.note_barrier(&post, false);
    // Generic Memory barrier narrowing sees only executed COMPUTE|INDIRECT work, NOT GRAPHICS!
    assert_eq!(domains.to_work_stages(), compute_ws);
    // Partial visibility barrier naming ALL_GRAPHICS still sees chain from DRAW_INDIRECT.
    let gfx_vis = Barrier::MemoryScoped {
        src_stage: S::ALL_GRAPHICS,
        dst_stage: S::ALL_TRANSFER,
        src_access: A::MEMORY_WRITE,
        dst_access: A::TRANSFER_READ,
    };
    assert!(narrow_src(gfx_vis, domains, false, true).is_some());
    // Full flush of COMPUTE empties dirty, which also clears chain.
    let flush = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER | S::DRAW_INDIRECT,
        dst_stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER | S::DRAW_INDIRECT,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
    };
    domains.note_barrier(&flush, false);
    assert_eq!(domains, DomainState::EMPTY);
}

#[test]
fn covering_dst_stages_skips_state_and_non_chaining_image_and_allows_total_drop() {
    let b = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::ALL_TRANSFER,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::TRANSFER_READ,
    };
    let k = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
    };
    // 80 pure state commands between b and k must not exceed MAX_DST_LOOKAHEAD.
    let mut cmds = vec![Command::Dispatch { x: 1, y: 1, z: 1 }, Command::Barrier(vec![b])];
    cmds.extend((0..80).map(|i| Command::SetStencilReference(i % 4)));
    cmds.push(Command::Barrier(vec![k]));
    let used = super::narrow::covering_dst_stages_for(&cmds, 1, &b, true, |_, _| true, |_| false, None)
        .expect("covered past 80 pure state commands");
    let (dropped_b, was_narrowed) = narrow_dst(b, used, true);
    assert!(was_narrowed);
    assert_opt_barrier_eq(dropped_b, None);

    // A non-chaining modelled image barrier (COMPUTE -> FRAGMENT while b.dst is TRANSFER)
    // must not block covering_dst_stages_for; a chaining one (TRANSFER -> FRAGMENT) must block.
    let non_chain = img_barrier(ATTACHMENT + 50, vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL, S::COMPUTE_SHADER, S::FRAGMENT_SHADER);
    let chaining = img_barrier(ATTACHMENT + 50, vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL, S::ALL_TRANSFER, S::FRAGMENT_SHADER);
    let ok_cmds = vec![
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::Barrier(vec![b]),
        Command::Barrier(vec![non_chain]),
        Command::Barrier(vec![k]),
    ];
    assert!(super::narrow::covering_dst_stages_for(&ok_cmds, 1, &b, true, |_, _| true, |_| false, None).is_some());
    let blocked_cmds = vec![
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::Barrier(vec![b]),
        Command::Barrier(vec![chaining]),
        Command::Barrier(vec![k]),
    ];
    assert!(super::narrow::covering_dst_stages_for(&blocked_cmds, 1, &b, true, |_, _| true, |_| false, None).is_none());

    // An intermediate non-covering barrier clearing b's source domain prevents total drop.
    let clear_compute = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER | S::DRAW_INDIRECT,
        src_access: A::SHADER_STORAGE_WRITE,
        dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
    };
    let b_wide = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER | S::ALL_TRANSFER,
        dst_stage: S::FRAGMENT_SHADER,
        src_access: A::MEMORY_WRITE,
        dst_access: A::SHADER_SAMPLED_READ,
    };
    let k_wide = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER | S::ALL_TRANSFER,
        dst_stage: S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER,
        src_access: A::MEMORY_WRITE,
        dst_access: A::MEMORY_READ | A::MEMORY_WRITE,
    };
    let clears_src_cmds = vec![
        Command::Barrier(vec![b_wide]),
        Command::Barrier(vec![clear_compute]),
        Command::Barrier(vec![k_wide]),
    ];
    assert!(super::narrow::covering_dst_stages_for(&clears_src_cmds, 0, &b_wide, true, |_, _| true, |_| false, None).is_none());
}

#[test]
fn elide_drops_same_layout_image_covered_by_global_barrier() {
    let global = Barrier::MemoryScoped {
        src_stage: S::COMPUTE_SHADER,
        dst_stage: S::FRAGMENT_SHADER,
        src_access: A::MEMORY_WRITE,
        dst_access: A::MEMORY_READ,
    };
    let same_img = img_barrier(
        ATTACHMENT + 50,
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::GENERAL,
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER,
    );
    let diff_img = img_barrier(
        ATTACHMENT + 50,
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        S::COMPUTE_SHADER,
        S::FRAGMENT_SHADER,
    );
    // Covered before: same_img dropped; diff_img kept.
    let cmds = vec![
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::Barrier(vec![global]),
        Command::Barrier(vec![same_img]),
        Command::Barrier(vec![diff_img]),
    ];
    let plan = crate::frame_graph::elide::plan(&cmds);
    assert!(plan.keeps(1, 0), "covering global barrier must stay");
    assert!(!plan.keeps(2, 0), "same-layout image covered before must be dropped");
    assert!(plan.keeps(3, 0), "layout-transition image must stay");

    // Covered after: same_img dropped, covering global kept.
    let after_cmds = vec![
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::Barrier(vec![same_img]),
        Command::Barrier(vec![global]),
    ];
    let after_plan = crate::frame_graph::elide::plan(&after_cmds);
    assert!(!after_plan.keeps(1, 0), "same-layout image covered after must be dropped");
    assert!(after_plan.keeps(2, 0), "later covering global barrier must stay");

    // Pass-closing barrier with draw after it pins the same-layout image as anchor.
    let pass_cmds = vec![
        begin(ATTACHMENT, None),
        draw(),
        Command::Barrier(vec![same_img]),
        draw(),
        Command::EndRendering,
        Command::Barrier(vec![global]),
    ];
    let pass_plan = crate::frame_graph::elide::plan(&pass_cmds);
    assert!(pass_plan.keeps(2, 0), "pass-closing barrier with following draw must keep anchor");
}

#[test]
fn hb_wave18d_stress_fuzz_with_images_and_state() {
    let mut rng = Rng(0x0018_d0de_adbe_ef77);
    let stages = [
        S::NONE,
        S::COMPUTE_SHADER,
        S::ALL_GRAPHICS,
        S::FRAGMENT_SHADER,
        S::VERTEX_SHADER,
        S::ALL_TRANSFER,
        S::DRAW_INDIRECT,
        S::ALL_GRAPHICS | S::COMPUTE_SHADER,
        S::ALL_TRANSFER | S::COMPUTE_SHADER,
        S::ALL_COMMANDS,
    ];
    let img_id = ATTACHMENT + 50;
    for case in 0..10_000u64 {
        let mut commands = Vec::new();
        let mut accesses = Accesses::new();
        let mut targeted = false;
        for _ in 0..10 + rng.below(26) {
            let at = commands.len();
            match rng.below(13) {
                0 => {
                    commands.push(Command::Dispatch { x: 1, y: 1, z: 1 });
                    let res = if rng.below(3) == 0 { img_id } else { rng.below(3) };
                    let write = rng.below(2) == 0;
                    accesses.insert(
                        at,
                        vec![Access {
                            res,
                            write,
                            stage: S::COMPUTE_SHADER,
                            access: if write { A::SHADER_STORAGE_WRITE } else { A::SHADER_STORAGE_READ },
                        }],
                    );
                }
                1 => {
                    commands.push(Command::EndRendering);
                    commands.push(begin(ATTACHMENT + rng.below(2), None));
                    targeted = true;
                }
                2 if targeted => {
                    commands.push(draw());
                    let res = if rng.below(3) == 0 { img_id } else { rng.below(3) };
                    let write = rng.below(2) == 0;
                    accesses.insert(
                        at,
                        vec![Access {
                            res,
                            write,
                            stage: S::FRAGMENT_SHADER,
                            access: if write { A::SHADER_STORAGE_WRITE } else { A::SHADER_SAMPLED_READ },
                        }],
                    );
                }
                3 if targeted => {
                    commands.push(draw_indirect());
                    accesses.insert(
                        at,
                        vec![Access {
                            res: rng.below(3),
                            write: false,
                            stage: S::DRAW_INDIRECT,
                            access: A::INDIRECT_COMMAND_READ,
                        }],
                    );
                }
                4 => {
                    commands.push(copy_buf());
                    let res = if rng.below(3) == 0 { img_id } else { rng.below(3) };
                    let write = rng.below(2) == 0;
                    accesses.insert(
                        at,
                        vec![Access {
                            res,
                            write,
                            stage: S::ALL_TRANSFER,
                            access: if write { A::TRANSFER_WRITE } else { A::TRANSFER_READ },
                        }],
                    );
                }
                5 => {
                    commands.push(Command::EndRendering);
                    targeted = false;
                }
                6 => {
                    // Burst of pure state commands to exercise MAX_DST_LOOKAHEAD.
                    for s in 0..1 + rng.below(5) {
                        commands.push(Command::SetStencilReference(s as u32));
                    }
                }
                7 | 8 => {
                    let to = if rng.below(4) == 0 {
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                    } else {
                        vk::ImageLayout::GENERAL
                    };
                    let img = img_barrier(
                        img_id,
                        vk::ImageLayout::GENERAL,
                        to,
                        rng.pick(&stages),
                        rng.pick(&stages),
                    );
                    if rng.below(3) == 0 {
                        let mem = Barrier::MemoryScoped {
                            src_stage: rng.pick(&stages),
                            dst_stage: rng.pick(&stages),
                            src_access: rng.pick(&[A::MEMORY_WRITE, A::SHADER_STORAGE_WRITE, A::TRANSFER_WRITE, A::NONE]),
                            dst_access: rng.pick(&[A::MEMORY_READ | A::MEMORY_WRITE, A::SHADER_READ, A::INDIRECT_COMMAND_READ, A::NONE]),
                        };
                        commands.push(Command::Barrier(vec![img, mem]));
                    } else {
                        commands.push(Command::Barrier(vec![img]));
                    }
                }
                _ => {
                    let b = if rng.below(5) == 0 {
                        Barrier::Memory {
                            src_access: crate::command::ALL_WRITES,
                            dst_access: crate::command::ALL_READS | crate::command::ALL_WRITES,
                        }
                    } else {
                        Barrier::MemoryScoped {
                            src_stage: rng.pick(&stages),
                            dst_stage: rng.pick(&stages),
                            src_access: rng.pick(&[A::MEMORY_WRITE, A::SHADER_STORAGE_WRITE, A::TRANSFER_WRITE]),
                            dst_access: rng.pick(&[
                                A::MEMORY_READ | A::MEMORY_WRITE,
                                A::SHADER_READ | A::SHADER_WRITE,
                                A::SHADER_READ,
                                A::INDIRECT_COMMAND_READ,
                            ]),
                        }
                    };
                    commands.push(Command::Barrier(vec![b]));
                }
            }
        }
        let baseline = issue(&commands, false);
        let opt = super::hb::issue_narrowed_strict(&commands, true, true, true, true, false);
        let dropped = lost(&baseline, &opt, &accesses);
        if !dropped.is_empty() {
            let dump: String = commands
                .iter()
                .enumerate()
                .map(|(i, c)| format!("{i}: {}", fmt_cmd(c)))
                .collect::<Vec<_>>()
                .join("\n");
            panic!("Wave 18-D fuzz case {case}: lost {dropped:?}\n{dump}");
        }
    }
}
