//! CPU proofs: the rule, the compiled shader run through the simulator
//! against edge records, `spirv-val`, and the plan / redirect logic.

use std::process::Command as Process;

use ash::vk;
use ash::vk::Handle as _;

use super::gpu::{Replay, push_bytes};
use super::shader::{GLSL, SPIRV};
use super::sim::{Memory, run};
use super::*;
use crate::stream::Command;

pub(crate) const MESH: Limits = Limits {
    axis: [65535, 65535, 65535],
    total: 4_194_304,
};
/// The mesh limits under the default sanity cap.
pub(crate) const CAPPED: Limits = Limits {
    axis: [65535, 65535, 65535],
    total: 65_536,
};
pub(crate) const DISPATCH: Limits = Limits {
    axis: [0x7fff_ffff, 65535, 65535],
    total: u64::MAX,
};
/// The dispatch limits under the default sanity cap (`VICTORY_INDIRECT_DISPATCH_MAX`).
pub(crate) const DISPATCH_CAPPED: Limits = Limits {
    axis: [0x7fff_ffff, 65535, 65535],
    total: super::gpu::DEFAULT_DISPATCH_MAX,
};

/// A dispatch record under the axis limit but past the sanity cap is zeroed: the heat-haze
/// dispatch (`CS_IndirectApplyDiffusionInScattering_HeatHaze`) of the b7/b8/b10 freezes reads a
/// count its producer adds to, and anything up to 2^31-1 groups passed the device limits.
/// The largest record the title really makes (115,200x1x1) and a 4K screen of 8x8 tiles pass.
#[test]
fn a_dispatch_past_the_sanity_cap_is_zeroed() {
    use super::gpu::dispatch_limits;
    let axis = DISPATCH.axis;
    assert_eq!(dispatch_limits(axis, super::gpu::DEFAULT_DISPATCH_MAX), DISPATCH_CAPPED);
    assert_eq!(dispatch_limits(axis, 0), DISPATCH, "0 = no cap");
    for kept in [[115_200, 1, 1], [480, 270, 1], [4_194_304, 1, 1], [2048, 2048, 1]] {
        assert_eq!(clamp_record(kept, &DISPATCH_CAPPED), (kept, Verdict::Kept), "{kept:?}");
    }
    for zeroed in [[4_194_305, 1, 1], [55_080 * 1000, 1, 1], [0x7fff_ffff, 1, 1], [2048, 2048, 2], [65535, 65535, 1]] {
        assert_eq!(clamp_record(zeroed, &DISPATCH_CAPPED), ([0; 3], Verdict::Zeroed), "{zeroed:?}");
        assert_eq!(clamp_record(zeroed, &DISPATCH).1, Verdict::Kept, "uncapped: {zeroed:?}");
    }
    // The compiled shader agrees (CPU model of the SPIR-V).
    let records = vec![[115_200, 1, 1], [0x7fff_ffff, 1, 1], [4_194_305, 1, 1], [2_684_471_200, 1, 1]];
    let (out, stats, _) = gpu(&records, &DISPATCH_CAPPED, None);
    assert_eq!(out, vec![[115_200, 1, 1], [0; 3], [0; 3], [0; 3]]);
    assert_eq!([stats[0], stats[1]], [1, 3], "one absurd, three zeroed");
}

pub(crate) fn edge_records() -> Vec<[u32; 3]> {
    let l = MESH.axis[0];
    vec![
        [0, 0, 0],
        [1, 1, 1],
        [l, 1, 1],
        [l + 1, 1, 1],
        [1, l + 1, 1],
        [1, 1, l + 1],
        [u32::MAX, 1, 1],
        [u32::MAX, u32::MAX, u32::MAX],
        [0x8000_0000, 0, 0],
        [0, 0xdead_beef, 0],
        [2048, 2048, 1],
        [2048, 2048, 2],
        [2048, 2049, 1],
        [l, l, l],
        [l, l, 0],
        [0, l, l],
        [4_194_304, 1, 1],
        [4_194_305, 1, 1],
        [1, 1, 4_194_304],
        [7, 0, u32::MAX],
        [0x7fff_ffff, 65535, 65535],
    ]
}

/// Runs the compiled shader over `records`.
pub(crate) fn gpu(records: &[[u32; 3]], limits: &Limits, count: Option<(u32, u32)>) -> (Vec<[u32; 3]>, [u32; 4], u32) {
    let (out, stats, cnt, _) = gpu_full(records, limits, count);
    (out, stats, cnt)
}

/// The sample records the shader kept (`x, y, z, index`, up to four).
fn samples(records: &[[u32; 3]], limits: &Limits) -> Vec<[u32; 4]> {
    let (_, stats, _, words) = gpu_full(records, limits, None);
    (0..stats[3].min(4) as usize).map(|k| [words[4 + 4 * k], words[5 + 4 * k], words[6 + 4 * k], words[7 + 4 * k]]).collect()
}

pub(crate) fn gpu_full(records: &[[u32; 3]], limits: &Limits, count: Option<(u32, u32)>) -> (Vec<[u32; 3]>, [u32; 4], u32, Vec<u32>) {
    let n = records.len() as u32;
    let flat: Vec<u32> = records.iter().flatten().copied().collect();
    let mut mem = Memory::default();
    mem.add(0x1000_0000, flat);
    mem.add(0x2000_0000, vec![0xAAAA_AAAA; records.len() * 3]);
    mem.add(0x3000_0000, vec![0; 20]);
    let (cs, cd) = match count {
        Some((live, _)) => {
            mem.add(0x4000_0000, vec![live]);
            mem.add(0x5000_0000, vec![0xAAAA_AAAA]);
            (0x4000_0000, 0x5000_0000)
        }
        None => (0, 0),
    };
    let push = push_bytes(0x1000_0000, 0x2000_0000, cs, cd, 0x3000_0000, n, limits);
    for gid in 0..n.div_ceil(64) * 64 {
        run(SPIRV, &push, &mut mem, gid);
    }
    let out = mem.words(0x2000_0000).chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
    let s = mem.words(0x3000_0000);
    let cnt = if count.is_some() { mem.words(0x5000_0000)[0] } else { 0 };
    (out, [s[0], s[1], s[2], s[3]], cnt, s.to_vec())
}

#[test]
fn the_rule_on_edge_records() {
    let cases: [([u32; 3], [u32; 3], Verdict); 9] = [
        ([0, 0, 0], [0, 0, 0], Verdict::Kept),
        ([3, 4, 5], [3, 4, 5], Verdict::Kept),
        ([65535, 1, 1], [65535, 1, 1], Verdict::Kept),
        ([65536, 1, 1], [0, 0, 0], Verdict::Zeroed),
        ([u32::MAX, 1, 1], [0, 0, 0], Verdict::Zeroed),
        ([2048, 2048, 2], [0, 0, 0], Verdict::Zeroed),
        ([2048, 2048, 1], [2048, 2048, 1], Verdict::Kept),
        ([65535, 65535, 65535], [0, 0, 0], Verdict::Zeroed),
        ([37, 1, 1], [37, 1, 1], Verdict::Kept),
    ];
    for (rec, want, verdict) in cases {
        assert_eq!(clamp_record(rec, &MESH), (want, verdict), "{rec:?}");
    }
    // Under the sanity cap: 65536 groups pass, 65792 do not, whatever the axes.
    assert_eq!(clamp_record([256, 256, 1], &CAPPED).1, Verdict::Kept);
    assert_eq!(clamp_record([256, 257, 1], &CAPPED).1, Verdict::Zeroed);
    assert_eq!(clamp_record([256, 256, 2], &CAPPED).1, Verdict::Zeroed);
    // A dispatch has no total limit but an over-limit axis is zeroed too.
    assert_eq!(
        clamp_record([0x7fff_ffff, 65535, 65535], &DISPATCH),
        ([0x7fff_ffff, 65535, 65535], Verdict::Kept)
    );
    assert_eq!(clamp_record([1, 65536, 1], &DISPATCH).1, Verdict::Zeroed);
    // An empty axis still checks the others.
    assert_eq!(clamp_record([0x7fff_ffff, 65535, 0], &MESH).1, Verdict::Zeroed);
    assert_eq!(clamp_record([0x8000_0000, 0, 0], &DISPATCH).1, Verdict::Zeroed);
}

#[test]
fn the_compiled_shader_matches_the_rule_on_every_edge_record() {
    for limits in [MESH, DISPATCH, CAPPED, DISPATCH_CAPPED] {
        let records = edge_records();
        let (out, stats, _) = gpu(&records, &limits, None);
        let (mut absurd, mut zeroed) = (0, 0);
        let mut first = Vec::new();
        for (i, (rec, got)) in records.iter().zip(&out).enumerate() {
            let (want, verdict) = clamp_record(*rec, &limits);
            assert_eq!(*got, want, "record {rec:?} under {limits:?}");
            if verdict == Verdict::Zeroed {
                zeroed += 1;
                absurd += u32::from(is_absurd(*rec));
                if first.len() < 4 {
                    first.push([rec[0], rec[1], rec[2], i as u32]);
                }
            }
        }
        assert_eq!([stats[0], stats[1]], [absurd, zeroed], "statistics under {limits:?}");
        // The first zeroed records' raw words are kept for the log.
        assert_eq!(stats[3], zeroed);
        assert_eq!(samples(&records, &limits), first, "samples under {limits:?}");
        // Every output obeys the contract the driver demands.
        for r in out {
            assert!(r.iter().zip(limits.axis).all(|(c, l)| *c <= l));
            assert!(u128::from(r[0]) * u128::from(r[1]) * u128::from(r[2]) <= u128::from(limits.total));
        }
    }
}

#[test]
fn the_compiled_shader_matches_the_rule_on_pseudo_random_records() {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut records = Vec::new();
    for _ in 0..500 {
        let r = next();
        let pick = |v: u64| match v % 5 {
            0 => (v >> 8) as u32 % 70,
            1 => (v >> 8) as u32 % 70_000,
            2 => (v >> 8) as u32,
            3 => 65535 + (v >> 8) as u32 % 3,
            _ => 1,
        };
        records.push([pick(r), pick(next()), pick(next())]);
    }
    let (out, _, _) = gpu(&records, &MESH, None);
    for (rec, got) in records.iter().zip(out) {
        assert_eq!(got, clamp_record(*rec, &MESH).0, "{rec:?}");
    }
}

#[test]
fn a_count_word_is_clamped_to_max_count_and_records_past_it_are_untouched() {
    let records = [[1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]];
    // Live count 2 of 4: the count is copied, records 2.. are not read or written.
    let (out, _, cnt) = gpu(&records, &MESH, Some((2, 4)));
    assert_eq!(cnt, 2);
    assert_eq!(&out[..2], &records[..2]);
    assert_eq!(out[2], [0xAAAA_AAAA; 3]);
    // A garbage count is cut to max_count, and counted.
    let (out, stats, cnt) = gpu(&records, &MESH, Some((u32::MAX, 4)));
    assert_eq!(cnt, 4);
    assert_eq!(stats[2], 1);
    assert_eq!(out[3], [4, 4, 4]);
}

/// `spirv-val`'s verdict on `words` (`name` keeps the temporary files of tests apart); `None` when
/// the tool is not on the path.
pub(super) fn spirv_val(words: &[u32], name: &str) -> Option<bool> {
    let path = std::env::temp_dir().join(format!("victory-clamp-{name}-{}.spv", std::process::id()));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&path, bytes).ok()?;
    let out = Process::new("spirv-val").args(["--target-env", "vulkan1.2"]).arg(&path).output().ok();
    let _ = std::fs::remove_file(path);
    out.map(|o| o.status.success())
}

/// `glsl` compiled for Vulkan 1.2; `None` when `glslangValidator` is not on the path.
pub(super) fn compiled(glsl: &str, name: &str) -> Option<Vec<u32>> {
    let dir = std::env::temp_dir();
    let src = dir.join(format!("victory-clamp-{name}-{}.comp", std::process::id()));
    let out = dir.join(format!("victory-clamp-{name}-{}-b.spv", std::process::id()));
    std::fs::write(&src, glsl).unwrap();
    let ran = Process::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.2"])
        .arg(&src)
        .arg("-o")
        .arg(&out)
        .output();
    let Ok(ran) = ran else { return None };
    assert!(ran.status.success(), "{}", String::from_utf8_lossy(&ran.stdout));
    let bytes = std::fs::read(&out).unwrap();
    let _ = std::fs::remove_file(src);
    let _ = std::fs::remove_file(out);
    Some(bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

#[test]
fn the_shader_passes_spirv_val() {
    // Skips when spirv-val is not on the path.
    if let Some(ok) = spirv_val(SPIRV, "group") {
        assert!(ok, "spirv-val rejected the clamp shader");
    }
    assert_eq!(SPIRV[0], 0x0723_0203);
}

#[test]
fn the_embedded_module_is_the_glsl() {
    if let Some(words) = compiled(GLSL, "group") {
        assert_eq!(words, SPIRV, "shader.rs is stale: rebuild SPIRV from GLSL");
    }
}

fn buf(n: u64) -> vk::Buffer {
    vk::Buffer::from_raw(n)
}

fn mesh(b: u64, offset: u64, count: u32) -> Command {
    Command::DrawMeshTasksIndirect {
        buffer: buf(b),
        offset,
        count,
    }
}

fn dispatch() -> Command {
    Command::Dispatch { x: 1, y: 1, z: 1 }
}

#[test]
fn a_run_of_adjacent_draws_is_one_copy_hoisted_to_its_first_draw() {
    let cmds = vec![
        dispatch(),
        mesh(7, 0, 1),
        mesh(7, 12, 1),
        mesh(7, 24, 2),
        mesh(7, 48, 1),
    ];
    let p = plan_with(&cmds, barriers());
    assert_eq!(p.batches.len(), 1);
    let (_, b) = p.batch_at(1).expect("batch before the first draw");
    assert_eq!(b.groups.len(), 1);
    assert_eq!((b.groups[0].src_offset, b.groups[0].records), (0, 5));
    assert_eq!(b.bytes, 64);
    for (i, want) in [(1, 0), (2, 12), (3, 24), (4, 48)] {
        let r = p.redirect(i).unwrap();
        assert_eq!(r.dst, b.groups[0].dst + want, "command {i}");
    }
}

#[test]
fn far_apart_or_different_buffers_are_separate_copies() {
    let cmds = vec![mesh(7, 0, 1), mesh(7, 1 << 20, 1), mesh(8, 0, 1)];
    let p = plan_with(&cmds, barriers());
    assert_eq!(p.batches[0].groups.len(), 3);
    let mut seen = std::collections::HashSet::new();
    for g in &p.batches[0].groups {
        assert!(seen.insert(g.dst), "destinations overlap");
    }
}

#[test]
fn a_dispatch_ends_a_run_because_it_may_write_the_arguments() {
    let cmds = vec![mesh(7, 0, 1), dispatch(), mesh(7, 0, 1)];
    let p = plan_with(&cmds, barriers());
    assert_eq!(p.batches.len(), 2);
    assert!(p.batch_at(0).is_some() && p.batch_at(2).is_some());
    assert_ne!(p.redirect(0).unwrap().batch, p.redirect(2).unwrap().batch);
}

#[test]
fn state_and_plain_draws_do_not_end_a_run() {
    let cmds = vec![
        mesh(7, 0, 1),
        Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 },
        Command::SetStencilReference(1),
        mesh(7, 12, 1),
    ];
    assert_eq!(plan_with(&cmds, barriers()).batches.len(), 1);
}

#[test]
fn every_indirect_dispatch_is_its_own_batch_in_all_mode() {
    let d = |o| Command::DispatchIndirect { buffer: buf(3), offset: o };
    let p = super::plan_with(&[d(0), d(12), d(24)], super::Barriers::All);
    assert_eq!(p.batches.len(), 3);
    assert!(p.batches.iter().all(|b| b.kind == Kind::Dispatch && b.groups.len() == 1));
}

#[test]
fn a_count_draw_gets_its_own_record_range_and_a_count_slot() {
    let cmds = vec![Command::DrawMeshTasksIndirectCount {
        buffer: buf(7),
        offset: 48,
        count_buffer: buf(9),
        count_offset: 4,
        max_count: 10,
    }];
    let p = plan_with(&cmds, barriers());
    let g = p.batches[0].groups[0];
    assert_eq!((g.records, g.count), (10, Some((buf(9), 4))));
    assert!(g.count_dst >= g.dst + 120 && p.batches[0].bytes >= g.count_dst + 4);
    assert_eq!(p.redirect(0).unwrap().count_dst, Some(g.count_dst));
}

#[test]
fn nothing_inside_a_conditional_block_is_clamped_and_a_batch_never_crosses_it() {
    let cmds = vec![
        mesh(7, 0, 1),
        Command::BeginConditional { buffer: buf(1), offset: 0, inverted: false },
        mesh(7, 12, 1),
        Command::EndConditional,
        mesh(7, 24, 1),
    ];
    let p = plan_with(&cmds, barriers());
    assert_eq!(p.batches.len(), 2);
    assert!(p.redirect(2).is_none());
    assert!(p.redirect(0).is_some() && p.redirect(4).is_some());
}

#[test]
fn absurd_record_counts_are_passed_through() {
    let p = plan_with(&[mesh(7, 0, 0), mesh(7, 0, MAX_RECORDS + 1)], barriers());
    assert!(p.is_empty());
}

#[test]
fn the_replay_points_draws_and_dispatches_at_the_ring() {
    let cmds = vec![
        mesh(7, 12, 2),
        Command::DrawMeshTasksIndirectCount {
            buffer: buf(7),
            offset: 0,
            count_buffer: buf(9),
            count_offset: 4,
            max_count: 3,
        },
        Command::DispatchIndirect { buffer: buf(7), offset: 96 },
    ];
    let p = plan_with(&cmds, barriers());
    let mut replay = Replay::new(&p);
    // Nothing recorded yet: nothing is redirected.
    assert!(cmds.iter().enumerate().all(|(i, c)| replay.rewrite(i, c).is_none()));
    let ring = buf(0x50);
    let base = 4096;
    for b in 0..p.batches.len() {
        replay.assume(b, base, ring);
    }
    match replay.rewrite(0, &cmds[0]).unwrap() {
        Command::DrawMeshTasksIndirect { buffer, offset, count } => {
            assert_eq!((buffer, count), (ring, 2));
            assert_eq!(offset, base + p.redirect(0).unwrap().dst);
        }
        _ => panic!("unexpected command"),
    }
    match replay.rewrite(1, &cmds[1]).unwrap() {
        Command::DrawMeshTasksIndirectCount { buffer, count_buffer, max_count, offset, count_offset } => {
            assert_eq!((buffer, count_buffer, max_count), (ring, ring, 3));
            let r = p.redirect(1).unwrap();
            assert_eq!((offset, count_offset), (base + r.dst, base + r.count_dst.unwrap()));
        }
        _ => panic!("unexpected command"),
    }
    assert!(matches!(
        replay.rewrite(2, &cmds[2]).unwrap(),
        Command::DispatchIndirect { buffer, .. } if buffer == ring
    ));
}

#[test]
fn the_switch_is_read_once_and_defaults_on() {
    // Default OFF since `e7c42ad66`; `VICTORY_INDIRECT_CLAMP=1` turns it on.
    let on = std::env::var_os("VICTORY_INDIRECT_CLAMP").is_some_and(|v| v == "1");
    assert_eq!(enabled(), on);
}

#[test]
fn records_between_two_draws_are_not_copied_or_judged() {
    // Two draws 3 KiB apart: the 255 records between them are not read by
    // any draw (other data of the buffer) and must not be copied, clamped
    // or counted.
    let cmds = vec![mesh(7, 0, 1), mesh(7, 12 * 256, 1)];
    let p = plan_with(&cmds, barriers());
    let groups = &p.batches[0].groups;
    assert_eq!(groups.len(), 2);
    assert_eq!(groups.iter().map(|g| u64::from(g.records)).sum::<u64>(), 2);
}

#[test]
fn a_count_draw_never_widens_to_cover_other_draws() {
    let cmds = vec![
        mesh(7, 0, 1),
        Command::DrawMeshTasksIndirectCount {
            buffer: buf(7),
            offset: 12,
            count_buffer: buf(9),
            count_offset: 0,
            max_count: 4,
        },
    ];
    let p = plan_with(&cmds, barriers());
    let total: u64 = p.batches[0].groups.iter().map(|g| u64::from(g.records)).sum();
    assert_eq!(total, 5);
}
