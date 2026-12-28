//! CPU proofs of the vertex-draw clamp: the rule on edge records (the b11 hair-blur record
//! included), the compiled shader through the simulator against the rule, `spirv-val`, the GLSL
//! being the embedded module, and the plan / redirects of `vkCmdDraw[Indexed]Indirect[Count]`.

use std::process::Command as Process;

use ash::vk;
use ash::vk::Handle as _;

use super::draw::{DEFAULT_DRAW_MAX, GLSL, SPIRV, clamp_draw, parse_max, push_bytes, total};
use super::gpu::Replay;
use super::sim::{Memory, run};
use super::*;
use crate::stream::Command;

const CAP: u64 = DEFAULT_DRAW_MAX;
/// The record of b11's hung draw (`VS_TiledHairBlur` + `PS_SingleDrawBlurLow`, `list #2 cmd 76`).
const B11: [u32; 4] = [4_293_655_596, 1, 0, 0];

fn draw_records() -> Vec<Vec<u32>> {
    let mut v: Vec<Vec<u32>> = vec![
        B11.to_vec(),
        vec![0, 0, 0, 0],
        vec![6, 1, 0, 0],
        vec![3, 1000, 12, 7],
        vec![1 << 26, 1, 5, 0],
        vec![(1 << 26) + 1, 1, 0, 0],
        vec![1 << 13, 1 << 13, 0, 0],
        vec![(1 << 13) + 1, 1 << 13, 0, 0],
        vec![0x7fff_ffff, 0, 0, 0],
        vec![0, 0x8000_0000, 0, 0],
        vec![0x8000_0000, 0, 0, 0],
        vec![u32::MAX, u32::MAX, u32::MAX, u32::MAX],
        vec![1, 0x7fff_ffff, 0, 0],
        vec![12, 1, 0xffff_fff0, 3],
    ];
    // Pseudo-random words, a few of them small.
    let mut s = 0x1234_5678_u32;
    for i in 0..40 {
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let (a, b, c, d) = (next(), next(), next(), next());
        v.push(if i % 3 == 0 { vec![a & 0xffff, b & 0x3ff, c, d] } else { vec![a, b, c, d] });
    }
    v
}

#[test]
fn the_b11_hair_blur_record_is_zeroed() {
    assert_eq!(clamp_draw(&B11, total(CAP)), (vec![0; 4], Verdict::Zeroed));
    // The high-bit rule stands without a cap.
    assert_eq!(clamp_draw(&B11, total(0)).1, Verdict::Zeroed);
    let mut indexed = B11.to_vec();
    indexed.push(9);
    assert_eq!(clamp_draw(&indexed, total(CAP)), (vec![0; 5], Verdict::Zeroed));
}

#[test]
fn the_rule_on_edge_records() {
    let kept = |r: &[u32]| clamp_draw(r, total(CAP)).1 == Verdict::Kept;
    assert!(kept(&[0, 0, 0, 0]));
    assert!(kept(&[6, 1, 0, 0]));
    assert!(kept(&[1 << 26, 1, 0, 0]), "the cap itself passes");
    assert!(!kept(&[(1 << 26) + 1, 1, 0, 0]));
    assert!(kept(&[1 << 13, 1 << 13, 0, 0]));
    assert!(!kept(&[(1 << 13) + 1, 1 << 13, 0, 0]));
    assert!(kept(&[0x7fff_ffff, 0, 0, 0]), "no instances: draws nothing, kept");
    assert!(!kept(&[0, 0x8000_0000, 0, 0]), "high bit in either count");
    // firstVertex/firstIndex/vertexOffset/firstInstance are not judged.
    assert!(kept(&[12, 1, 0xffff_fff0, 0xffff_ffff, 0x8000_0000]));
    // No cap: only the high bit.
    assert!(clamp_draw(&[0x7fff_ffff, 0x7fff_ffff, 0, 0], total(0)).1 == Verdict::Kept);
}

#[test]
fn the_switch_parses_with_zero_as_no_cap() {
    assert_eq!(parse_max(None), DEFAULT_DRAW_MAX);
    assert_eq!(parse_max(Some(" 1000 ")), 1000);
    assert_eq!(parse_max(Some("junk")), DEFAULT_DRAW_MAX);
    assert_eq!(total(parse_max(Some("0"))), u64::MAX);
}

/// Runs the draw shader over `records` (all `words` long), with an optional count word
/// `(live, max_count)`. Returns the ring records, the stats slot and the copied count.
fn gpu(records: &[Vec<u32>], words: u32, cap: u64, count: Option<u32>) -> (Vec<Vec<u32>>, Vec<u32>, u32) {
    let n = records.len() as u32;
    let flat: Vec<u32> = records.iter().flatten().copied().collect();
    let mut mem = Memory::default();
    // A word past the last record: the shader must not copy it.
    let mut src = flat.clone();
    src.push(0xdead_beef);
    mem.add(0x1000_0000, src);
    mem.add(0x2000_0000, vec![0xAAAA_AAAA; flat.len() + 1]);
    mem.add(0x3000_0000, vec![0; 20]);
    let (cs, cd) = match count {
        Some(live) => {
            mem.add(0x4000_0000, vec![live]);
            mem.add(0x5000_0000, vec![0xAAAA_AAAA]);
            (0x4000_0000, 0x5000_0000)
        }
        None => (0, 0),
    };
    let push = push_bytes(0x1000_0000, 0x2000_0000, cs, cd, 0x3000_0000, n, words, total(cap));
    for gid in 0..n.div_ceil(64) * 64 {
        run(SPIRV, &push, &mut mem, gid);
    }
    let out = mem.words(0x2000_0000);
    assert_eq!(out[flat.len()], 0xAAAA_AAAA, "wrote past the last record");
    let out = out[..flat.len()].chunks(words as usize).map(<[u32]>::to_vec).collect();
    let cnt = if count.is_some() { mem.words(0x5000_0000)[0] } else { 0 };
    (out, mem.words(0x3000_0000).to_vec(), cnt)
}

#[test]
fn the_compiled_shader_matches_the_rule_on_draw_and_indexed_records() {
    for words in [DRAW_WORDS, INDEXED_WORDS] {
        for cap in [CAP, 0, 1000] {
            let records: Vec<Vec<u32>> = draw_records()
                .into_iter()
                .map(|mut r| {
                    r.resize(words as usize, 0x5eed_0000 + r[0] % 7);
                    r
                })
                .collect();
            let (out, stats, _) = gpu(&records, words, cap, None);
            let mut zeroed = 0;
            let mut absurd = 0;
            let mut first_zeroed = Vec::new();
            for (i, (r, o)) in records.iter().zip(&out).enumerate() {
                let (want, verdict) = clamp_draw(r, total(cap));
                assert_eq!(o, &want, "words {words} cap {cap} record {i} {r:x?}");
                if verdict == Verdict::Zeroed {
                    zeroed += 1;
                    absurd += u32::from((r[0] | r[1]) & 0x8000_0000 != 0);
                    if first_zeroed.len() < 4 {
                        first_zeroed.push(i);
                    }
                }
            }
            assert_eq!([stats[0], stats[1], stats[2], stats[3]], [absurd, zeroed, 0, zeroed], "words {words} cap {cap}");
            // Samples: count, instances, first, index (order of the atomics = record order in the
            // simulator, which runs invocations one after another).
            for (k, &i) in first_zeroed.iter().enumerate() {
                let s = &stats[4 + 4 * k..8 + 4 * k];
                assert_eq!(s, [records[i][0], records[i][1], records[i][2], i as u32]);
            }
        }
    }
    // The b11 record alone: zeroed, one absurd.
    let (out, stats, _) = gpu(&[B11.to_vec()], DRAW_WORDS, CAP, None);
    assert_eq!(out, vec![vec![0; 4]]);
    assert_eq!(&stats[..4], &[1, 1, 0, 1]);
}

#[test]
fn a_draw_count_word_is_cut_to_max_count_and_records_past_it_are_untouched() {
    let records = vec![vec![3, 1, 0, 0, 0], B11.iter().copied().chain([0]).collect(), vec![9, 9, 9, 9, 9]];
    let (out, stats, cnt) = gpu(&records, INDEXED_WORDS, CAP, Some(2));
    assert_eq!(cnt, 2);
    assert_eq!(out[0], records[0]);
    assert_eq!(out[1], vec![0; 5]);
    assert_eq!(out[2], vec![0xAAAA_AAAA; 5], "past the live count: not written");
    assert_eq!(stats[2], 0);
    let (_, stats, cnt) = gpu(&records, INDEXED_WORDS, CAP, Some(7));
    assert_eq!((cnt, stats[2]), (3, 1), "a count over max_count is cut and counted");
}

fn spirv_val(words: &[u32]) -> Option<bool> {
    let path = std::env::temp_dir().join(format!("victory-clamp-draw-{}.spv", std::process::id()));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&path, bytes).ok()?;
    let out = Process::new("spirv-val").args(["--target-env", "vulkan1.2"]).arg(&path).output().ok();
    let _ = std::fs::remove_file(path);
    out.map(|o| o.status.success())
}

#[test]
fn the_draw_shader_passes_spirv_val() {
    if let Some(ok) = spirv_val(SPIRV) {
        assert!(ok, "spirv-val rejected the draw clamp shader");
    }
    assert_eq!(SPIRV[0], 0x0723_0203);
}

#[test]
fn the_embedded_draw_module_is_the_glsl() {
    let dir = std::env::temp_dir();
    let src = dir.join(format!("victory-clamp-draw-{}.comp", std::process::id()));
    let out = dir.join(format!("victory-clamp-draw-{}-b.spv", std::process::id()));
    std::fs::write(&src, GLSL).unwrap();
    let ran = Process::new("glslangValidator").args(["-V", "--target-env", "vulkan1.2"]).arg(&src).arg("-o").arg(&out).output();
    let Ok(ran) = ran else { return };
    assert!(ran.status.success(), "{}", String::from_utf8_lossy(&ran.stdout));
    let bytes = std::fs::read(&out).unwrap();
    let _ = std::fs::remove_file(src);
    let _ = std::fs::remove_file(out);
    let words: Vec<u32> = bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(words, SPIRV, "draw.rs is stale: rebuild SPIRV from GLSL");
}

fn buf(n: u64) -> vk::Buffer {
    vk::Buffer::from_raw(n)
}

fn bind(raw: u64) -> Command {
    Command::BindPipeline {
        point: vk::PipelineBindPoint::GRAPHICS,
        pipeline: vk::Pipeline::from_raw(raw),
        layout: vk::PipelineLayout::null(),
    }
}

#[test]
fn vertex_draws_get_their_own_batch_with_their_record_size_and_consumers() {
    let cmds = vec![
        bind(0x51),
        Command::DrawIndirect { buffer: buf(7), offset: 0xa2fee0, count: 1 },
        Command::DrawMeshTasksIndirect { buffer: buf(7), offset: 0, count: 1 },
        bind(0x52),
        Command::DrawIndexedIndirect { buffer: buf(8), offset: 40, count: 2 },
        Command::DrawIndexedIndirect { buffer: buf(8), offset: 80, count: 1 },
        Command::DrawIndirectCount { buffer: buf(9), offset: 16, count_buffer: buf(10), count_offset: 4, max_count: 3 },
    ];
    let p = plan_with(&cmds, barriers());
    let kinds: Vec<Kind> = p.batches.iter().map(|b| b.kind).collect();
    assert_eq!(kinds, vec![Kind::Mesh, Kind::Draw]);
    let (_, draw) = p.batch_at(1).expect("the draw batch sits at the first vertex draw");
    assert_eq!(draw.kind, Kind::Draw);
    assert_eq!(draw.consumers, vec![0x51, 0x52]);
    assert_eq!(p.batch_at(2).map(|(_, b)| b.kind), Some(Kind::Mesh));
    let by_src: Vec<(u64, u64, u32, u32)> =
        draw.groups.iter().map(|g| (g.src.as_raw(), g.src_offset, g.records, g.words)).collect();
    // The indexed pair touch (40 + 2 * 20 = 80) and line up: one group of 3 records.
    assert!(by_src.contains(&(7, 0xa2fee0, 1, DRAW_WORDS)), "{by_src:?}");
    assert!(by_src.contains(&(8, 40, 3, INDEXED_WORDS)), "{by_src:?}");
    assert!(by_src.contains(&(9, 16, 3, DRAW_WORDS)), "{by_src:?}");
    let counted = draw.groups.iter().find(|g| g.count.is_some()).unwrap();
    assert_eq!(counted.count_dst, (counted.dst + 48).next_multiple_of(16));
    // Ring layout: every group's bytes fit the batch and do not overlap.
    let mut spans: Vec<(u64, u64)> =
        draw.groups.iter().map(|g| (g.dst, g.dst + u64::from(g.records) * u64::from(g.words) * 4)).collect();
    spans.extend(draw.groups.iter().filter(|g| g.count.is_some()).map(|g| (g.count_dst, g.count_dst + 4)));
    spans.sort();
    assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0), "{spans:?}");
    assert!(spans.iter().all(|s| s.1 <= draw.bytes && s.0 % 4 == 0));
    // Redirect offsets inside the merged indexed group.
    let g = draw.groups.iter().find(|g| g.src == buf(8)).unwrap();
    assert_eq!(p.redirect(4).unwrap().dst, g.dst);
    assert_eq!(p.redirect(5).unwrap().dst, g.dst + 40);
}

#[test]
fn records_that_do_not_line_up_are_separate_groups() {
    // 16-byte draw records 8 bytes apart, and a draw and an indexed draw over the same bytes:
    // a record judged at another's word offset would zero the wrong words.
    let cmds = vec![
        Command::DrawIndirect { buffer: buf(7), offset: 0, count: 2 },
        Command::DrawIndirect { buffer: buf(7), offset: 8, count: 1 },
        Command::DrawIndexedIndirect { buffer: buf(7), offset: 0, count: 1 },
    ];
    let p = plan_with(&cmds, barriers());
    assert_eq!(p.batches.len(), 1);
    assert_eq!(p.batches[0].groups.len(), 3);
}

#[test]
fn the_replay_points_vertex_draws_at_the_ring() {
    let cmds = vec![
        Command::DrawIndirect { buffer: buf(7), offset: 0xa2fee0, count: 1 },
        Command::DrawIndexedIndirectCount { buffer: buf(7), offset: 0, count_buffer: buf(9), count_offset: 4, max_count: 2 },
    ];
    let p = plan_with(&cmds, barriers());
    let mut replay = Replay::new(&p);
    assert!(replay.rewrite(0, &cmds[0]).is_none(), "nothing recorded yet");
    let ring = buf(0x50);
    replay.assume(0, 4096, ring);
    let r0 = p.redirect(0).unwrap();
    let want0 = 4096 + r0.dst;
    assert!(matches!(
        replay.rewrite(0, &cmds[0]),
        Some(Command::DrawIndirect { buffer, offset, count: 1 }) if buffer == ring && offset == want0
    ));
    let r1 = p.redirect(1).unwrap();
    let (want1, want_count) = (4096 + r1.dst, 4096 + r1.count_dst.unwrap());
    assert!(matches!(
        replay.rewrite(1, &cmds[1]),
        Some(Command::DrawIndexedIndirectCount { buffer, offset, count_buffer, count_offset, max_count: 2 })
            if buffer == ring && count_buffer == ring && offset == want1 && count_offset == want_count
    ));
}

#[test]
fn vertex_draws_in_a_conditional_block_are_left_alone() {
    let cmds = vec![
        Command::BeginConditional { buffer: buf(3), offset: 0, inverted: false },
        Command::DrawIndirect { buffer: buf(7), offset: 0, count: 1 },
        Command::EndConditional,
    ];
    assert!(plan_with(&cmds, barriers()).is_empty());
}
