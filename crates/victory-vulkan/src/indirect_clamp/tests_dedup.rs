//! Tests for `VICTORY_CLAMP_DEDUP`: cache matching, conservative invalidation,
//! ring-generation wrap safety, and happens-before proof using the same stage/access
//! expansion rules as `title_barrier::hb`.

use ash::vk::{self, AccessFlags2 as A, Handle as _, PipelineStageFlags2 as S};

use super::ahead::POST;
use super::dedup::{Cache, RingCursor, match_group};
use super::precise::{DispatchHint, Record, WriteSet};
use super::{Group, Kind};
use crate::command::Barrier;
use crate::frame_graph::stages::{expand_access, expand_stages, logically_earlier, logically_later};
use crate::stream::Command;

fn grp(buf: u64, off: u64, records: u32, words: u32, count: Option<(u64, u64)>, rec: Option<Record>) -> Group {
    Group {
        src: vk::Buffer::from_raw(buf),
        src_offset: off,
        records,
        words,
        count: count.map(|(b, o)| (vk::Buffer::from_raw(b), o)),
        dst: 0,
        count_dst: 0,
        record: rec,
    }
}

fn known_dispatch(writes: &[(u64, u64)]) -> [Command; 2] {
    [
        Command::DispatchHint(DispatchHint {
            writes: WriteSet::Known(writes.into()),
            args: None,
            args_in_uav: true,
            access: None,
        }),
        Command::Dispatch { x: 1, y: 1, z: 1 },
    ]
}

fn heap_dispatch(writes: &[(u64, u64)]) -> [Command; 2] {
    [
        Command::DispatchHint(DispatchHint {
            writes: WriteSet::Heap(writes.into()),
            args: None,
            args_in_uav: true,
            access: None,
        }),
        Command::Dispatch { x: 1, y: 1, z: 1 },
    ]
}

fn bind_cs(p: u64) -> Command {
    Command::BindPipeline {
        point: vk::PipelineBindPoint::COMPUTE,
        pipeline: vk::Pipeline::from_raw(p),
        layout: vk::PipelineLayout::from_raw(1),
    }
}

fn bind_gfx(p: u64) -> Command {
    Command::BindPipeline {
        point: vk::PipelineBindPoint::GRAPHICS,
        pipeline: vk::Pipeline::from_raw(p),
        layout: vk::PipelineLayout::from_raw(1),
    }
}

/// Checks whether a sequence of barriers between `producer` and `consumer` establishes a
/// Vulkan happens-before + visibility chain (identical rule to `title_barrier::hb`).
fn has_hb_chain(
    barriers: &[Barrier],
    prod_stage: S,
    prod_access: A,
    cons_stage: S,
    cons_access: A,
) -> bool {
    let mut exec = expand_stages(prod_stage).unwrap();
    let mut avail = false;
    let mut vis = false;
    let pa = expand_access(prod_access).unwrap();
    let ca = expand_access(cons_access).unwrap();
    let cs = expand_stages(cons_stage).unwrap();
    for b in barriers {
        let Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } = *b else {
            continue;
        };
        let src = expand_stages(src_stage).unwrap();
        let dst = expand_stages(dst_stage).unwrap();
        let sa = expand_access(src_access).unwrap();
        let da = expand_access(dst_access).unwrap();
        if logically_earlier(src).intersects(exec) {
            if !avail && src.intersects(expand_stages(prod_stage).unwrap()) && sa.intersects(pa) {
                avail = true;
            }
            if avail && da.intersects(ca) {
                vis = true;
            }
            exec |= logically_later(dst);
        }
    }
    exec.intersects(cs) && avail && vis
}

#[test]
fn ring_cursor_wrap_safety() {
    let ring = 1000u64;
    let margin = 200u64;

    // Same epoch, no wrap.
    let c = RingCursor { offset: 400, epoch: 0 };
    assert!(c.is_live(0, 100, ring, 200, margin));

    // Same epoch, reserve causes wrap: live only if reserve + margin <= entry_offset.
    assert!(!c.is_live(0, 300, ring, 700, margin));
    assert!(c.is_live(0, 900, ring, 700, margin));

    // Next epoch: live only if offset + reserve + margin <= entry_offset.
    let c1 = RingCursor { offset: 150, epoch: 1 };
    assert!(c1.is_live(0, 500, ring, 100, margin));
    assert!(!c1.is_live(0, 449, ring, 100, margin));
    assert!(c1.is_live(0, 450, ring, 100, margin));

    // Two epochs ahead: never live.
    let c2 = RingCursor { offset: 0, epoch: 2 };
    assert!(!c2.is_live(0, 999, ring, 0, margin));
}

#[test]
fn exact_kind_and_aligned_subrange_matching() {
    let mut cache = Cache::new();
    let rec = Record { at: (0x1000, 48), in_uav: false };
    let parent = grp(1, 0x40, 4, 3, None, Some(rec));
    cache.insert(Kind::Dispatch, &parent, 0x2000, None, 0);

    let h = cache.lookup(Kind::Dispatch, &parent, |_, _| true).unwrap();
    assert_eq!((h.abs_dst, h.abs_count_dst), (0x2000, None));

    // Wrong kind must miss (mesh vs dispatch limits differ).
    assert!(cache.lookup(Kind::Mesh, &parent, |_, _| true).is_none());

    // Aligned sub-range inside parent hits at offset delta.
    let sub = grp(1, 0x40 + 24, 2, 3, None, None);
    let h = cache.lookup(Kind::Dispatch, &sub, |_, _| true).unwrap();
    assert_eq!(h.abs_dst, 0x2000 + 24);

    // Misaligned offset and past-end miss.
    assert!(cache.lookup(Kind::Dispatch, &grp(1, 0x40 + 4, 1, 3, None, None), |_, _| true).is_none());
    assert!(cache.lookup(Kind::Dispatch, &grp(1, 0x40 + 36, 2, 3, None, None), |_, _| true).is_none());

    // Counted group requires exact match and never sub-range matches.
    let counted = grp(2, 0x80, 4, 4, Some((9, 16)), None);
    cache.insert(Kind::Draw, &counted, 0x3000, Some(0x3040), 0);
    let ch = cache.lookup(Kind::Draw, &counted, |_, _| true).unwrap();
    assert_eq!((ch.abs_dst, ch.abs_count_dst), (0x3000, Some(0x3040)));
    assert!(cache.lookup(Kind::Draw, &grp(2, 0x80, 2, 4, Some((9, 16)), None), |_, _| true).is_none());
    assert!(cache.lookup(Kind::Draw, &grp(2, 0x80, 4, 4, None, None), |_, _| true).is_none());
    assert_eq!(match_group(Kind::Dispatch, &parent, Kind::Dispatch, &sub), Some(24));
}

#[test]
fn invalidation_handles_known_heap_unknown_draw_copy_and_conditional() {
    let mut cache = Cache::new();
    let writer = |p: u64| p != 99;
    let g_safe = grp(1, 0, 1, 3, None, Some(Record { at: (0x1000, 12), in_uav: false }));
    let g_uav = grp(2, 0, 1, 3, None, Some(Record { at: (0x2000, 12), in_uav: true }));
    let g_unk = grp(3, 0, 1, 3, None, None);
    let g_cnt = grp(4, 0, 2, 4, Some((9, 0)), Some(Record { at: (0x4000, 32), in_uav: false }));

    let refill = |c: &mut Cache| {
        c.clear();
        c.insert(Kind::Dispatch, &g_safe, 0x100, None, 0);
        c.insert(Kind::Dispatch, &g_uav, 0x200, None, 0);
        c.insert(Kind::Dispatch, &g_unk, 0x300, None, 0);
        c.insert(Kind::Draw, &g_cnt, 0x400, Some(0x420), 0);
    };

    // Barriers and read-only compute pipeline keep everything.
    refill(&mut cache);
    cache.note_work_with(&Command::Barrier(vec![POST]), &writer);
    cache.note_work_with(&bind_cs(99), &writer);
    cache.note_work_with(&Command::Dispatch { x: 1, y: 1, z: 1 }, &writer);
    assert!(cache.lookup(Kind::Dispatch, &g_safe, |_, _| true).is_some());
    assert!(cache.lookup(Kind::Dispatch, &g_uav, |_, _| true).is_some());
    assert!(cache.lookup(Kind::Dispatch, &g_unk, |_, _| true).is_some());
    assert!(cache.lookup(Kind::Draw, &g_cnt, |_, _| true).is_some());

    // Known write overlapping g_safe drops g_safe, g_unk, and counted; keeps g_uav.
    refill(&mut cache);
    cache.note_work_with(&bind_cs(10), &writer);
    for c in known_dispatch(&[(0x1008, 16)]) {
        cache.note_work_with(&c, &writer);
    }
    assert!(cache.lookup(Kind::Dispatch, &g_safe, |_, _| true).is_none());
    assert!(cache.lookup(Kind::Dispatch, &g_uav, |_, _| true).is_some());
    assert!(cache.lookup(Kind::Dispatch, &g_unk, |_, _| true).is_none());
    assert!(cache.lookup(Kind::Draw, &g_cnt, |_, _| true).is_none());

    // Heap write drops in_uav, unknown, counted, and overlapping; keeps disjoint non-UAV.
    refill(&mut cache);
    for c in heap_dispatch(&[(0x9000, 16)]) {
        cache.note_work_with(&c, &writer);
    }
    assert!(cache.lookup(Kind::Dispatch, &g_safe, |_, _| true).is_some());
    assert!(cache.lookup(Kind::Dispatch, &g_uav, |_, _| true).is_none());
    assert!(cache.lookup(Kind::Dispatch, &g_unk, |_, _| true).is_none());
    assert!(cache.lookup(Kind::Draw, &g_cnt, |_, _| true).is_none());

    // Unknown dispatch write clears all.
    refill(&mut cache);
    cache.note_work_with(&Command::Dispatch { x: 1, y: 1, z: 1 }, &writer);
    assert!(cache.lookup(Kind::Dispatch, &g_safe, |_, _| true).is_none());

    // Writing graphics draw clears all; read-only draw keeps all.
    refill(&mut cache);
    cache.note_work_with(&bind_gfx(99), &writer);
    cache.note_work_with(
        &Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 },
        &writer,
    );
    assert!(cache.lookup(Kind::Dispatch, &g_safe, |_, _| true).is_some());
    cache.note_work_with(&bind_gfx(11), &writer);
    cache.note_work_with(
        &Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 },
        &writer,
    );
    assert!(cache.lookup(Kind::Dispatch, &g_safe, |_, _| true).is_none());

    // Conditional rendering clears and disables caching inside the block.
    refill(&mut cache);
    cache.note_work_with(
        &Command::BeginConditional { buffer: vk::Buffer::from_raw(1), offset: 0, inverted: false },
        &writer,
    );
    assert!(cache.lookup(Kind::Dispatch, &g_safe, |_, _| true).is_none());
    cache.insert(Kind::Dispatch, &g_safe, 0x500, None, 0);
    cache.note_work_with(&Command::EndConditional, &writer);
    assert!(cache.lookup(Kind::Dispatch, &g_safe, |_, _| true).is_none());
}

#[test]
fn happens_before_model_proves_dedup_ordering_over_random_streams() {
    // 256 randomized streams with 4 source buffers, known/heap writers, barriers,
    // indirect consumers, and a small wrapping ring (256 B, margin 64 B, 16 B/entry).
    // Verifies: (1) zero stale reads, (2) zero ring-wrap overwrites,
    // (3) every clamp write -> consumer edge has a valid Vulkan HB+visibility chain.
    let mut seed = 0xCAFE_BABE_1337_0001u64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let writer = |p: u64| p != 50;
    let ring_bytes = 256u64;
    let margin = 64u64;
    let entry_bytes = 16u64;
    let mut total_hits = 0u64;
    let mut total_misses = 0u64;

    for _stream in 0..256 {
        let mut cache = Cache::new();
        let mut cur = RingCursor::default();
        let mut src_ver = [0u64; 4];
        // Per ring slot (offset / 16): (src_buf, src_version, write_barrier_index).
        let mut ring_state: Vec<Option<(usize, u64, usize)>> = vec![None; (ring_bytes / entry_bytes) as usize];
        let mut emitted_barriers: Vec<Barrier> = Vec::new();

        for _step in 0..32 {
            match next(5) {
                0 => {
                    let target = next(4) as usize;
                    let addr = (0x10_0000 * (target as u64 + 1), 12);
                    cache.note_work_with(&bind_cs(1), &writer);
                    for c in known_dispatch(&[addr]) {
                        cache.note_work_with(&c, &writer);
                    }
                    src_ver[target] += 1;
                }
                1 => {
                    let direct = next(4) as usize;
                    let addr = (0x10_0000 * (direct as u64 + 1), 12);
                    cache.note_work_with(&bind_cs(2), &writer);
                    for c in heap_dispatch(&[addr]) {
                        cache.note_work_with(&c, &writer);
                    }
                    for (t, v) in src_ver.iter_mut().enumerate() {
                        if t == direct || t % 2 == 1 {
                            *v += 1;
                        }
                    }
                }
                _ => {
                    let target = next(4) as usize;
                    let in_uav = target % 2 == 1;
                    let rec = Record { at: (0x10_0000 * (target as u64 + 1), 12), in_uav };
                    let g = grp(target as u64 + 1, 0, 1, 3, None, Some(rec));
                    let slot_off = if let Some(hit) = cache.lookup(Kind::Dispatch, &g, |egen, edst| {
                        cur.is_live(egen, edst, ring_bytes, entry_bytes, margin)
                    }) {
                        total_hits += 1;
                        hit.abs_dst
                    } else {
                        total_misses += 1;
                        let at = if cur.offset + entry_bytes > ring_bytes {
                            cur.epoch += 1;
                            cur.offset = entry_bytes;
                            0
                        } else {
                            let a = cur.offset;
                            cur.offset += entry_bytes;
                            a
                        };
                        let b_idx = emitted_barriers.len();
                        emitted_barriers.push(POST);
                        ring_state[(at / entry_bytes) as usize] = Some((target, src_ver[target], b_idx));
                        cache.insert(Kind::Dispatch, &g, at, None, cur.epoch);
                        at
                    };

                    let (stored_buf, stored_ver, b_idx) =
                        ring_state[(slot_off / entry_bytes) as usize].expect("ring slot populated");
                    assert_eq!(stored_buf, target, "dedup pointed at wrong buffer");
                    assert_eq!(stored_ver, src_ver[target], "dedup served stale source version");
                    assert!(
                        has_hb_chain(
                            &emitted_barriers[b_idx..],
                            S::COMPUTE_SHADER,
                            A::SHADER_STORAGE_WRITE,
                            S::DRAW_INDIRECT,
                            A::INDIRECT_COMMAND_READ,
                        ),
                        "missing HB+visibility chain for clamp write -> indirect consumer"
                    );
                    // Read-only indirect dispatch keeps cache alive.
                    cache.note_work_with(&bind_cs(50), &writer);
                    cache.note_work_with(
                        &Command::DispatchIndirect { buffer: vk::Buffer::from_raw(target as u64 + 1), offset: 0 },
                        &writer,
                    );
                }
            }
        }
    }
    assert!(total_hits > 0 && total_misses > 0, "expected both hits and misses");
}
