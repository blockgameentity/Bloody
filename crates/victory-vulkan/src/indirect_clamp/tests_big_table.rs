//! Tests for `VICTORY_CLAMP_BIG_TABLE`: validates SPIR-V, checks `glslangValidator`
//! parity when present, and runs mixed `Mesh`/`Dispatch`/`Draw` batches through both
//! `big_table::dispatches` and `table::dispatches(..., false)` via `sim`, comparing
//! ring words, statistics slots, samples, and title memory bit-for-bit.

use ash::vk;
use ash::vk::Handle as _;

use super::big_table::{self, ENTRY_BYTES, ENTRY_WORDS, EntrySpec, MAX_GROUPS, PUSH_BYTES, Rules};
use super::sim::{Memory, Module};
use super::table::{self, Addresses, Rule, Targets};
use super::tests::{CAPPED, DISPATCH_CAPPED, MESH, compiled, spirv_val};
use super::{Batch, Group, Kind, Limits};

const RING: u64 = 0x100_0000_0000;
const STATS_BASE: u64 = 0x200_0000_0000;
const STATS_STRIDE: u64 = 80;
const TABLE: u64 = 0x300_0000_0000;
const BUFFER_WORDS: usize = 4096;
const DRAW_TOTAL: u64 = 1 << 26;

fn address(buffer: vk::Buffer) -> u64 {
    buffer.as_raw() << 32
}

struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }

    fn word(&mut self) -> u32 {
        match self.next(12) {
            0 => 0,
            1 => self.next(70_000) as u32,
            2 => 65_535 + self.next(3) as u32,
            3 => u32::MAX - self.next(3) as u32,
            4 => 0x8000_0000 | self.next(100) as u32,
            5 => 0x7fff_ffff,
            6 => (1 << 13) + self.next(1 << 14) as u32,
            _ => 1 + self.next(40) as u32,
        }
    }
}

fn group(buffer: u64, offset: u64, records: u32, words: u32, count: Option<u64>) -> Group {
    Group {
        src: vk::Buffer::from_raw(buffer),
        src_offset: offset,
        records,
        words,
        count: count.map(|o| (vk::Buffer::from_raw(9), o)),
        dst: 0,
        count_dst: 0,
        record: None,
    }
}

fn layout_batch(kind: Kind, mut groups: Vec<Group>) -> Batch {
    let mut bytes = 0u64;
    for g in &mut groups {
        g.dst = bytes;
        bytes = (bytes + u64::from(g.records) * u64::from(g.words) * 4 + 15) & !15;
        if g.count.is_some() {
            g.count_dst = bytes;
            bytes += 16;
        }
    }
    Batch { start: 0, kind, groups, bytes, consumers: Vec::new(), records: None }
}

fn run_pass_compare(batches: &[Batch], mesh: Limits, dispatch: Limits, draw_total: u64, seed: u64) -> Vec<u32> {
    let mut rng = Xorshift(seed);
    let total_bytes: u64 = batches.iter().map(|b| b.bytes).sum();
    let total_entries: usize = batches.iter().map(|b| b.groups.len()).sum();

    let mut base_mem = Memory::default();
    for handle in 1..=3 {
        base_mem.add(
            address(vk::Buffer::from_raw(handle)),
            (0..BUFFER_WORDS).map(|_| rng.word()).collect(),
        );
    }
    let counts = (0..64)
        .map(|_| if rng.next(4) == 0 { rng.word() } else { rng.next(9) as u32 })
        .collect();
    base_mem.add(address(vk::Buffer::from_raw(9)), counts);
    base_mem.add(RING, vec![0xAAAA_AAAA; (total_bytes as usize / 4) + 8]);
    for i in 0..batches.len() {
        let mut stats = vec![0u32; 20];
        stats[..3].fill(5);
        base_mem.add(STATS_BASE + i as u64 * STATS_STRIDE, stats);
    }

    let old_group = Module::new(super::shader::SPIRV);
    let old_draw = Module::new(super::draw::SPIRV);
    let big_mod = Module::new(super::big_table_shader::SPIRV);

    // Run old per-range shader for every batch in the pass.
    let mut old_mem = base_mem.clone();
    let mut off = 0u64;
    let mut old_groups_sum = 0u32;
    for (bi, batch) in batches.iter().enumerate() {
        let limits = if batch.kind == Kind::Mesh { mesh } else { dispatch };
        let targets = Targets { ring: RING + off, stats: STATS_BASE + bi as u64 * STATS_STRIDE };
        let rule = Rule { limits: &limits, draw_total };
        table::dispatches(batch, targets, rule, false, &mut Addresses::new(address), |push, n| {
            let m = if batch.kind == Kind::Draw { &old_draw } else { &old_group };
            for gid in 0..n * 64 {
                m.run(push, &mut old_mem, gid);
            }
            old_groups_sum += n;
        });
        off += batch.bytes;
    }

    // Run big_table shader for the entire pass in one shot.
    let mut specs = Vec::with_capacity(total_entries);
    let mut off = 0u64;
    for (bi, batch) in batches.iter().enumerate() {
        let stats = STATS_BASE + bi as u64 * STATS_STRIDE;
        for g in &batch.groups {
            specs.push(EntrySpec {
                kind: batch.kind,
                src: g.src,
                src_offset: g.src_offset,
                dst: RING + off + g.dst,
                stats,
                count: g.count,
                count_dst: if g.count.is_some() { RING + off + g.count_dst } else { 0 },
                records: g.records,
                words: g.words,
            });
        }
        off += batch.bytes;
    }
    let mut table_words = vec![0u32; total_entries * ENTRY_WORDS];
    let mut pushes = Vec::new();
    let rules = Rules { mesh, dispatch, draw_total };
    let made = big_table::dispatches(&specs, TABLE, &mut table_words, &rules, &mut Addresses::new(address), |push, n| {
        assert_eq!(push.len() as u32, PUSH_BYTES);
        pushes.push((push.to_vec(), n));
    });
    assert_eq!(made as usize, pushes.len());

    let mut new_mem = base_mem;
    new_mem.add(TABLE, table_words.clone());
    let mut new_groups = Vec::new();
    for (push, n) in &pushes {
        for gid in 0..(*n) * 64 {
            big_mod.run(push, &mut new_mem, gid);
        }
        new_groups.push(*n);
    }

    assert_eq!(old_mem.words(RING), new_mem.words(RING), "ring mismatch seed={seed}");
    for i in 0..batches.len() {
        let s = STATS_BASE + i as u64 * STATS_STRIDE;
        assert_eq!(old_mem.words(s), new_mem.words(s), "stats mismatch batch={i} seed={seed}");
    }
    for handle in [1, 2, 3, 9] {
        let a = address(vk::Buffer::from_raw(handle));
        assert_eq!(old_mem.words(a), new_mem.words(a), "source mutated buf={handle}");
    }
    assert_eq!(old_groups_sum, new_groups.iter().sum::<u32>(), "total workgroups mismatch");
    new_groups
}

#[test]
fn big_table_shader_validates_and_matches_glsl() {
    spirv_val(super::big_table_shader::SPIRV, "big_table_shader");
    if let Some(fresh) = compiled(super::big_table_shader::GLSL, "big_table_shader") {
        assert_eq!(
            super::big_table_shader::SPIRV,
            fresh.as_slice(),
            "big_table_shader::SPIRV out of date with GLSL"
        );
    }
}

#[test]
fn big_table_mixed_pass_more_than_13_slots_runs_in_one_dispatch() {
    let mesh = layout_batch(
        Kind::Mesh,
        (0..6).map(|i| group(1, i * 64, 1 + (i as u32 % 5), 3, (i % 2 == 0).then_some(i * 4))).collect(),
    );
    let disp = layout_batch(
        Kind::Dispatch,
        (0..8).map(|i| group(2, i * 48, 1 + (i as u32 % 4), 3, None)).collect(),
    );
    let draw = layout_batch(
        Kind::Draw,
        (0..6).map(|i| group(3, i * 160, 1 + (i as u32 % 7), if i % 2 == 0 { 4 } else { 5 }, (i % 3 == 0).then_some(32 + i * 4))).collect(),
    );
    let groups = run_pass_compare(&[mesh, disp, draw], MESH.one_dimension(), DISPATCH_CAPPED, DRAW_TOTAL, 0x1234_5678);
    assert_eq!(groups.len(), 1, "20 entries including counted draws fit in one big_table dispatch");
}

#[test]
fn big_table_splits_above_max_groups() {
    let entries: Vec<EntrySpec> = (0..3)
        .map(|i| EntrySpec {
            kind: Kind::Dispatch,
            src: vk::Buffer::from_raw(1),
            src_offset: 0,
            dst: RING + i * 0x1000,
            stats: STATS_BASE,
            count: None,
            count_dst: 0,
            records: 30_000 * 64, // 30,000 groups each -> 90,000 > 65,535
            words: 3,
        })
        .collect();
    let mut table_words = vec![0u32; entries.len() * ENTRY_WORDS];
    let rules = Rules { mesh: MESH, dispatch: DISPATCH_CAPPED, draw_total: DRAW_TOTAL };
    let mut chunks = Vec::new();
    let made = big_table::dispatches(&entries, TABLE, &mut table_words, &rules, &mut Addresses::new(address), |push, n| {
        assert!(n <= MAX_GROUPS);
        let addr = u64::from_le_bytes(push[0..8].try_into().unwrap());
        let count = u32::from_le_bytes(push[8..12].try_into().unwrap());
        chunks.push((addr, count, n));
    });
    assert_eq!(made, 2);
    assert_eq!(chunks, vec![(TABLE, 2, 60_000), (TABLE + 2 * ENTRY_BYTES, 1, 30_000)]);
    // Prefix sums reset per chunk.
    assert_eq!(table_words[11], 30_000);
    assert_eq!(table_words[ENTRY_WORDS + 11], 60_000);
    assert_eq!(table_words[2 * ENTRY_WORDS + 11], 30_000);
}

#[test]
fn big_table_random_passes_match_old_bit_for_bit() {
    let mut rng = Xorshift(0xBEEF_CAFE_0102_0304);
    for case in 0..64u64 {
        let mesh_lim = match case % 3 {
            0 => MESH,
            1 => CAPPED,
            _ => MESH.one_dimension(),
        };
        let n_batches = 1 + rng.next(4) as usize;
        let mut batches = Vec::with_capacity(n_batches);
        for _ in 0..n_batches {
            let kind = match rng.next(3) {
                0 => Kind::Mesh,
                1 => Kind::Dispatch,
                _ => Kind::Draw,
            };
            let n_groups = 1 + rng.next(18) as usize;
            let mut groups = Vec::with_capacity(n_groups);
            for _ in 0..n_groups {
                let buf = 1 + rng.next(3);
                let words = match kind {
                    Kind::Draw => if rng.next(2) == 0 { 4 } else { 5 },
                    _ => 3,
                };
                let records = match rng.next(8) {
                    0 => 1,
                    1 => 64,
                    2 => 65,
                    3 => 128,
                    _ => 1 + rng.next(72) as u32,
                };
                let max_off = (BUFFER_WORDS as u64 - u64::from(records * words) - 16) * 4;
                let off = (rng.next(max_off / 4) * 4).min(max_off);
                let count = (rng.next(4) == 0).then(|| rng.next(40) * 4);
                groups.push(group(buf, off, records, words, count));
            }
            batches.push(layout_batch(kind, groups));
        }
        let disp_lim = if case % 2 == 0 { DISPATCH_CAPPED } else { Limits { axis: [65535, 65535, 65535], total: 500 } };
        let draw_tot = if case % 4 == 0 { 200 } else { DRAW_TOTAL };
        let got = run_pass_compare(&batches, mesh_lim, disp_lim, draw_tot, 0x9999_0001 + case * 17);
        assert_eq!(got.len(), 1, "random case {case} fits in one big_table dispatch");
    }
}
