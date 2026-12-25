//! `VICTORY_CLAMP_TABLE`: one batch recorded in both forms through [`table::dispatches`] (the
//! function the recorder calls) and run through the compiled shaders on equal memory, which must
//! come out equal in every word: ring records, count words, statistics and samples.

use ash::vk;
use ash::vk::Handle as _;

use super::sim::{Memory, Module};
use super::table::{Addresses, Rule, SLOTS, TABLE_PUSH_BYTES, Targets, dispatches, keep_push};
use super::tests::{CAPPED, DISPATCH_CAPPED, MESH, compiled, spirv_val};
use super::{Barriers, Batch, Group, Kind, Limits, plan_with};
use crate::stream::Command;

const RING: u64 = 0x100_0000_0000;
const STATS: u64 = 0x200_0000_0000;
/// Words of every source buffer.
const BUFFER_WORDS: usize = 4096;

/// The fake device address of a fake buffer.
fn address(buffer: vk::Buffer) -> u64 {
    buffer.as_raw() << 32
}

struct Modules {
    group: Module,
    draw: Module,
    table: Module,
}

impl Modules {
    fn new() -> Modules {
        Modules {
            group: Module::new(super::shader::SPIRV),
            draw: Module::new(super::draw::SPIRV),
            table: Module::new(super::table_shader::SPIRV),
        }
    }
}

struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }

    /// A record word: mostly small, with every kind of bad value.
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

/// The title's buffers (1..=3 records, 9 count words), the batch's ring space and its slot.
fn memory(rng: &mut Xorshift, batch: &Batch) -> Memory {
    let mut mem = Memory::default();
    for handle in 1..=3 {
        mem.add(address(vk::Buffer::from_raw(handle)), (0..BUFFER_WORDS).map(|_| rng.word()).collect());
    }
    let counts = (0..64).map(|_| if rng.next(4) == 0 { rng.word() } else { rng.next(9) as u32 }).collect();
    mem.add(address(vk::Buffer::from_raw(9)), counts);
    mem.add(RING, vec![0xAAAA_AAAA; batch.bytes as usize / 4 + 4]);
    let mut stats = vec![0; 20];
    stats[..3].fill(5);
    mem.add(STATS, stats);
    mem
}

/// Records `batch` in one form and runs what it recorded; returns each dispatch's group count.
fn run(modules: &Modules, batch: &Batch, rule: Rule<'_>, table: bool, mem: &mut Memory) -> Vec<u32> {
    let mut groups = Vec::new();
    let targets = Targets { ring: RING, stats: STATS };
    let made = dispatches(batch, targets, rule, table, &mut Addresses::new(address), |push, n| {
        let module = match (table, batch.kind) {
            (true, _) => &modules.table,
            (false, Kind::Draw) => &modules.draw,
            (false, _) => &modules.group,
        };
        if table {
            // The header and exactly the slots it names (the simulator panics on a read past them).
            let used = u32::from_le_bytes(push[16..20].try_into().unwrap());
            assert_eq!(push.len() as u32, 40 + 16 * used);
            assert!(push.len() as u32 <= TABLE_PUSH_BYTES);
        } else {
            assert_eq!(push.len() as u32, super::shader::PUSH_BYTES);
        }
        for gid in 0..n * 64 {
            module.run(push, mem, gid);
        }
        groups.push(n);
    });
    assert_eq!(made as usize, groups.len());
    groups
}

/// Both forms of `batch` on the same memory; returns the memory and the two dispatch lists.
fn both(modules: &Modules, batch: &Batch, rule: Rule<'_>, mem: &Memory) -> (Memory, Vec<u32>, Vec<u32>) {
    let (mut old, mut new) = (mem.clone(), mem.clone());
    let was = run(modules, batch, rule, false, &mut old);
    let now = run(modules, batch, rule, true, &mut new);
    assert_eq!(old.words(RING), new.words(RING), "ring of {batch:?}");
    assert_eq!(old.words(STATS), new.words(STATS), "statistics of {batch:?}");
    assert!(old == new, "the title's memory of {batch:?}");
    assert_eq!(was.iter().sum::<u32>(), now.iter().sum::<u32>(), "the same groups");
    (new, was, now)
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

/// A batch laid out as [`super::emit::emit`] does it: aligned ranges and count slots.
fn batch(kind: Kind, mut groups: Vec<Group>) -> Batch {
    let mut bytes = 0u64;
    for g in &mut groups {
        g.dst = bytes;
        bytes = (bytes + u64::from(g.records * g.words) * 4 + 15) & !15;
        if g.count.is_some() {
            g.count_dst = bytes;
            bytes += 16;
        }
    }
    Batch { start: 0, kind, groups, bytes, consumers: Vec::new(), records: None }
}

fn rule(limits: &Limits) -> Rule<'_> {
    Rule { limits, draw_total: 1 << 20 }
}

#[test]
fn a_table_holds_thirteen_slots_and_a_count_takes_two() {
    let modules = Modules::new();
    let plain = |n: u64| (0..n).map(|k| group(1, 24 * k, 1, 3, None)).collect::<Vec<_>>();
    let mut rng = Xorshift(3);
    for (groups, want) in [
        (plain(1), vec![1]),
        (plain(SLOTS as u64), vec![13]),
        (plain(SLOTS as u64 + 1), vec![13, 1]),
        (plain(40), vec![13, 13, 13, 1]),
        // The counted range's two slots do not straddle two tables.
        (plain(12).into_iter().chain([group(2, 0, 3, 3, Some(8))]).collect(), vec![12, 1]),
        ((0..7).map(|k| group(2, 36 * k, 3, 3, Some(4 * k))).collect(), vec![6, 1]),
    ] {
        let b = batch(Kind::Mesh, groups);
        let mem = memory(&mut rng, &b);
        let (_, was, now) = both(&modules, &b, rule(&CAPPED), &mem);
        assert_eq!(was.len(), b.groups.len());
        assert_eq!(now, want, "{b:?}");
    }
}

#[test]
fn ranges_of_every_length_and_kind_come_out_alike() {
    let modules = Modules::new();
    let mut rng = Xorshift(11);
    let lengths = [1, 63, 64, 65, 128, 129, 2, 200];
    for (kind, words) in [(Kind::Mesh, 3), (Kind::Dispatch, 3), (Kind::Draw, 4), (Kind::Draw, 5)] {
        // Two ranges of the same source words, plain and counted: overlapping reads.
        let groups = lengths
            .iter()
            .enumerate()
            .map(|(k, &n)| group(1 + k as u64 % 2, 8 * k as u64, n, words, (k % 3 == 0).then_some(4 * k as u64)))
            .chain([group(1, 0, 64, words, None), group(1, 0, 64, words, None)])
            .collect();
        let b = batch(kind, groups);
        for limits in [MESH, CAPPED, DISPATCH_CAPPED, CAPPED.one_dimension()] {
            let mem = memory(&mut rng, &b);
            let (out, _, now) = both(&modules, &b, rule(&limits), &mem);
            assert!(now.len() < b.groups.len());
            assert!(out.words(STATS)[1] > 5, "some record was zeroed, so the atomics were compared");
        }
    }
}

#[test]
fn a_count_word_past_max_count_below_it_or_zero_is_cut_alike() {
    let modules = Modules::new();
    let b = batch(Kind::Mesh, vec![group(1, 0, 70, 3, Some(0)), group(2, 0, 70, 3, Some(4)), group(3, 0, 5, 3, Some(8))]);
    let mut mem = memory(&mut Xorshift(5), &b);
    mem = {
        let mut fresh = Memory::default();
        for handle in 1..=3 {
            let base = address(vk::Buffer::from_raw(handle));
            fresh.add(base, mem.words(base).to_vec());
        }
        fresh.add(address(vk::Buffer::from_raw(9)), vec![u32::MAX, 0, 3]);
        fresh.add(RING, mem.words(RING).to_vec());
        fresh.add(STATS, mem.words(STATS).to_vec());
        fresh
    };
    let (out, _, now) = both(&modules, &b, rule(&CAPPED), &mem);
    assert_eq!(now.len(), 1);
    let count = |g: &Group| out.words(RING)[g.count_dst as usize / 4];
    assert_eq!([count(&b.groups[0]), count(&b.groups[1]), count(&b.groups[2])], [70, 0, 3]);
    assert_eq!(out.words(STATS)[2], 6, "one count was cut");
}

#[test]
fn a_table_never_names_more_groups_than_a_dispatch_may() {
    let b = batch(Kind::Mesh, vec![group(1, 0, 40_000 * 64, 3, None), group(2, 0, 25_535 * 64, 3, None), group(3, 0, 1, 3, None)]);
    let mut groups = Vec::new();
    let targets = Targets { ring: RING, stats: STATS };
    dispatches(&b, targets, rule(&CAPPED), true, &mut Addresses::new(address), |_, n| groups.push(n));
    assert_eq!(groups, [65_535, 1]);
}

/// Random command streams through the planner, in every barrier mode: each batch recorded in both
/// forms leaves the same memory.
#[test]
fn random_streams_leave_the_same_memory_in_both_forms() {
    let modules = Modules::new();
    let mut rng = Xorshift(0x9e37_79b9_7f4a_7c15);
    let (mut batches, mut old, mut new, mut full, mut counted, mut long, mut zeroed) = (0, 0, 0, 0, 0, 0, 0);
    let mut kinds = [0; 3];
    for _ in 0..60 {
        // Mostly one sort of indirect command a stream, so runs grow long.
        let main = rng.next(3);
        let cmds: Vec<Command> = (0..rng.next(48))
            .map(|_| {
                let buffer = vk::Buffer::from_raw(1 + rng.next(3));
                // Offsets repeat and overlap, adjacent ones merge into one range.
                let span = if rng.next(2) == 0 { 40 } else { 900 };
                let offset = 4 * rng.next(span);
                let count = if rng.next(12) == 0 { 1 + rng.next(150) as u32 } else { 1 + rng.next(3) as u32 };
                let count_buffer = vk::Buffer::from_raw(9);
                let count_offset = 4 * rng.next(64);
                let pick = if rng.next(4) == 0 { 3 + rng.next(5) } else { main };
                match pick {
                    0 => Command::DrawMeshTasksIndirect { buffer, offset, count },
                    1 => Command::DispatchIndirect { buffer, offset },
                    2 => Command::DrawIndexedIndirect { buffer, offset, count },
                    3 => Command::DrawIndirect { buffer, offset, count },
                    4 => Command::DrawMeshTasksIndirectCount { buffer, offset, count_buffer, count_offset, max_count: count },
                    5 => Command::DrawIndexedIndirectCount { buffer, offset, count_buffer, count_offset, max_count: count },
                    6 if rng.next(3) == 0 => Command::Dispatch { x: 1, y: 1, z: 1 },
                    _ => Command::SetStencilReference(1),
                }
            })
            .collect();
        let mode = [Barriers::Precise, Barriers::Title, Barriers::All][rng.next(3) as usize];
        for b in &plan_with(&cmds, mode).batches {
            let limits = match b.kind {
                Kind::Mesh => [MESH, CAPPED, CAPPED.one_dimension()][rng.next(3) as usize],
                _ => DISPATCH_CAPPED,
            };
            let mem = memory(&mut rng, b);
            let (out, was, now) = both(&modules, b, rule(&limits), &mem);
            let slots: usize = b.groups.iter().map(|g| 1 + usize::from(g.count.is_some())).sum();
            assert!(now.len() <= slots.div_ceil(SLOTS - 1), "{} dispatches for {slots} slots", now.len());
            batches += 1;
            old += was.len();
            new += now.len();
            full += u32::from(now.len() > 1);
            counted += u32::from(b.groups.iter().any(|g| g.count.is_some()));
            long += u32::from(b.groups.iter().any(|g| g.records > 64));
            zeroed += out.words(STATS)[1] - 5;
            kinds[b.kind as usize] += 1;
        }
    }
    let seen = (batches, old, new, full, counted, long, zeroed, kinds);
    assert!(full > 10 && counted > 20 && long > 10 && zeroed > 100 && kinds.iter().all(|&k| k > 20), "{seen:?}");
    // Short random batches; a title batch names about 10.7 ranges.
    assert!(new * 2 < old, "{seen:?}");
}

#[test]
fn the_table_shader_passes_spirv_val_and_is_its_glsl() {
    let spirv = super::table_shader::SPIRV;
    // Both skip when the tool is not on the path.
    if let Some(ok) = spirv_val(spirv, "table") {
        assert!(ok, "spirv-val rejected the range-table shader");
    }
    if let Some(words) = compiled(super::table_shader::GLSL, "table") {
        assert_eq!(words, spirv, "table_shader.rs is stale: rebuild SPIRV from GLSL");
    }
    assert_eq!(TABLE_PUSH_BYTES, 248);
}

/// The batch's push block overwrites the title's compute pushes; replaying the kept ones must
/// leave every byte the title pushed as it was, partial re-pushes included.
#[test]
fn replaying_the_kept_pushes_restores_every_pushed_word() {
    let mut rng = Xorshift(17);
    let apply = |block: &mut [u32; 32], push: &Command| {
        if let Command::PushConstants { offset, constants, .. } = push {
            block[*offset as usize / 4..][..constants.len()].copy_from_slice(constants);
        }
    };
    for _ in 0..2000 {
        let pushes: Vec<Command> = (0..1 + rng.next(12))
            .map(|i| {
                let at = rng.next(32) as u32;
                let len = 1 + rng.next(u64::from(32 - at).min(8));
                Command::PushConstants {
                    layout: vk::PipelineLayout::from_raw(1),
                    stages: vk::ShaderStageFlags::COMPUTE,
                    offset: 4 * at,
                    constants: (0..len).map(|k| (100 * i + k + 1) as u32).collect(),
                }
            })
            .collect();
        let (mut want, mut got) = ([0u32; 32], [0u32; 32]);
        let mut kept = Vec::new();
        for push in &pushes {
            apply(&mut want, push);
            keep_push(&mut kept, push);
        }
        kept.iter().for_each(|p| apply(&mut got, p));
        assert_eq!(got, want);
    }
}

#[test]
fn the_logged_ranges_read_as_before() {
    let args = super::log::Args::new((1..9).map(|k| (0x1000 * k, k as u32)));
    assert_eq!(args.to_string(), "0x1000x1,0x2000x2,0x3000x3,0x4000x4,0x5000x5,0x6000x6");
    assert_eq!(super::log::Args::new(std::iter::empty()).to_string(), "");
}
