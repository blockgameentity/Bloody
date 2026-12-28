//! The title's instance records made Vulkan's, three ways over the same
//! records: the compute pass the host records (`accel_passes::INSTANCES`, run
//! by the SPIR-V simulator), its CPU rule (`patch_instance`), and the console's
//! own node writer (`XboxBvhBuilder.dll`, program `b6bd4986`, on the reference
//! interpreter), whose 128-byte node is what the title's walks read.
//!
//! The builder program reads a 96-byte record of the builder's own, not the
//! title's 64 bytes: the transform, then at 72 the id and mask word, at 76 the
//! contribution and flags word, at 84 the node's index and at 88 the bottom
//! level's address. The step from the title's record to this one was not found
//! among the 52 programs; it is taken to copy the D3D12 words.

use std::collections::{BTreeMap, HashMap};

use victory_vulkan::accel_passes::{INSTANCES, Instance, InstanceStats, MISSED_KEPT, STATS_WORDS, patch_instance, transform_usable};

use crate::emitter::sim::{Val, group, mem::Hooks};

use super::{fake, native, tests_bvh_builder};

const SRC: u64 = 0x10_0000;
const DST: u64 = 0x20_0000;
const TABLE: u64 = 0x30_0000;
const STATS: u64 = 0x38_0000;

type Record = [u8; 64];

fn record(matrix: [f32; 12], id: u32, contribution: u32, title: u64) -> Record {
    let mut r = [0u8; 64];
    for (i, v) in matrix.iter().enumerate() {
        r[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    r[48..52].copy_from_slice(&id.to_le_bytes());
    r[52..56].copy_from_slice(&contribution.to_le_bytes());
    r[56..64].copy_from_slice(&title.to_le_bytes());
    r
}

fn word(r: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(r[4 * i..4 * i + 4].try_into().expect("a word"))
}

/// Exactly the memory the pass is given: any other access panics.
struct Pass {
    bytes: BTreeMap<u64, u8>,
    push: Val,
}

impl Hooks for Pass {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        None
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        (0..u64::from(bytes)).fold(0, |v, k| {
            let byte = *self.bytes.get(&(address + k)).unwrap_or_else(|| panic!("a load outside at {:#x}", address + k));
            v | u64::from(byte) << (8 * k)
        })
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        for k in 0..u64::from(bytes) {
            let at = self.bytes.get_mut(&(address + k)).unwrap_or_else(|| panic!("a store outside at {:#x}", address + k));
            assert!((DST..TABLE).contains(&address) || address >= STATS, "a store to an input at {address:#x}");
            *at = (value >> (8 * k)) as u8;
        }
    }
    fn lane(&self) -> u32 {
        0
    }
    fn push_constants(&mut self) -> Option<Val> {
        Some(self.push.clone())
    }
}

/// The pass alone, its counts checked against the rule's on the way.
fn pass(records: &[Record], table: &[(u64, u64)]) -> Vec<Record> {
    let (out, stats) = run(records, table);
    check_stats(&stats, records, &rule(records, table));
    out
}

/// The counts the rule gives, and missed addresses of as many distinct keys as
/// the block has room for (the key is bits 8..40 of the address).
fn check_stats(stats: &InstanceStats, records: &[Record], rule: &[(Record, Instance)]) {
    let of = |what: Instance| rule.iter().filter(|r| r.1 == what).count() as u32;
    assert_eq!(
        [stats.resolved, stats.missed, stats.degenerate, stats.empty],
        [of(Instance::Resolved), of(Instance::Missed), of(Instance::Degenerate), of(Instance::Empty)]
    );
    let title = |r: &Record| u64::from(word(r, 14)) | u64::from(word(r, 15)) << 32;
    let key = |t: u64| match (t >> 8) as u32 {
        0 => u32::MAX,
        k => k,
    };
    let missed: Vec<u64> = records.iter().zip(rule).filter(|p| p.1.1 == Instance::Missed).map(|p| title(p.0)).collect();
    let keys: std::collections::BTreeSet<u32> = missed.iter().map(|&t| key(t)).collect();
    let kept: std::collections::BTreeSet<u32> = stats.addresses.iter().map(|&t| key(t)).collect();
    assert_eq!((stats.addresses.len(), kept.len()), (keys.len().min(MISSED_KEPT), keys.len().min(MISSED_KEPT)));
    assert!(stats.addresses.iter().all(|t| missed.contains(t)), "{:x?}", stats.addresses);
}

/// The pass over `records` with `table` (sorted by title): every group the
/// host dispatches, the destination exactly `records.len() * 64` bytes.
fn run(records: &[Record], table: &[(u64, u64)]) -> (Vec<Record>, InstanceStats) {
    let mut bytes = BTreeMap::new();
    let mut put = |at: u64, data: &[u8]| bytes.extend(data.iter().enumerate().map(|(k, &b)| (at + k as u64, b)));
    put(SRC, records.as_flattened());
    put(DST, &vec![0xcd; records.len() * 64]);
    put(STATS, &[0; 4 * STATS_WORDS]);
    for (i, &(title, host)) in table.iter().enumerate() {
        put(TABLE + 16 * i as u64, &title.to_le_bytes());
        put(TABLE + 16 * i as u64 + 8, &host.to_le_bytes());
    }
    let at = |a: u64| Val::Phys(a);
    let table_address = if table.is_empty() { 0 } else { TABLE };
    let count = records.len() as u32;
    let push = Val::Comp(vec![at(SRC), at(DST), at(table_address), Val::Int(count), Val::Int(table.len() as u32), at(STATS)]);
    let mut memory = Pass { bytes, push };
    let module: Vec<u8> = INSTANCES.words.iter().flat_map(|w| w.to_le_bytes()).collect();
    for g in 0..count.div_ceil(64) {
        let invocations: Vec<_> = (0..64).map(|i| group::builtins(i, [64, 1, 1], [g, 0, 0], 32)).collect();
        let done = group::run_group(&module, &invocations, 32, 1, &mut memory);
        assert!(done.notes.is_empty(), "{:?}", done.notes);
    }
    let out = (0..records.len()).map(|i| std::array::from_fn(|k| memory.bytes[&(DST + 64 * i as u64 + k as u64)])).collect();
    let words = std::array::from_fn(|i| u32::from_le_bytes(std::array::from_fn(|k| memory.bytes[&(STATS + 4 * i as u64 + k as u64)])));
    (out, InstanceStats::parse(&words, count).expect("the pass wrote its count"))
}

/// The CPU rule on every record.
fn rule(records: &[Record], table: &[(u64, u64)]) -> Vec<(Record, Instance)> {
    let map: HashMap<u64, u64> = table.iter().copied().collect();
    records
        .iter()
        .map(|r| {
            let mut out = *r;
            let what = patch_instance(&mut out, |title| map.get(&title).copied());
            (out, what)
        })
        .collect()
}

#[rustfmt::skip]
const PLACED: [f32; 12] = [0.0, -2.0, 0.0, 5.0,  0.5, 0.0, 0.0, -6.0,  0.0, 0.0, -3.0, 7.0];

/// Addresses that are first, last, in the middle, absent, and apart from a
/// present one in the high or the low dword alone.
fn addresses(table: &[(u64, u64)]) -> Vec<u64> {
    let mut out = vec![0, 1, 0x7fff_ff00, u64::MAX];
    for &(title, _) in table {
        out.extend([title, title ^ 1 << 32, title.wrapping_add(0x100), title.wrapping_sub(0x100)]);
    }
    out
}

fn table_of(n: u64) -> Vec<(u64, u64)> {
    // Pairs that differ only above bit 31, and only below it.
    let mut t: Vec<(u64, u64)> = (0..n).map(|i| ((1 + i / 3) << 32 | (0x1000 + (i % 3) * 0x100), 0xdead_0000_0000 + i * 0x100)).collect();
    t.sort_unstable();
    t
}

#[test]
fn the_pass_and_the_rule_give_the_same_bytes() {
    let mut runs = 0;
    for entries in [0, 1, 2, 7, 64] {
        let table = table_of(entries);
        let titles = addresses(&table);
        // Every address, with words that tell a moved or cut field apart.
        let records: Vec<Record> = titles
            .iter()
            .enumerate()
            .map(|(i, &title)| {
                let i = i as u32;
                record(PLACED, 0xff00_0000 | (0x12_3450 + i), (i % 16) << 28 | (i % 16) << 24 | (0xab_0000 + i), title)
            })
            .collect();
        let got = pass(&records, &table);
        for (i, ((want, what), got)) in rule(&records, &table).iter().zip(&got).enumerate() {
            assert_eq!(got, want, "{entries} entries, address {:#x}", titles[i]);
            let found = table.iter().find(|e| e.0 == titles[i]);
            let expected = match found {
                Some(_) => Instance::Resolved,
                None if titles[i] == 0 => Instance::Empty,
                None => Instance::Missed,
            };
            assert_eq!(*what, expected, "address {:#x}", titles[i]);
            assert_eq!(u64::from(word(want, 14)) | u64::from(word(want, 15)) << 32, found.map_or(0, |e| e.1));
            runs += 1;
        }
    }
    assert!(runs > 300, "{runs}");
}

#[test]
fn the_pass_writes_its_count_and_no_more() {
    let table = table_of(2);
    // `pass` holds exactly `count` records: a read or write past them panics.
    for count in [0usize, 1, 63, 64, 65, 128, 129] {
        let records: Vec<Record> = (0..count)
            .map(|i| record(PLACED, 0xff00_0000 | i as u32, i as u32, table.get(i % 3).map_or(5, |e| e.0)))
            .collect();
        let want: Vec<Record> = rule(&records, &table).into_iter().map(|r| r.0).collect();
        assert_eq!(pass(&records, &table), want, "count {count}");
    }
}

#[test]
fn the_pass_keeps_eight_distinct_missed_addresses() {
    for distinct in [1u64, 8, 9, 40] {
        let records: Vec<Record> = (0..200).map(|i| record(PLACED, 0, 0, 0x7_0000_0000 + 0x100 * (i % distinct))).collect();
        let stats = run(&records, &[]).1;
        assert_eq!((stats.resolved, stats.missed), (0, 200));
        assert_eq!(pass(&records, &[]).len(), 200);
        assert_eq!(stats.addresses.len(), distinct.min(8) as usize);
    }
}

/// Transforms Vulkan does not take.
fn degenerate() -> Vec<(&'static str, [f32; 12])> {
    let with = |edits: &[(usize, f32)]| {
        let mut m = PLACED;
        for &(i, v) in edits {
            m[i] = v;
        }
        m
    };
    vec![
        ("all zero", [0.0; 12]),
        ("zero scale", [0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, -6.0, 0.0, 0.0, 0.0, 7.0]),
        ("flat on one axis", with(&[(10, 0.0)])),
        ("two equal rows", [1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        ("denormal determinant", [1.0e-13, 0.0, 0.0, 0.0, 0.0, 1.0e-13, 0.0, 0.0, 0.0, 0.0, 1.0e-13, 0.0]),
        ("determinant past f32", [1.0e20, 0.0, 0.0, 0.0, 0.0, 1.0e20, 0.0, 0.0, 0.0, 0.0, 1.0e20, 0.0]),
        ("NaN in the basis", with(&[(1, f32::NAN)])),
        ("NaN in the translation", with(&[(3, f32::NAN)])),
        ("infinite basis", with(&[(4, f32::INFINITY)])),
        ("infinite translation", with(&[(11, f32::NEG_INFINITY)])),
    ]
}

#[test]
fn a_transform_vulkan_does_not_take_is_an_inactive_instance() {
    let table = table_of(1);
    let records: Vec<Record> = degenerate()
        .iter()
        .flat_map(|d| [table[0].0, 0x40, 0].map(|title| record(d.1, 0xff12_3456, 0x0500_0007, title)))
        .collect();
    let got = pass(&records, &table);
    for (i, ((want, what), got)) in rule(&records, &table).iter().zip(&got).enumerate() {
        let name = degenerate()[i / 3].0;
        assert_eq!(got, want, "{name}");
        assert_eq!(*what, Instance::Degenerate, "{name}");
        let matrix: [f32; 12] = std::array::from_fn(|k| f32::from_bits(word(got, k)));
        assert!(transform_usable(&matrix), "{name}: {matrix:?}");
        // Id, contribution and flags stay; mask and structure go.
        assert_eq!([word(got, 12), word(got, 13), word(got, 14), word(got, 15)], [0x12_3456, 0x0500_0007, 0, 0], "{name}");
    }
    // Small, mirrored and sheared transforms are left as they are.
    for matrix in [PLACED, [1.0e-6, 0.0, 0.0, 0.0, 0.0, 1.0e-6, 0.0, 0.0, 0.0, 0.0, -1.0e-6, 0.0], [1.0, 9.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]] {
        assert!(transform_usable(&matrix));
    }
}

/// The console's node for one instance: `b6bd4986` on a record of the
/// builder's own, the bottom level's header at `blas` with `root`.
fn console_node(code: &victory_shader::native::NativeProgram, matrix: &[f32; 12], id: u32, contribution: u32, blas: u64, root: u32) -> [u32; 32] {
    const SPILL: u64 = 0x40_0000;
    const INPUTS: u64 = 0x50_0000;
    const BVH: u64 = 0x60_0000;
    const INDEX: u64 = 3;
    let list = victory_shader::gfx10::decode(&code.code).expect("decode");
    let mut mem = fake::Mem::new(1, fake::Side::Native, Vec::new());
    for (at, v) in [(SPILL, INPUTS), (SPILL + 8, BVH)] {
        mem.poke(at, 8, v);
    }
    mem.poke(SPILL + 16, 4, 1);
    // The node array's offset in the output structure's header.
    mem.poke(BVH + 52, 4, 128);
    for (i, v) in matrix.iter().enumerate() {
        mem.poke(INPUTS + 4 * i as u64, 4, u64::from(v.to_bits()));
    }
    mem.poke(INPUTS + 72, 4, u64::from(id));
    mem.poke(INPUTS + 76, 4, u64::from(contribution));
    mem.poke(INPUTS + 84, 4, INDEX);
    mem.poke(INPUTS + 88, 8, blas);
    if blas != 0 {
        mem.poke(blas + 48, 4, u64::from(root));
        mem.poke(blas + 60, 4, 0);
    }
    let mut wave = victory_isa_ref::Wave::new();
    wave.sgpr[0] = SPILL as u32;
    wave.exec = 1;
    native::run(&list, false, wave, 0, &mut mem, 10_000, Default::default()).expect("the builder runs");
    let node = BVH + 128 + 128 * INDEX;
    assert_eq!(mem.stored().keys().next(), Some(&node));
    assert_eq!(mem.stored().len(), 128);
    std::array::from_fn(|i| mem.read(node + 4 * i as u64, 4) as u32)
}

/// `a b` of two 3x4 transforms (a first applied last).
fn product(a: &[f32; 12], b: &[f32; 12]) -> [f32; 12] {
    std::array::from_fn(|i| {
        let (r, c) = (i / 4, i % 4);
        (0..3).map(|k| a[4 * r + k] * b[4 * k + c]).sum::<f32>() + if c == 3 { a[4 * r + 3] } else { 0.0 }
    })
}

/// The node's world to object: translation at 16, the 3x3 at 19.
fn inverse_of(node: &[u32; 32]) -> [f32; 12] {
    std::array::from_fn(|i| {
        let (r, c) = (i / 4, i % 4);
        f32::from_bits(node[if c == 3 { 16 + r } else { 19 + 3 * r + c }])
    })
}

#[test]
#[ignore = "reads the title's XboxBvhBuilder.dll"]
fn the_builders_node_means_the_vulkan_record() {
    let programs = tests_bvh_builder::builder_programs();
    let writer = &programs.iter().find(|p| p.1.starts_with("b6bd4986")).expect("the node writer").2;
    let blas = 0x12_3456_7800u64;
    let table = [(blas, 0xdead_0000_0100u64)];
    let identity = [1.0, 0.0, 0.0, 4.0, 0.0, 1.0, 0.0, 5.0, 0.0, 0.0, 1.0, 6.0];
    let sheared = [2.0, 0.5, 0.0, -1.0, 0.0, -1.5, 0.25, 2.0, 0.75, 0.0, 0.5, 3.0];
    for matrix in [PLACED, identity, sheared] {
        // Every flag bit, the two above the API's four among them.
        for flags in [0u32, 1, 2, 4, 8, 0x40, 0x80, 0xff] {
            for address in [blas, 0] {
                let (id, contribution) = (0xd500_0000 | 0x65_4321, flags << 24 | 0x00ab_cdef);
                let node = console_node(writer, &matrix, id, contribution, address, 0x8d);
                let mut vulkan = record(matrix, id, contribution, address);
                patch_instance(&mut vulkan, |t| table.iter().find(|e| e.0 == t).map(|e| e.1));
                // The transform, object to world, as it came.
                for (i, &w) in node.iter().enumerate().take(12) {
                    assert_eq!(w, word(&vulkan, i), "transform {i}");
                }
                // Id and mask: the console clears the mask where there is no
                // structure, Vulkan's record is inactive by its address 0.
                if address == 0 {
                    assert_eq!(node[12], id & 0x00ff_ffff);
                    assert_eq!([word(&vulkan, 14), word(&vulkan, 15)], [0, 0]);
                } else {
                    assert_eq!(node[12], word(&vulkan, 12), "id and mask");
                }
                // Contribution whole, the flags' low four bits; the console
                // keeps all eight.
                assert_eq!(node[13], contribution);
                assert_eq!(word(&vulkan, 13), contribution & 0x0fff_ffff);
                // What the walks read besides, from the structure address.
                if address != 0 {
                    assert_eq!(node[15], (address >> 8) as u32);
                    assert_eq!(node[14] & 0x3fff_ffff, 0x8d);
                }
                // The inverse the walks transform the ray by.
                let back = product(&inverse_of(&node), &matrix);
                for (i, v) in back.iter().enumerate() {
                    let want = if i % 5 == 0 { 1.0 } else { 0.0 };
                    assert!((v - want).abs() < 1e-5, "{matrix:?}: {back:?}");
                }
            }
        }
    }
    // Where the console has no inverse it writes zeros: a ray in that space
    // has no direction and hits nothing, as an inactive instance.
    for (name, matrix) in degenerate() {
        let node = console_node(writer, &matrix, 0xff00_0001, 0, blas, 0x8d);
        let back = inverse_of(&node);
        let zero_basis = (0..12).filter(|i| i % 4 != 3).all(|i| back[i] == 0.0);
        let poisoned = (0..12).filter(|i| i % 4 != 3).any(|i| !back[i].is_finite()) || (0..12).filter(|i| i % 4 == 3).any(|i| !back[i].is_finite());
        eprintln!("{name}: zero basis {zero_basis}, non-finite {poisoned}, {back:?}");
    }
}
