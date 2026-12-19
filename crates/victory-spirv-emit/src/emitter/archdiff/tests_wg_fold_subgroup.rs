//! `VICTORY_WG_FOLD_SUBGROUP`'s proof on a module built by hand, so it needs no archive and stores
//! on every invocation (the archive's skinning and spline kernels reach no store on random memory:
//! `ARCHDIFF_FOLD_MODE=subgroup` there only proves the rewrite validates and runs).
//!
//! Each invocation computes `v = 7 * local_x + workgroup_x`, takes the `ShuffleXor 1` value of its
//! lane and the `BroadcastFirst` value of its subgroup, adds its `SubgroupLocalInvocationId` and
//! stores the sum at `base + 4 * (workgroup_x * 32 + local_x)`. K = 2 workgroups of 32 against one
//! folded workgroup of 64 (two subgroups), grids with a tail, every stored byte compared; and the
//! values themselves are pinned so a fold that merely stores nothing cannot pass.

use std::collections::BTreeMap;

use crate::emitter::sim::Val;
use crate::emitter::sim::group;
use crate::emitter::sim::mem::Hooks;
use crate::emitter::sim::prep::prepare;

const BASE: u64 = 0x1000_0000;

fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = vec![(((operands.len() + 1) as u32) << 16) | op];
    v.extend_from_slice(operands);
    v
}

fn string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The module: ids 1 main, 2 void, 3 fn type, 4 u32, 5 u64, 6 uvec3, 7/8 Input pointers, 9 PSB u32
/// pointer, 10 `LocalInvocationId`, 11 `WorkgroupId`, 12 `SubgroupLocalInvocationId`, 13.. constants.
fn module(scope: u32) -> Vec<u8> {
    let mut w = vec![0x0723_0203, 0x0001_0500, 0, 64, 0];
    for cap in [1, 11, 61, 64, 65, 5347] {
        w.extend(inst(17, &[cap]));
    }
    w.extend(inst(10, &string("SPV_KHR_physical_storage_buffer")));
    w.extend(inst(14, &[5348, 1]));
    let mut ep = vec![5, 1];
    ep.extend(string("main"));
    ep.extend([10, 11, 12]);
    w.extend(inst(15, &ep));
    w.extend(inst(16, &[1, 17, 32, 1, 1]));
    w.extend(inst(71, &[10, 11, 27]));
    w.extend(inst(71, &[11, 11, 26]));
    w.extend(inst(71, &[12, 11, 41]));
    w.extend(inst(19, &[2]));
    w.extend(inst(33, &[3, 2]));
    w.extend(inst(21, &[4, 32, 0]));
    w.extend(inst(21, &[5, 64, 0]));
    w.extend(inst(23, &[6, 4, 3]));
    w.extend(inst(32, &[7, 1, 6]));
    w.extend(inst(32, &[8, 1, 4]));
    w.extend(inst(32, &[9, 5349, 4]));
    w.extend(inst(59, &[7, 10, 1]));
    w.extend(inst(59, &[7, 11, 1]));
    w.extend(inst(59, &[8, 12, 1]));
    // 13 = scope (Subgroup 3, or the Workgroup 2 of the refusal), 14 = 1, 15 = 32, 16 = 7, 17 = 4.
    for (id, v) in [(13, scope), (14, 1), (15, 32), (16, 7), (17, 4)] {
        w.extend(inst(43, &[4, id, v]));
    }
    w.extend(inst(43, &[5, 18, BASE as u32, (BASE >> 32) as u32]));
    w.extend(inst(54, &[2, 1, 0, 3]));
    w.extend(inst(248, &[20]));
    w.extend(inst(61, &[6, 21, 10]));
    w.extend(inst(81, &[4, 22, 21, 0])); // local x
    w.extend(inst(61, &[6, 23, 11]));
    w.extend(inst(81, &[4, 24, 23, 0])); // workgroup x
    w.extend(inst(61, &[4, 25, 12])); // lane
    w.extend(inst(132, &[4, 26, 22, 16]));
    w.extend(inst(128, &[4, 27, 26, 24])); // v
    w.extend(inst(346, &[4, 28, 13, 27, 14])); // ShuffleXor v 1
    w.extend(inst(338, &[4, 29, 13, 27])); // BroadcastFirst v
    w.extend(inst(128, &[4, 30, 28, 29]));
    w.extend(inst(128, &[4, 31, 30, 25]));
    w.extend(inst(132, &[4, 32, 24, 15]));
    w.extend(inst(128, &[4, 33, 32, 22])); // the unfolded linear index
    w.extend(inst(132, &[4, 34, 33, 17]));
    w.extend(inst(113, &[5, 35, 34])); // UConvert
    w.extend(inst(128, &[5, 36, 18, 35]));
    w.extend(inst(120, &[9, 37, 36])); // ConvertUToPtr
    w.extend(inst(62, &[37, 31, 2, 4])); // Store Aligned 4
    w.extend(inst(253, &[]));
    w.extend(inst(56, &[]));
    w[3] = 64;
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[derive(Default)]
struct Stores(BTreeMap<u64, u8>);

impl Hooks for Stores {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        None
    }
    fn load(&mut self, _: u64, _: u32) -> u64 {
        0
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        for b in 0..bytes {
            self.0.insert(address + u64::from(b), (value >> (8 * b)) as u8);
        }
    }
    fn lane(&self) -> u32 {
        0
    }
}

/// The stored bytes of `module` run as every group of `groups` (`local` threads each), `push_x` set if given.
fn run(module: &[u8], local: u32, groups: u32, push_x: Option<u32>) -> BTreeMap<u64, u8> {
    let mut hooks = Stores::default();
    let mut p = prepare(module, &mut hooks);
    if let Some(x) = push_x {
        let pcs: Vec<u32> = p.class.iter().filter(|(_, c)| **c == 9).map(|(v, _)| *v).collect();
        assert_eq!(pcs.len(), 1);
        p.vars.insert(pcs[0], Val::Comp(vec![Val::Int(x)]));
        p.defined.insert(pcs[0]);
    }
    for g in 0..groups {
        let invocations: Vec<_> = (0..local).map(|i| group::builtins(i, [local, 1, 1], [g, 0, 0], 32)).collect();
        group::run_prepared(&p, &invocations, 32, 32, &mut hooks);
    }
    hooks.0
}

fn word(stores: &BTreeMap<u64, u8>, index: u64) -> u32 {
    (0..4).fold(0, |w, b| w | u32::from(stores[&(BASE + 4 * index + b)]) << (8 * b))
}

#[test]
fn a_subgroup_fold_stores_what_the_unfolded_groups_stored() {
    let m = module(3);
    let folded = victory_vulkan::wg_fold::fold_subgroup(&m, 64, false, 32).expect("folds");
    assert_eq!((folded.k, folded.local), (2, [32, 1, 1]));
    if let Some(why) = crate::validate::validate(&folded.spirv).reason() {
        panic!("the folded module does not validate: {why}");
    }
    for grid in [1u32, 2, 5, 7, 11] {
        let a = run(&m, 32, grid, None);
        let b = run(&folded.spirv, 64, grid.div_ceil(2), Some(grid));
        assert_eq!(a.len() as u32, grid * 32 * 4, "every invocation stored a word");
        assert_eq!(a, b, "grid {grid}");
    }
    // The values are the hand-computed ones (ShuffleXor 1 partner, lane 0's value, own lane).
    let a = run(&m, 32, 3, None);
    for g in 0..3u32 {
        for lx in 0..32u32 {
            let v = |l: u32| 7 * l + g;
            let want = v(lx ^ 1) + v(0) + lx;
            assert_eq!(word(&a, u64::from(g * 32 + lx)), want, "group {g} lane {lx}");
        }
    }
}

#[test]
fn a_workgroup_scope_op_is_not_folded() {
    assert_eq!(victory_vulkan::wg_fold::fold_subgroup(&module(2), 64, false, 32).err(), Some("a subgroup operation"));
    // Without the subgroup width the lane-id built-in (read first) already refuses.
    assert!(victory_vulkan::wg_fold::fold_subgroup(&module(3), 64, false, 0).is_err());
    assert!(victory_vulkan::wg_fold::fold(&module(3), 64).is_err());
}
