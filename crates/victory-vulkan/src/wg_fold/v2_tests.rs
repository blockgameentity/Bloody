//! Unit tests for `VICTORY_WG_FOLD_V2`: flattened N-D whole-subgroup folding, barrier-free
//! `Workgroup` slice partitioning, `LocalInvocationIndex` remapping, size cap, and indirect rules.

use std::collections::HashMap;

use super::*;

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

fn words(m: &[u8]) -> Vec<u32> {
    m.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
}

fn parse_insts(m: &[u8]) -> (Vec<u32>, Vec<(u32, usize, usize)>) {
    let w = words(m);
    let mut at = 5;
    let mut out = Vec::new();
    while at < w.len() {
        let n = (w[at] >> 16) as usize;
        assert!(n > 0 && at + n <= w.len(), "malformed instruction at {at}");
        out.push((w[at] & 0xffff, at, n));
        at += n;
    }
    (w, out)
}

/// Checks basic SPIR-V structural validity: every instruction parsed to EOF, bound > all ids,
/// and all `Workgroup` OpVariables appear strictly before the first `OpFunction` and after the
/// element/array types they reference.
fn check_basic_structure(m: &[u8]) {
    let (w, insts) = parse_insts(m);
    assert_eq!(w[0], 0x0723_0203);
    let bound = w[3];
    let mut first_fn = insts.len();
    let mut defined_types = std::collections::HashSet::new();
    for (idx, &(op, s, n)) in insts.iter().enumerate() {
        if op == 54 && first_fn == insts.len() {
            first_fn = idx;
        }
        if matches!(op, 19..=33) {
            assert!(w[s + 1] < bound);
            if op == 28 {
                assert!(defined_types.contains(&w[s + 2]), "OpTypeArray elem type defined after use");
            }
            if op == 32 {
                assert!(defined_types.contains(&w[s + 3]), "OpTypePointer pointee type defined after use");
            }
            defined_types.insert(w[s + 1]);
        }
        if op == 59 && n >= 4 {
            assert!(defined_types.contains(&w[s + 1]), "OpVariable ptr type defined after use");
            assert!(w[s + 2] < bound);
            if w[s + 3] == 4 {
                assert!(idx < first_fn, "Workgroup var must be global");
            }
        }
    }
}

/// Builds a compute module with `LocalSize`, optional `SubgroupSize` execution mode, optional
/// `Workgroup` `[wg_len x i32]` array (id 18), optional `LocalInvocationIndex` (id 19), and body.
fn build_mod(
    local: [u32; 3],
    sg_mode: Option<u32>,
    wg_len: Option<u32>,
    with_local_index: bool,
    extra_globals: &[Vec<u32>],
    body: &[Vec<u32>],
    extra_fn: &[Vec<u32>],
) -> Vec<u8> {
    // 1 main, 2 void, 3 fn, 4 u32, 5 uvec3, 6 ptr<Input,uvec3>, 7 wid, 8 lid,
    // 9 const_0, 10 const_3(Subgroup), 11 const_2(Workgroup), 12 ptr<Input,u32>,
    // 13 lidx_var, 14 wg_len_const, 15 wg_arr_ty, 16 ptr<WG,arr>, 17 ptr<WG,u32>, 18 wg_var.
    let mut w = vec![0x0723_0203, 0x0001_0500, 0, 64, 0];
    w.extend(inst(17, &[1]));
    w.extend(inst(14, &[0, 1]));
    let mut ep = vec![5, 1];
    ep.extend(string("main"));
    ep.extend([7, 8]);
    if with_local_index {
        ep.push(13);
    }
    if wg_len.is_some() {
        ep.push(18);
    }
    w.extend(inst(15, &ep));
    w.extend(inst(16, &[1, 17, local[0], local[1], local[2]]));
    if let Some(sg) = sg_mode {
        w.extend(inst(16, &[1, 4461, sg]));
    }
    w.extend(inst(71, &[7, 11, 26])); // WorkgroupId
    w.extend(inst(71, &[8, 11, 27])); // LocalInvocationId
    if with_local_index {
        w.extend(inst(71, &[13, 11, 29])); // LocalInvocationIndex
    }
    w.extend(inst(19, &[2]));
    w.extend(inst(33, &[3, 2]));
    w.extend(inst(21, &[4, 32, 0]));
    w.extend(inst(23, &[5, 4, 3]));
    w.extend(inst(32, &[6, 1, 5]));
    w.extend(inst(32, &[12, 1, 4]));
    w.extend(inst(43, &[4, 9, 0]));
    w.extend(inst(43, &[4, 10, 3]));
    w.extend(inst(43, &[4, 11, 2]));
    if let Some(len) = wg_len {
        w.extend(inst(43, &[4, 14, len]));
        w.extend(inst(28, &[15, 4, 14]));
        w.extend(inst(32, &[16, 4, 15]));
        w.extend(inst(32, &[17, 4, 4]));
        w.extend(inst(59, &[16, 18, 4]));
    }
    w.extend(inst(59, &[6, 7, 1]));
    w.extend(inst(59, &[6, 8, 1]));
    if with_local_index {
        w.extend(inst(59, &[12, 13, 1]));
    }
    for g in extra_globals {
        w.extend_from_slice(g);
    }
    w.extend(inst(54, &[2, 1, 0, 3]));
    w.extend(inst(248, &[20]));
    w.extend(inst(61, &[5, 21, 7])); // load wid
    w.extend(inst(61, &[5, 22, 8])); // load lid
    if with_local_index {
        w.extend(inst(61, &[4, 23, 13])); // load lidx
    }
    for b in body {
        w.extend_from_slice(b);
    }
    w.extend(inst(253, &[]));
    w.extend(inst(56, &[]));
    if !extra_fn.is_empty() {
        for b in extra_fn {
            w.extend_from_slice(b);
        }
    }
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Evaluates the logical `(orig_lid, orig_lidx, orig_wx)` produced by a folded module at one
/// physical `(wx, tid)`.
type EvalIds = (Option<[u32; 3]>, Option<u32>, Option<[u32; 3]>, bool);

fn eval_ids(m: &[u8], wx: u32, tid: u32) -> EvalIds {
    let (w, insts) = parse_insts(m);
    let mut reg: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut builtin_var = HashMap::new();
    for &(op, s, _) in &insts {
        if op == 71 && w[s + 2] == 11 {
            builtin_var.insert(w[s + 1], w[s + 3]);
        }
        if op == 43 {
            reg.insert(w[s + 2], vec![w[s + 3]]);
        }
    }
    let mut out_lid = None;
    let mut out_lidx = None;
    let mut out_wid = None;
    let mut exited = false;
    let mut in_guard = true;
    for &(op, s, n) in &insts {
        let a = &w[s + 1..s + n];
        let val = |id: u32| reg[&id][0];
        match op {
            65 => {
                // push constant load: pretend pushed width is huge so tail guard stays in-bounds
                reg.insert(a[1], vec![1000]);
            }
            61 => {
                if let Some(&b) = builtin_var.get(&a[2]) {
                    let v = match b {
                        26 => vec![wx, 3, 5],
                        27 => vec![tid, 0, 0],
                        24 => vec![1000, 1, 1],
                        _ => vec![0],
                    };
                    reg.insert(a[1], v);
                    if !in_guard
                        && b == 27
                        && a[1] == 22
                    {
                        out_lid = None;
                    }
                } else {
                    reg.insert(a[1], vec![1000]);
                }
            }
            81 => {
                let v = reg[&a[2]][a[3] as usize];
                reg.insert(a[1], vec![v]);
                if !in_guard && a[1] == 23 {
                    out_lidx = Some(v);
                }
            }
            80 => {
                let v = vec![val(a[2]), val(a[3]), val(a[4])];
                reg.insert(a[1], v.clone());
                if !in_guard && a[1] == 22 {
                    out_lid = Some([v[0], v[1], v[2]]);
                }
            }
            82 => {
                let mut v = reg[&a[3]].clone();
                v[a[4] as usize] = val(a[2]);
                reg.insert(a[1], v.clone());
                if !in_guard && a[1] == 21 {
                    out_wid = Some([v[0], v[1], v[2]]);
                }
                if !in_guard && a[1] == 22 {
                    out_lid = Some([v[0], v[1], v[2]]);
                }
            }
            128 => {
                reg.insert(a[1], vec![val(a[2]).wrapping_add(val(a[3]))]);
            }
            132 => {
                reg.insert(a[1], vec![val(a[2]).wrapping_mul(val(a[3]))]);
            }
            134 => {
                reg.insert(a[1], vec![val(a[2]) / val(a[3])]);
            }
            137 => {
                let r = val(a[2]) % val(a[3]);
                reg.insert(a[1], vec![r]);
                if !in_guard && a[1] == 23 {
                    out_lidx = Some(r);
                }
            }
            174 => {
                reg.insert(a[1], vec![u32::from(val(a[2]) >= val(a[3]))]);
            }
            250 if in_guard => {
                exited = val(a[0]) != 0;
                in_guard = false;
            }
            _ => {}
        }
    }
    (out_lid, out_lidx, out_wid, exited)
}

#[test]
fn v2_switch_cap_indirect_and_warm_word() {
    assert!(!v2_from(None) && !v2_from(Some("0")) && !v2_from(Some("off")));
    assert!(v2_from(Some("1")) && v2_from(Some("on")) && v2_from(Some("TRUE")));

    assert_eq!(max_spirv_bytes_for(None, false), MAX_SPIRV_BYTES);
    assert_eq!(max_spirv_bytes_for(None, true), MAX_SPIRV_BYTES_V2);
    assert_eq!(max_spirv_bytes_for(Some("1024"), true), 1024 * 1024);

    assert!(!indirect_from(None, "abcd1234", false));
    assert!(indirect_from(None, "abcd1234", true));
    assert!(!indirect_from(Some("0"), "abcd1234", true));
    assert!(indirect_from(Some("abcd"), "abcd1234", false));
    assert!(!indirect_from(Some("beef"), "abcd1234", true));

    let v1 = warm_word(|_| None);
    let v2 = warm_word(|k| (k == "VICTORY_WG_FOLD_V2").then(|| "1".to_owned()));
    assert_eq!(v1, "wg-fold=64/524288/0");
    assert_eq!(v2, "wg-fold=64/2097152/0/v2");
}

#[test]
fn flattened_nd_subgroup_preserves_exact_linear_ids_and_order() {
    for local in [[8, 4, 1], [4, 8, 1], [2, 2, 8]] {
        let ballot = inst(339, &[4, 30, 10, 4]);
        let m = build_mod(local, Some(32), None, true, &[], &[ballot], &[]);
        assert!(fold(&m, 64).is_err(), "V1 refuses subgroup op");
        assert!(fold_subgroup(&m, 64, false, 32).is_err(), "V1 subgroup refuses N-D shape");

        let f = fold_v2(&m, 64, false, 32).expect("V2 flattens N-D whole-subgroup");
        check_basic_structure(&f.spirv);
        assert_eq!(f.k, 2);
        assert_eq!(f.folded_local, [64, 1, 1]);
        assert!(f.features.v2 && f.features.flattened && f.features.local_index_remapped);

        for tid in 0..64u32 {
            let (lid, lidx, wid, exited) = eval_ids(&f.spirv, 7, tid);
            assert!(!exited);
            let slice = tid / 32;
            let rem = tid % 32;
            let exp_x = rem % local[0];
            let exp_y = (rem / local[0]) % local[1];
            let exp_z = rem / (local[0] * local[1]);
            assert_eq!(lid, Some([exp_x, exp_y, exp_z]), "local={local:?} tid={tid}");
            assert_eq!(lidx, Some(rem), "local={local:?} tid={tid}");
            assert_eq!(wid, Some([7 * 2 + slice, 3, 5]), "local={local:?} tid={tid}");
        }
    }
}

#[test]
fn subgroup_mode_and_scope_checks_stay_strict() {
    let ballot_sg = inst(339, &[4, 30, 10, 4]);
    let ballot_wg = inst(339, &[4, 30, 11, 4]);
    // Mismatched SubgroupSize execution mode (64 on 32-lane device).
    let bad_mode = build_mod([8, 4, 1], Some(64), None, false, &[], std::slice::from_ref(&ballot_sg), &[]);
    assert_eq!(fold_v2(&bad_mode, 64, false, 32).err(), Some("subgroup size mismatch"));
    // Workgroup-scope subgroup op refused even in V2.
    let bad_scope = build_mod([8, 4, 1], Some(32), None, false, &[], &[ballot_wg], &[]);
    assert_eq!(fold_v2(&bad_scope, 64, false, 32).err(), Some("a subgroup operation"));
    // Sub-wave workgroup with subgroup op refused.
    let sub_wave = build_mod([4, 4, 1], Some(32), Some(129), false, &[], &[ballot_sg], &[]);
    assert_eq!(fold_v2(&sub_wave, 64, false, 32).err(), Some("a subgroup operation"));
}

#[test]
fn barrier_free_lds_partitions_by_slice_and_keeps_barriers_refused() {
    let ac = inst(65, &[17, 30, 18, 9]);
    let store = inst(62, &[30, 9]);
    let load = inst(61, &[4, 31, 30]);
    let atomic_exch = inst(229, &[4, 32, 30, 11, 9, 9]);
    let m = build_mod([4, 8, 1], Some(32), Some(129), false, &[], &[ac, store, load, atomic_exch], &[]);
    assert_eq!(fold(&m, 64).err(), Some("workgroup memory"));

    let f = fold_v2(&m, 64, true, 32).expect("V2 folds barrier-free LDS");
    check_basic_structure(&f.spirv);
    assert!(f.features.v2 && f.features.flattened && f.features.lds_partitioned);
    assert_eq!(f.folded_local, [64, 1, 1]);

    // Verify OpAccessChain on wg var 18 now has 2 indices (slice, 9).
    let (w, insts) = parse_insts(&f.spirv);
    let ac_inst = insts.iter().find(|&&(op, s, _)| op == 65 && w[s + 3] == 18).expect("rewritten AC");
    assert_eq!(ac_inst.2, 6, "OpAccessChain must prepend slice index: {ac_inst:?}");

    // Workgroup memory + OpControlBarrier MUST stay refused.
    let bar = inst(224, &[11, 11, 9]);
    let with_bar = build_mod([4, 8, 1], Some(32), Some(129), false, &[], &[inst(65, &[17, 30, 18, 9]), bar], &[]);
    assert_eq!(fold_v2(&with_bar, 64, false, 32).err(), Some("a workgroup barrier"));

    // Workgroup memory + OpMemoryBarrier MUST stay refused.
    let membar = inst(225, &[11, 9]);
    let with_membar = build_mod([4, 8, 1], Some(32), Some(129), false, &[], &[inst(65, &[17, 30, 18, 9]), membar], &[]);
    assert_eq!(fold_v2(&with_membar, 64, false, 32).err(), Some("a memory barrier with workgroup memory"));

    // Workgroup memory exceeding 32 KiB doubled budget MUST stay refused.
    let huge_wg = build_mod([4, 8, 1], Some(32), Some(5000), false, &[], &[inst(65, &[17, 30, 18, 9])], &[]);
    assert_eq!(fold_v2(&huge_wg, 64, false, 32).err(), Some("workgroup memory exceeds budget"));

    // Atomic exchange on non-Workgroup pointer MUST stay refused.
    let bad_atomic = build_mod([4, 8, 1], Some(32), Some(129), false, &[], &[inst(229, &[4, 32, 7, 11, 9, 9])], &[]);
    assert_eq!(
        fold_v2(&bad_atomic, 64, false, 32).err(),
        Some("an atomic load, exchange or compare-exchange (a possible spin)")
    );
}

#[test]
fn real_module_v2_smoke() {
    let Some(path) = std::env::var_os("VICTORY_FOLD_V2_SPV") else { return };
    let spirv = std::fs::read(&path).expect("VICTORY_FOLD_V2_SPV");
    let v1 = fold(&spirv, 64);
    let v2 = fold_v2_within(&spirv, 64, true, Limits::OFFLINE);
    match v2 {
        Ok(f) => {
            check_basic_structure(&f.spirv);
            if let Some(out) = std::env::var_os("VICTORY_FOLD_V2_OUT") {
                std::fs::write(out, &f.spirv).expect("VICTORY_FOLD_V2_OUT");
            }
            eprintln!(
                "v2 ok: k={} local={:?} -> {:?} features={:?} v1={:?} ({} -> {} bytes)",
                f.k,
                f.local,
                f.folded_local,
                f.features,
                v1.map(|x| x.k),
                spirv.len(),
                f.spirv.len()
            );
        }
        Err(why) => eprintln!("v2 refused: {why} (v1={:?})", v1.map(|x| x.k)),
    }
}
