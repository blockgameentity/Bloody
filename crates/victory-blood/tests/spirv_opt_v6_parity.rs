//! Parity and edge-case tests for `victory_blood::spirv_opt_v6`.

use victory_blood::spirv_opt_v6::{self, DynCoalesceScratch, LOAD_STRIDE, NONE_U32};

#[test]
fn fill_and_copy_u32_avx2_exact() {
    if !spirv_opt_v6::supported() {
        return;
    }
    for n in [0usize, 1, 7, 8, 15, 31, 32, 33, 127, 1024, 4099] {
        let mut dst = vec![0xdead_beefu32; n + 5];
        assert!(spirv_opt_v6::fill_u32(&mut dst, 0x1234_5678, n));
        assert!(dst[..n].iter().all(|&x| x == 0x1234_5678));
        assert!(dst[n..].iter().all(|&x| x == 0xdead_beef));

        let src: Vec<u32> = (0..n + 7).map(|i| (i as u32).wrapping_mul(2654435761)).collect();
        let mut out = vec![0u32; n + 9];
        assert!(spirv_opt_v6::copy_u32(&src, 3, &mut out, 4, n));
        assert_eq!(&out[4..4 + n], &src[3..3 + n]);
        assert!(out[..4].iter().all(|&x| x == 0));
        assert!(out[4 + n..].iter().all(|&x| x == 0));
    }
    // Bounds failures must return false without trapping.
    let mut small = [0u32; 4];
    assert!(!spirv_opt_v6::fill_u32(&mut small, 1, 5));
    assert!(!spirv_opt_v6::copy_u32(&[1, 2], 1, &mut small, 0, 2));
}

fn push_inst(w: &mut Vec<u32>, op: u32, ops: &[u32]) {
    w.push((((ops.len() + 1) as u32) << 16) | op);
    w.extend_from_slice(ops);
}

#[test]
fn parse_stats_and_find_chain_synthetic_diamond() {
    if !spirv_opt_v6::supported() {
        return;
    }
    // Build a minimal SPIR-V module with two consecutive guarded u32 PSB loads sharing
    // (base_u64, len, reach, base_u32) at offsets base_u32 + 0 and base_u32 + 4.
    let mut w = vec![0x0723_0203u32, 0x0001_0400, 0, 80, 0];
    // Types/consts
    push_inst(&mut w, 20, &[1]); // TypeBool %1
    push_inst(&mut w, 21, &[2, 32, 0]); // TypeInt u32 %2
    push_inst(&mut w, 21, &[3, 64, 0]); // TypeInt u64 %3
    push_inst(&mut w, 32, &[4, 5349, 2]); // TypePointer PSB u32 %4
    push_inst(&mut w, 43, &[2, 5, 0]); // u32 0 %5
    push_inst(&mut w, 43, &[2, 6, 4]); // u32 4 %6
    push_inst(&mut w, 33, &[7, 2]); // TypeFunction %7 ()->u32
    // Params/globals (IDs 10..13)
    push_inst(&mut w, 54, &[2, 8, 0, 7]); // Function %8
    push_inst(&mut w, 248, &[20]); // Label %20 (hdr 0)
    // cond0 = (off0 <= eff0) && ((eff0 - off0) >= 4)
    push_inst(&mut w, 176, &[1, 21, 13, 11]); // ULT %21 %13 %11 (off0 < len)
    push_inst(&mut w, 169, &[2, 22, 21, 12, 5]); // Select %22 %21 %12 %5 (eff0)
    push_inst(&mut w, 178, &[1, 23, 13, 22]); // ULE %23 %13 %22
    push_inst(&mut w, 130, &[2, 24, 22, 13]); // ISub %24 %22 %13
    push_inst(&mut w, 174, &[1, 25, 24, 6]); // UGE %25 %24 %6
    push_inst(&mut w, 167, &[1, 26, 23, 25]); // LogicalAnd %26
    push_inst(&mut w, 247, &[30, 0]); // SelectionMerge %30
    push_inst(&mut w, 250, &[26, 29, 30]); // BranchConditional
    push_inst(&mut w, 248, &[29]); // Label %29 (then 0)
    push_inst(&mut w, 113, &[3, 31, 13]); // UConvert u64 %31 %13
    push_inst(&mut w, 128, &[3, 32, 10, 31]); // IAdd %32 %10 %31
    push_inst(&mut w, 120, &[4, 33, 32]); // ConvertUToPtr %33 %32
    push_inst(&mut w, 61, &[2, 34, 33]); // Load %34 %33
    push_inst(&mut w, 249, &[30]); // Branch %30
    push_inst(&mut w, 248, &[30]); // Label %30 (merge 0 / hdr 1)
    push_inst(&mut w, 245, &[2, 35, 34, 29, 5, 20]); // Phi %35
    // Diamond 1: off1 = off0 + 4
    push_inst(&mut w, 128, &[2, 40, 13, 6]); // IAdd %40 %13 %6
    push_inst(&mut w, 176, &[1, 41, 40, 11]);
    push_inst(&mut w, 169, &[2, 42, 41, 12, 5]);
    push_inst(&mut w, 178, &[1, 43, 40, 42]);
    push_inst(&mut w, 130, &[2, 44, 42, 40]);
    push_inst(&mut w, 174, &[1, 45, 44, 6]);
    push_inst(&mut w, 167, &[1, 46, 43, 45]);
    push_inst(&mut w, 247, &[50, 0]);
    push_inst(&mut w, 250, &[46, 49, 50]);
    push_inst(&mut w, 248, &[49]); // Label %49 (then 1)
    push_inst(&mut w, 113, &[3, 51, 40]);
    push_inst(&mut w, 128, &[3, 52, 10, 51]);
    push_inst(&mut w, 120, &[4, 53, 52]);
    push_inst(&mut w, 61, &[2, 54, 53]);
    push_inst(&mut w, 249, &[50]);
    push_inst(&mut w, 248, &[50]); // Label %50 (merge 1)
    push_inst(&mut w, 245, &[2, 55, 54, 49, 5, 30]); // Phi %55
    push_inst(&mut w, 254, &[35]); // ReturnValue
    push_inst(&mut w, 56, &[]); // FunctionEnd

    let mut op_class = vec![0u8; 65536];
    for op in [20, 21, 32, 33, 43, 54, 61, 113, 120, 128, 130, 167, 169, 174, 176, 178, 245] {
        op_class[op] = 5; // valid + def1
    }
    for op in [56, 247, 248, 249, 250, 254] {
        op_class[op] = 1; // valid
    }
    for op in [128, 130, 167, 169, 174, 176, 178] {
        op_class[op] |= 8; // hoistable sep
    }

    let mut sc = DynCoalesceScratch { words: w, ..Default::default() };
    let bound = 80;
    sc.reserve_for(sc.words.len(), bound);
    assert_eq!(spirv_opt_v6::parse_index(&mut sc, &op_class, bound), Some(true));
    assert_eq!(sc.out_meta[7], 1); // 1 function
    let (fs, fe) = (sc.fn_start[0], sc.fn_end[0]);
    let nb = spirv_opt_v6::build_fn_stats(&mut sc, &op_class, fs, fe, bound).unwrap();
    assert_eq!(nb, 5);
    let (clen, n_seps) = spirv_opt_v6::find_chain(&mut sc, &op_class, nb, bound).unwrap();
    assert_eq!(clen, 2);
    assert_eq!(n_seps, 7); // IAdd + ULT + Select + ULE + ISub + UGE + LogicalAnd
    assert_eq!(sc.out_loads[5], 0); // coff 0
    assert_eq!(sc.out_loads[LOAD_STRIDE + 5], 4); // coff 4
    assert_eq!(sc.out_loads[4], NONE_U32); // no align mask
}
