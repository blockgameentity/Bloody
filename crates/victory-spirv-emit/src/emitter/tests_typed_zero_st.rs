use std::collections::HashMap;

use super::*;
use crate::validate::validate;
use victory_spirv::ops::Op;

fn name_words(s: &[u8]) -> Vec<u32> {
    let mut out = Vec::new();
    for chunk in s.chunks(4) {
        let mut b = [0u8; 4];
        b[..chunk.len()].copy_from_slice(chunk);
        out.push(u32::from_le_bytes(b));
    }
    out
}

fn validate_ok(spv: &[u8]) {
    let res = validate(spv);
    assert!(res.reason().is_none(), "spirv-val failed: {:?}", res.reason());
}

fn fn_names(spv: &[u8]) -> Vec<String> {
    let (w, insts) = to_words(spv).expect("words");
    let mut names = Vec::new();
    for &i in &insts {
        if i.op == OP_NAME
            && let Some(s) = read_name(ops_of(&w, i))
        {
            names.push(s);
        }
    }
    names
}

/// Builds a valid compute shader with `typed_enc`, `typed_st(base, off, code, r0, r1, r2, r3)`
/// (recording the returned `(v0, m0, v1, m1)` into `OUT`), and `main` calling `typed_st`
/// once per entry in `calls`.
fn build_module_inner(calls: &[(u32, [u32; 4])], use_neg_zero: bool) -> Vec<u8> {
    const VOID: u32 = 1;
    const BOOL: u32 = 2;
    const U32: u32 = 3;
    const U64: u32 = 4;
    const F32: u32 = 5;
    const V4U32: u32 = 6;
    const PTR_V4: u32 = 7;
    const OUT: u32 = 8;
    const FN_MAIN: u32 = 9;
    const FN_ENC: u32 = 10;
    const FN_ST: u32 = 11;
    const MAIN: u32 = 12;
    const ENC: u32 = 13;
    const ST: u32 = 14;
    const C0: u32 = 15;
    const C1: u32 = 16;
    const C2: u32 = 17;
    const C3: u32 = 18;
    const C0_64: u32 = 19;
    const C_NEG0: u32 = 20;
    const C_NZ: u32 = 21;
    const STRUCT_OUT: u32 = 22;
    const PTR_STRUCT: u32 = 23;
    const ENTRY_MAIN: u32 = 24;
    const ENTRY_ENC: u32 = 25;
    const ENTRY_ST: u32 = 26;
    const ST_P_BASE: u32 = 27;
    const ST_P_OFF: u32 = 28;
    const ST_P_CODE: u32 = 29;
    const ST_P_R: [u32; 4] = [30, 31, 32, 33];
    const ENC_P: [u32; 5] = [34, 35, 36, 37, 38];
    let mut next = 40u32;
    let mut fresh = || {
        let id = next;
        next += 1;
        id
    };
    let mut w = vec![0x0723_0203, 0x0001_0300, 0, 0, 0];
    let raw_ty = if use_neg_zero { F32 } else { U32 };
    let mut push = |op: Op, ops: &[u32]| w.extend(encode(op as u32, ops));

    push(Op::Capability, &[1]);
    push(Op::Capability, &[11]);
    push(Op::MemoryModel, &[0, 1]);
    push(Op::EntryPoint, &[&[5, MAIN][..], &name_words(b"main\0")].concat());
    push(Op::ExecutionMode, &[MAIN, 17, 1, 1, 1]);
    push(Op::Name, &[&[ENC][..], &name_words(b"typed_enc\0")].concat());
    push(Op::Name, &[&[ST][..], &name_words(b"typed_st\0")].concat());
    push(Op::MemberDecorate, &[STRUCT_OUT, 0, 35, 0]);
    push(Op::Decorate, &[STRUCT_OUT, 2]);
    push(Op::Decorate, &[OUT, 34, 0]);
    push(Op::Decorate, &[OUT, 33, 0]);

    push(Op::TypeVoid, &[VOID]);
    push(Op::TypeBool, &[BOOL]);
    push(Op::TypeInt, &[U32, 32, 0]);
    push(Op::TypeInt, &[U64, 64, 0]);
    push(Op::TypeFloat, &[F32, 32]);
    push(Op::TypeVector, &[V4U32, U32, 4]);
    push(Op::TypeStruct, &[STRUCT_OUT, V4U32]);
    push(Op::TypePointer, &[PTR_STRUCT, 12, STRUCT_OUT]);
    push(Op::TypePointer, &[PTR_V4, 12, V4U32]);
    push(Op::TypeFunction, &[FN_MAIN, VOID]);
    push(Op::TypeFunction, &[FN_ENC, V4U32, U32, U32, U32, U32, V4U32]);
    push(Op::TypeFunction, &[FN_ST, VOID, U64, U32, U32, raw_ty, raw_ty, raw_ty, raw_ty]);
    push(Op::Constant, &[U32, C0, 0]);
    push(Op::Constant, &[U32, C1, 1]);
    push(Op::Constant, &[U32, C2, 2]);
    push(Op::Constant, &[U32, C3, 3]);
    push(Op::Constant, &[U64, C0_64, 0, 0]);
    let c_pos0 = fresh();
    push(Op::Constant, &[F32, c_pos0, 0]);
    push(Op::Constant, &[F32, C_NEG0, 0x8000_0000]);
    push(Op::Constant, &[raw_ty, C_NZ, if use_neg_zero { 1.0f32.to_bits() } else { 7 }]);
    push(Op::Variable, &[PTR_STRUCT, OUT, 12]);
    let mut code_consts = HashMap::new();
    for &(code, _) in calls {
        code_consts.entry(code).or_insert_with(|| {
            let cid = fresh();
            push(Op::Constant, &[U32, cid, code]);
            cid
        });
    }

    // `main`
    push(Op::Function, &[VOID, MAIN, 0, FN_MAIN]);
    push(Op::Label, &[ENTRY_MAIN]);
    for &(code, raws) in calls {
        let cid = code_consts[&code];
        let mut rids = [if use_neg_zero { c_pos0 } else { C0 }; 4];
        for (i, &rv) in raws.iter().enumerate() {
            rids[i] = match (use_neg_zero, rv) {
                (true, 0) => c_pos0,
                (true, 0x8000_0000) => C_NEG0,
                (false, 0) => C0,
                _ => C_NZ,
            };
        }
        let call_res = fresh();
        push(Op::FunctionCall, &[VOID, call_res, ST, C0_64, C0, cid, rids[0], rids[1], rids[2], rids[3]]);
    }
    push(Op::Return, &[]);
    push(Op::FunctionEnd, &[]);

    // `typed_enc` (identity stub returning `acc`)
    push(Op::Function, &[V4U32, ENC, 0, FN_ENC]);
    for &p in &ENC_P {
        let ty = if p == ENC_P[4] { V4U32 } else { U32 };
        push(Op::FunctionParameter, &[ty, p]);
    }
    push(Op::Label, &[ENTRY_ENC]);
    push(Op::ReturnValue, &[ENC_P[4]]);
    push(Op::FunctionEnd, &[]);

    // `typed_st` (chains 4 `typed_enc` calls and stores result vector to `OUT.0`)
    push(Op::Function, &[VOID, ST, 2, FN_ST]); // Inline = 2
    push(Op::FunctionParameter, &[U64, ST_P_BASE]);
    push(Op::FunctionParameter, &[U32, ST_P_OFF]);
    push(Op::FunctionParameter, &[U32, ST_P_CODE]);
    for &rp in &ST_P_R {
        push(Op::FunctionParameter, &[raw_ty, rp]);
    }
    push(Op::Label, &[ENTRY_ST]);
    let mut cast_r = [0u32; 4];
    for i in 0..4 {
        cast_r[i] = if use_neg_zero {
            let b = fresh();
            push(Op::Bitcast, &[U32, b, ST_P_R[i]]);
            b
        } else {
            ST_P_R[i]
        };
    }
    let mut acc = fresh();
    push(Op::CompositeConstruct, &[V4U32, acc, C0, C0, C0, C0]);
    for (k, &ck) in [C0, C1, C2, C3].iter().enumerate() {
        let r = fresh();
        push(Op::FunctionCall, &[V4U32, r, ENC, ST_P_CODE, cast_r[k], cast_r[k], ck, acc]);
        acc = r;
    }
    let ptr = fresh();
    push(Op::AccessChain, &[PTR_V4, ptr, OUT, C0]);
    push(Op::Store, &[ptr, acc]);
    push(Op::Return, &[]);
    push(Op::FunctionEnd, &[]);

    w[3] = next;
    to_bytes(&w)
}

/// Evaluates `typed_st_zero(0, 0, code)` by interpreting its straight-line SSA ops.
fn eval_zero_masks(spv: &[u8], code: u32) -> [u32; 4] {
    let (w, insts) = to_words(spv).expect("words");
    let mut consts = HashMap::new();
    let mut zero_fn = None;
    for &i in &insts {
        let o = ops_of(&w, i);
        if i.op == OP_CONSTANT && o.len() == 3 {
            consts.insert(o[1], o[2]);
        } else if i.op == OP_NAME && read_name(o).as_deref() == Some("typed_st_zero") {
            zero_fn = Some(o[0]);
        }
    }
    let zf = zero_fn.expect("typed_st_zero present");
    let &(s, e) = find_functions(&insts).iter().find(|&&(s, _)| ops_of(&w, insts[s])[1] == zf).expect("fn body");
    let mut vals = consts;
    let mut vecs: HashMap<u32, [u32; 4]> = HashMap::new();
    let mut params = Vec::new();
    for &i in &insts[s + 1..e] {
        let o = ops_of(&w, i);
        match i.op {
            OP_FUNCTION_PARAM => params.push(o[1]),
            OP_BITWISE_AND => {
                vals.insert(o[1], vals[&o[2]] & vals[&o[3]]);
            }
            OP_BITWISE_OR => {
                vals.insert(o[1], vals[&o[2]] | vals[&o[3]]);
            }
            OP_IADD => {
                vals.insert(o[1], vals[&o[2]].wrapping_add(vals[&o[3]]));
            }
            OP_SHR => {
                vals.insert(o[1], vals[&o[2]] >> (vals[&o[3]] & 31));
            }
            OP_IEQUAL => {
                vals.insert(o[1], u32::from(vals[&o[2]] == vals[&o[3]]));
            }
            OP_ULT => {
                vals.insert(o[1], u32::from(vals[&o[2]] < vals[&o[3]]));
            }
            OP_SELECT => {
                let c = vals[&o[2]] != 0;
                vals.insert(o[1], vals[&o[if c { 3 } else { 4 }]]);
            }
            OP_COMPOSITE_CONSTRUCT => {
                vecs.insert(o[1], [vals[&o[2]], vals[&o[3]], vals[&o[4]], vals[&o[5]]]);
            }
            _ if i.op == Op::Store as u32 => return vecs[&o[1]],
            _ => {}
        }
        if params.len() == 3 {
            vals.insert(params[2], code);
        }
    }
    panic!("no store found in typed_st_zero");
}

#[test]
fn all_zero_removes_typed_st_and_typed_enc() {
    let spv = build_module_inner(&[(0, [0, 0, 0, 0]), (3, [0, 0, 0, 0])], false);
    validate_ok(&spv);
    let out = run(&spv).expect("should rewrite");
    validate_ok(&out);
    let names = fn_names(&out);
    assert!(names.contains(&"typed_st_zero".to_string()), "names={names:?}");
    assert!(!names.contains(&"typed_st".to_string()), "typed_st should be dropped: {names:?}");
    assert!(!names.contains(&"typed_enc".to_string()), "typed_enc should be dropped: {names:?}");
}

#[test]
fn mixed_zero_and_nonzero_keeps_typed_st_for_nonzero() {
    let spv = build_module_inner(&[(0, [0, 0, 0, 0]), (3, [1, 0, 0, 0])], false);
    validate_ok(&spv);
    let out = run(&spv).expect("should rewrite");
    validate_ok(&out);
    let names = fn_names(&out);
    assert!(names.contains(&"typed_st_zero".to_string()));
    assert!(names.contains(&"typed_st".to_string()));
    assert!(names.contains(&"typed_enc".to_string()));
}

#[test]
fn neg_zero_is_not_specialized() {
    let spv = build_module_inner(&[(0, [0x8000_0000, 0, 0, 0])], true);
    validate_ok(&spv);
    assert!(run(&spv).is_none(), "-0.0 must not be treated as +0");
}

#[test]
fn emitted_zero_masks_match_every_class_and_count() {
    let spv = build_module_inner(&[(0, [0, 0, 0, 0])], false);
    let out = run(&spv).expect("should rewrite");
    validate_ok(&out);
    for cls in 0..4u32 {
        for cnt in 1..=4u32 {
            let code = (cls << 2) | (cnt - 1);
            let got = eval_zero_masks(&out, code);
            let mut want_m0 = 0u32;
            let mut want_m1 = 0u32;
            for k in 0..cnt {
                if cls == 1 && k >= 2 {
                    want_m1 |= if k == 2 { 0x0000_FFFF } else { 0xFFFF_0000 };
                } else {
                    want_m0 |= channel_mask(cls as usize, k as usize);
                }
            }
            assert_eq!(got, [0, want_m0, 0, want_m1], "cls={cls} cnt={cnt}");
        }
    }
}

#[test]
fn disabled_by_default() {
    force(None);
    let mut spv = build_module_inner(&[(0, [0, 0, 0, 0])], false);
    let orig = spv.clone();
    apply(&mut spv);
    assert_eq!(spv, orig, "VICTORY_TYPED_ZERO_ST must default off");
}
