//! Unit tests for `wave_butterfly` (`VICTORY_WAVE_BUTTERFLY`).

use victory_spirv::enums::BuiltIn;
use victory_spirv::ops::{Capability, Op};

use super::guard_spv::{encode, ops_of, to_bytes, to_words};
use super::wave_butterfly;

const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;

struct ModBuf {
    words: Vec<u32>,
    next_id: u32,
}

impl ModBuf {
    fn new() -> Self {
        Self { words: vec![0x0723_0203, 0x0001_0300, 0, 0, 0], next_id: 1 }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn op(&mut self, op: Op, ops: &[u32]) {
        self.words.extend_from_slice(&encode(op as u32, ops));
    }

    fn finish(mut self) -> Vec<u8> {
        self.words[3] = self.next_id;
        to_bytes(&self.words)
    }
}

struct Header {
    glsl: u32,
    u32_ty: u32,
    i32_ty: u32,
    f32_ty: u32,
    void_ty: u32,
    fn_ty: u32,
    c0: u32,
    c1: u32,
    c3: u32,
    c7: u32,
    c15: u32,
    c16: u32,
    c_mask_f8: u32,
    c_mask_f0: u32,
    c_dpp_2: u32,
    c_dpp_4: u32,
    lane_var: u32,
    out_ptr_ty: u32,
    out_var: u32,
}

fn build_header(m: &mut ModBuf, include_arith_cap: bool) -> Header {
    m.op(Op::Capability, &[Capability::Shader as u32]);
    m.op(Op::Capability, &[Capability::GroupNonUniform as u32]);
    m.op(Op::Capability, &[Capability::GroupNonUniformShuffle as u32]);
    if include_arith_cap {
        m.op(Op::Capability, &[Capability::GroupNonUniformArithmetic as u32]);
    }
    let glsl = m.id();
    m.op(
        Op::ExtInstImport,
        &[
            glsl,
            u32::from_le_bytes(*b"GLSL"),
            u32::from_le_bytes(*b".std"),
            u32::from_le_bytes(*b".450"),
            0,
        ],
    );
    m.op(Op::MemoryModel, &[0, 1]); // Logical, GLSL450
    let entry = m.id();
    let lane_var = m.id();
    let out_var = m.id();
    m.op(Op::EntryPoint, &[5, entry, u32::from_le_bytes(*b"main"), 0, lane_var, out_var]);
    m.op(Op::ExecutionMode, &[entry, 17, 32, 1, 1]); // LocalSize 32 1 1
    m.op(Op::Decorate, &[lane_var, 11, BuiltIn::SubgroupLocalInvocationId as u32]);
    let void_ty = m.id();
    m.op(Op::TypeVoid, &[void_ty]);
    let fn_ty = m.id();
    m.op(Op::TypeFunction, &[fn_ty, void_ty]);
    let u32_ty = m.id();
    m.op(Op::TypeInt, &[u32_ty, 32, 0]);
    let i32_ty = m.id();
    m.op(Op::TypeInt, &[i32_ty, 32, 1]);
    let f32_ty = m.id();
    m.op(Op::TypeFloat, &[f32_ty, 32]);
    let in_ptr_ty = m.id();
    m.op(Op::TypePointer, &[in_ptr_ty, 1, u32_ty]); // Input
    let out_ptr_ty = m.id();
    m.op(Op::TypePointer, &[out_ptr_ty, 4, u32_ty]); // Workgroup
    let c0 = m.id();
    m.op(Op::Constant, &[u32_ty, c0, 0]);
    let c1 = m.id();
    m.op(Op::Constant, &[u32_ty, c1, 1]);
    let c3 = m.id();
    m.op(Op::Constant, &[u32_ty, c3, 3]);
    let c7 = m.id();
    m.op(Op::Constant, &[u32_ty, c7, 7]);
    let c15 = m.id();
    m.op(Op::Constant, &[u32_ty, c15, 15]);
    let c16 = m.id();
    m.op(Op::Constant, &[u32_ty, c16, 16]);
    let c_mask_f8 = m.id();
    m.op(Op::Constant, &[u32_ty, c_mask_f8, 0xFFFF_FFF8]);
    let c_mask_f0 = m.id();
    m.op(Op::Constant, &[u32_ty, c_mask_f0, 0xFFFF_FFF0]);
    let c_dpp_2 = m.id();
    m.op(Op::Constant, &[u32_ty, c_dpp_2, 9_658_386]);
    let c_dpp_4 = m.id();
    m.op(Op::Constant, &[u32_ty, c_dpp_4, 2_340]);
    m.op(Op::Variable, &[in_ptr_ty, lane_var, 1]);
    m.op(Op::Variable, &[out_ptr_ty, out_var, 4]);
    let _ = entry;
    Header {
        glsl,
        u32_ty,
        i32_ty,
        f32_ty,
        void_ty,
        fn_ty,
        c0,
        c1,
        c3,
        c7,
        c15,
        c16,
        c_mask_f8,
        c_mask_f0,
        c_dpp_2,
        c_dpp_4,
        lane_var,
        out_ptr_ty,
        out_var,
    }
}

/// Emits the shared DPP8 (`[2,2,0,0,6,6,4,4]`, `[4,4,4,4,0,0,0,0]`) and `permlanex16` indices.
fn emit_indices(m: &mut ModBuf, h: &Header) -> (u32, u32, u32) {
    let lane = m.id();
    m.op(Op::Load, &[h.u32_ty, lane, h.lane_var]);
    let lo = m.id();
    m.op(Op::BitwiseAnd, &[h.u32_ty, lo, lane, h.c7]);
    let sh = m.id();
    m.op(Op::IMul, &[h.u32_ty, sh, lo, h.c3]);
    let hi = m.id();
    m.op(Op::BitwiseAnd, &[h.u32_ty, hi, lane, h.c_mask_f8]);
    let d2_s = m.id();
    m.op(Op::ShiftRightLogical, &[h.u32_ty, d2_s, h.c_dpp_2, sh]);
    let d2_m = m.id();
    m.op(Op::BitwiseAnd, &[h.u32_ty, d2_m, d2_s, h.c7]);
    let idx_d2 = m.id();
    m.op(Op::BitwiseOr, &[h.u32_ty, idx_d2, hi, d2_m]);
    let d4_s = m.id();
    m.op(Op::ShiftRightLogical, &[h.u32_ty, d4_s, h.c_dpp_4, sh]);
    let d4_m = m.id();
    m.op(Op::BitwiseAnd, &[h.u32_ty, d4_m, d4_s, h.c7]);
    let idx_d4 = m.id();
    m.op(Op::BitwiseOr, &[h.u32_ty, idx_d4, hi, d4_m]);
    let px = m.id();
    m.op(Op::BitwiseXor, &[h.u32_ty, px, lane, h.c16]);
    let idx_p16 = m.id();
    m.op(Op::BitwiseAnd, &[h.u32_ty, idx_p16, px, h.c_mask_f0]);
    (idx_d2, idx_d4, idx_p16)
}

fn count_op(bytes: &[u8], op: Op) -> usize {
    let (w, insts) = to_words(bytes).unwrap();
    let _ = w;
    insts.iter().filter(|i| i.op == op as u32).count()
}

fn has_cap(bytes: &[u8], cap: Capability) -> bool {
    let (w, insts) = to_words(bytes).unwrap();
    insts.iter().any(|&i| i.op == Op::Capability as u32 && ops_of(&w, i) == [cap as u32])
}

fn build_float_butterfly(glsl_op: u32, with_barrier: bool, leak_mid: bool) -> Vec<u8> {
    let mut m = ModBuf::new();
    let h = build_header(&mut m, false);
    let f = 6; // matches EntryPoint placeholder if fixed below
    let _ = f;
    let fn_id = m.words[find_entry_word(&m.words)];
    let lbl = m.id();
    m.op(Op::Function, &[h.void_ty, fn_id, 0, h.fn_ty]);
    m.op(Op::Label, &[lbl]);
    let (idx_d2, idx_d4, idx_p16) = emit_indices(&mut m, &h);
    let raw = m.id();
    m.op(Op::Load, &[h.u32_ty, raw, h.out_var]);
    let x0 = m.id();
    m.op(Op::Bitcast, &[h.f32_ty, x0, raw]);

    let steps = [
        (true, h.c1),
        (false, idx_d2),
        (false, idx_d4),
        (true, h.c15),
        (false, idx_p16),
    ];
    let mut cur = x0;
    let mut mid = 0;
    for (k, &(is_xor, arg)) in steps.iter().enumerate() {
        if with_barrier && k == 2 {
            m.op(Op::ControlBarrier, &[h.c3, h.c3, h.c0]);
        }
        let bi = m.id();
        m.op(Op::Bitcast, &[h.i32_ty, bi, cur]);
        let sh = m.id();
        if is_xor {
            m.op(Op::GroupNonUniformShuffleXor, &[h.i32_ty, sh, h.c3, bi, arg]);
        } else {
            m.op(Op::GroupNonUniformShuffle, &[h.i32_ty, sh, h.c3, bi, arg]);
        }
        let bf = m.id();
        m.op(Op::Bitcast, &[h.f32_ty, bf, sh]);
        let next = m.id();
        m.op(Op::ExtInst, &[h.f32_ty, next, h.glsl, glsl_op, bf, cur]);
        if k == 2 {
            mid = next;
        }
        cur = next;
    }
    let out_u = m.id();
    m.op(Op::Bitcast, &[h.u32_ty, out_u, cur]);
    let stored = if leak_mid {
        let mid_u = m.id();
        m.op(Op::Bitcast, &[h.u32_ty, mid_u, mid]);
        let sum = m.id();
        m.op(Op::IAdd, &[h.u32_ty, sum, out_u, mid_u]);
        sum
    } else {
        out_u
    };
    let _ = h.out_ptr_ty;
    m.op(Op::Store, &[h.out_var, stored]);
    m.op(Op::Return, &[]);
    m.op(Op::FunctionEnd, &[]);
    m.finish()
}

fn find_entry_word(words: &[u32]) -> usize {
    let mut at = 5;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        if (words[at] & 0xffff) == Op::EntryPoint as u32 {
            return at + 2;
        }
        at += len;
    }
    panic!("no EntryPoint");
}

fn build_iadd_butterfly(double_count_step: bool, with_trailing_shfl0: bool) -> Vec<u8> {
    let mut m = ModBuf::new();
    let h = build_header(&mut m, true);
    let fn_id = m.words[find_entry_word(&m.words)];
    let lbl = m.id();
    m.op(Op::Function, &[h.void_ty, fn_id, 0, h.fn_ty]);
    m.op(Op::Label, &[lbl]);
    let (idx_d2, idx_d4, idx_p16) = emit_indices(&mut m, &h);
    let raw = m.id();
    m.op(Op::Load, &[h.u32_ty, raw, h.out_var]);
    let x0 = m.id();
    m.op(Op::Bitcast, &[h.i32_ty, x0, raw]);

    let steps = [
        (true, h.c1),
        (false, if double_count_step { h.c1 } else { idx_d2 }),
        (false, idx_d4),
        (true, h.c15),
        (false, idx_p16),
    ];
    let mut cur = x0;
    for &(is_xor, arg) in &steps {
        let sh = m.id();
        if is_xor {
            m.op(Op::GroupNonUniformShuffleXor, &[h.i32_ty, sh, h.c3, cur, arg]);
        } else {
            m.op(Op::GroupNonUniformShuffle, &[h.i32_ty, sh, h.c3, cur, arg]);
        }
        let next = m.id();
        m.op(Op::IAdd, &[h.i32_ty, next, sh, cur]);
        cur = next;
    }
    if with_trailing_shfl0 {
        let bc = m.id();
        m.op(Op::GroupNonUniformShuffle, &[h.i32_ty, bc, h.c3, cur, h.c0]);
        cur = bc;
    }
    let out_u = m.id();
    m.op(Op::Bitcast, &[h.u32_ty, out_u, cur]);
    m.op(Op::Store, &[h.out_var, out_u]);
    m.op(Op::Return, &[]);
    m.op(Op::FunctionEnd, &[]);
    m.finish()
}

#[test]
fn collapses_float_nmin_and_nmax_butterflies_and_inserts_cap() {
    for (glsl_op, expected) in [
        (GLSL_NMIN, Op::GroupNonUniformFMin),
        (GLSL_NMAX, Op::GroupNonUniformFMax),
    ] {
        let input = build_float_butterfly(glsl_op, false, false);
        assert!(!has_cap(&input, Capability::GroupNonUniformArithmetic));
        let out = wave_butterfly::run(&input).expect("butterfly should collapse");
        assert!(has_cap(&out, Capability::GroupNonUniformArithmetic));
        assert_eq!(count_op(&out, expected), 1);
        assert_eq!(count_op(&out, Op::GroupNonUniformShuffle), 0);
        assert_eq!(count_op(&out, Op::GroupNonUniformShuffleXor), 0);
        assert_eq!(count_op(&out, Op::ExtInst), 0);
    }
}

#[test]
fn collapses_iadd_butterfly_and_trailing_shuffle_zero() {
    let input = build_iadd_butterfly(false, true);
    let out = wave_butterfly::run(&input).expect("iadd butterfly should collapse");
    assert_eq!(count_op(&out, Op::GroupNonUniformIAdd), 1);
    assert_eq!(count_op(&out, Op::GroupNonUniformShuffle), 0);
    assert_eq!(count_op(&out, Op::GroupNonUniformShuffleXor), 0);
    assert_eq!(count_op(&out, Op::IAdd), 0);
}

#[test]
fn rejects_incomplete_iadd_butterfly() {
    let input = build_iadd_butterfly(true, false);
    assert!(wave_butterfly::run(&input).is_none());
}

#[test]
fn rejects_intervening_barrier() {
    let input = build_float_butterfly(GLSL_NMIN, true, false);
    assert!(wave_butterfly::run(&input).is_none());
}

#[test]
fn rejects_external_use_of_intermediate() {
    let input = build_float_butterfly(GLSL_NMIN, false, true);
    assert!(wave_butterfly::run(&input).is_none());
}

#[test]
fn default_off_leaves_bytes_unchanged() {
    let input = build_float_butterfly(GLSL_NMIN, false, false);
    let mut bytes = input.clone();
    // Assumes VICTORY_WAVE_BUTTERFLY is unset in default test runs.
    if std::env::var_os("VICTORY_WAVE_BUTTERFLY").is_none() {
        wave_butterfly::apply(&mut bytes);
        assert_eq!(bytes, input);
    }
}
