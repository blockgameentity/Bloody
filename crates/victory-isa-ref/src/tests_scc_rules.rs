//! SCC rules the scalar ALU had no fixture for (RDNA2 ISA, SOP1/SOP2/SOPK):
//! the lshl-add carry, the 64-bit results' `D != 0`, `s_addk_i32`'s overflow,
//! `s_abs`/`s_bcnt`.

use crate::op::Op;
use crate::run::{Operands, Source, run_one};

fn scc2(op: Op, a: u32, b: u32) -> bool {
    run_one(op, &Operands::with(&[Source::of(a), Source::of(b)])).scc
}

fn pair_scc(op: Op, a: u64, b: u64) -> bool {
    run_one(op, &Operands::with(&[Source::pair(a), Source::pair(b)])).scc
}

#[test]
fn lshl_add_scc_is_the_carry_out_of_32_bits() {
    // (0x8000_0000 << 1) + 0 = 2^32: carry; (1 << 1) + 0xffff_fffe = 2^32: carry.
    assert!(scc2(Op::SLshl1AddU32, 0x8000_0000, 0));
    assert!(scc2(Op::SLshl1AddU32, 1, 0xffff_fffe));
    assert!(!scc2(Op::SLshl1AddU32, 1, 0xffff_fffd));
    assert!(scc2(Op::SLshl4AddU32, 0x1000_0000, 0));
    assert!(!scc2(Op::SLshl4AddU32, 0x0fff_ffff, 0));
}

#[test]
fn b64_results_set_scc_when_nonzero_in_either_dword() {
    assert!(pair_scc(Op::SAndB64, 1 << 40, 1 << 40));
    assert!(!pair_scc(Op::SAndB64, 1 << 40, 1 << 41));
    assert!(pair_scc(Op::SNandB64, u64::MAX, 0));
    assert!(!pair_scc(Op::SNandB64, u64::MAX, u64::MAX));
    // A shift by 32 moves the whole value into the high dword.
    assert!(run_one(Op::SLshlB64, &Operands::with(&[Source::pair(1), Source::of(32)])).scc);
    assert!(!run_one(Op::SLshrB64, &Operands::with(&[Source::pair(1), Source::of(1)])).scc);
}

#[test]
fn addk_scc_is_signed_overflow_of_the_sign_extended_immediate() {
    let k = |d: u32, imm: u32| run_one(Op::SAddkI32, &Operands::with(&[Source::of(d)]).literal(imm));
    assert!(k(0x7fff_ffff, 1).scc);
    assert!(!k(0x7fff_fffe, 1).scc);
    // imm16 0xffff is -1: INT_MIN - 1 overflows, 0 - 1 does not.
    assert!(k(0x8000_0000, 0xffff).scc);
    assert!(!k(0, 0xffff).scc);
    assert_eq!(k(5, 0xfffe).scalar, 3);
}

#[test]
fn abs_and_bcnt_scc_is_the_result_nonzero() {
    let one1 = |op, a: u32| run_one(op, &Operands::with(&[Source::of(a)]));
    let r = one1(Op::SAbsI32, 0x8000_0000);
    assert_eq!((r.scalar, r.scc), (0x8000_0000, true));
    assert!(!one1(Op::SAbsI32, 0).scc);
    assert_eq!(one1(Op::SBcnt1I32B32, 0xff).scalar, 8);
    assert!(!one1(Op::SBcnt1I32B32, 0).scc);
    assert!(!one1(Op::SBcnt0I32B32, u32::MAX).scc);
}
