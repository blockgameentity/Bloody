//! The reference side's DPP, VOP3P half selection and VOP3 output modifiers on hand-assembled
//! instructions, with every expected word worked out from the manual's rules by hand.

use std::collections::{BTreeSet, HashMap};

use victory_isa_ref::Wave;

use super::fake::{Mem, Side};
use super::native::{Flow, Native};

const END: u32 = 0xBF81_0000;

/// Runs `words` + `s_endpgm` from `wave`, the one-lane model at `lane` or the whole wave.
fn run(words: &[u32], wave64: bool, wave: Wave, lane: usize, full: bool) -> Result<Wave, String> {
    let mut code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    code.extend_from_slice(&END.to_le_bytes());
    let list = victory_shader::gfx10::decode(&code).map_err(|e| e.to_string())?;
    let at: HashMap<usize, usize> = list.iter().enumerate().map(|(i, x)| (x.offset, i)).collect();
    let mut mem = Mem::new(1, Side::Native, Vec::new());
    let mut n = Native::new(wave, wave64, lane, &mut mem, BTreeSet::new());
    n.full = full;
    let mut pc = 0;
    loop {
        match n.step(&list, &at, pc)? {
            Flow::Next(p) | Flow::Barrier(p) => pc = p,
            Flow::End => return Ok(n.wave),
        }
    }
}

fn name_of(words: &[u32]) -> String {
    let code: Vec<u8> = words.iter().chain([&END]).flat_map(|w| w.to_le_bytes()).collect();
    let list = victory_shader::gfx10::decode(&code).unwrap();
    assert_eq!(list[1].offset, 4 * words.len(), "{} is not {} words", list[0].name().unwrap_or("?"), words.len());
    list[0].name().unwrap_or("?").to_owned()
}

/// v0 = 0x100 + lane, v1 = 100 + lane, v3 (the old destination) = 0xdead_0000 + lane.
fn seeded(exec: u64) -> Wave {
    let mut w = Wave::new();
    for l in 0..64 {
        w.vgpr[0][l] = 0x100 + l as u32;
        w.vgpr[1][l] = 100 + l as u32;
        w.vgpr[3][l] = 0xdead_0000 + l as u32;
    }
    w.exec = exec;
    w
}

/// `v_add_nc_u32_dpp v3, v0, v1 <ctrl>` (VOP2 0x25 with the DPP16 word).
fn add_dpp16(ctrl: u32, row_mask: u32, bank_mask: u32, bound_ctrl: bool, fi: bool) -> [u32; 2] {
    [
        0x25 << 25 | 3 << 17 | 1 << 9 | 0xFA,
        ctrl << 8 | u32::from(fi) << 18 | u32::from(bound_ctrl) << 19 | bank_mask << 24 | row_mask << 28,
    ]
}

#[test]
fn encodings_are_the_instructions_named() {
    assert_eq!(name_of(&add_dpp16(0x111, 0xf, 0xf, false, false)), "v_add_nc_u32");
    assert_eq!(name_of(&pk(0x0a, 0, 0b11, 0, 0)), "v_pk_add_u16");
    assert_eq!(name_of(&pk(0x0f, 0, 0b11, 0, 0)), "v_pk_add_f16");
}

/// Whole wave, every lane on: `row_shr:1` reads the lane below inside the row; the row's first
/// lane keeps the old word without `bound_ctrl` and reads zero with it.
#[test]
fn whole_wave_row_shr() {
    let w = run(&add_dpp16(0x111, 0xf, 0xf, false, false), false, seeded(0xffff_ffff), 0, true).unwrap();
    assert_eq!(w.vgpr[3][5], 0x104 + 105);
    assert_eq!(w.vgpr[3][16], 0xdead_0010);
    let w = run(&add_dpp16(0x111, 0xf, 0xf, true, false), false, seeded(0xffff_ffff), 0, true).unwrap();
    assert_eq!(w.vgpr[3][16], 116);
}

/// A disabled source lane without `fi`: no write (the reference wrote zero data here whatever
/// `bound_ctrl` said); zero with `bound_ctrl`; read as it stands with `fi`.
#[test]
fn whole_wave_disabled_source_lane() {
    let exec = 0xffff_ffff & !(1 << 4);
    let w = run(&add_dpp16(0x111, 0xf, 0xf, false, false), false, seeded(exec), 0, true).unwrap();
    assert_eq!(w.vgpr[3][5], 0xdead_0005);
    let w = run(&add_dpp16(0x111, 0xf, 0xf, true, false), false, seeded(exec), 0, true).unwrap();
    assert_eq!(w.vgpr[3][5], 105);
    let w = run(&add_dpp16(0x111, 0xf, 0xf, false, true), false, seeded(exec), 0, true).unwrap();
    assert_eq!(w.vgpr[3][5], 0x104 + 105);
}

/// `row_half_mirror` in the third row of a wave64 wave: lane 41 reads lane 46.
#[test]
fn whole_wave64_half_mirror() {
    let w = run(&add_dpp16(0x141, 0xf, 0xf, false, false), true, seeded(u64::MAX), 0, true).unwrap();
    assert_eq!(w.vgpr[3][41], 0x100 + 46 + 141);
}

/// The one-lane model (EXEC = lane 9 alone): a control that reads the lane itself runs, an
/// invalid source is zero or no write, and a source in a lane it does not hold is refused.
#[test]
fn one_lane_dpp() {
    let exec = 1 << 9;
    // quad_perm:[0,1,2,3] (0xe4): the lane itself.
    let w = run(&add_dpp16(0xe4, 0xf, 0xf, false, false), false, seeded(exec), 9, false).unwrap();
    assert_eq!(w.vgpr[3][9], 0x109 + 109);
    let w = run(&add_dpp16(0x111, 0xf, 0xf, true, false), false, seeded(exec), 9, false).unwrap();
    assert_eq!(w.vgpr[3][9], 109);
    let w = run(&add_dpp16(0x111, 0xf, 0xf, false, false), false, seeded(exec), 9, false).unwrap();
    assert_eq!(w.vgpr[3][9], 0xdead_0009);
    let e = run(&add_dpp16(0x111, 0xf, 0xf, false, true), false, seeded(exec), 9, false).unwrap_err();
    assert!(e.contains("one-lane model"), "{e}");
    // Lane 8 on too: its register is one the one-lane model never computed.
    let e = run(&add_dpp16(0x111, 0xf, 0xf, false, false), false, seeded(exec | 1 << 8), 9, false).unwrap_err();
    assert!(e.contains("one-lane model"), "{e}");
    // RDNA2 has no row_bcast15.
    let e = run(&add_dpp16(0x142, 0xf, 0xf, false, false), false, seeded(exec), 9, false).unwrap_err();
    assert!(e.contains("not RDNA2"), "{e}");
}

/// VOP3P `v_pk_* v2, v0, v1` with `op_sel`, `op_sel_hi`, `neg`, `neg_hi`.
fn pk(op: u32, opsel: u32, opsel_hi: u32, neg: u32, neg_hi: u32) -> [u32; 2] {
    [
        0x198 << 23 | op << 16 | (opsel_hi >> 2 & 1) << 14 | opsel << 11 | neg_hi << 8 | 2,
        0x100 | 0x101 << 9 | (opsel_hi & 3) << 27 | neg << 29,
    ]
}

fn pk_wave(a: u32, b: u32) -> Wave {
    let mut w = Wave::new();
    w.vgpr[0][0] = a;
    w.vgpr[1][0] = b;
    w.exec = 1;
    w
}

/// The high lane reads the high halves by `op_sel_hi` (the reference used to read the low
/// halves for both lanes: it never passed the selectors on).
#[test]
fn packed_half_selection() {
    let w = run(&pk(0x0a, 0, 0b11, 0, 0), false, pk_wave(0x0003_0001, 0x0010_0020), 0, false).unwrap();
    assert_eq!(w.vgpr[2][0], 0x0013_0021);
    // op_sel[0]: the low lane of source 0 reads its high half (3 + 0x20).
    let w = run(&pk(0x0a, 0b01, 0b11, 0, 0), false, pk_wave(0x0003_0001, 0x0010_0020), 0, false).unwrap();
    assert_eq!(w.vgpr[2][0], 0x0013_0023);
    // op_sel_hi = 0: the high lane reads the low halves (1 + 0x20 in both).
    let w = run(&pk(0x0a, 0, 0, 0, 0), false, pk_wave(0x0003_0001, 0x0010_0020), 0, false).unwrap();
    assert_eq!(w.vgpr[2][0], 0x0021_0021);
    // f16: 1.0 + 1.0 low, 2.0 + -(1.0) high (neg_hi on source 1).
    let w = run(&pk(0x0f, 0, 0b11, 0, 0b10), false, pk_wave(0x4000_3c00, 0x3c00_3c00), 0, false).unwrap();
    assert_eq!(w.vgpr[2][0], 0x3c00_4000);
    // neg on an integer packed op is not a modifier the manual gives a meaning.
    assert!(run(&pk(0x0a, 0, 0b11, 1, 0), false, pk_wave(1, 1), 0, false).is_err());
}

/// `v_add_f32` (VOP3 0x103) `omod` then `clamp`: 0.375 + 0.375 = 0.75, x2 = 1.5, clamped 1.0.
#[test]
fn omod_before_clamp() {
    let vop3 = |omod: u32, clamp: bool| [0x35 << 26 | 0x103 << 16 | u32::from(clamp) << 15 | 2, 0x100 | 0x101 << 9 | omod << 27];
    assert_eq!(name_of(&vop3(1, true)), "v_add_f32");
    let w = pk_wave(0.375f32.to_bits(), 0.375f32.to_bits());
    assert_eq!(f32::from_bits(run(&vop3(1, true), false, w.clone(), 0, false).unwrap().vgpr[2][0]), 1.0);
    assert_eq!(f32::from_bits(run(&vop3(1, false), false, w.clone(), 0, false).unwrap().vgpr[2][0]), 1.5);
    assert_eq!(f32::from_bits(run(&vop3(3, true), false, w, 0, false).unwrap().vgpr[2][0]), 0.375);
}
