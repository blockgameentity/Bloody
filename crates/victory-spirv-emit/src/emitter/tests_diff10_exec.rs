//! Differential checks for two translation gaps the tiled-lighting pixel shaders (`TL_PS_*`,
//! e.g. `70b2acafa6820847`) showed on the CPU (`archdiff` with `ARCHDIFF_STAGE=ps`):
//!
//! * VOP3 `v_cndmask_b32` with `neg`/`abs` on its sources (`v_cndmask_b32 v13, v12, -v12, vcc`,
//!   the octahedral normal decode): the modifiers were dropped, so the select picked `v12`.
//! * EXEC read as data before any write (`s_cselect_b32 s80, exec_lo, 0`, `s_mov_b32 s2,
//!   exec_lo`): the register variable started undefined (0 on the simulator), not "lane on".

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};

/// Runs `words` (then `s_endpgm`) as a one-wave wave32 compute program and reads `regs`.
fn run(words: &[u32], regs: &[Reg]) -> Vec<u32> {
    let mut code: Vec<u32> = words.to_vec();
    code.push(0xBF81_0000);
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [32, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (module, registers) = crate::driver::translate_with_registers(&program).expect("it translates");
    let outcome = sim::run(&module);
    regs.iter()
        .map(|reg| {
            let id = registers.iter().find(|(r, _)| r == reg).map(|(_, id)| *id).expect("register kept");
            match outcome.vars.get(&id) {
                Some(Val::Int(v)) => *v,
                Some(Val::Float(f)) => f.to_bits(),
                Some(Val::Bool(b)) => u32::from(*b),
                other => panic!("{reg:?} holds {other:?}"),
            }
        })
        .collect()
}

/// `v_mov_b32 v<n>, <literal>`.
fn vmov(n: u32, bits: u32) -> [u32; 2] {
    [0x7E00_02FF | n << 17, bits]
}

/// VOP3 `v_cndmask_b32 v<d>, v<a>, v<b>, vcc_lo` with `abs`/`neg` bits (bit i = source i).
fn cndmask(d: u32, a: u32, b: u32, abs: u32, neg: u32) -> [u32; 2] {
    [0xD501_0000 | abs << 8 | d, (256 + a) | (256 + b) << 9 | 106 << 18 | neg << 29]
}

#[test]
fn vop3_cndmask_applies_neg_and_abs_to_its_sources() {
    let mut w = Vec::new();
    w.extend(vmov(1, 2.5f32.to_bits()));
    w.extend(vmov(2, (-1.5f32).to_bits()));
    // vcc on: src1 picked, negated (`v12, -v12`).
    w.push(0xBEEA_03C1); // s_mov_b32 vcc_lo, -1
    w.extend(cndmask(3, 1, 1, 0, 0b10));
    // vcc off: src0 picked, its absolute value; then negated too.
    w.push(0xBEEA_0380); // s_mov_b32 vcc_lo, 0
    w.extend(cndmask(4, 2, 1, 0b01, 0));
    w.extend(cndmask(5, 2, 1, 0b01, 0b01));
    let got = run(&w, &[Reg::V(3), Reg::V(4), Reg::V(5)]);
    let want = [(-2.5f32).to_bits(), 1.5f32.to_bits(), (-1.5f32).to_bits()];
    assert_eq!(got, want, "got {:?}", got.iter().map(|b| f32::from_bits(*b)).collect::<Vec<_>>());
}

#[test]
fn exec_read_as_data_at_entry_is_the_lane_on() {
    let w = [
        0xBE82_037E, // s_mov_b32 s2, exec_lo
        0xBF06_8080, // s_cmp_eq_u32 0, 0 (SCC = 1)
        0x8503_807E, // s_cselect_b32 s3, exec_lo, 0
    ];
    let got = run(&w, &[Reg::S(2), Reg::S(3)]);
    assert!(got.iter().all(|&x| x != 0), "EXEC at entry read as {got:x?}: the lane must be on");
}
