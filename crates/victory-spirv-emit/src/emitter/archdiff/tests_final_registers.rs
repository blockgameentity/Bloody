//! What a whole-program comparison looks at once the program has ended: the register map of the probe build
//! (`reg_opt_meta::keeping_registers`) and layered image stores (`wg_images::stored_dim`).

use victory_shader::ir::Reg;
use victory_shader::native::NativeProgram;

use super::tests_writelane::program;
use super::wg::{self, WgVerdict};
use super::wg_images;
use crate::emitter::reg_opt_meta::keeping_registers;

/// `v1` is stored to memory after a join, written again and stored again: the last write reaches its reader without
/// the variable, so a run's module leaves it out.
fn rewritten_register() -> NativeProgram {
    program(&[
        0xF420_0304, // s_buffer_load_dword s12, s[8:11], 0x0
        0xFA00_0000,
        0x7E02_02F2, // v_mov_b32 v1, 1.0
        0xBF0A_880C, // s_cmp_lt_u32 s12, 8
        0xBF84_0001, // s_cbranch_scc0 +1
        0x7E02_02F4, // v_mov_b32 v1, 2.0
        0xE070_1000, // buffer_store_dword v1, v2, s[8:11], 0 offen
        0x8002_0102,
        0x7E02_0300, // v_mov_b32 v1, v0
        0xE070_1100, // buffer_store_dword v1, v2, s[8:11], 0 offen offset:0x100
        0x8002_0102,
    ])
}

/// `OpStore`s to the variable of `v1`.
fn stores_to_v1((module, registers): (Vec<u8>, Vec<(Reg, u32)>)) -> usize {
    let id = registers.iter().find(|r| r.0 == Reg::V(1)).expect("v1 has a variable").1;
    let code = victory_spirv::parse::parse(&module).expect("parses");
    code.iter().filter(|i| i.op == 62 && i.operands().first() == Some(&id)).count()
}

#[test]
fn the_probe_build_keeps_the_last_write_of_a_register() {
    let p = rewritten_register();
    let build = || crate::driver::translate_with_registers(&p).expect("translates");
    let (run, probe) = (stores_to_v1(build()), stores_to_v1(keeping_registers(build)));
    assert!(probe > run, "run {run}, probe {probe}");
    for seed in 7..15 {
        let v = wg::compare(&p, seed, 32, None);
        assert!(matches!(v, WgVerdict::Match { stores: 128, .. }), "seed {seed}: {v:?}");
    }
}

#[test]
fn a_layered_store_is_compared_at_its_layer() {
    let p = program(&[
        0xF40C_0402, // s_load_dwordx8 s[16:23], s[4:5], 0x40
        0xFA00_0040,
        0x7E02_0283, // v_mov_b32 v1, 3
        0x7E04_0282, // v_mov_b32 v2, 2
        0x7E08_0D00, // v_cvt_f32_u32 v4, v0
        0x7E0A_0304, // v_mov_b32 v5..v7, v4
        0x7E0C_0304,
        0x7E0E_0304,
        0xF020_1F28, // image_store v[4:7], v[0:2], s[16:23] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY
        0x0004_0400,
    ]);
    wg_images::ON.set(true);
    for prod in [false, true] {
        wg::PROD.set(prod);
        let v = wg::compare(&p, 7, 32, None);
        assert!(matches!(v, WgVerdict::Match { .. }), "{v:?}");
        let at: Vec<[u32; 3]> = wg_images::LAST.with(|l| l.borrow().keys().copied().collect());
        assert_eq!(at, (0..64).map(|x| [x, 3, 2]).collect::<Vec<_>>());
    }
}

/// `v6` is written nowhere: stored, its random bits are a difference; in a masked lane's old value they are not (`s5`,
/// the high half of the root pointer, is such a read in every program above).
#[test]
fn an_unset_register_counts_when_it_reaches_a_store() {
    let p = program(&[
        0xE070_1000, // buffer_store_dword v6, v2, s[8:11], 0 offen
        0x8002_0602,
    ]);
    let v = wg::compare(&p, 7, 32, None);
    assert!(matches!(&v, WgVerdict::Mismatch(c) if c.iter().all(|c| c.0.starts_with("ub:undefined: %"))), "{v:?}");
}

/// `CS_TAA2_Resolve` 225f7456a170b50e at 0x174c (wave32): `s15` is EXEC or no lane, a mask the translation holds as one
/// bit a lane. An op with a number in it stays compared.
#[test]
fn a_wave32_select_of_exec_is_a_mask() {
    let body = |select: u32| {
        let mut p = program(&[
            0xBF06_8080, // s_cmp_eq_u32 0, 0
            select,
            0x876A_0F7E, // s_and_b32 vcc_lo, exec_lo, s15
            0x0206_0080, // v_cndmask_b32 v3, 0, v0, vcc_lo
            0xE070_1000, // buffer_store_dword v3, v2, s[8:11], 0 offen
            0x8002_0302,
        ]);
        p.wave64 = false;
        p
    };
    // s_cselect_b32 s15, exec_lo, 0
    let v = wg::compare(&body(0x850F_807E), 7, 32, None);
    assert!(matches!(v, WgVerdict::Match { stores: 64, .. }), "{v:?}");
    // s_mov_b32 s15, exec_lo (water_tessellation 8906b93b at 0xe4)
    let v = wg::compare(&body(0xBE8F_037E), 7, 32, None);
    assert!(matches!(v, WgVerdict::Match { stores: 64, .. }), "{v:?}");
    // s_cselect_b32 s15, exec_lo, 5
    let v = wg::compare(&body(0x850F_857E), 7, 32, None);
    assert!(matches!(&v, WgVerdict::Mismatch(c) if c[0].0.starts_with("reg:s_cselect_b32")), "{v:?}");
}

/// `v_mul_u32_u24` of a word (SDWA) and `v_cmp_class_f32` of `-x`: with the whole register both store something else
/// than the console (`VICTORY_SDWA_SOURCES`).
#[test]
fn sources_are_selected_before_the_operation() {
    let mul = [
        0xBE8C_0386, // s_mov_b32 s12, 6
        0x4A04_00FF, // v_add_nc_u32 v2, 0x2a0000, v0
        0x002A_0000,
        0x1602_04F9, // v_mul_u32_u24 v1, s12, v2 src1_sel:WORD_0
        0x0486_060C,
    ];
    let class = [
        0x7E04_02F2, // v_mov_b32 v2, 1.0
        0xD488_006A, // v_cmp_class_f32 vcc, -v2, 8 (a negative normal)
        0x2001_1102,
        0x7E06_0281, // v_mov_b32 v3, 1
        0x0202_0680, // v_cndmask_b32 v1, 0, v3, vcc
    ];
    for body in [mul, class] {
        let mut words = body.to_vec();
        words.extend([0x3406_0082, 0xE070_1000, 0x8002_0103]); // v_lshlrev_b32 v3, 2, v0; buffer_store_dword v1, v3, s[8:11] offen
        let p = program(&words);
        for on in [false, true] {
            // SAFETY: nextest runs each test in its own process.
            unsafe { std::env::set_var("VICTORY_SDWA_SOURCES", if on { "1" } else { "0" }) };
            let v = wg::compare(&p, 7, 32, None);
            println!("switch {on}: {v:?}"); // `compare` silences panic messages
            assert_eq!(matches!(v, WgVerdict::Match { stores: 64, .. }), on);
        }
    }
}
