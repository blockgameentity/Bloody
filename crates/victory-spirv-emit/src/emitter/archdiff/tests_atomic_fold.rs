//! `VICTORY_ATOMIC_FOLD` (`atomic_fold.rs`): the console's counters as whole workgroups, against the console reference and
//! against the translation without the switch. The archive's own programs: `tests_switch_census.rs` with
//! `CENSUS_ON='VICTORY_ATOMIC_FOLD=1' CENSUS_OP=buffer_atomic`.
//!
//! A count that loses an add leaves another word in memory; two lanes given the same slot lose one of the stores behind
//! it, and a store to another slot than the console's lane gets is another value there. All three are memory differences.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
use victory_shader::spv_features::{support, with_features};

use super::super::atomic_fold::FORCE;
use super::tests_wave_split::shape;
use super::wg::WgVerdict;

const VAR: &str = "VICTORY_ATOMIC_FOLD";
const RECONVERGES: u32 = support::STATED | support::MAXIMAL_RECONVERGENCE;
const ADD: u32 = 0x32;
const SUB: u32 = 0x33;
const ATOMIC_IADD: u16 = 234;
const ATOMIC_ISUB: u16 = 235;

fn int(n: u32) -> u32 {
    128 + n
}
#[allow(dead_code)] fn v(n: u32) -> u32 {
    256 + n
}
fn vop1_mov(dst: u32, src: u32) -> u32 {
    0x7E00_0200 | dst << 17 | src
}
fn vop2(op: u32, dst: u32, a: u32, b: u32) -> u32 {
    op << 25 | dst << 17 | b << 9 | a
}

/// Where the atomic's address comes from.
#[derive(Clone, Copy, PartialEq, Debug)]
enum At {
    /// `soffset` alone, as the draw records' instance counts.
    Offset,
    /// `idxen` by a copy of a scalar, as the per-batch counts.
    Index,
    /// `offen` by `v0 & 3`: four dwords, each a quarter of the lanes'.
    Lane,
}

/// `v4 = operand; v_cmp_gt(lanes, v0) -> exec; buffer_atomic_<op> v4; exec = all; v5 = (v4 & 255) * 4` and, with `glc`,
/// the lane's number stored at its slot, `v4` at `0x800 + tid * 4`.
fn program(op: u32, glc: bool, at: At, operand: u32, lanes: u32, picks: Pick) -> NativeProgram {
    let mut words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xFA00_0000,
        0xBE8C_0390, // s_mov_b32 s12, 16
        vop1_mov(1, int(0)),
        vop2(0x1B, 3, int(3), 0), // v_and_b32 v3, 3, v0
        0x3406_0682,              // v_lshlrev_b32 v3, 2, v3
        operand,                  // v4
        0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
        0xBE82_047E,              // s_mov_b64 s[2:3], exec
    ];
    words.extend(match picks {
        Pick::Below => [0x7C00_0000 | 0xC4 << 17 | int(lanes)], // v_cmp_gt_u32 vcc, lanes, v0
        Pick::From => [0x7C00_0000 | 0xC3 << 17 | int(lanes)],  // v_cmp_le_u32 vcc, lanes, v0
    });
    words.extend([
        0xBEFE_046A, // s_mov_b64 exec, vcc
        vop1_mov(2, 12), // v_mov_b32 v2, s12
    ]);
    let (flags, vaddr) = match at {
        At::Offset => (0, 1),
        At::Index => (1 << 13, 2),
        At::Lane => (1 << 12, 3),
    };
    words.extend([0xE000_0000 | op << 18 | flags | u32::from(glc) << 14, 12 << 24 | 2 << 16 | 4 << 8 | vaddr]);
    words.push(0xBF8C_3F70); // s_waitcnt vmcnt(0)
    if glc {
        words.extend([
            vop2(0x1B, 5, 255, 4), // v_and_b32 v5, literal, v4
            0xFF,
            0x340A_0A82, // v_lshlrev_b32 v5, 2, v5
            0xE070_1400, // buffer_store_dword v0, v5, s[8:11], 0 offen offset:0x400
            0x8002_0005,
        ]);
    }
    words.extend([
        0xBEFE_0402, // s_mov_b64 exec, s[2:3]
        0x340C_0082, // v_lshlrev_b32 v6, 2, v0
        0xE070_1800, // buffer_store_dword v4, v6, s[8:11], 0 offen offset:0x800
        0x8002_0406,
        // The masks are lane state, nobody's once the program ends: the same on every side.
        0xBE82_0480, // s_mov_b64 s[2:3], 0
        0xBEEA_0480, // s_mov_b64 vcc, 0
        0xBF81_0000, // s_endpgm
    ]);
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7 | 2 << 1, threads: [128, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[derive(Clone, Copy, Debug)]
enum Pick {
    Below,
    From,
}

/// `v_mov_b32 v4, 1` and `v_add_nc_u32 v4, 3, v0`.
fn one() -> u32 {
    vop1_mov(4, int(1))
}
fn by_lane() -> u32 {
    vop2(0x25, 4, int(3), 0)
}

fn switch(on: bool) {
    // SAFETY: nextest runs each test in its own process; these tests are single-threaded.
    unsafe {
        std::env::set_var("ARCHDIFF_NO_UB", "1");
        if on { std::env::set_var(VAR, "1") } else { std::env::remove_var(VAR) }
    }
}

fn module(p: &NativeProgram, on: bool, host: u32) -> Vec<u8> {
    switch(on);
    victory_shader::emit::with_host_max_wave(host, || crate::driver::translate_program(p)).expect("translates").spirv
}

fn count(m: &[u8], op: u16) -> usize {
    victory_spirv::parse::parse(m).expect("parses").iter().filter(|i| i.op as u16 == op).count()
}

/// The simulator silences panics, so what failed is said here.
fn must(ok: bool, what: &str) {
    if !ok {
        println!("{}", what.chars().take(900).collect::<String>());
        panic!("{what}");
    }
}

/// `Below 0`: no lane passes, and the optimiser drops the atomic with its branch.
fn check(name: &str, p: &NativeProgram) {
    for host in [32, 64] {
        let on = module(p, true, host);
        must(crate::validate::validate(&on).reason().is_none(), &format!("{name} host {host}: invalid"));
        must(name.ends_with("Below 0") || shape(&on).subgroup > shape(&module(p, false, host)).subgroup, &format!("{name} host {host}: nothing folded"));
        for seed in [7, 8, 9] {
            let ab = super::wg_ab::translated_ab(p, seed, host, &switch);
            must(matches!(ab, WgVerdict::Match { .. }), &format!("{name} host {host} seed {seed}, off against on: {ab:?}"));
            switch(true);
            let console = super::wg::compare(p, seed, host, None);
            must(matches!(console, WgVerdict::Match { stores, .. } if stores > 0), &format!("{name} host {host} seed {seed}, console: {console:?}"));
        }
    }
}

/// Every lane, one wave and a part, the upper half of the group, a few lanes, one, none.
const PICKS: [(Pick, u32); 8] = [
    (Pick::From, 1),
    (Pick::From, 0),
    (Pick::Below, 64),
    (Pick::Below, 40),
    (Pick::From, 45),
    (Pick::Below, 5),
    (Pick::Below, 1),
    (Pick::Below, 0),
];

#[test]
fn a_folded_count_and_its_slots_are_the_consoles() {
    with_features(RECONVERGES, || {
        for at in [At::Offset, At::Index] {
            for (op, glc) in [(ADD, true), (ADD, false), (SUB, true), (SUB, false)] {
                for (operand, what) in [(one(), "one"), (by_lane(), "by lane")] {
                    for (pick, lanes) in PICKS {
                        let p = program(op, glc, at, operand, lanes, pick);
                        check(&format!("{at:?} op {op:#x} glc {glc} {what} {pick:?} {lanes}"), &p);
                    }
                }
            }
        }
    });
}

#[test]
fn the_fold_keeps_one_atomic_a_site_and_nothing_else_moves_without_the_switch() {
    with_features(RECONVERGES, || {
        for (op, atomic) in [(ADD, ATOMIC_IADD), (SUB, ATOMIC_ISUB)] {
            let p = program(op, true, At::Offset, one(), 0, Pick::From);
            let (off, on) = (module(&p, false, 32), module(&p, true, 32));
            assert_eq!(count(&off, atomic), count(&on, atomic));
        }
        // An address of each lane's own is not this rule's business.
        let p = program(ADD, true, At::Lane, one(), 0, Pick::From);
        assert_eq!(module(&p, false, 32), module(&p, true, 32));
    });
}

/// Without maximal reconvergence nothing promises that the first lane's old value reaches the others.
#[test]
fn an_old_value_is_not_shared_on_a_device_without_reconvergence() {
    with_features(support::STATED, || {
        let returned = program(ADD, true, At::Offset, one(), 0, Pick::From);
        assert_eq!(module(&returned, false, 32), module(&returned, true, 32));
        check("no old value", &program(ADD, false, At::Offset, one(), 0, Pick::From));
    });
}

/// The program says one address and the lanes hold four: the test in the shader keeps them apart. The old values then come
/// in another order than the console's lanes take, so only a sum without them is compared word for word.
#[test]
fn lanes_at_other_addresses_add_for_themselves() {
    FORCE.set(true);
    with_features(RECONVERGES, || {
        for op in [ADD, SUB] {
            for operand in [one(), by_lane()] {
                for (pick, lanes) in PICKS {
                    for host in [32, 64] {
                        let p = program(op, false, At::Lane, operand, lanes, pick);
                        must(matches!((pick, lanes), (Pick::Below, 0)) || shape(&module(&p, false, host)).subgroup > 0, "not folded");
                        let v = super::wg::compare(&p, 7, host, None);
                        must(matches!(v, WgVerdict::Match { .. }), &format!("op {op:#x} {pick:?} {lanes} host {host}: {v:?}"));
                    }
                }
            }
        }
    });
}
