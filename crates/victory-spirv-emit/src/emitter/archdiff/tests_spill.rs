//! `VICTORY_SPILL_LANES=1` (`emitter/spill_lanes.rs`): an SGPR spilled into a
//! low VGPR lane of a wave64 program, run as a whole workgroup on the CPU
//! against the console reference (`wg.rs`), and the module's shape.

use std::collections::BTreeSet;

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_spirv::ops::Op;

use super::wg::{self, WgVerdict};

fn vop3(op: u32, dst: u32, src: [u32; 3]) -> [u32; 2] {
    [(0b110101 << 26) | (op << 16) | dst, src[0] | (src[1] << 9) | (src[2] << 18)]
}

/// `s_mov_b32 s3, 0x1234; v_writelane_b32 v8, s3, 2; v_readlane_b32 s4, v8, 2;
/// v_mov_b32 v1, s4; s_endpgm` (and `v_add_nc_u32 v9, v8, v0` before the end
/// when `touch` makes v8 an ordinary VGPR).
fn program(touch: bool) -> NativeProgram {
    let mut w = vec![0xBE83_03FF, 0x1234];
    w.extend(vop3(0x361, 8, [3, 128 + 2, 0]));
    w.extend(vop3(0x360, 4, [256 + 8, 128 + 2, 0]));
    w.push((0x3F << 25) | (1 << 17) | (0x01 << 9) | 4); // v_mov_b32 v1, s4
    if touch {
        w.push((0x25 << 25) | (9 << 17) | 256 | (8 << 9)); // v_add_nc_u32 v9, v0, v8
    }
    w.push(0xBF81_0000);
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

fn with_switch<T>(on: bool, f: impl FnOnce() -> T) -> T {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_SPILL_LANES", if on { "1" } else { "0" }) };
    let out = f();
    unsafe { std::env::remove_var("VICTORY_SPILL_LANES") };
    out
}

/// (cross-lane ops: shuffles + barriers + workgroup-memory variables, selects).
fn ops(prog: &NativeProgram, host: u32) -> (usize, usize) {
    let t = victory_shader::emit::with_host_max_wave(host, || crate::driver::translate_program(prog)).expect("translates");
    assert!(
        !matches!(crate::validate::validate(&t.spirv), crate::validate::Validity::Invalid(_)),
        "spirv-val accepts it"
    );
    let list = victory_spirv::parse::parse(&t.spirv).expect("parses");
    let n = |op: Op| list.iter().filter(|i| i.op == op as u32).count();
    let workgroup = list.iter().filter(|i| i.op == Op::Variable as u32 && i.operands.get(2) == Some(&4)).count();
    (n(Op::GroupNonUniformShuffle) + n(Op::ControlBarrier) + workgroup, n(Op::Select))
}

fn live() -> BTreeSet<Reg> {
    [Reg::V(1), Reg::S(4)].into_iter().collect()
}

/// The old form on a split wave: the upper host subgroup shuffles its own lane
/// 2 (console lane 34), which `write_lane` never wrote, so v1/s4 differ from
/// the console in invocations 32..63. With the switch every invocation holds
/// the slot and the whole workgroup matches the reference.
#[test]
fn low_lane_spill_matches_the_console_on_a_split_wave() {
    let prog = program(false);
    let off = with_switch(false, || wg::compare(&prog, 7, 32, Some(&live())));
    assert!(matches!(off, WgVerdict::Mismatch(_)), "old form differs from the console: {off:?}");
    for seed in 7..10 {
        let on = with_switch(true, || wg::compare(&prog, seed, 32, Some(&live())));
        assert!(matches!(on, WgVerdict::Match { .. }), "seed {seed}: {on:?}");
    }
}

/// A 64-lane host (the Steam Deck's wave64) matches the console with the switch too.
#[test]
fn low_lane_spill_matches_the_console_on_a_wave64_host() {
    let prog = program(false);
    let on = with_switch(true, || wg::compare(&prog, 7, 64, Some(&live())));
    assert!(matches!(on, WgVerdict::Match { .. }), "{on:?}");
}

/// Module shape: no cross-lane op (shuffle, or the whole-workgroup exchange: a
/// workgroup slot and barriers) and fewer selects with the switch, on both host
/// widths; the default has one on both.
#[test]
fn spill_slot_is_a_variable_with_the_switch() {
    let prog = program(false);
    for host in [32, 64] {
        let (shuffles_off, selects_off) = with_switch(false, || ops(&prog, host));
        let (shuffles_on, selects_on) = with_switch(true, || ops(&prog, host));
        println!("host {host}: cross-lane {shuffles_off} -> {shuffles_on}, selects {selects_off} -> {selects_on}");
        assert!(shuffles_off >= 1, "host {host}: default reaches lane 2 across lanes");
        assert_eq!(shuffles_on, 0, "host {host}: the slot is a variable");
        assert!(selects_on < selects_off, "host {host}: the write_lane select is gone ({selects_on} vs {selects_off})");
    }
}

/// A VGPR something else reads is not a spill slot: the switch leaves it alone.
#[test]
fn an_ordinary_vgpr_keeps_the_lane_ops() {
    let prog = program(true);
    let (shuffles, _) = with_switch(true, || ops(&prog, 64));
    assert!(shuffles >= 1);
}

/// `ARCHDIFF_SPILL_CENSUS=1`: compute programs of the archive with SGPR spill
/// slots the default leaves to lane ops (`< 32` of a wave64, any of a wave32).
#[test]
fn spill_census() {
    let (Some(data), Some(_)) = (super::archive::open(), std::env::var_os("ARCHDIFF_SPILL_CENSUS")) else { return };
    let (mut seen, mut w64, mut w32, mut slots) = (0usize, 0usize, 0usize, 0usize);
    for e in super::archive::compute(&data, "", usize::MAX) {
        let Ok(p) = victory_shader::spill::build(&e.program) else { continue };
        seen += 1;
        let all = crate::emitter::spill_lanes::collect_with(&p, 32, true);
        let old = crate::emitter::spill_lanes::collect_with(&p, 32, false);
        let new = all.len() - old.len();
        if new > 0 {
            slots += new;
            if p.wave64 { w64 += 1 } else { w32 += 1 }
            println!("{} {} wave64={} slots {} (old {})", e.hash, e.name, p.wave64, all.len(), old.len());
        }
    }
    println!("spill census: {seen} compute programs, {w64} wave64 + {w32} wave32 with low-lane slots, {slots} slots");
}
