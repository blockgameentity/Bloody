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

/// EXEC narrowed to lanes 0..20, saved, spilled into lane 2 of v8, all lanes on, restored from v8 and used as a guard
/// (v1 = 7 where on) with an indexed move of v2..v3 in the program (it names every VGPR after v2, v8 too).
fn saved_exec_beside_movrels(wave64: bool) -> NativeProgram {
    let s = |narrow: u32, wide: u32| if wave64 { wide } else { narrow };
    let mov = s(3, 4);
    let sop1 = |op: u32, dst: u32, src: u32| 0xBE80_0000 | dst << 16 | op << 8 | src;
    let v_mov = |dst: u32, src: u32| 0x7E00_0000 | dst << 17 | 1 << 9 | src;
    let mut w = vec![v_mov(2, 256), v_mov(3, 256), sop1(3, 124, 129)]; // v2 = v3 = v0; m0 = 1
    w.push(0x7E00_0000 | 4 << 17 | 0x43 << 9 | (256 + 2)); // v_movrels_b32 v4, v2
    w.extend([v_mov(1, 128), 0x7C00_0000 | 0xC4 << 17 | (128 + 20)]); // v1 = 0; vcc = 20 > v0
    w.extend([sop1(mov, 126, 106), sop1(mov, 6, 126)]); // exec = vcc; s6 = exec
    for half in 0..s(1, 2) {
        w.extend(vop3(0x361, 8, [6 + half, 128 + 2 + half, 0]));
    }
    w.extend([sop1(mov, 126, 193), sop1(mov, 6, 128)]); // exec = -1; s6 = 0
    for half in 0..s(1, 2) {
        w.extend(vop3(0x360, 6 + half, [256 + 8, 128 + 2 + half, 0]));
    }
    w.extend([sop1(mov, 126, 6), v_mov(1, 128 + 7), sop1(mov, 126, 193), v_mov(5, 257), 0xBF81_0000]);
    NativeProgram {
        wave64,
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ..program(false)
    }
}

#[test]
fn a_saved_exec_stays_the_lanes_own_beside_an_indexed_move() {
    let live = BTreeSet::from([Reg::V(4), Reg::V(5)]);
    for (wave64, host) in [(false, 32), (true, 32), (true, 64)] {
        let p = saved_exec_beside_movrels(wave64);
        let run = |on: &str| {
            // SAFETY: nextest runs each test in its own process.
            unsafe { std::env::set_var("VICTORY_SPILL_MOVREL", on) };
            wg::compare(&p, 7, host, Some(&live))
        };
        let new = run("1");
        assert!(matches!(new, WgVerdict::Match { registers, .. } if registers > 0), "wave64 {wave64} host {host}: {new:?}");
        assert!(matches!(run("0"), WgVerdict::Mismatch { .. }), "wave64 {wave64} host {host}: the old slots agree too");
        let ops_of = |on: &str| {
            // SAFETY: as above.
            unsafe { std::env::set_var("VICTORY_SPILL_MOVREL", on) };
            ops(&p, host).0
        };
        assert!(ops_of("1") < ops_of("0"));
    }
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

/// A split wave: the slot is read back in the upper host subgroup too, by the exchange over the whole workgroup in the
/// old form and from a variable with the switch. (The old form was once expected to differ here; what differed was a
/// load of a register nobody set, which reaches no result.)
#[test]
fn low_lane_spill_matches_the_console_on_a_split_wave() {
    let prog = program(false);
    for seed in 7..10 {
        for on in [false, true] {
            let verdict = with_switch(on, || wg::compare(&prog, seed, 32, Some(&live())));
            assert!(matches!(verdict, WgVerdict::Match { .. }), "switch {on}, seed {seed}: {verdict:?}");
        }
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

/// The archive's own instructions in `keep` (`(from, to)`, bytes) at their own addresses, everything else `s_endpgm`, and
/// `glue` written over that: `(at, words, where to go on)`.
fn spliced(real: &NativeProgram, keep: &[(usize, usize)], glue: &[(usize, Vec<u32>, Option<usize>)]) -> NativeProgram {
    let code = &real.code;
    let mut out: Vec<u8> = (0..code.len() / 4).flat_map(|_| 0xBF81_0000u32.to_le_bytes()).collect();
    for &(from, to) in keep {
        out[from..to].copy_from_slice(&code[from..to]);
    }
    for (at, words, next) in glue {
        let mut words = words.clone();
        if let Some(next) = next {
            let after = at + 4 * words.len() + 4;
            words.push(0xBF82_0000 | u32::from(((*next as i64 - after as i64) / 4) as i16 as u16));
        }
        for (k, w) in words.iter().enumerate() {
            out[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    let io = StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] });
    NativeProgram { wave64: false, io, vgprs: real.vgprs, code: out, ..program(false) }
}

/// The two archive programs `VICTORY_SPILL_MOVREL` changes, cut to one saved EXEC each: their indexed move, their save
/// and spill (EXEC = lanes 0..20) and their restore, then v1 = 7 where that leaves a lane on.
#[test]
fn the_billboard_resolves_restore_the_exec_they_spilled() {
    let Some(data) = super::archive::open() else { return };
    let v_mov = |dst: u32, src: u32| 0x7E00_0000 | dst << 17 | 1 << 9 | src;
    let s_mov = |dst: u32, src: u32| 0xBE80_0300 | dst << 16 | src;
    let entry = |array: u32| {
        // The array's first register, v1 = 0, s1 = s3 = 0; vcc = 20 > v0; exec = vcc.
        vec![v_mov(array, 256), v_mov(1, 128), s_mov(1, 128), s_mov(3, 128), 0x7C00_0000 | 0xC4 << 17 | (128 + 20), s_mov(126, 106)]
    };
    let end = || vec![v_mov(1, 128 + 7), s_mov(126, 193), v_mov(5, 257), 0xBF81_0000];
    let all_on = || vec![s_mov(126, 193), s_mov(0, 128), s_mov(1, 128)];
    let cuts = [
        ("650ebbd796a12e9d", 67, vec![(0x124c, 0x1254), (0x6f50, 0x6f5c), (0x13554, 0x13560)],
            vec![(0x1254, vec![], Some(0x6f50)), (0x6f5c, all_on(), Some(0x13554)), (0x13560, end(), None)]),
        ("eb745a0b8bf26298", 60, vec![(0x15f4, 0x15fc), (0x21c8, 0x21cc), (0x21e0, 0x21e8), (0x8348, 0x8354)],
            vec![(0x15fc, vec![s_mov(1, 193)], Some(0x21c8)), (0x21cc, vec![], Some(0x21e0)), (0x21e8, all_on(), Some(0x8348)), (0x8354, end(), None)]),
    ];
    // SAFETY: nextest runs each test in its own process. NO_UB: the move also names registers the cut leaves unset, and with
    // such a note the registers would not be compared.
    unsafe {
        std::env::set_var("ARCHDIFF_MAX_BYTES", "200000");
        std::env::set_var("ARCHDIFF_NO_UB", "1");
    }
    let programs = super::archive::compute(&data, "billboard_nobump", usize::MAX);
    for (hash, array, keep, mut glue) in cuts {
        let e = programs.iter().find(|e| e.hash == hash).expect("the archive holds it");
        glue.push((0, entry(array), Some(keep[0].0)));
        let p = spliced(&e.program, &keep, &glue);
        let live = BTreeSet::from([Reg::V(1), Reg::V(5)]);
        let run = |on: &str| {
            // SAFETY: as above.
            unsafe { std::env::set_var("VICTORY_SPILL_MOVREL", on) };
            wg::compare(&p, 7, 32, Some(&live))
        };
        let (new, old) = (run("1"), run("0"));
        println!("{hash}: new {new:?}\n    old {old:?}");
        assert!(matches!(new, WgVerdict::Match { registers, .. } if registers > 0), "{hash}: {new:?}");
        assert!(matches!(old, WgVerdict::Mismatch(_)), "{hash}: the old slots agree too: {old:?}");
    }
}
