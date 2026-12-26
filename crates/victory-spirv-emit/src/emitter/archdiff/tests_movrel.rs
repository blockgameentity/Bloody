//! `VICTORY_MOVREL_NARROW` (`movrel_own.rs`, `movrel_range.rs`): hand-made programs with the console's loop over per-lane
//! register indices, as whole workgroups against the console reference and against the translation without the switch.
//! The archive's own programs: `tests_switch_census.rs` with `CENSUS_ON='VICTORY_MOVREL_NARROW=1' CENSUS_OP=movrel`.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::tests_wave_split::shape;
use super::wg::WgVerdict;

const VAR: &str = "VICTORY_MOVREL_NARROW";
const EXEC: u32 = 126;
const VCC: u32 = 106;
const M0: u32 = 124;
const MOVRELD: u32 = 0x42;
const MOVRELS: u32 = 0x43;
const VGPRS: u16 = 16;
const SELECT: u16 = 169;

fn int(n: u32) -> u32 {
    128 + n
}
fn v(n: u32) -> u32 {
    256 + n
}
fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | src
}
fn sop2(op: u32, dst: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | op << 23 | dst << 16 | b << 8 | a
}
fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x7E00_0000 | dst << 17 | op << 9 | src
}
fn vop2(op: u32, dst: u32, a: u32, b: u32) -> u32 {
    op << 25 | dst << 17 | b << 9 | a
}
fn vopc(op: u32, a: u32, b: u32) -> u32 {
    0x7C00_0000 | op << 17 | b << 9 | a
}
fn execnz(back: i16) -> u32 {
    0xBF89_0000 | u32::from(-back as u16)
}

/// The loop: `movrel` with M0 = each lane's `v1`.
fn index_loop(movrel: u32) -> [u32; 8] {
    [
        sop1(0x04, 12, EXEC),        // s_mov_b64 s[12:13], exec
        vop1(0x02, 8, v(1)),         // v_readfirstlane_b32 s8, v1
        vopc(0xC2, 8, 1),            // v_cmp_eq_u32 vcc, s8, v1
        sop1(0x24, 6, VCC),          // s_and_saveexec_b64 s[6:7], vcc
        sop1(0x03, M0, 8),           // s_mov_b32 m0, s8
        movrel,
        sop2(0x13, EXEC, EXEC, 6),   // s_xor_b64 exec, exec, s[6:7]
        execnz(7),
    ]
}

fn program(body: &[u32]) -> NativeProgram {
    // v2..v15 hold something each lane can tell apart.
    let mut words: Vec<u32> = (2..u32::from(VGPRS)).map(|r| vop2(0x25, r, int(r), 0)).collect();
    words.extend(body);
    // What the loop leaves in its scalars is nobody's: the same on every side.
    words.extend([sop1(0x03, 8, int(0)), sop1(0x03, M0, int(0)), sop1(0x04, 6, int(0)), sop1(0x04, VCC, int(0)), 0xBF06_8080, 0xBF81_0000]);
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: VGPRS,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// One move by `v0 & mask`, for the lanes below `lanes`.
fn one_move(mask: u32, lanes: u32, movrel: u32, after: &[u32]) -> NativeProgram {
    let mut body = vec![vop2(0x1B, 1, int(mask), 0), vopc(0xC4, int(lanes), 0), sop1(0x24, 10, VCC)];
    body.extend(index_loop(movrel));
    body.push(sop1(0x04, EXEC, 10));
    body.extend(after);
    program(&body)
}

/// `for (v1 = 0; v1 <= v13; v1++) v[2 + v1] = v0` with `v13 = v0 & mask`: the bound is a register the write could reach.
fn counted(mask: u32) -> NativeProgram {
    let mut body = vec![vop2(0x1B, 13, int(mask), 0), vop1(0x01, 1, int(0)), sop1(0x04, 10, EXEC)];
    body.extend(index_loop(vop1(MOVRELD, 2, v(0))));
    body.extend([
        sop1(0x04, EXEC, 12),
        vop2(0x25, 1, int(1), 1), // v_add_nc_u32 v1, 1, v1
        vopc(0xD6, v(13), 1),     // v_cmpx_ge_u32 v13, v1
        execnz(12),
        sop1(0x04, EXEC, 10),
    ]);
    program(&body)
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

/// Both comparisons at both host widths.
fn check(name: &str, p: &NativeProgram, native: bool) {
    for host in [32, 64] {
        assert!(crate::validate::validate(&module(p, true, host)).reason().is_none(), "{name} host {host}: invalid");
        for seed in [7, 8] {
            let ab = super::wg_ab::translated_ab(p, seed, host, &switch);
            // The simulator silences panics, so what failed is said here.
            println!("{name} host {host} seed {seed}: {}", format!("{ab:?}").chars().take(500).collect::<String>());
            assert!(matches!(ab, WgVerdict::Match { .. }), "{name} host {host} seed {seed}, off against on: {ab:?}");
            if native {
                switch(true);
                let v = super::wg::compare(p, seed, host, None);
                println!("    console: {}", format!("{v:?}").chars().take(500).collect::<String>());
                assert!(matches!(v, WgVerdict::Match { .. }), "{name} host {host} seed {seed}, against the console: {v:?}");
            }
        }
    }
}

#[test]
fn a_move_by_a_bounded_index_reaches_its_registers_only() {
    for (name, movrel) in [("read", vop1(MOVRELS, 14, v(2))), ("write", vop1(MOVRELD, 2, v(0)))] {
        // Every lane, the lower half without the upper, a part of one half, none.
        for lanes in [64, 32, 5, 0] {
            check(name, &one_move(3, lanes, movrel, &[]), true);
        }
        let p = one_move(3, 40, movrel, &[]);
        let (off, on) = (module(&p, false, 32), module(&p, true, 32));
        let lane_reads = [&off, &on].map(|m| shape(m).subgroup);
        assert!(lane_reads[1] < lane_reads[0], "{name}: each lane has its index: {lane_reads:?}");
        // 14 registers of the file, 4 the index can name.
        assert!(count(&on, SELECT) + 10 <= count(&off, SELECT), "{name}: {} -> {}", count(&off, SELECT), count(&on, SELECT));
    }
}

#[test]
fn a_loop_counter_is_held_by_a_bound_the_write_could_reach() {
    let p = counted(3);
    check("counted", &p, true);
    let (off, on) = (module(&p, false, 32), module(&p, true, 32));
    if let Ok(dir) = std::env::var("MOVREL_DUMP") {
        std::fs::write(format!("{dir}/counted.off.spv"), &off).expect("writes");
        std::fs::write(format!("{dir}/counted.on.spv"), &on).expect("writes");
    }
    assert!(count(&on, SELECT) + 10 <= count(&off, SELECT), "{} -> {}", count(&off, SELECT), count(&on, SELECT));
}

/// Up to v15 and past it: v13, the bound itself, is written on the way.
#[test]
fn an_index_that_reaches_its_own_bound_keeps_every_register() {
    let p = counted(31);
    check("clobbered", &p, false);
    let (off, on) = (module(&p, false, 32), module(&p, true, 32));
    assert!(count(&on, SELECT) + 10 > count(&off, SELECT), "{} -> {}", count(&off, SELECT), count(&on, SELECT));
}

#[test]
fn the_last_trips_index_read_after_the_loop_keeps_the_loop() {
    let p = one_move(3, 64, vop1(MOVRELS, 14, v(2)), &[vop1(0x01, 15, 8)]); // v_mov_b32 v15, s8
    let [off, on] = [false, true].map(|on| shape(&module(&p, on, 32)).subgroup);
    assert_eq!(on, off, "the lane read stays");
    check("read after", &p, false);
}
