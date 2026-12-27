//! Lane masks read as data (`emitter::mask_words`) against the console reference (`wg::compare`).
//!
//! Each program switches lanes 0-4 off (the old translation answered lane 0, a count of one or the
//! lane's own SCC) and puts what it read into `v3` of every lane.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::wg::{self, WgVerdict};

const VCC: u32 = 106;
const EXEC: u32 = 126;
fn int(n: u32) -> u32 {
    128 + n
}
fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | src
}
fn sop2(op: u32, dst: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | op << 23 | dst << 16 | b << 8 | a
}
fn vopc(op: u32, src0: u32, v: u32) -> u32 {
    0x7C00_0000 | op << 17 | v << 9 | src0
}
fn mov(dst: u32, src: u32) -> u32 {
    0x7E00_0000 | dst << 17 | 1 << 9 | src
}
const LT: u32 = 0xC1;
const GT: u32 = 0xC4;
const CMPX_EQ: u32 = 0xD2;
const END: u32 = 0xBF81_0000;

/// The mask opcodes of one wave width.
struct Ops {
    mov: u32,
    and_save: u32,
    ff1: u32,
    bcnt: u32,
    and: u32,
    or: u32,
    xor: u32,
}
const W32: Ops = Ops { mov: 0x03, and_save: 0x3C, ff1: 0x13, bcnt: 0x0F, and: 0x0E, or: 0x10, xor: 0x12 };
const W64: Ops = Ops { mov: 0x04, and_save: 0x24, ff1: 0x14, bcnt: 0x10, and: 0x0F, or: 0x11, xor: 0x13 };

fn make(words: &[u32], wave64: bool) -> NativeProgram {
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [if wave64 { 64 } else { 32 }, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn programs(o: &Ops) -> Vec<(&'static str, Vec<u32>)> {
    vec![
        // WaveIsFirstLane's election: the first lane of EXEC.
        (
            "first lane of exec",
            vec![vopc(LT, int(4), 0), sop1(o.and_save, 8, VCC), sop1(o.ff1, 2, EXEC), sop1(o.mov, EXEC, 8), mov(3, 2), END],
        ),
        // A waterfall's: the first lane left in a saved mask, then that lane's value.
        (
            "first lane of a saved mask, read",
            vec![
                vopc(LT, int(4), 0),
                sop2(o.and, 4, VCC, EXEC),
                sop1(o.ff1, 2, 4),
                0xD760_0003,
                2 << 9 | 256, // v_readlane_b32 s3, v0, s2
                mov(3, 3),
                END,
            ],
        ),
        // `if (WaveIsFirstLane()) n = WaveActiveCountBits(true)`, in lane 5 alone.
        (
            "count of a saved exec in one lane",
            vec![
                mov(3, int(0)),
                vopc(LT, int(4), 0),
                sop1(o.and_save, 8, VCC),
                sop1(o.mov, 4, EXEC),
                vopc(CMPX_EQ, int(5), 0),
                0xBF88_0002, // s_cbranch_execz +2
                sop1(o.bcnt, 2, 4),
                mov(3, 2),
                sop1(o.mov, EXEC, 8),
                END,
            ],
        ),
        // A mask operation's SCC picks a value: "some lane", the same in all.
        (
            "scc of a mask as data",
            vec![vopc(LT, int(4), 0), sop2(o.and, 4, VCC, EXEC), sop2(0x0A, 2, int(7), int(3)), mov(3, 2), END],
        ),
        // Two masks combined, then counted: lanes 5..20 of either kind.
        (
            "count of combined masks",
            vec![
                vopc(LT, int(4), 0),
                sop1(o.mov, 4, VCC),
                vopc(GT, int(20), 0),
                sop2(o.and, 4, 4, VCC),
                sop2(o.xor, 4, 4, EXEC),
                sop1(o.bcnt, 2, 4),
                mov(3, 2),
                END,
            ],
        ),
        // A mask through a join: kept across the block's phis.
        (
            "count after a branch",
            vec![
                vopc(LT, int(4), 0),
                sop1(o.mov, 4, VCC),
                vopc(GT, int(20), 0),
                sop1(o.and_save, 8, VCC),
                0xBF88_0002, // s_cbranch_execz +2
                sop2(o.or, 4, 4, EXEC),
                mov(1, int(1)),
                sop1(o.mov, EXEC, 8),
                sop1(o.bcnt, 2, 4),
                mov(3, 2),
                END,
            ],
        ),
        // A scalar word written inside a region that lanes outside EXEC skip, read by all.
        (
            "scalar word of a skipped region",
            vec![
                sop1(W32.mov, 2, int(9)),
                vopc(GT, int(20), 0),
                sop1(o.and_save, 8, VCC),
                0xBF88_0002, // s_cbranch_execz +2
                sop1(W32.mov, 2, int(33)),
                mov(1, int(1)),
                sop1(o.mov, EXEC, 8),
                mov(3, 2),
                END,
            ],
        ),
    ]
}

/// Half of a wave64 mask copied into an SGPR of its own and gone over bit by bit (993228c8's light loop), and each half
/// read after the other's register was written again.
#[test]
fn a_moved_half_of_a_mask_is_the_waves_word() {
    // The count of EXEC gives the program the exact plan (`lane_exact`), without which the halves cannot meet.
    let mask = [sop1(W64.bcnt, 10, EXEC), vopc(LT, int(4), 0), sop2(W64.and, 4, VCC, EXEC)];
    let scc_1 = sop2(W32.and, 9, int(1), int(1)); // s_and_b32 s9, 1, 1: SCC = 1
    let loop_over = |half: u32| {
        // s2 += each set bit's number.
        let lsb = [sop1(W32.ff1, 3, 6), sop2(0x00, 2, 2, 3), sop2(0x0E, 7, 6, 6)];
        let next = [sop2(0x01, 7, 6, int(1)), sop2(W32.and, 6, 6, 7), 0xBF85_FFFA]; // s_sub_u32, s_and_b32, s_cbranch_scc1 -6
        let head = [sop1(W32.mov, 2, int(0)), sop1(W32.mov, 6, half)];
        [&mask[..], &head, &lsb, &next, &[mov(3, 2), END]].concat()
    };
    let after = |gone: u32, half: u32| {
        [&mask[..], &[sop1(W32.mov, gone, int(3)), sop1(W32.mov, 6, half), sop1(W32.bcnt, 2, 6), mov(3, 2), END]].concat()
    };
    let programs = [
        ("bits of the low half", loop_over(4)),
        ("bits of the high half", loop_over(5)),
        ("a half or zero", [&mask[..], &[scc_1, sop2(0x0A, 6, 5, int(0)), sop1(W32.bcnt, 2, 6), mov(3, 2), END]].concat()),
        ("the high half alone", after(4, 5)),
        ("the low half alone", after(5, 4)),
    ];
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_NO_UB", "1") };
    // SAFETY: as above.
    unsafe { std::env::set_var("ARCHDIFF_IGNORE", "S4,S5,Scc") };
    let differ = |on: &str| {
        // SAFETY: as above.
        unsafe { std::env::set_var("VICTORY_MASK_HALVES", on) };
        let mut bad = Vec::new();
        for (what, words) in &programs {
            for host in [32, 64] {
                let v = wg::compare(&make(words, true), 7, host, None);
                println!("halves {on} host {host} {what}: {v:?}");
                if !matches!(v, WgVerdict::Match { registers: 1.., .. }) {
                    bad.push(format!("host {host} {what}: {v:?}"));
                }
            }
        }
        bad
    };
    assert_eq!(differ("1"), Vec::<String>::new());
    assert!(!differ("0").is_empty(), "the old rule takes the lane's bit");
}

#[test]
fn masks_read_as_data_are_the_waves() {
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_NO_UB", "1") };
    // How a mask is stored (the lane's own bit, not the wave's word) is not its value: `v3` is.
    // SAFETY: as above.
    unsafe { std::env::set_var("ARCHDIFF_IGNORE", "S4,S5,Scc") };
    let mut bad = Vec::new();
    for (ops, wave64, hosts) in [(&W32, false, &[32u32][..]), (&W64, true, &[32, 64][..])] {
        for (what, words) in programs(ops) {
            let program = make(&words, wave64);
            for &host in hosts {
                let m = victory_shader::emit::with_host_max_wave(host, || crate::driver::translate_program(&program)).expect("translates");
                if let Some(reason) = crate::validate::validate(&m.spirv).reason() {
                    bad.push(format!("{what}: spirv-val: {reason}"));
                }
                let v = wg::compare(&program, 7, host, None);
                println!("wave64 {wave64} host {host} {what}: {v:?}");
                if !matches!(v, WgVerdict::Match { registers: 1.., .. }) {
                    bad.push(format!("wave64 {wave64} host {host} {what}: {v:?}"));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

const BOTH: &str = "moved, counted and select";

/// A pair put together from two moved halves is a lane mask again: each lane has its own bit of it.
#[test]
fn two_moved_halves_are_a_lane_mask_again() {
    let mask = [sop1(W64.bcnt, 10, EXEC), vopc(LT, int(4), 0), sop2(W64.and, 4, VCC, EXEC)];
    let scc_1 = sop2(W32.and, 9, int(1), int(1));
    let halves = |dst: u32| [sop1(W32.mov, dst, 4), sop1(W32.mov, dst + 1, 5)];
    let chosen = [scc_1, sop2(0x0A, 6, 4, int(0)), sop2(0x0A, 7, 5, int(0))]; // s_cselect_b32
    let pick = [0xD501_0003, int(9) | int(7) << 9 | 6 << 18, END]; // v_cndmask_b32 v3, 9, 7, s[6:7]
    let under = |save: u32| [mov(3, int(9)), save, mov(3, int(7)), sop1(W64.mov, EXEC, 8), END];
    let programs: Vec<(&str, Vec<u32>)> = vec![
        ("moved, select", [&mask[..], &halves(6), &pick].concat()),
        ("chosen, select", [&mask[..], &chosen, &pick].concat()),
        ("moved, exec", [&mask[..], &halves(6), &under(sop1(W64.and_save, 8, 6))].concat()),
        ("chosen, exec", [&mask[..], &chosen, &under(sop1(W64.and_save, 8, 6))].concat()),
        ("moved, vcc", [&mask[..], &halves(VCC), &[mov(1, int(7)), 0x0200_0000 | 3 << 17 | 1 << 9 | int(9), END]].concat()),
        ("moved, and, select", [&mask[..], &halves(6), &[sop2(W64.and, 6, 6, EXEC)], &pick].concat()),
        // Known gap, with the switch off too: one register cannot be the word and the bit. The bit is kept, the count is wrong.
        (BOTH,  [&mask[..], &halves(6), &[sop1(W32.bcnt, 2, 6), mov(2, 2)], &pick].concat()),
    ];
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_NO_UB", "1") };
    // SAFETY: as above.
    unsafe { std::env::set_var("ARCHDIFF_IGNORE", "S4,S5,S6,S7,S8,S9,S106,S107,Scc") };
    let mut bad = Vec::new();
    for on in ["0", "1"] {
        // SAFETY: as above.
        unsafe { std::env::set_var("VICTORY_MASK_HALVES", on) };
        for (what, words) in &programs {
            for host in [32, 64] {
                let v = wg::compare(&make(words, true), 7, host, None);
                println!("halves {on} host {host} {what}: {v:?}");
                let selects = *what == BOTH && matches!(&v, WgVerdict::Mismatch(m) if !format!("{m:?}").contains("v_cndmask"));
                if on == "1" && !selects && !matches!(v, WgVerdict::Match { registers: 1.., .. }) {
                    bad.push(format!("host {host} {what}: {v:?}"));
                }
            }
        }
    }
    assert_eq!(bad, Vec::<String>::new());
}
