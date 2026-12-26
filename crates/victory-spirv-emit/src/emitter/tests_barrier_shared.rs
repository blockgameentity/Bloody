//! `barrier_shared`: with `VICTORY_BARRIER_CLOSED=1` a barrier behind a word all lanes know alike stays structured, run
//! in the simulator as four 32-lane subgroups of two console waves, one subgroup ahead of the others.

use victory_shader::native::NativeProgram;
use victory_shader::structure;

use super::barrier_flow::{BarrierFlow, classify};
use super::sim::{group, mem};
use super::tests::validate;
use super::tests_lds_no_skip::program;

const S_BARRIER: u32 = 0xBF8A_0000;
const S_ENDPGM: u32 = 0xBF81_0000;
const V_MOV_V6_0: u32 = 0x7E0C_0280;
const DS_OR_V6_V9: [u32; 2] = [0xD828_0000, 0x0000_0906];
const DS_READ_V6_V6: [u32; 2] = [0xD8D8_0000, 0x0600_0006];
/// The same read by an address of the lane's own.
const DS_READ_V6_V0: [u32; 2] = [0xD8D8_0000, 0x0600_0000];
/// Two console waves.
const WAVES: [u32; 3] = [128, 1, 1];

fn set(name: &str, value: &str) {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var(name, value) }
}

fn flow(p: &NativeProgram, closed: &str) -> BarrierFlow {
    set("VICTORY_BARRIER_CLOSED", closed);
    let ir = victory_shader::spill::build(p).expect("ir");
    let st = structure::structure(&ir).expect("structure");
    classify(p, &ir, &st)
}

/// `v9 = 0; if (v0 > hit) v9 = 1; lds[0] |= v9; ask; if (v6 != 0) { if (group != 3) s_barrier; v5 = 0 }`, as
/// `CS_BatchCullPreSkinnedMeshlets` asks whether some lane saw it. No lane sees it with `hit` 127.
fn asked(hit: u32, ask: &[u32]) -> NativeProgram {
    let mut w = vec![
        V_MOV_V6_0,
        0x7E12_0280, // v_mov_b32 v9, 0
        0x7E02_02FF, // v_mov_b32 v1, hit
        hit,
        0x7D88_0300, // v_cmp_gt_u32 vcc, v0, v1
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0x7E12_0281, // v_mov_b32 v9, 1
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        S_BARRIER,
    ];
    w.extend(DS_OR_V6_V9);
    w.extend(ask);
    w.extend([
        0x7D84_0C80, // v_cmp_eq_u32 vcc, 0, v6
        0xBF87_0004, // s_cbranch_vccnz +4
        0xBF06_8304, // s_cmp_eq_u32 s4, 3
        0xBF85_0001, // s_cbranch_scc1 +1
        S_BARRIER,
        0x7E0A_0280, // v_mov_b32 v5, 0
        S_ENDPGM,
    ]);
    program(&w, WAVES)
}

fn ask(before: &[u32], read: [u32; 2], after: &[u32]) -> Vec<u32> {
    [before, &read, after].concat()
}

/// The barriers some invocation missed; each subgroup runs as far as it can alone.
fn missed(p: &NativeProgram) -> (Vec<u8>, Vec<String>) {
    victory_shader::emit::set_host_max_wave(32);
    let t = crate::driver::translate_program(p).expect("translates");
    if let Some(e) = validate(&t.spirv) {
        panic!("spirv-val failed: {e}");
    }
    assert!(!t.machine);
    let inv: Vec<_> = (0..128).map(|i| group::builtins(i, WAVES, [0; 3], 32)).collect();
    let run = group::run_group(&t.spirv, &inv, 32, 32, &mut mem::NoMemory);
    (t.spirv, run.notes.into_iter().filter(|n| n.starts_with("barrier")).collect())
}

#[test]
fn a_word_read_back_behind_a_barrier_keeps_the_structured_form() {
    for hit in [5, 100, 127] {
        let p = asked(hit, &ask(&[S_BARRIER], DS_READ_V6_V6, &[]));
        assert_eq!(flow(&p, "0"), BarrierFlow::Uniform);
        let (open, _) = missed(&p);
        assert_eq!(flow(&p, "1"), BarrierFlow::Uniform, "hit {hit}");
        let (closed, notes) = missed(&p);
        assert!(notes.is_empty(), "hit {hit}: {notes:?}");
        assert!(open == closed, "no code of its own");
    }
}

/// Whatever lets two lanes read different words keeps the barrier on the machine.
#[test]
fn a_word_lanes_may_read_differently_is_no_common_one() {
    let shapes = [
        ("no barrier before the read", ask(&[], DS_READ_V6_V6, &[])),
        ("a write between barrier and read", ask(&[S_BARRIER, DS_OR_V6_V9[0], DS_OR_V6_V9[1]], DS_READ_V6_V6, &[])),
        ("a write before the next barrier", ask(&[S_BARRIER], DS_READ_V6_V6, &DS_OR_V6_V9)),
        ("an address of the lane's own", ask(&[S_BARRIER], DS_READ_V6_V0, &[])),
        // v_cmpx_gt_u32 exec, v0, v1: the others keep what they had.
        ("some lanes read", ask(&[S_BARRIER, 0x7DA8_0300], DS_READ_V6_V6, &[0xBEFE_0406])),
    ];
    for (what, ask) in shapes {
        assert_eq!(flow(&asked(5, &ask), "1"), BarrierFlow::Divergent, "{what}");
    }
}

/// A write lanes make before the next barrier, as `CS_BatchCullPreSkinnedMeshlets_Prev` (`d7afc2a74c23ebe0`, 0x6e8):
/// `lds[12 * lane + at] = v9`. At 0 it can be the word itself.
#[test]
fn a_write_past_the_word_leaves_it_common() {
    let write = |at: u32| [0x3404_0082, 0xD834_0000 | at, 0x0000_0902]; // v_lshlrev_b32 v2, 2, v0; ds_write_b32 v2, v9
    for (at, want) in [(4, BarrierFlow::Uniform), (0, BarrierFlow::Divergent), (3, BarrierFlow::Divergent)] {
        let p = asked(5, &ask(&[S_BARRIER], DS_READ_V6_V6, &write(at)));
        assert_eq!(flow(&p, "1"), want, "offset {at}");
        if want == BarrierFlow::Uniform {
            let notes = missed(&p).1;
            assert!(notes.is_empty(), "{notes:?}");
        }
    }
    // An address that may wrap to the word: v2 = v9 << 2, v9 no thread id.
    let far = [0x3404_1282, 0xD834_0004, 0x0000_0902];
    assert_eq!(flow(&asked(5, &ask(&[S_BARRIER], DS_READ_V6_V6, &far)), "1"), BarrierFlow::Divergent);
}

/// `s12 = view[0]; [more]; view[0] = v4; if (s12 != 0) s_barrier`.
fn loaded(more: &[u32], threads: [u32; 3]) -> NativeProgram {
    let mut w = vec![0xF408_0200, 0xFA00_0020, 0xF420_0304, 0xFA00_0000];
    w.extend(more);
    w.extend([0xE070_0000, 0x8002_0400, 0xBF06_800C, 0xBF85_0001, S_BARRIER, S_ENDPGM]);
    program(&w, threads)
}

/// Each console wave of a larger group loads the word itself, as each half does here.
#[test]
fn a_load_every_console_wave_makes_is_as_safe_here() {
    set("VICTORY_LDS_NO_SKIP", "1");
    const S_DCACHE_INV: [u32; 2] = [0xF480_0000, 0];
    assert_eq!(flow(&loaded(&[], WAVES), "1"), BarrierFlow::Uniform);
    assert_eq!(flow(&loaded(&[], [64, 1, 1]), "1"), BarrierFlow::Divergent, "one wave: one load on the console");
    assert_eq!(flow(&loaded(&S_DCACHE_INV, WAVES), "1"), BarrierFlow::Divergent, "a wave may read its own store");
}
