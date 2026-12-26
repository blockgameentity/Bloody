//! `VICTORY_LDS_NO_SKIP`: the ways left to a workgroup barrier one host half never reaches (H1..H4 of the
//! 2026-12-26 review), run in the simulator as 32-lane subgroups. A note that starts with `barrier` is the hang.

use victory_shader::native::{NativeProgram, RootParam, RootType};
use victory_spirv::ops::Op;

use super::sim::{group, mem};
use super::tests::{count, validate};
use super::tests_lds_no_skip::{missed, module, program, straight};

const WHOLE: [u32; 3] = [64, 1, 1];
const S_ENDPGM: u32 = 0xBF81_0000;
const S_BARRIER: u32 = 0xBF8A_0000;
const S_BRANCH: u32 = 0xBF82_0000;
const S_CBRANCH_SCC0: u32 = 0xBF84_0000;
const S_CBRANCH_SCC1: u32 = 0xBF85_0000;
const S_CBRANCH_VCCZ: u32 = 0xBF86_0000;
const V_MOV_V5_0: u32 = 0x7E0A_0280;
const V_READFIRSTLANE_S2_V0: u32 = 0x7E04_0500;
/// `v_mov_b32` v1 = 0, v2 = 0, v4 = 1: what [`straight`] works on.
const START: [u32; 3] = [0x7E02_0280, 0x7E04_0280, 0x7E08_0281];

fn s_mov(d: u32, n: u32) -> u32 {
    0xBE80_0300 | d << 16 | (128 + n)
}
fn s_inc(d: u32) -> u32 {
    0x8000_8100 | d << 16 | d
}
fn s_cmp_lt(s: u32, n: u32) -> u32 {
    0xBF0A_0000 | (128 + n) << 8 | s
}
pub(super) fn s_cmp_eq(s: u32, n: u32) -> u32 {
    0xBF06_0000 | (128 + n) << 8 | s
}
/// A branch `op` back over `words` words before it.
fn back(op: u32, words: usize) -> u32 {
    op | (-(words as i32) - 1) as u32 & 0xffff
}

/// `do { body; s<n> += 1 } while (s<n> < trips)`: one count for the whole workgroup.
pub(super) fn uniform_loop(n: u32, trips: u32, body: &[u32]) -> Vec<u32> {
    let mut w = vec![s_mov(n, 0)];
    w.extend(body);
    w.extend([s_inc(n), s_cmp_lt(n, trips), back(S_CBRANCH_SCC1, body.len() + 2)]);
    w
}

/// Eight times a loop of one trip in lanes 0..32 and seven in lanes 32..64: 0 and 48 back edges, none of
/// the loops near [`LIMIT`].
pub(super) fn spender() -> Vec<u32> {
    uniform_loop(
        5,
        8,
        &[
            0xBE8A_047E, // s_mov_b64 s[10:11], exec
            0x7E0E_0280, // v_mov_b32 v7, 0
            0x3610_00A0, // v_and_b32 v8, 32, v0
            0x4A0E_0E85, // v_add_nc_u32 v7, 5, v7
            0x7DA2_1107, // v_cmpx_lt_u32 v7, v8
            0xBF89_FFFD, // s_cbranch_execnz -3
            0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        ],
    )
}

/// The per-loop limit of these tests; all loops together may take four times as many back edges.
const LIMIT: u32 = 8;

fn after_the_spender(tail: &[u32]) -> NativeProgram {
    let mut w = START.to_vec();
    w.extend(spender());
    w.extend(tail);
    w.push(S_ENDPGM);
    program(&w, WHOLE)
}

/// An LDS phase behind `s6 == 3`, `s6` the count a uniform loop made.
fn lds_after_a_loop() -> NativeProgram {
    let body = straight();
    let mut w = uniform_loop(6, 3, &[]);
    w.extend([s_cmp_eq(6, 3), S_CBRANCH_SCC0 | body.len() as u32]);
    w.extend(body);
    after_the_spender(&w)
}

fn s_barrier_in_a_loop() -> NativeProgram {
    after_the_spender(&uniform_loop(6, 3, &[S_BARRIER]))
}

/// `v9 = v0 + 5`, `s2` the first lane's word of it.
fn exchange_in_a_loop() -> NativeProgram {
    after_the_spender(&uniform_loop(6, 3, &[0x4A12_0085, 0x7E04_0509]))
}

/// The same with a count only the exchange makes uniform: `s6 += first lane of (v0 + 1)`.
fn exchange_that_counts_its_loop() -> NativeProgram {
    let mut w = vec![s_mov(6, 0)];
    // v_add_nc_u32 v9, 1, v0; v_readfirstlane_b32 s2, v9; s_add_u32 s6, s6, s2.
    w.extend([0x4A12_0081, 0x7E04_0509, 0x8006_0206, s_cmp_lt(6, 3), back(S_CBRANCH_SCC1, 4)]);
    after_the_spender(&w)
}

/// Group 3 ends; the others enter a loop with no way out but the limit: it has no merge, leaving it returns.
fn endless_loop() -> NativeProgram {
    after_the_spender(&[s_cmp_eq(4, 3), S_CBRANCH_SCC1 | 2, S_BARRIER, back(S_BRANCH, 1)])
}

pub(super) fn table() -> Vec<RootParam> {
    vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 2, slot: 0 }]
}

pub(super) const LOAD_VIEW_AND_WORD: [u32; 4] = [
    0xF408_0201, 0xFA00_0020, // s_load_dwordx4 s[8:11], s[2:3], 0x20
    0xF420_0304, 0xFA00_0000, // s_buffer_load_dword s12, s[8:11], 0
];
pub(super) const STORE_V4: [u32; 2] = [0xE070_0000, 0x8002_0400]; // buffer_store_dword v4, off, s[8:11], 0

/// `s12 = view[0]; [between]; if (s12 != 0) { LDS phases }; [store]`.
fn behind_a_loaded_word(between: &[u32], store: bool) -> NativeProgram {
    let body = straight();
    let mut w = START.to_vec();
    w.extend(LOAD_VIEW_AND_WORD);
    w.extend(between);
    w.extend([s_cmp_eq(12, 0), S_CBRANCH_SCC1 | body.len() as u32]);
    w.extend(body);
    if store {
        w.extend(STORE_V4);
    }
    w.push(S_ENDPGM);
    NativeProgram { layout: table(), ..program(&w, WHOLE) }
}

/// Lanes 0..7: `if (group != 3) { LDS phases }`; then two last blocks with an exchange, each shared by two
/// uniform arms, which nests only with the ends copied.
fn divergent_arm_then_crossed_ends() -> NativeProgram {
    let body = straight();
    let mut w = START.to_vec();
    w.extend([0x7D88_0087, S_CBRANCH_VCCZ | (body.len() + 3) as u32]); // v_cmp_gt_u32 vcc, 7, v0
    w.extend([s_cmp_eq(4, 3), S_CBRANCH_SCC1 | body.len() as u32]);
    w.extend(body);
    w.push(V_MOV_V5_0); // the arm's own join
    w.extend([s_cmp_eq(4, 3), S_CBRANCH_SCC1 | 3]); // d -> a | b
    w.extend([s_cmp_eq(4, 1), S_CBRANCH_SCC1 | 5, S_BRANCH | 2]); // b -> p | t
    w.extend([s_cmp_eq(4, 2), S_CBRANCH_SCC1 | 2]); // a -> p | t
    w.extend([V_READFIRSTLANE_S2_V0, S_ENDPGM, V_READFIRSTLANE_S2_V0, S_ENDPGM]); // t, p
    program(&w, WHOLE)
}

/// `if (first lane == 0) { s2 = first lane of v0 }`: a 128-thread group's second wave stays outside.
fn one_wave_goes_in() -> NativeProgram {
    program(&[V_READFIRSTLANE_S2_V0, s_cmp_eq(2, 0), S_CBRANCH_SCC0 | 1, V_READFIRSTLANE_S2_V0, S_ENDPGM], [128, 1, 1])
}

/// The simulator's notes of barriers some invocations miss, and the module.
fn hangs(p: &NativeProgram, on: bool, threads: u32, group_x: u32) -> (Vec<String>, Vec<u8>) {
    victory_shader::emit::set_host_max_wave(32);
    let spirv = module(p, on);
    if let Some(e) = validate(&spirv) {
        panic!("spirv-val failed: {e}");
    }
    let local = [threads, 1, 1];
    let inv: Vec<_> = (0..threads).map(|i| group::builtins(i, local, [group_x, 0, 0], 32)).collect();
    let run = group::run_group(&spirv, &inv, 32, 32, &mut mem::NoMemory);
    (missed(&run.notes).into_iter().cloned().collect(), spirv)
}

pub(super) fn limited() {
    // SAFETY: nextest runs each test in its own process; the limit is read once, by the first translation.
    unsafe { std::env::set_var("VICTORY_LOOP_LIMIT", LIMIT.to_string()) };
}

/// Every invocation meets every barrier with the switch, there is one, and without it the halves part.
fn met_with_the_switch(p: &NativeProgram) {
    limited();
    let (on, spirv) = hangs(p, true, 64, 0);
    assert!(on.is_empty(), "{on:?}");
    assert!(count(&spirv, Op::ControlBarrier) > 0, "there is a barrier to miss");
}

#[test]
fn an_lds_phase_after_a_uniform_loop_survives_a_spent_budget() {
    met_with_the_switch(&lds_after_a_loop());
}

/// The barriers of `VICTORY_LDS_LOOP_BARRIERS`, three trips of them.
#[test]
fn an_lds_phase_in_a_uniform_loop_survives_a_spent_budget() {
    let p = after_the_spender(&uniform_loop(6, 3, &straight()));
    met_with_the_switch(&p);
    let barriers = |p: &NativeProgram| count(&module(p, true), Op::ControlBarrier);
    let with = barriers(&p);
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LDS_LOOP_BARRIERS", "0") };
    assert!(with > barriers(&p), "the loop's own");
}

#[test]
fn an_s_barrier_in_a_uniform_loop_survives_a_spent_budget() {
    let p = s_barrier_in_a_loop();
    met_with_the_switch(&p);
    assert!(!hangs(&p, false, 64, 0).0.is_empty(), "control: one half leaves the loop early");
}

#[test]
fn an_exchange_in_a_uniform_loop_survives_a_spent_budget() {
    met_with_the_switch(&exchange_in_a_loop());
}

#[test]
fn an_exchange_that_counts_its_own_loop_survives_a_spent_budget() {
    met_with_the_switch(&exchange_that_counts_its_loop());
}

#[test]
fn a_loop_with_no_merge_survives_a_spent_budget() {
    met_with_the_switch(&endless_loop());
}

/// Each half loads the word on its own, and the other half may have stored it by then.
#[test]
fn a_branch_on_a_word_the_program_stores_gets_no_barrier() {
    victory_shader::emit::set_host_max_wave(32);
    let barriers = |p: &NativeProgram| count(&module(p, true), Op::ControlBarrier);
    assert_eq!(barriers(&behind_a_loaded_word(&[], true)), 0);
    assert!(barriers(&behind_a_loaded_word(&[], false)) > 0, "control: nothing stores");
    // Behind an `s_barrier` the store comes after both loads; in front of one it may come between them.
    assert!(barriers(&behind_a_loaded_word(&[S_BARRIER], true)) > 1, "the phases keep their barriers");
    let mut stored_first = STORE_V4.to_vec();
    stored_first.push(S_BARRIER);
    assert_eq!(barriers(&behind_a_loaded_word(&stored_first, true)), 1, "the program's own");
}

#[test]
fn the_fallback_keeps_the_closed_analysis() {
    let p = divergent_arm_then_crossed_ends();
    assert!(!hangs(&p, false, 64, 0).0.is_empty(), "control: the default's barrier in the arm");
    for group_x in 0..4 {
        let (on, spirv) = hangs(&p, true, 64, group_x);
        assert!(on.is_empty(), "group {group_x}: {on:?}");
        assert_eq!(count(&spirv, Op::Switch), 0, "still structured");
    }
}

#[test]
fn a_wave_that_goes_alone_makes_no_exchange() {
    let p = one_wave_goes_in();
    assert!(!hangs(&p, false, 128, 0).0.is_empty(), "control: 64 invocations wait for the other wave");
    let (on, _) = hangs(&p, true, 128, 0);
    assert!(on.is_empty(), "{on:?}");
}

/// Unset is `1`, for every program of the barrier tests on both host widths. `LDS_DIGESTS=1` prints a digest of
/// each such module, to compare two builds.
#[test]
fn the_switch_unset_is_the_module_of_the_switch_on() {
    let mut all = vec![
        ("lds after a loop", lds_after_a_loop()),
        ("s_barrier in a loop", s_barrier_in_a_loop()),
        ("exchange in a loop", exchange_in_a_loop()),
        ("exchange counts its loop", exchange_that_counts_its_loop()),
        ("endless loop", endless_loop()),
        ("loaded word", behind_a_loaded_word(&[], false)),
        ("loaded and stored word", behind_a_loaded_word(&[], true)),
        ("loaded, barrier, stored", behind_a_loaded_word(&[S_BARRIER], true)),
        ("crossed ends", divergent_arm_then_crossed_ends()),
        ("one wave", one_wave_goes_in()),
    ];
    all.extend(super::tests_lds_no_skip::programs());
    all.extend(super::tests_barrier_flow::programs());
    for host in [32, 64] {
        victory_shader::emit::set_host_max_wave(host);
        for (name, p) in &all {
            let on = module(p, true);
            // SAFETY: nextest runs each test in its own process.
            unsafe { std::env::remove_var("VICTORY_LDS_NO_SKIP") };
            let unset = crate::driver::translate_program(p).expect("translates").spirv;
            assert!(unset == on, "{name}, host {host}");
            if std::env::var_os("LDS_DIGESTS").is_some() {
                // FNV-1a.
                let sum = unset.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3));
                println!("digest {host} {name}: {} {sum:016x}", unset.len());
            }
        }
    }
}
