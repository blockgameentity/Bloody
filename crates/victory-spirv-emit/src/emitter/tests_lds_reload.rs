//! `VICTORY_LDS_NO_SKIP`: exchanges of the exact plan that one host half could miss or meet at another barrier,
//! run in the simulator as 32-lane subgroups, the lower half first. A note that starts with `barrier` is the hang.

use std::collections::BTreeMap;

use victory_shader::native::{NativeProgram, RootParam, RootType};
use victory_spirv::ops::Op;

use super::sim::{group, mem::Hooks};
use super::tests::count;
use super::tests_lds_no_skip::{missed, module, program};
use super::tests_ptr::with_ptr_check;

const WHOLE: [u32; 3] = [64, 1, 1];
const TABLE: u64 = 0x7100_0000;
const VIEW: u64 = 0x7300_0000;

const S_ENDPGM: u32 = 0xBF81_0000;
const S_BRANCH: u32 = 0xBF82_0000;
const S_CBRANCH_SCC1: u32 = 0xBF85_0000;
const S_CBRANCH_VCCZ: u32 = 0xBF86_0000;
const V_MOV_V4_1: u32 = 0x7E08_0281;
const V_MOV_V5_0: u32 = 0x7E0A_0280;
const V_READFIRSTLANE_S2_V0: u32 = 0x7E04_0500;
const LOAD_S12: [u32; 6] = [
    0xBE84_0300,
    0xBE85_0380, // s[4:5] = the table, high half 0
    0xF408_0202,
    0xFA00_0020, // s_load_dwordx4 s[8:11], s[4:5], 0x20
    0xF420_0304,
    0xFA00_0000, // s_buffer_load_dword s12, s[8:11], 0
];
const STORE_V4: [u32; 2] = [0xE070_0000, 0x8002_0400]; // buffer_store_dword v4, off, s[8:11], 0

fn s_cmp_eq(s: u32, n: u32) -> u32 {
    0xBF06_0000 | (128 + n) << 8 | s
}

/// One buffer view, at `+0x20` of the table; stores land.
struct Mem(BTreeMap<u64, u8>);

impl Mem {
    fn new() -> Self {
        let mut m = Self(BTreeMap::new());
        m.store(TABLE + 0x20, 4, 0x4549_5676);
        m.store(TABLE + 0x2c, 4, 0x1000);
        m.store(TABLE + 0x30, 8, VIEW);
        m
    }
}

impl Hooks for Mem {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        Some(vec![TABLE; 64])
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        (0..u64::from(bytes)).fold(0, |v, k| {
            v | u64::from(self.0.get(&(address + k)).copied().unwrap_or(0)) << (8 * k)
        })
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        (0..u64::from(bytes))
            .for_each(|k| drop(self.0.insert(address + k, (value >> (8 * k)) as u8)));
    }
    fn lane(&self) -> u32 {
        0
    }
}

/// `v4 = 1; s12 = view[0]; words; [view[0] = v4]`.
fn loaded(words: &[u32], store: bool) -> NativeProgram {
    let mut w = vec![V_MOV_V4_1];
    w.extend(LOAD_S12);
    w.extend(words);
    if store {
        w.extend(STORE_V4);
    }
    w.push(S_ENDPGM);
    let table = RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 2,
        base_register: 0,
        user_data: 0,
        slot: 0,
    };
    NativeProgram {
        layout: vec![table],
        ..program(&w, WHOLE)
    }
}

/// `if (s12 != 0) s2 = first lane's v0`.
fn exchange_behind_the_word(store: bool) -> NativeProgram {
    loaded(
        &[s_cmp_eq(12, 0), S_CBRANCH_SCC1 | 1, V_READFIRSTLANE_S2_V0],
        store,
    )
}

/// The same behind the first lane's copy of the word, read back from a VGPR: `v_mov_b32 v6, s12`, which
/// `readfirst_mov` answers with s12 itself.
fn exchange_behind_a_copy() -> NativeProgram {
    loaded(
        &[
            0x7E0C_020C,
            0x7E1A_0506,
            s_cmp_eq(13, 0),
            S_CBRANCH_SCC1 | 1,
            V_READFIRSTLANE_S2_V0,
        ],
        true,
    )
}

/// Behind the first lane's word of `v0 + s12`: an exchange every invocation makes, so one answer.
fn exchange_behind_an_exchange() -> NativeProgram {
    // v_add_nc_u32 v6, s12, v0; v_readfirstlane_b32 s13, v6.
    loaded(
        &[
            0x4A0C_000C,
            0x7E1A_0506,
            s_cmp_eq(13, 0),
            S_CBRANCH_SCC1 | 1,
            V_READFIRSTLANE_S2_V0,
        ],
        true,
    )
}

/// The barriers some invocations miss, and the module's count of barriers.
fn hangs(p: &NativeProgram, on: bool, threads: u32, group_x: u32) -> (Vec<String>, usize) {
    victory_shader::emit::set_host_max_wave(32);
    let spirv = with_ptr_check(false, || module(p, on));
    let inv: Vec<_> = (0..threads)
        .map(|i| group::builtins(i, [threads, 1, 1], [group_x, 0, 0], 32))
        .collect();
    let run = group::run_group(&spirv, &inv, 32, 32, &mut Mem::new());
    (
        missed(&run.notes).into_iter().cloned().collect(),
        count(&spirv, Op::ControlBarrier),
    )
}

#[test]
fn an_exchange_behind_a_reloaded_word_is_met_by_both_halves() {
    for (name, p) in [
        ("word", exchange_behind_the_word(true)),
        ("copy", exchange_behind_a_copy()),
    ] {
        assert!(
            !hangs(&p, false, 64, 0).0.is_empty(),
            "control, {name}: the second half reads the first one's store"
        );
        let (on, _) = hangs(&p, true, 64, 0);
        assert!(on.is_empty(), "{name}: {on:?}");
    }
}

#[test]
fn an_exchange_nothing_can_part_stays() {
    for p in [
        exchange_behind_the_word(false),
        exchange_behind_an_exchange(),
    ] {
        let (off, before) = hangs(&p, false, 64, 0);
        let (on, after) = hangs(&p, true, 64, 0);
        assert!(off.is_empty() && on.is_empty(), "{off:?} {on:?}");
        assert!(before > 0 && before == after, "{before} -> {after}");
    }
}

/// Two arms by lane meet in a block with an exchange that an outer arm shares, so the nesting copies it; then
/// two last blocks with an exchange that nest only as copies, so the program is the fallback's.
fn a_copied_join_then_crossed_ends(threads: u32) -> NativeProgram {
    let is = |n| s_cmp_eq(4, n);
    let mut w = vec![V_MOV_V5_0, is(3), S_CBRANCH_SCC1 | 8]; // 0 -> 1 | 5
    w.extend([is(1), S_CBRANCH_SCC1 | 8]); // 1 -> 2 | 6
    w.extend([0x7D88_00A0, S_CBRANCH_VCCZ | 2]); // 2 -> 3 | 4: v_cmp_gt_u32 vcc, 32, v0
    w.extend([V_MOV_V5_0, S_BRANCH | 5]); // 3
    w.extend([V_MOV_V5_0, S_BRANCH | 3]); // 4
    w.extend([V_MOV_V5_0, S_BRANCH | 1]); // 5
    w.extend([S_BRANCH | 1]); // 6 -> 8
    w.push(V_READFIRSTLANE_S2_V0); // 7
    w.extend([V_MOV_V5_0, is(3), S_CBRANCH_SCC1 | 3]); // 8: d -> a | b
    w.extend([is(1), S_CBRANCH_SCC1 | 5, S_BRANCH | 2]); // b -> p | t
    w.extend([is(2), S_CBRANCH_SCC1 | 2]); // a -> p | t
    w.extend([
        V_READFIRSTLANE_S2_V0,
        S_ENDPGM,
        V_READFIRSTLANE_S2_V0,
        S_ENDPGM,
    ]); // t, p
    program(&w, [threads, 1, 1])
}

#[test]
fn the_fallback_makes_no_exchange_in_two_places_at_once() {
    let mut parted = 0;
    for threads in [64, 128] {
        let p = a_copied_join_then_crossed_ends(threads);
        for group_x in 0..4 {
            parted += usize::from(!hangs(&p, false, threads, group_x).0.is_empty());
            let (on, _) = hangs(&p, true, threads, group_x);
            assert!(on.is_empty(), "{threads} threads, group {group_x}: {on:?}");
        }
    }
    assert!(
        parted > 0,
        "control: the copies part the lanes without the switch"
    );
}
