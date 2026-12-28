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
// v_lshlrev_b32 v5, 2, v0; buffer_store_dword v3, v5, s[8:11], 0 offen offset:0x100
const STORE_V3: [u32; 3] = [0x340A_0082, 0xE070_1100, 0x8002_0305];
const STORE_V4: [u32; 2] = [0xE070_0000, 0x8002_0400]; // buffer_store_dword v4, off, s[8:11], 0

fn s_cmp_eq(s: u32, n: u32) -> u32 {
    0xBF06_0000 | (128 + n) << 8 | s
}

/// One buffer view, at `+0x20` of the table; stores land.
struct Mem(BTreeMap<u64, u8>);

impl Mem {
    /// The view's first word is `word`.
    fn new(word: u64) -> Self {
        let mut m = Self(BTreeMap::new());
        m.store(TABLE + 0x20, 4, 0x4549_5676);
        m.store(TABLE + 0x2c, 4, 0x1000);
        m.store(TABLE + 0x30, 8, VIEW);
        m.store(VIEW, 4, word);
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
            .for_each(|k| { let _ = self.0.insert(address + k, (value >> (8 * k)) as u8); });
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
    whole(&w)
}

/// `words` as one console wave with the table at `s[0]`.
fn whole(words: &[u32]) -> NativeProgram {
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
        ..program(words, WHOLE)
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
    let run = group::run_group(&spirv, &inv, 32, 32, &mut Mem::new(0));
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

/// What every invocation of the one wave stored of its `v3` ([`STORE_V3`]) with `word` in the view, and the
/// barriers some miss.
fn ran(p: &NativeProgram, on: bool, word: u64) -> (Vec<u32>, Vec<String>) {
    victory_shader::emit::set_host_max_wave(32);
    let spirv = with_ptr_check(false, || module(p, on));
    let inv: Vec<_> = (0..64)
        .map(|i| group::builtins(i, WHOLE, [0; 3], 32))
        .collect();
    let mut mem = Mem::new(word);
    let run = group::run_group(&spirv, &inv, 32, 32, &mut mem);
    let v3 = (0..64).map(|i| mem.load(VIEW + 0x100 + 4 * i, 4) as u32);
    (v3.collect(), missed(&run.notes).into_iter().cloned().collect())
}

/// `CS_Prop_BatchCull` (`5c2aea34de44d827`, 0x27b4..0x2820): a loop that loads the next batch's word, ends on zero and sums
/// a VGPR over the wave, the title's own words. `v4` goes over the word between the load and the branch.
fn sum_behind_a_batch_word() -> NativeProgram {
    let mut w = vec![0x7E08_0280, 0x7E06_0280, 0xBE8E_0380]; // v4 = 0, v3 = 0, s14 = 0
    w.extend(&LOAD_S12[..4]);
    let mut body = vec![0xF420_0304, 0x1C00_0000]; // s_buffer_load_dword s12, s[8:11], s14
    body.extend(STORE_V4);
    body.push(s_cmp_eq(12, 0));
    let sum = [
        0x800E_840E, // s_add_u32 s14, s14, 4
        0x4A1C_0081, // v_add_nc_u32 v14, 1, v0
        0xBEAA_25C1, // s_or_saveexec_b64 s[42:43], -1
        0xD501_0001, 0x00AA_1C80, // v_cndmask_b32 v1, 0, v14, s[42:43]
        0x4A02_02E9, 0xDE54_C101, // v_add_nc_u32 v1, v1, v1 dpp8:[1,0,3,2,5,4,7,6]
        0x4A02_02E9, 0x9360_1201, // dpp8:[2,2,0,0,6,6,4,4]
        0x4A02_02E9, 0x0009_2401, // dpp8:[4,4,4,4,0,0,0,0]
        0x4A02_02FA, 0xFF09_4001, // row_mirror bound_ctrl:1
        0xD778_0002, 0x0201_0101, // v_permlanex16_b32 v2, v1, 0, 0
        0x4A02_0302, // v_add_nc_u32 v1, v2, v1
        0xD760_0031, 0x0001_4101, // v_readlane_b32 s49, v1, 32
        0x4A02_0231, // v_add_nc_u32 v1, s49, v1
        0xD760_0031, 0x0001_0101, // v_readlane_b32 s49, v1, 0
        0xBEFE_042A, // s_mov_b64 exec, s[42:43]
        0x4A06_0631, // v_add_nc_u32 v3, s49, v3
    ];
    body.extend([S_CBRANCH_SCC1 | (sum.len() as u32 + 1)]);
    body.extend(sum);
    body.push(S_BRANCH | (0x1_0000 - (body.len() as u32 + 1)));
    w.extend(body);
    w.extend(STORE_V3);
    w.push(S_ENDPGM);
    whole(&w)
}

/// `CS_GenerateShadowMasks` (`7e89f4add3601622`): a count of the lanes a compare found and a lane read by an SGPR,
/// both behind a word it loads. `v3` = lanes past 19 (44) + `v1` of lane 40 (41).
fn count_behind_a_light_word() -> NativeProgram {
    let mut w = vec![0x7E08_0280, 0x7E06_0280, 0x4A02_0081, 0xBE92_03A8]; // v4 = 0, v3 = 0, v1 = 1 + v0, s18 = 40
    w.extend(LOAD_S12);
    w.extend(STORE_V4);
    let count = [
        0x7D82_0093, // v_cmp_lt_u32 vcc, 19, v0
        0xBE98_106A, // s_bcnt1_i32_b64 s24, vcc
        0xD760_0012, 0x0000_2501, // v_readlane_b32 s18, v1, s18
        0x7E06_0218, // v_mov_b32 v3, s24
        0x4A06_0612, // v_add_nc_u32 v3, s18, v3
    ];
    w.extend([s_cmp_eq(12, 0), S_CBRANCH_SCC1 | count.len() as u32]);
    w.extend(count);
    w.extend(STORE_V3);
    w.push(S_ENDPGM);
    whole(&w)
}

#[test]
fn both_halves_go_on_with_one_word_and_the_sums_are_the_wave_s() {
    let shapes = [("batch", sum_behind_a_batch_word(), 64 * 65 / 2), ("light", count_behind_a_light_word(), 44 + 41)];
    for (name, p, want) in shapes {
        let (_, apart) = ran(&p, false, 1);
        assert!(!apart.is_empty(), "control, {name}: the second half reads the first one's store");
        let (v3, apart) = ran(&p, true, 1);
        assert!(apart.is_empty(), "{name}: {apart:?}");
        assert_eq!(v3, vec![want; 64], "{name}");
        // The console's other way: the word is zero at once.
        assert_eq!(ran(&p, true, 0), (vec![0; 64], vec![]), "{name}, nothing to do");
        let (was, is) = (hangs(&p, false, 64, 0).1, hangs(&p, true, 64, 0).1);
        assert!(is > was, "{name}: {was} barriers -> {is}: every exchange stays, and the word's own");
    }
}

/// Multi-wave (128 threads = 2 console waves) version of [`count_behind_a_light_word`]: mirrors
/// `CS_ShadowRenderTiled*Alpha*/*CB`, where a descriptor-table `s_load_dwordx4` feeds an `s_buffer_load_dword`
/// flag guarding a cross-half `s_bcnt1_i32_b64` and `v_readlane_b32` with a store later in the shader.
/// Without `walk_reads` in `agree_waves`, `Reloads` tainted the descriptor load and dropped the CB flag from
/// `at`, losing the cross-half ballot exchange (half-wave ballots).
#[test]
fn multi_wave_agrees_on_descriptor_and_cb_load() {
    struct Mem128(Mem);
    impl Hooks for Mem128 {
        fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
            Some(vec![TABLE; 128])
        }
        fn load(&mut self, address: u64, bytes: u32) -> u64 {
            self.0.load(address, bytes)
        }
        fn store(&mut self, address: u64, bytes: u32, value: u64) {
            self.0.store(address, bytes, value);
        }
        fn lane(&self) -> u32 {
            0
        }
    }
    let mut p = count_behind_a_light_word();
    let victory_shader::native::StageIo::Cs(ref mut cs) = p.io else { unreachable!() };
    cs.threads = [128, 1, 1];

    victory_shader::emit::set_host_max_wave(32);
    let was = count(&with_ptr_check(false, || module(&p, false)), Op::ControlBarrier);
    let spirv = with_ptr_check(false, || module(&p, true));
    let is = count(&spirv, Op::ControlBarrier);
    assert!(is >= was, "two-wave descriptor+CB chain: {was} barriers -> {is}");

    let inv: Vec<_> = (0..128).map(|i| group::builtins(i, [128, 1, 1], [0; 3], 32)).collect();
    let mut mem = Mem128(Mem::new(1));
    let run = group::run_group(&spirv, &inv, 32, 32, &mut mem);
    let apart: Vec<_> = missed(&run.notes).into_iter().cloned().collect();
    assert!(apart.is_empty(), "two-wave missed barriers: {apart:?}");
    for i in 0..128u64 {
        // Wave 0 (lanes 0..63): 44 lanes past 19 + lane 40's v1 (41) = 85.
        // Wave 1 (lanes 64..127): 64 lanes past 19 + lane 104's v1 (105) = 169.
        let want = if i < 64 { 44 + 41 } else { 64 + 105 };
        assert_eq!(mem.load(VIEW + 0x100 + 4 * i, 4) as u32, want, "lane {i}");
    }
}
