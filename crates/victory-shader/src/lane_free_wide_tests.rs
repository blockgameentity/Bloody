use super::*;

const END: u32 = 0xBF81_0000;
const RFL: u32 = 0x7E5C_0506; // v_readfirstlane_b32 s46, v6
const CVT_S5: u32 = 0x7E0C_2205; // v_cvt_f32_ubyte0 v6, s5
const CVT_S10: u32 = 0x7E0C_220A; // v_cvt_f32_ubyte0 v6, s10
const ZERO_S10: u32 = 0xBE8A_0380; // s_mov_b32 s10, 0
const NEXT_S10: u32 = 0x810A_810A; // s_add_i32 s10, s10, 1
const LAST: u32 = 0xBF06_050A; // s_cmp_eq_u32 s10, s5
const LOAD: [u32; 2] = [0xE030_2000, 0x8000_0606]; // buffer_load_dword v6, v6, s[0:3], 0 idxen
const STORE: [u32; 2] = [0xE070_2000, 0x8000_0606]; // buffer_store_dword v6, v6, s[0:3], 0 idxen

/// The offsets (in words) of the marked reads, and how many instructions feed them.
fn marked(words: &[u32], mode: Wide) -> (Vec<usize>, usize) {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = crate::ir::build(&code, true, 256).unwrap();
    let (reads, chain) = sites(&p, mode);
    (reads.iter().map(|&(b, i)| p.blocks[b].insts[i].machine.offset / 4).collect(), chain.len())
}

/// A word made of the loop counter: every invocation in trip k has the same one.
#[test]
fn a_word_of_the_loop_counter_is_free_inside_the_loop() {
    let words = [ZERO_S10, CVT_S10, RFL, NEXT_S10, LAST, 0xBF84_FFFB, END];
    assert_eq!(marked(&words, Wide::Chains), (vec![2], 1));
}

/// After the loop an invocation that left early holds an old counter.
#[test]
fn a_word_of_the_loop_counter_is_not_free_after_the_loop() {
    let words = [ZERO_S10, NEXT_S10, LAST, 0xBF84_FFFD, CVT_S10, RFL, END];
    assert_eq!(marked(&words, Wide::Chains), (vec![], 0));
}

/// The counter's step is a lane's own word (`v_readfirstlane_b32 s10, v0`): the phi is refuted.
#[test]
fn a_counter_stepped_by_a_lane_word_is_not_free() {
    let words = [ZERO_S10, CVT_S10, RFL, 0x7E14_0500, LAST, 0xBF84_FFFB, END];
    assert_eq!(marked(&words, Wide::Chains), (vec![], 0));
}

/// Two arms that set the SGPR differently: invocations may have come by either.
#[test]
fn a_join_of_two_arms_is_not_free() {
    let words = [ZERO_S10, 0xBF85_0001, 0xBE8A_0381, CVT_S10, RFL, END]; // s_cbranch_scc1; s_mov_b32 s10, 1
    let (reads, _) = marked(&words, Wide::Loads);
    assert_eq!(reads, Vec::<usize>::new());
}

/// A read of a word made from another read's SGPR.
#[test]
fn a_read_of_a_read_is_free() {
    let words = [CVT_S5, RFL, 0x7E0C_222E, RFL, END]; // v_cvt_f32_ubyte0 v6, s46
    assert_eq!(marked(&words, Wide::Chains), (vec![1, 3], 2));
}

/// `v_fmac_f32 v6, s5, v7` reads the old `v6` too: free only when that is.
#[test]
fn an_accumulator_is_a_source() {
    let (v7, fmac) = (0x7E0E_2205, 0x560C_0E05);
    assert_eq!(marked(&[CVT_S5, v7, fmac, RFL, END], Wide::Chains), (vec![3], 3));
    assert_eq!(marked(&[v7, fmac, RFL, END], Wide::Chains), (vec![], 0));
}

/// The read runs under another EXEC than its chain (`s_mov_b64 exec, s[2:3]`).
#[test]
fn another_exec_is_not_free() {
    assert_eq!(marked(&[CVT_S5, 0xBEFE_0402, RFL, END], Wide::Loads), (vec![], 0));
}

/// A load at one address for all: `=1` only, and not where the program writes a buffer.
#[test]
fn a_load_at_one_address_is_free_unless_the_program_writes_buffers() {
    let [l0, l1] = LOAD;
    let [s0, s1] = STORE;
    let read = [CVT_S5, l0, l1, RFL, END];
    assert_eq!(marked(&read, Wide::Loads), (vec![3], 2));
    assert_eq!(marked(&read, Wide::Chains), (vec![], 0));
    assert_eq!(marked(&[CVT_S5, l0, l1, RFL, s0, s1, END], Wide::Loads), (vec![], 0));
    // The lane's own index.
    assert_eq!(marked(&[l0, l1, RFL, END], Wide::Loads), (vec![], 0));
}
