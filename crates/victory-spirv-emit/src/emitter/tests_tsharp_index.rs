//! The table-index rule (`tsharp_index.rs`): the two sites of e93df6716fe499af (0x31fc, 0x6a24), and
//! what must keep a load a descriptor.
use victory_shader::ir::Reg;
use victory_spirv::ops::Op;

use super::sim::{self, Val};
use super::tests_tsharp::{TAG, fma_s16_s17, sbuf_load, sbuf_program, stamped_const_slot, with_constants_switch};

/// `s_mul_i32 s2, s18, 3` (word 2).
const MUL3: u32 = 0x9302_8312;
/// `s_ashr_i32 s3, s2, 31`; `s_lshl_b64 s[6:7], s[2:3], 2`.
const INDEX: [u32; 2] = [0x9103_9F02, 0x8F86_8202];
/// `s_add_i32 s12, s2, 1`; its sign in s13; `s_lshl_b64 s[14:15], s[12:13], 2`.
const NEXT: [u32; 3] = [0x810C_8102, 0x910D_9F0C, 0x8F8E_820C];

/// `f32` reads of words 0 and 1, then `tail`.
fn with_floats(tail: &[u32]) -> Vec<u32> {
    let mut t = fma_s16_s17();
    t.extend(tail);
    t
}

pub(super) fn site() -> Vec<u32> {
    with_floats(&[MUL3, INDEX[0], INDEX[1], NEXT[0], NEXT[1], NEXT[2]])
}

fn queries(m: &[u8]) -> usize {
    [Op::ImageQuerySizeLod, Op::ImageQuerySize, Op::ImageQueryLevels].map(|op| super::tests::count(m, op)).iter().sum()
}

#[test]
fn the_two_sites_are_constants_only_when_opted_in() {
    let load = sbuf_load(&site());
    assert!(load.proven_numeric_const && load.index_words == 0b100, "{load:?}");
    assert!(load.is_tsharp_with(false) && !load.is_tsharp_with(true));
    // The constant first.
    assert!(sbuf_load(&with_floats(&[0x9302_1283, INDEX[0], INDEX[1]])).proven_numeric_const);
}

#[test]
fn a_program_with_the_site_computes_the_same_on_and_off() {
    let prog = sbuf_program(&site());
    let run = |on: bool, word0: u32| {
        let (m, regs) =
            with_constants_switch(true, on, || crate::driver::translate_with_registers(&prog).expect("translates"));
        assert_eq!(super::tests::validate(&m), None);
        assert_eq!(queries(&m) == 0, on, "the rebuild goes with the switch only");
        let words = [word0, 1.5f32.to_bits(), 7, 0, 0, 0, 0, 0];
        let out = sim::run_hooked(&m, &[], &mut stamped_const_slot(&words));
        [2, 3, 6, 7, 12, 13, 14, 15, 16, 17, 18].map(|k| {
            let id = regs.iter().find(|(r, _)| *r == Reg::S(k)).map(|(_, id)| *id);
            match id.and_then(|id| out.vars.get(&id)) {
                Some(Val::Int(v)) => *v,
                other => panic!("s{k}: {other:?}"),
            }
        })
    };
    let word0 = 2.5f32.to_bits();
    let on = run(true, word0);
    assert_eq!(on, run(false, word0));
    assert_eq!(on[..8], [21, 0, 84, 0, 22, 0, 88, 0]);
    // A constant that equals the tag: only the new translation keeps the index.
    assert_eq!(run(true, TAG)[0], 21);
}

#[test]
fn a_real_descriptor_with_a_constant_looking_word_stays() {
    // An image takes it: every other condition holds.
    let mut image = site();
    image.extend([0xF000_1108, 0x0004_0B00]); // image_load v11, v[0:1], s[16:23] dim:1
    // GetDimensions beside the product: s_bfe_u32 s2, s18, 0x10000e (HEIGHT) / s_lshr_b32 s2, s17, 30.
    let mut height = site();
    height.extend([0x9382_FF12, 0x0010_000E]);
    let mut width = site();
    width.extend([0x9002_9E11]);
    for (what, tail) in [("image", image), ("height", height), ("width", width)] {
        let load = sbuf_load(&tail);
        assert!(!load.proven_numeric_const && load.is_tsharp_with(true), "{what}: {load:?}");
        let (m, _) = with_constants_switch(true, true, || {
            crate::driver::translate_with_registers(&sbuf_program(&tail)).expect("translates")
        });
        assert_eq!(super::tests::validate(&m), None, "{what}");
        assert!(queries(&m) >= 1, "{what}: the rebuild must stay");
    }
}

#[test]
fn each_condition_is_needed() {
    let fma = |word: u32| super::tests_valu::vop3(0x14b, 0, [word, 242, 244]);
    let mut same_word = fma(18);
    same_word.extend([MUL3, INDEX[0], INDEX[1]]);
    let cases: [(&str, Vec<u32>); 11] = [
        ("2: no float use", vec![MUL3, INDEX[0], INDEX[1]]),
        ("2: the float use is of the same word", same_word),
        ("3: times 4", with_floats(&[0x9302_8412, INDEX[0], INDEX[1]])),
        ("3: times 1", with_floats(&[0x9302_8112, INDEX[0], INDEX[1]])),
        ("3: times -3", with_floats(&[0x9302_C312, INDEX[0], INDEX[1]])),
        ("3: a shift", with_floats(&[0x8F02_8112, INDEX[0], INDEX[1]])),
        ("4: word 4", with_floats(&[0x9302_8314, INDEX[0], INDEX[1]])),
        ("5: the product is masked", with_floats(&[MUL3, INDEX[0], INDEX[1], 0x8706_FF02, 0xFFFF])),
        ("5: the sum is shifted down", with_floats(&[MUL3, INDEX[0], INDEX[1], NEXT[0], 0x900C_8E0C])),
        ("5: the high half is not the sign", with_floats(&[MUL3, 0xBE83_0380, INDEX[1]])),
        ("5: never scaled", with_floats(&[MUL3, INDEX[0]])),
    ];
    for (what, tail) in cases {
        let load = sbuf_load(&tail);
        assert!(!load.proven_numeric_const && load.is_tsharp_with(true), "{what}: {load:?}");
    }
}
