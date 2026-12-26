//! `VICTORY_TYPED_OUTLINE` changes the module's shape, never a byte of what it reads or writes:
//! every format, every named-channel count, loads and stores, plain and d16 forms.
use super::super::tests_ref::split::{assert_covers, mine, split_tests};
use super::super::typed_format_outline;
use super::{DATA, ELEMENTS, Host, OUT, formats, load_op, run, store_op, word24};

/// The formats of one part, each with every op and element.
fn forms_agree(part: usize, parts: usize) {
    let ops: Vec<u32> = (1..=4).flat_map(|n| [load_op(n), store_op(n)]).chain((0x80..0x88).map(|o| 0xE000_2000 | o << 18)).collect();
    for (_, (_, widths, _, code)) in formats().into_iter().enumerate().filter(|(index, _)| mine(*index, part, parts)) {
        let stride = (widths.iter().sum::<u32>().div_ceil(8)).max(1);
        for &op in &ops {
            for element in ELEMENTS {
                let outs: Vec<Vec<u32>> = [false, true]
                    .iter()
                    .map(|&outline| {
                        typed_format_outline::force(Some(outline));
                        let (host, _) = run([0x1234_5678, 0x9ABC_DEF0, 0x3C00_4000, 0xFFFF_0001], op, Host::view(word24(stride, code), element), true);
                        typed_format_outline::force(None);
                        (0..8).map(|k| host.word(DATA + 4 * k)).chain((0..4).map(|k| host.word(DATA + OUT + 4 * k))).collect()
                    })
                    .collect();
                assert_eq!(outs[0], outs[1], "code {code:#x} op {op:#x} element {element:02x?}");
            }
        }
    }
}

split_tests!(forms_agree, PARTS:
    the_outlined_and_the_per_site_forms_agree_0 = 0,
    the_outlined_and_the_per_site_forms_agree_1 = 1,
    the_outlined_and_the_per_site_forms_agree_2 = 2,
    the_outlined_and_the_per_site_forms_agree_3 = 3,
    the_outlined_and_the_per_site_forms_agree_4 = 4,
);

#[test]
fn the_parts_cover_every_format_once() {
    assert_covers(PARTS, formats().len());
}
