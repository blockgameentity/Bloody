//! The survey's pure halves: the opcode scan and the refusal histogram.
//! Nothing here reads the pack.
use super::*;
use victory_spirv_emit::Error;

fn inst(offset: usize, encoding: Encoding, opcode: u16) -> Instruction {
    Instruction {
        offset,
        encoding,
        opcode,
        words: vec![0],
    }
}

#[test]
fn the_scan_finds_both_bvh_opcodes_and_only_as_mimg() {
    let code = [
        inst(0x00, Encoding::Mimg, 0x0e5),
        inst(0x08, Encoding::Mimg, 0x0e6),
        inst(0x10, Encoding::Sopp, 0x0e6),
        inst(0x14, Encoding::Mimg, 0x0e7),
        inst(0x1c, Encoding::Vop3, 0x0e7),
    ];
    assert_eq!(bvh_offsets(&code), vec![0x08, 0x14]);
    assert!(bvh_offsets(&[]).is_empty());
    assert!(is_bvh(Encoding::Mimg, 0x0e6));
    assert!(!is_bvh(Encoding::Mtbuf, 0x0e6));
}

#[test]
fn a_reason_is_the_instruction_or_the_validators_finding() {
    let unsupported = refusal_of(&Error::Unsupported {
        offset: 0x1a4,
        what: "image_bvh_intersect_ray",
    });
    assert_eq!(unsupported.reason, "image_bvh_intersect_ray");
    assert_eq!(unsupported.offset, Some(0x1a4));
    let invalid = refusal_of(&Error::Invalid("bad module".to_owned()));
    assert_eq!(invalid.reason, "spirv-val: bad module");
    assert_eq!(invalid.offset, None);
    let panic = refusal_of(&Error::Panicked("unexpected opcode".into()));
    assert_eq!(panic.reason, "translator panic: unexpected opcode");
    assert_eq!(panic.offset, None);
}

#[test]
fn a_reason_head_drops_the_offset_and_the_sentence() {
    assert_eq!(
        head("GFX10 code at 0x1a4: image_bvh_intersect_ray is not supported"),
        "GFX10 code"
    );
    assert_eq!(
        head("malformed container: no DXIL part"),
        "malformed container"
    );
    assert_eq!(
        head("a container with no DXIL part"),
        "a container with no DXIL part"
    );
    assert_eq!(head(""), "");
}

#[test]
fn the_histogram_orders_by_count_and_marks_the_rt_ones() {
    let mut histogram = Histogram::default();
    histogram.note("image_bvh_intersect_ray", true);
    histogram.note("image_bvh_intersect_ray", true);
    histogram.note("image_bvh_intersect_ray", false);
    histogram.note("ds_read_b64_tr_b16", false);
    let ranked = histogram.ranked();
    assert_eq!(ranked[0], ("image_bvh_intersect_ray".to_owned(), 3, 2));
    assert_eq!(ranked[1], ("ds_read_b64_tr_b16".to_owned(), 1, 0));
    assert_eq!(ranked.len(), 2, "one line per reason");
    // Equal counts break by name, so two runs print the same order.
    let mut tie = Histogram::default();
    tie.note("b", false);
    tie.note("a", false);
    assert_eq!(tie.ranked()[0].0, "a");
}
