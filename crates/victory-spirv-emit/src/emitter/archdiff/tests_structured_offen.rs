//! A structured table view (stamped stride > a dword) reached by `offen` alone, past its stamped byte
//! length: the console's V# of a D3D12 structured buffer is `OOB_SELECT` 1 (index only), so the access
//! reads data. b14's skinned meshes read their meshlet data that way through a 2-element view
//! (`MSNC_VS_TransformSkinD`, `target/loop/id2`: 159 loads up to 323 KB past a 0x100-byte view);
//! `VICTORY_LOAD_BOUNDS` zeroed them (every vertex at one point: the screen-sized wedges).

use super::fake::{PATTERN, VIEW0, View0};
use super::run::{self, Verdict};
use super::tests_bounds::{DATA, mubuf};

fn agreed(on: bool, view: View0, lanes: &[usize]) -> (usize, usize) {
    crate::emitter::load_bounds::force(Some(true));
    crate::emitter::load_bounds::force_structured_offen(Some(on));
    PATTERN.with(|p| p.set(Some(&DATA)));
    VIEW0.with(|v| v.set(Some(view)));
    let (mut ok, mut bad) = (0, 0);
    for (op, shift) in [(12, 2), (14, 4), (13, 3)] {
        let p = mubuf(op, shift, false, 0, 0x80);
        for &lane in lanes {
            match run::compare(&p, 7, lane) {
                Verdict::Match { stores, .. } if stores > 0 => ok += 1,
                _ => bad += 1,
            }
        }
    }
    VIEW0.with(|v| v.set(None));
    PATTERN.with(|p| p.set(None));
    crate::emitter::load_bounds::force(None);
    crate::emitter::load_bounds::force_structured_offen(None);
    (ok, bad)
}

#[test]
fn offen_past_a_structured_views_length_reads_data_like_the_console() {
    // 2 elements of 0x80 bytes; lanes 8.. read offsets 32..: past the 0x100 bytes at shift 2..4.
    let view = View0 { stride: 0x80, byte_len: 0x100, raw: false };
    let lanes = [0usize, 7, 8, 15, 24, 40, 63];
    let (ok, bad) = agreed(true, view, &lanes);
    println!("structured offen rule on: {ok} agreed, {bad} differ");
    assert_eq!(bad, 0);
    let (ok_old, bad_old) = agreed(false, view, &lanes);
    println!("structured offen rule off: {ok_old} agreed, {bad_old} differ");
    assert!(bad_old > 0, "the old rule zeroes loads the console serves");
}

#[test]
fn a_raw_view_is_still_bounded_by_its_length() {
    let view = View0 { stride: 4, byte_len: 0x100, raw: true };
    let (ok, bad) = agreed(true, view, &[0, 7, 8, 15, 24, 40, 63]);
    println!("raw view, rule on: {ok} agreed, {bad} differ");
    assert_eq!(bad, 0);
}
