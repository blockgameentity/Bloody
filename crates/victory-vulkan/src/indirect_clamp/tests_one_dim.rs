//! `VICTORY_MESH_ONE_DIM`: a mesh record is one dimension. The compiled clamp shader (run through
//! the simulator) is compared with `clamp_record` on records and limits that carry the marker, and
//! the old limits are shown to be untouched by the new shader.

use super::tests::{CAPPED, DISPATCH, MESH, edge_records, gpu, gpu_full};
use super::*;

/// The mesh limits with the marker.
fn one() -> Limits {
    CAPPED.one_dimension()
}

#[test]
fn the_marker_is_only_on_marked_limits() {
    assert!(one().is_one_dimension());
    assert_eq!(one().axis[0], CAPPED.axis[0]);
    assert_eq!(one().total, CAPPED.total);
    for limits in [MESH, CAPPED, DISPATCH] {
        assert!(!limits.is_one_dimension(), "{limits:?}");
    }
}

#[test]
fn a_mesh_record_means_x_groups_whatever_the_other_words_hold() {
    let l = one();
    // The CalcChunkOffsets record (x, 0, 0): x groups, not x * 0 * 0.
    assert_eq!(clamp_record([37, 0, 0], &l), ([37, 1, 1], Verdict::Kept));
    assert_eq!(clamp_record([37, 5, 9], &l), ([37, 1, 1], Verdict::Kept));
    assert_eq!(clamp_record([37, 1, 1], &l), ([37, 1, 1], Verdict::Kept));
    // Garbage in the unused words is not read: no longer an absurd record.
    assert_eq!(clamp_record([37, 0xdead_beef, u32::MAX], &l), ([37, 1, 1], Verdict::Kept));
    // x alone is held to the x limit, the total and the sign bit.
    assert_eq!(clamp_record([65_535, 0, 0], &l), ([65_535, 1, 1], Verdict::Kept));
    assert_eq!(clamp_record([65_536, 1, 1], &l), ([0; 3], Verdict::Zeroed));
    assert_eq!(clamp_record([0x8000_0000, 1, 1], &l), ([0; 3], Verdict::Zeroed));
    assert_eq!(clamp_record([0, 0, 0], &l), ([0, 1, 1], Verdict::Kept));
    // Without the marker the same words are what they were.
    assert_eq!(clamp_record([37, 0, 0], &CAPPED), ([37, 0, 0], Verdict::Kept));
    assert_eq!(clamp_record([37, 0xdead_beef, 0], &CAPPED).1, Verdict::Zeroed);
}

#[test]
fn the_compiled_shader_matches_the_rule_with_the_marker() {
    let mut records = edge_records();
    let mut x = 0x2545_f491_4f6c_dd1du64;
    for _ in 0..400 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let pick = |v: u64| match v % 4 {
            0 => 0,
            1 => (v >> 8) as u32 % 100,
            2 => 65_535 + (v >> 8) as u32 % 4,
            _ => (v >> 8) as u32,
        };
        records.push([pick(x), pick(x >> 3), pick(x >> 5)]);
    }
    for limits in [one(), MESH.one_dimension(), CAPPED, DISPATCH] {
        let (out, stats, _, _) = gpu_full(&records, &limits, None);
        let mut zeroed = 0;
        for (rec, got) in records.iter().zip(&out) {
            let (want, verdict) = clamp_record(*rec, &limits);
            assert_eq!(*got, want, "{rec:?} under {limits:?}");
            zeroed += u32::from(verdict == Verdict::Zeroed);
        }
        assert_eq!(stats[1], zeroed, "zeroed count under {limits:?}");
        if limits.is_one_dimension() {
            // Every kept record is (x, 1, 1) within the contract.
            assert!(out.iter().all(|r| *r == [0; 3] || (r[1] == 1 && r[2] == 1 && r[0] <= limits.axis[0])));
            assert!(out.iter().all(|r| u64::from(r[0]) <= limits.total));
        }
    }
}

#[test]
fn a_mesh_record_zeroed_under_the_marker_keeps_its_raw_words_in_the_log() {
    let records = [[10, 0, 0], [70_000, 3, 4], [5, 2, 2]];
    let (out, stats, _, words) = gpu_full(&records, &one(), None);
    assert_eq!(out, vec![[10, 1, 1], [0, 0, 0], [5, 1, 1]]);
    assert_eq!(stats[3], 1);
    // The sample is the record as the title wrote it, not the rewritten one.
    assert_eq!(&words[4..8], &[70_000, 3, 4, 1]);
    // Dispatch limits never carry the marker: (x, 0, 0) stays (x, 0, 0) there.
    let (out, _, _) = gpu(&[[10, 0, 0]], &DISPATCH, None);
    assert_eq!(out, vec![[10, 0, 0]]);
}
