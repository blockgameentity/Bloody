//! Run each half of a prefix count independently. Combining the results
//! too early hides miscompiles where the intermediate value is also used.
use super::wg::{self, WgVerdict};
use crate::emitter::tests_valu::{V0, smov, vop3};
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

fn check(words: Vec<u32>, wave64: bool, lo: u32, hi: u32) {
    check_threads(words, wave64, lo, hi, 64, 135);
}

fn check_threads(words: Vec<u32>, wave64: bool, lo: u32, hi: u32, threads: u32, add: u32) {
    run(words, wave64, lo, hi, threads, add, false);
}

fn run(mut words: Vec<u32>, wave64: bool, lo: u32, hi: u32, threads: u32, add: u32, narrow: bool) {
    words.extend([
        0x7e06_0280,
        0x7e08_0280,
        0x7e0a_0280,
        0xbf82_0001,
        0xbf80_0000,
    ]);
    if narrow {
        // Preserve the initial values for lanes 0..4, and count only lanes 5..63.
        words.extend([0x7c00_0000 | (0xc1 << 17) | 132, 0xbe88_246a]);
    }
    words.extend(vop3(0x365, 3, [lo, add, 0]));
    words.extend(vop3(0x366, 4, [hi, V0 + 3, 0]));
    words.extend(vop3(0x366, 5, [hi, 131, 0]));
    if narrow {
        words.push(0xbefe_0408); // s_mov_b64 exec, s[8:9]
        // Observe the preserved lanes too, even when the host skipped their writes.
        for reg in 3..=5 {
            words.push(0x4a00_0081 | reg << 17 | reg << 9); // v_add_nc_u32 vN, 1, vN
        }
    }
    // Force an SSA flush at a block boundary before the terminal block.
    words.extend([0xBF82_0001, 0xBF80_0000, 0xBF81_0000]);
    let p = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 7,
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    for host in [32, 64] {
        let live = [3, 4, 5]
            .map(victory_shader::ir::Reg::V)
            .into_iter()
            .collect();
        wg::WIDE_HOST.set(true);
        let v = wg::compare(&p, 7, host, Some(&live));
        wg::WIDE_HOST.set(false);
        assert!(
            matches!(v, WgVerdict::Match { registers, .. } if registers == threads as usize * 3),
            "wave64={wave64} host={host} source={lo}: {v:?}"
        );
    }
}

#[test]
fn packed_scalar_words_count_bits_before_each_lane() {
    for wide in [true, false] {
        let mut words = smov(4, 0x8000_0041);
        words.extend(smov(5, 0x5555_aaaa));
        check(words, wide, 4, 5);
    }
}

#[test]
fn vector_masks_count_each_lanes_own_bits() {
    for wide in [true, false] {
        check(vec![], wide, V0, V0);
    }
}

#[test]
fn inline_masks_and_all_ones_respect_wave_width() {
    for wide in [true, false] {
        check(vec![], wide, 193, 193);
        check(vec![], wide, 133, 129);
    }
}

#[test]
fn exec_words_have_separate_prefix_counts() {
    check(vec![], true, 126, 127);
}

#[test]
fn compare_masks_survive_as_packed_words() {
    // v_cmp_gt_u32 vcc, 37, v0. The words are 0xffffffff and 0x1f.
    check(
        vec![0x7c00_0000 | (0xc4 << 17) | (128 + 37)],
        true,
        106,
        107,
    );
}

#[test]
fn saved_mask_survives_a_later_compare() {
    // Keep lanes above 4 in s[4:5], replace VCC with an unrelated mask.
    let words = vec![
        0x7c00_0000 | (0xc1 << 17) | 132,
        0xbe84_046a,
        0x7c00_0000 | (0xc4 << 17) | 130,
    ];
    check(words, true, 4, 5);
}

#[test]
fn wave32_compare_mask_uses_its_own_host_half() {
    // Use the workgroup index to give each 32-lane wave a different mask.
    check(
        vec![0x7c00_0000 | (0xc4 << 17) | (128 + 37)],
        false,
        106,
        128,
    );
}

#[test]
fn partial_wave_and_lane_id_pair() {
    for threads in [48, 64] {
        check_threads(vec![], true, 193, 193, threads, 128);
        check_threads(vec![], true, 126, 127, threads, 128);
    }
}

#[test]
fn narrowed_exec_counts_only_enabled_predecessors() {
    run(vec![], true, 126, 127, 64, 128, true);
}
