//! Unit tests for `vram_tiles_args_split.rs` wiring between `vram_tiles::{args,written,no_hitch}`
//! and `vram_shadow::args::split`.

use super::*;
use crate::phys::vram_shadow::args::split as shadow_split;
use crate::phys::vram_tiles::written::{self, args, no_hitch};

struct SplitGuard {
    no_hitch: u8,
}

impl SplitGuard {
    fn on(no_hitch_force: u8) -> Self {
        shadow_split::test_reset();
        shadow_split::set_test_override(Some(true));
        no_hitch::FORCE.store(no_hitch_force, std::sync::atomic::Ordering::Release);
        no_hitch::test_reset();
        Self { no_hitch: no_hitch_force }
    }

    fn off(no_hitch_force: u8) -> Self {
        shadow_split::test_reset();
        shadow_split::set_test_override(Some(false));
        no_hitch::FORCE.store(no_hitch_force, std::sync::atomic::Ordering::Release);
        no_hitch::test_reset();
        Self { no_hitch: no_hitch_force }
    }
}

impl Drop for SplitGuard {
    fn drop(&mut self) {
        let _ = self.no_hitch;
        no_hitch::test_reset();
        no_hitch::FORCE.store(0, std::sync::atomic::Ordering::Release);
        shadow_split::test_reset();
        shadow_split::set_test_override(None);
    }
}

#[test]
fn subpage_admission_isolates_live_r200_w10_pairs_and_blocks_exact_args() {
    let _serial = crate::test_serial::lock();
    let _g = SplitGuard::on(1);

    // Live r200-w10-vis-fixed spans:
    // - 0xf54fdc00+480 (sub-page 13) vs 0xf54f59e0+128 (sub-page 5) and 0xf54fd000+128 (sub-page 13 disjoint)
    // - 0xf635ffc0+32 (sub-page 15) vs 0xf6350000+0xf000 and 0xf635f000+0xfc0
    // - 0x731a045450+3072 (sub-page 5) vs 0x731a041980+4100 (sub-pages 1..2)
    let f54f_args = 0xf54f_dc00u64;
    let f54f_mate = 0xf54f_59e0u64;
    let f54f_sub = 0xf54f_d000u64;
    let f635_args = 0xf635_ffc0u64;
    let a04_args = 0x73_1a04_5450u64;
    let a04_mate = 0x73_1a04_1980u64;

    args::test_mark_range(f54f_args, 480);
    args::test_mark_range(f635_args, 32);
    args::test_mark_range(a04_args, 3072);

    assert_eq!(subpage_mask(0xf54f_0000), 1u16 << 13);
    assert_eq!(subpage_mask(0xf635_0000), 1u16 << 15);
    assert_eq!(subpage_mask(0x73_1a04_0000), (1u16 << 5) | (1u16 << 6));

    assert_eq!(
        admit_range(f54f_mate, 128),
        (GranuleSplit::PageMateDisjoint, AdmitDecision::AdmitPageMateDisjoint)
    );
    assert_eq!(
        admit_range(f54f_sub, 128),
        (GranuleSplit::SubpageMateDisjoint, AdmitDecision::AdmitSubpageMateDisjoint)
    );
    assert_eq!(
        admit_range(f54f_args, 480),
        (GranuleSplit::ExactArgs, AdmitDecision::BlockExactArgs)
    );
    assert!(!overlaps_subpage(f54f_mate, 128));
    assert!(overlaps_subpage(f54f_sub, 128));
    assert!(overlaps_subpage(f54f_args, 480));

    assert_eq!(
        admit_range(0xf635_0000, 0xf000),
        (GranuleSplit::PageMateDisjoint, AdmitDecision::AdmitPageMateDisjoint)
    );
    assert_eq!(
        admit_range(0xf635_f000, 0x0fc0),
        (GranuleSplit::SubpageMateDisjoint, AdmitDecision::AdmitSubpageMateDisjoint)
    );
    assert_eq!(
        admit_range(f635_args, 32),
        (GranuleSplit::ExactArgs, AdmitDecision::BlockExactArgs)
    );

    assert_eq!(
        admit_range(a04_mate, 4100),
        (GranuleSplit::PageMateDisjoint, AdmitDecision::AdmitPageMateDisjoint)
    );
    assert_eq!(
        admit_range(a04_args, 3072),
        (GranuleSplit::ExactArgs, AdmitDecision::BlockExactArgs)
    );

    // written::reason_range reports indirect_args for exact overlap and stays safe for page-mates.
    assert_eq!(written::reason_range(f54f_args, 480), Some("indirect_args"));
    assert_eq!(written::reason_range(a04_args, 3072), Some("indirect_args"));

    // Clean up static args state.
    args::test_forget_page(0xf54f_0000, 1);
    args::test_forget_page(0xf635_0000, 1);
    args::test_forget_page(0x73_1a04_0000, 1);
}

#[test]
fn args_arena_large_buffer_exemption_and_speculative_page_isolation() {
    let _serial = crate::test_serial::lock();
    let _g = SplitGuard::on(1);

    // Three small indirect_args pages classify the 2 MiB arena 0x734b400000..0x734b600000.
    let p1 = 0x73_4b41_0000u64;
    let p2 = 0x73_4b42_0000u64;
    let p3 = 0x73_4b45_0000u64;
    let untouched = 0x73_4b49_0000u64;
    let eed_start = 0x73_4b25_0000u64;
    let eed_len = 1_835_008u64; // ends at 0x73_4b41_0000 (grazes arena without overlapping p1)

    for p in [p1, p2, p3] {
        args::test_mark_range(p + 0x100, 480);
        no_hitch::note_args_range(p + 0x100, 480);
    }

    // Speculative untouched page inside the 2 MiB arena is NOT blocked under split mode.
    assert!(!no_hitch::keep_on_host(untouched));
    assert!(!no_hitch::any_on_host(&[untouched]));
    assert_eq!(no_hitch::reason(untouched), None);
    assert!(!no_hitch::overlaps_args_arena(untouched, 16_384));

    // The exact noted indirect_args page inside the arena stays strictly blocked.
    assert!(no_hitch::keep_on_host(p1));
    assert!(no_hitch::any_on_host(&[untouched, p1]));
    assert_eq!(no_hitch::reason(p1), Some("indirect_args_arena"));
    assert!(no_hitch::overlaps_args_arena(p1 + 0x100, 480));

    // Large buffer grazing the 2 MiB arena without exact overlap is exempt.
    assert!(is_args_arena_exempt(eed_start, eed_len));
    assert!(!no_hitch::overlaps_args_arena(eed_start, eed_len));
    assert_eq!(split_diag(eed_start, eed_len), Some(("clear", 1)));

    // Exact overlap inside the large buffer immediately revokes exemption and blocks.
    let inside_args = 0x73_4b40_ffc0u64;
    args::test_mark_range(inside_args, 32);
    assert!(!is_args_arena_exempt(eed_start, eed_len));
    assert!(no_hitch::overlaps_args_arena(eed_start, eed_len));
    assert_eq!(split_diag(eed_start, eed_len), Some(("exact_args", 0)));

    // Large buffers (>= 256 KiB) alone never classify a fresh 2 MiB arena under split mode.
    let other_arena = 0x73_4c40_0000u64;
    no_hitch::note_args_range(other_arena, 512 << 10);
    no_hitch::note_args_range(other_arena + (2 << 16), 512 << 10);
    no_hitch::note_args_range(other_arena + (4 << 16), 512 << 10);
    assert!(!no_hitch::overlaps_args_arena(other_arena + (16 << 16), 4096));

    args::test_forget_page(p1, 1);
    args::test_forget_page(p2, 1);
    args::test_forget_page(p3, 1);
    args::test_forget_page(0x73_4b40_0000, 1);
}

#[test]
fn no_hitch_subpage_fault_isolation_and_huge_range_fast_path() {
    let _serial = crate::test_serial::lock();
    let _g = SplitGuard::on(1);

    // Guest CPU write at 0x73915a0100 (4 KiB sub-page 0 inside 64 KiB granule 0x73915a0000).
    let granule = 0x73_915a_0000u64;
    no_hitch::note_fault(granule + 0x100, 0x1450e23ed, true, false);

    // Same 4 KiB sub-page (0x0000..0x1000) is blocked.
    assert!(no_hitch::blocks_shadow(granule, 4096));
    assert!(no_hitch::blocks_shadow(granule + 0x800, 256));

    // Disjoint 4 KiB sub-pages inside the same 64 KiB granule (e.g. +0xd800 buffer!) are allowed.
    assert!(!no_hitch::blocks_shadow(granule + 0x1000, 4096));
    assert!(!no_hitch::blocks_shadow(granule + 0xd800, 1_144_064));

    // A buffer spanning sub-page 0 is blocked.
    assert!(no_hitch::blocks_shadow(granule, 1_144_064));

    // Huge-range (> 64 granules) fast path stays exact.
    let huge_start = 0x73_9000_0000u64;
    let huge_len = 8 << 20; // 128 granules
    assert!(!no_hitch::blocks_shadow(huge_start, huge_len));
    no_hitch::note_fault(huge_start + (4 << 20) + 0x200, 0x1450e23ed, true, false);
    assert!(no_hitch::blocks_shadow(huge_start, huge_len));
    assert!(!no_hitch::blocks_shadow(huge_start + (4 << 20) + 0x1000, 0x2000));
}

#[test]
fn off_mode_preserves_legacy_arena_and_granule_blocks() {
    let _serial = crate::test_serial::lock();
    let _g = SplitGuard::off(1);

    // Legacy 2 MiB arena still blocks untouched neighbor pages when split mode is off.
    let p1 = 0xf647_0000u64;
    let p2 = 0xf64f_0000u64;
    let p3 = 0xf651_0000u64;
    let future = 0xf659_0000u64;
    no_hitch::note_args_range(p1, 480);
    no_hitch::note_args_range(p2, 480);
    no_hitch::note_args_range(p3, 480);
    assert!(no_hitch::keep_on_host(future));
    assert!(no_hitch::overlaps_args_arena(future, 480));
    assert_eq!(no_hitch::reason(future), Some("indirect_args_arena"));
    assert!(!is_args_arena_exempt(future, 512 << 10));
    assert_eq!(split_diag(future, 480), None);

    // Legacy 64 KiB granule write-fault block still blocks disjoint sub-page +0xd800 when off.
    let granule = 0x73_915a_0000u64;
    no_hitch::note_fault(granule + 0x100, 0x1450e23ed, true, false);
    assert!(no_hitch::blocks_shadow(granule + 0xd800, 524_288));
}

#[test]
fn exports_new_split_wire_and_no_hitch_counters() {
    let mut out = Vec::new();
    counts(&mut out);
    for key in [
        "vram_tiles.args_host.split_on",
        "vram_tiles.args_host.split_admit_clear",
        "vram_tiles.args_host.split_admit_page_mate",
        "vram_tiles.args_host.split_admit_subpage_mate",
        "vram_tiles.args_host.split_admit_large_exempt",
        "vram_tiles.args_host.split_block_exact",
    ] {
        assert!(out.iter().any(|(k, _)| k == key), "missing counter {key}");
    }
}
