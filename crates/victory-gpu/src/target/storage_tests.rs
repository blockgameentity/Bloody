use super::*;
use crate::hazard::{Side, gpu_written, note_bind, written_alias};

fn counter(name: &str) -> u64 {
    crate::counters::fields()
        .into_iter()
        .find_map(|(k, v)| (k == name).then_some(v))
        .unwrap_or(0)
}

#[test]
fn placed_uav_phys_cache_defaults_on_and_disables_with_zero() {
    assert!(parse_placed_uav_phys_cache(None));
    assert!(parse_placed_uav_phys_cache(Some("")));
    assert!(parse_placed_uav_phys_cache(Some("1")));
    assert!(!parse_placed_uav_phys_cache(Some("0")));
    assert!(!parse_placed_uav_phys_cache(Some(" 0 ")));
}

#[test]
fn placed_srv_is_retired_and_reopened_before_committed_uav_bind() {
    let _serial = crate::test_serial::lock();
    let addr = 0xf3_892f_0000u64;
    let placed_key = addr as usize;
    let committed_key = 0x200_0106_a800usize;
    let desc = ResourceDesc::sampled(42, 2560, 1440).with_mips_and_flags(1, 0x30_0005);

    super::super::DESCRIPTIONS.insert(placed_key, desc);
    note_bind(Side::Sampled, placed_key, addr, &desc, "srv_placed");
    crate::list::heap_owners::note(0x9000_1000, addr);

    let before = counter("hazard.stale_image_read.uav_after_srv");
    assert!(prepare_committed_storage_bind(addr, committed_key));
    assert!(!super::super::DESCRIPTIONS.contains(placed_key));
    assert_eq!(
        crate::list::heap_owners::reopen_for(addr),
        0,
        "heap owner slot was already reopened by prepare_committed_storage_bind"
    );

    note_bind(Side::Storage, committed_key, addr, &desc, "uav_committed");
    let after = counter("hazard.stale_image_read.uav_after_srv");
    assert_eq!(after, before, "committed UAV bind after retired placed SRV must not log uav_after_srv");
    assert_eq!(written_alias(addr, &desc), Some(committed_key));

    super::super::made::retire(committed_key);
}

#[test]
fn gpu_written_placed_target_is_not_retired_by_committed_uav_bind() {
    let _serial = crate::test_serial::lock();
    let addr = 0xf3_893f_0000u64;
    let placed_key = addr as usize;
    let committed_key = 0x200_0106_b000usize;
    let desc = ResourceDesc::sampled(42, 128, 128).with_mips_and_flags(1, 0x30_0004);

    super::super::DESCRIPTIONS.insert(placed_key, desc);
    note_bind(Side::Storage, placed_key, addr, &desc, "uav_placed");
    crate::list::heap_owners::note(0x9000_2000, addr);

    assert!(!prepare_committed_storage_bind(addr, committed_key));
    assert!(gpu_written(placed_key));
    assert!(super::super::DESCRIPTIONS.contains(placed_key));

    super::super::made::retire(placed_key);
    let _ = crate::list::heap_owners::reopen_for(addr);
}

/// Reproduces the w248 frame-14767 `uav_after_srv` regression:
/// `this_key=0x2006e85f000 this=[0x70e2900000,0x70e2c90000) other_key=0x70e2900000 other_gpu_written=false dim=3 fmt=42 2048x456 mips=1 flags=0x300004`.
#[test]
fn orphan_overlapping_and_raced_placed_srvs_do_not_trigger_uav_after_srv_on_committed_uav() {
    let _serial = crate::test_serial::lock();
    let addr = 0x70_e290_0000u64;
    let sub_addr = 0x70_e2a0_0000u64;
    let committed_key = 0x200_6e85_f000usize;
    let desc = ResourceDesc::sampled(42, 2048, 456).with_mips_and_flags(1, 0x30_0004);
    let sub_desc = ResourceDesc::sampled(42, 512, 256).with_mips_and_flags(1, 0x30_0004);

    let before = counter("hazard.stale_image_read.uav_after_srv");

    // 1. Orphaned placed SRV at exact address (in hazard only, absent from TARGETS/DESCRIPTIONS).
    note_bind(Side::Sampled, addr as usize, addr, &desc, "srv_placed");
    // 2. Overlapping placed SRV at a sub-offset within [addr, addr + 0x390000).
    note_bind(Side::Sampled, sub_addr as usize, sub_addr, &sub_desc, "srv_placed");
    crate::list::heap_owners::note(0x9000_3000, addr);
    crate::list::heap_owners::note(0x9000_3020, sub_addr);

    assert!(prepare_committed_storage_bind_desc(addr, committed_key, &desc));
    assert!(!crate::hazard::has_unwritten_sampled(addr as usize));
    assert!(!crate::hazard::has_unwritten_sampled(sub_addr as usize));
    assert_eq!(crate::list::heap_owners::reopen_for(addr), 0);
    assert_eq!(crate::list::heap_owners::reopen_for(sub_addr), 0);

    // 3. Simulate a concurrent tex-make finishing placed SRV right between prepare and committed bind.
    note_bind(Side::Sampled, addr as usize, addr, &desc, "srv_placed");
    crate::list::heap_owners::note(0x9000_3040, addr);
    crate::hazard::note_committed_storage_bind(committed_key, addr, &desc, "uav_committed");

    let after = counter("hazard.stale_image_read.uav_after_srv");
    assert_eq!(after, before, "superseded placed SRVs must not raise uav_after_srv");
    assert_eq!(written_alias(addr, &desc), Some(committed_key));
    assert!(!crate::hazard::has_unwritten_sampled(addr as usize));
    assert_eq!(crate::list::heap_owners::reopen_for(addr), 0);

    // 4. A committed SRV overlapping the same range MUST still raise uav_after_srv.
    let other_committed = 0x200_6e85_f800usize;
    note_bind(Side::Sampled, other_committed, addr, &desc, "srv_committed");
    crate::hazard::note_committed_storage_bind(committed_key, addr, &desc, "uav_committed");
    let after_real = counter("hazard.stale_image_read.uav_after_srv");
    assert_eq!(after_real, before + 1, "real committed-SRV overlap must still trigger uav_after_srv");

    super::super::made::retire(other_committed);
    super::super::made::retire(committed_key);
}

#[test]
fn stand_in_hits_cached_default_view_probe() {
    let probe = |dxgi, storage| {
        let same = |f| same_or_compatible_srv(f, ash::vk::Format::R8G8B8A8_UNORM, storage);
        cached_cast_probe(same, 1, true, None, 11, 22, [].into_iter(), [].into_iter(), [].into_iter(), 0, dxgi, storage, ViewShape::PLAIN)
    };
    assert_eq!(
        (probe(86, true), probe(86, false), probe(115, true), probe(42, true)),
        (Some(Some(11)), Some(Some(22)), Some(Some(11)), None)
    );
}

#[test]
fn depth_sampled_as_color_srv_hits_cached_depth_view_without_cast() {
    let probe = |img_fmt, dxgi, rel_mip, mips, storage, supports_storage, firsts: &[(u32, Plane, u64)]| {
        let same = |f| same_or_compatible_srv(f, img_fmt, storage);
        cached_cast_probe(
            same,
            mips,
            supports_storage,
            None,
            11,
            22,
            firsts.iter().copied(),
            [].into_iter(),
            [].into_iter(),
            rel_mip,
            dxgi,
            storage,
            ViewShape::PLAIN,
        )
    };
    // D16_UNORM sampled as R16_UNORM (DXGI 56) hits the default DEPTH-aspect view.
    assert_eq!(probe(ash::vk::Format::D16_UNORM, 56, 0, 1, false, false, &[]), Some(Some(22)));
    // Non-zero mip hits cached mip view in `firsts` (or misses only to create the D16_UNORM mip view).
    assert_eq!(probe(ash::vk::Format::D16_UNORM, 56, 1, 3, false, false, &[(1, Plane::Default, 33)]), Some(Some(33)));
    assert_eq!(probe(ash::vk::Format::D16_UNORM, 56, 2, 3, false, false, &[]), None);
    // D32_SFLOAT sampled as R32_SFLOAT (DXGI 41) hits the default DEPTH-aspect view.
    assert_eq!(probe(ash::vk::Format::D32_SFLOAT, 41, 0, 1, false, false, &[]), Some(Some(22)));
    // Integer casts (R16_UINT = 57, R32_UINT = 42) still miss so cast/refusal handling runs.
    assert_eq!(probe(ash::vk::Format::D16_UNORM, 57, 0, 1, false, false, &[]), None);
    assert_eq!(probe(ash::vk::Format::D32_SFLOAT, 42, 0, 1, false, false, &[]), None);
    // Storage requests on depth images return None (no storage usage; routed to depth_twin).
    assert_eq!(probe(ash::vk::Format::D16_UNORM, 56, 0, 1, true, false, &[]), Some(None));
    assert!(!same_or_compatible_srv(56, ash::vk::Format::D16_UNORM, true));
}
