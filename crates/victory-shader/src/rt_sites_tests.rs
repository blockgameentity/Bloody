//! The shadow table's invariants, without the title's archive (the check
//! against the real code is `victory-shaders/tests/rt_sites.rs`, ignored
//! without `shaders.rpf`).

use super::*;

#[test]
fn twenty_programs_256_sites_unique_hashes() {
    assert_eq!(SHADOW32.len(), 20);
    assert_eq!(SHADOW32.iter().map(|p| p.sites.len()).sum::<usize>(), 256);
    let mut ours: Vec<u64> = SHADOW32.iter().map(|p| p.ours).collect();
    ours.sort_unstable();
    ours.dedup();
    assert_eq!(ours.len(), 20);
    assert!(SHADOW32.iter().all(|p| p.name.starts_with("CS_RTShadowTrace32")));
    assert_eq!(of(0x9d43_a87e_f778_f4ab).map(|p| p.name), Some("CS_RTShadowTrace32HQ"));
    assert_eq!(of(0), None);
}

#[test]
fn every_site_is_ordered_and_names_its_count() {
    for p in SHADOW32 {
        let mut last_exit = 0;
        for s in p.sites {
            assert!(s.entry < s.stop && s.stop < s.exit, "{} {:#x}", p.name, s.entry);
            assert!(s.entry >= last_exit, "{}: sites overlap at {:#x}", p.name, s.entry);
            last_exit = s.exit;
            assert!(usize::from(s.view) < p.views.len(), "{} {:#x}", p.name, s.entry);
            assert_eq!(f32::from_bits(s.tmax), 4096.0);
            // The count register is read after X, as the count.
            assert!(s.outputs.contains(&(s.count, Meaning::Count)), "{} {:#x}", p.name, s.entry);
            assert!(s.outputs.iter().any(|o| o.1 == Meaning::Hit), "{} {:#x}", p.name, s.entry);
            // Near sites have constant flags, far ones a register.
            match (s.form, s.flags) {
                (Form::Near, SiteFlags::Const) | (Form::Far, SiteFlags::Reg(_)) => {}
                other => panic!("{} {:#x}: {other:?}", p.name, s.entry),
            }
        }
    }
}

#[test]
fn far_only_programs_have_one_view_and_far_sites() {
    for p in SHADOW32.iter().filter(|p| p.name.contains("FarOnly")) {
        assert_eq!(p.views, &[8], "{}", p.name);
        assert!(p.sites.iter().all(|s| s.form == Form::Far), "{}", p.name);
    }
    for p in SHADOW32.iter().filter(|p| !p.name.contains("FarOnly")) {
        assert_eq!(p.views.len(), 2, "{}", p.name);
        assert_eq!(p.views[1], 8, "{}", p.name);
    }
}

#[test]
fn masks_and_flags_are_the_headers() {
    let near = SHADOW32[0].sites.iter().find(|s| s.form == Form::Near).unwrap();
    assert_eq!((near.mask(), Site::NEAR_FLAGS), (0xe5, 0x4));
    let far = SHADOW32[0].sites.iter().find(|s| s.form == Form::Far).unwrap();
    assert_eq!(far.mask(), 0xa0);
}
