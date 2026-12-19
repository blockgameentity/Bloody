use super::*;

#[test]
fn sample_zero_bit_of_each_pixel_picks_the_kept_set() {
    assert_eq!(bits_of(u64::MAX), None);
    assert_eq!(bits_of(0xffff_ffff_ffff_ffff), None);
    // Pixel 0 only, pixel 1 only, ... (16 bits per pixel).
    assert_eq!(bits_of(0x0000_0000_0000_0001), Some(0b0001));
    assert_eq!(bits_of(0x0000_0000_0001_0000), Some(0b0010));
    assert_eq!(bits_of(0x0000_0001_0000_0000), Some(0b0100));
    assert_eq!(bits_of(0x0001_0000_0000_0000), Some(0b1000));
    // The vodka / title fade masks: the other samples of a pixel do not count.
    assert_eq!(bits_of(0xfffe_ffff_fffe_ffff), Some(0b0101));
    assert_eq!(bits_of(0xfffe_fffe_fffe_fffe), Some(0));
}

#[test]
fn twins_are_named_per_mask_and_shared() {
    let ps = crate::pipeline::test_shader_with_hash("pixel", "00112233445566ff");
    let a = twin_of(&ps, 0b0101);
    let b = twin_of(&ps, 0b0101);
    let c = twin_of(&ps, 0b1010);
    assert!(Arc::ptr_eq(&a, &b));
    assert_ne!(a.hash(), c.hash());
    assert_ne!(a.hash(), "00112233445566ff");
    assert_eq!(a.hash().len(), 16);
    assert_eq!(a.source_hash(), "00112233445566ff");
    assert_eq!(a.quad_pixels(), Some(0b0101));
    assert_eq!(ps.quad_pixels(), None);
    // A twin of a twin is a twin of the source.
    assert!(Arc::ptr_eq(&twin_of(&a, 0b0101), &a));
    assert!(any_twin(&[ps, a]));
}

#[test]
fn a_twin_gets_the_rewritten_module_and_a_plain_shader_does_not() {
    let ps = crate::pipeline::test_shader_with_hash("pixel", "00112233445566ff");
    let plain = crate::pipeline::dual_source_spirv::tests::pixel(&[0]);
    assert_eq!(pixel(&ps, &plain), None);
    let twin = twin_of(&ps, 0b0110);
    let m = pixel(&twin, &plain).expect("rewritten");
    assert!(m.len() > plain.len());
}
