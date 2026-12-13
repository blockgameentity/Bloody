use super::*;

#[test]
fn a_pool_or_protected_span_is_never_offered_to_the_driver() {
    assert!(refuses(true, false), "pool memory served from VRAM");
    assert!(refuses(false, true), "a protected (PROT_NONE) view inside the span");
    assert!(refuses(true, true));
    assert!(!refuses(false, false), "an ordinary heap span still imports across VMAs");
}

#[test]
fn without_a_pool_or_protected_view_nothing_is_skipped() {
    let _serial = crate::test_serial::lock();
    // No pool reserved, no VRAM book: the real predicate must not skip.
    assert!(!skip(0x20_0000_0000, 0x20_0000_0000, 0x20_0080_0000));
}

#[test]
fn a_pool_reservation_is_skipped_only_while_vram_serves_it() {
    let _serial = crate::test_serial::lock();
    // Pool addresses skip exactly when `phys::vram` serves the pool (config Ok); no protected view here.
    crate::counters::memory::reserved(0xf0_86c0_0000, 3_542_286_336, 0x2404, 0x23);
    assert_eq!(skip(0xf0_e156_0000, 0xf0_e156_0000, 0xf0_e1c6_8000), crate::phys::vram::config().is_ok());
    crate::counters::memory::released(0xf0_86c0_0000);
}
