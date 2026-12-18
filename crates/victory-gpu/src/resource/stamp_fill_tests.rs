use super::*;
use crate::phys::Place;
use crate::resource::{device_room, hold_import_at, retire_imports};

/// Three real b42 `stamp room:` lines (view length, host, cut to), all `next: Some(Gap)`.
const CASES: [(u64, u64, u64); 3] = [
    (0x3f_ffc0, 0xf3_9d1f_9e00, 0x200),
    (0x38_4000, 0xf0_d4bd_0000, 0x14_0000),
    (0x3c_0000, 0xf0_d8e3_0000, 0x1c_0000),
];

#[test]
fn every_logged_cut_view_with_a_readable_tail_wants_a_fill() {
    for (size, host, cut) in CASES {
        assert_eq!(need(host, size, Some(cut), Some(host + size + 0x1000)), Need::Fill, "{host:#x}");
        assert_eq!(need(host, size, Some(cut), Some(host + cut)), Need::TailUnreadable, "{host:#x}: real end");
        assert_eq!(need(host, size, Some(size), Some(host + cut)), Need::No, "{host:#x}: fits");
        assert_eq!(need(host, size, None, Some(host + size)), Need::Fill, "no import yet");
    }
}

/// Title runs: the first `cut` bytes, then 64 KiB runs, device-contiguous from `dev`, except that
/// from title address `jump` on the device address leaps elsewhere (scattered backing).
fn runs(host: u64, size: u64, cut: u64, dev: u64, jump: Option<u64>) -> impl Fn(u64) -> Option<Place> {
    move |a| {
        if a < host || a >= host + size {
            return None;
        }
        let (lo, hi) = if a < host + cut {
            (host, host + cut)
        } else {
            let k = (a - host - cut) / 0x1_0000;
            (host + cut + k * 0x1_0000, (host + cut + (k + 1) * 0x1_0000).min(host + size))
        };
        let device = if jump.is_some_and(|j| lo >= j) { dev + (1 << 40) + (lo - host) } else { dev + (lo - host) };
        Some(Place { va_lo: lo, va_hi: hi, buffer: 5, device, into: lo - host })
    }
}

fn hold(p: &Place) {
    hold_import_at(p.va_lo, p.va_hi - p.va_lo, p.buffer, p.device, p.into);
}

#[test]
fn a_gap_view_grows_to_its_full_length_from_the_chunk() {
    for (size, host, cut) in CASES {
        let _serial = crate::test_serial::lock();
        let (host, dev) = (host + 0x1000_0000_0000, host + 0x5000_0000_0000);
        let place = runs(host, size, cut, dev, None);
        let first = place(host).unwrap();
        hold(&first);
        assert_eq!(device_room(host), Some(cut));
        let (_, reached) = crate::phys::vram_grow::grow(&first, host + size, &place, hold);
        let room = device_room(host);
        retire_imports(host, host + size);
        assert!(reached);
        assert_eq!(room, Some(size), "{host:#x}");
    }
}

#[test]
fn a_scattered_view_stops_at_the_jump_and_needs_the_span_import() {
    let _serial = crate::test_serial::lock();
    let (size, host, cut) = (0x38_4000u64, 0xf0_d4bd_0000u64 + 0x1000_0000_0000, 0x14_0000u64);
    let place = runs(host, size, cut, 0x6000_0000_0000, Some(host + cut + 0x4_0000));
    let first = place(host).unwrap();
    hold(&first);
    let (n, reached) = crate::phys::vram_grow::grow(&first, host + size, &place, hold);
    let room = device_room(host);
    retire_imports(host, host + size);
    assert!(!reached);
    assert_eq!(n, 4);
    assert_eq!(room, Some(cut + 0x4_0000), "cut at the device jump: the host span import fills the rest");
}

#[test]
fn a_failed_fill_is_not_retried_at_once() {
    note_failed((0x1234_0000, 0x1000));
    assert!(recently_failed((0x1234_0000, 0x1000)));
    assert!(!recently_failed((0x1234_0000, 0x2000)));
}

#[test]
fn a_sub_4k_view_straddling_a_run_boundary_wants_fill_and_grows() {
    let _serial = crate::test_serial::lock();
    // E.g. a 1024-byte bone/morph/CBV view starting 512 B before a 64 KiB run seam.
    let host = 0xf4_1234_fe00u64 + 0x1000_0000_0000;
    let (size, cut) = (1024u64, 512u64);
    assert_eq!(need(host, size, Some(cut), Some(host + size)), Need::Fill);
    let place = runs(host, size, cut, 0x7000_0000_0000, None);
    let first = place(host).unwrap();
    hold(&first);
    assert_eq!(device_room(host), Some(cut));
    let (_, reached) = crate::phys::vram_grow::grow(&first, host + size, &place, hold);
    let room = device_room(host);
    retire_imports(host, host + size);
    assert!(reached);
    assert_eq!(room, Some(size));
}
