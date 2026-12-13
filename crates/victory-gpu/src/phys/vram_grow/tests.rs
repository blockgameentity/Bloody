use super::*;
use crate::resource::{device_room, hold_import_at, retire_imports};

/// Title runs of `len` bytes at `host`: the first `first` bytes, then `step`-sized runs, all
/// continuing in one VRAM chunk at device `dev`. `jump_at`: the run index that starts elsewhere.
fn pieces(host: u64, len: u64, first: u64, step: u64, dev: u64, jump_at: Option<usize>) -> Vec<Place> {
    let (mut out, mut at, mut i) = (Vec::new(), 0u64, 0usize);
    while at < len {
        let n = (if i == 0 { first } else { step }).min(len - at);
        let device = if jump_at == Some(i) { dev + (1 << 40) + at } else { dev + at };
        out.push(Place { va_lo: host + at, va_hi: host + at + n, buffer: 3, device, into: at });
        at += n;
        i += 1;
    }
    out
}

fn run_case(host: u64, len: u64, cut: u64, jump_at: Option<usize>) -> (Option<u64>, (u32, bool)) {
    let _serial = crate::test_serial::lock();
    let dev = host + 0x7000_0000_0000;
    let all = pieces(host, len, cut, 0x10_0000, dev, jump_at);
    let held = std::cell::RefCell::new(Vec::new());
    let hold = |p: &Place| {
        hold_import_at(p.va_lo, p.va_hi - p.va_lo, p.buffer, p.device, p.into);
        held.borrow_mut().push(*p);
    };
    let place = |a: u64| all.iter().find(|p| a >= p.va_lo && a < p.va_hi).copied();
    // What the old path entered: the first window only.
    hold(&all[0]);
    assert_eq!(device_room(host), Some(cut), "before: cut at the first run, as stamp_room saw it");
    let g = grow(&all[0], host + len, place, hold);
    let room = device_room(host);
    retire_imports(host, host + len);
    (room, g)
}

/// The three b38d views (`/target/loop/b38d/views/index.txt`): (host, full length, length cut to).
const CASES: [(u64, u64, u64); 3] = [
    (0xf0_df43_0000, 11_862_740, 1_835_008), // RayMiss ray list, 15 %
    (0xf0_e156_0000, 7_372_800, 1_900_544),  // ray directions, 26 %
    (0xf0_e200_0000, 7_372_800, 6_488_064),  // ray radiance, 88 %
];

#[test]
fn the_three_cut_views_reach_their_full_length() {
    for (host, full, cut) in CASES {
        let (room, (n, reached)) = run_case(host, full, cut, None);
        assert!(reached, "{host:#x}: growth reached the view's end");
        assert!(n >= 1);
        assert_eq!(room, Some(full), "{host:#x}: one device range of the full {full}");
    }
}

#[test]
fn a_real_seam_ends_the_growth_and_keeps_the_cut() {
    for (host, full, cut) in CASES {
        // Run 2 lands elsewhere in device space (another chunk): not device-contiguous.
        let (room, (_, reached)) = run_case(host, full, cut, Some(1));
        assert!(!reached);
        assert_eq!(room, Some(cut), "{host:#x}: cut where the device address jumps, as before");
    }
}

#[test]
fn a_view_inside_its_first_run_grows_nothing() {
    let (room, (n, reached)) = run_case(0xf0_9000_0000, 0x8_0000, 0x8_0000, None);
    assert_eq!((n, reached, room), (0, true, Some(0x8_0000)));
}

#[test]
fn a_hole_after_the_first_run_stops_the_growth() {
    let first = Place { va_lo: 0x1000_0000, va_hi: 0x1010_0000, buffer: 1, device: 0x9000_0000, into: 0 };
    let (n, reached) = grow(&first, 0x1030_0000, |_| None, |_| panic!("nothing to hold"));
    assert_eq!((n, reached), (0, false));
}
