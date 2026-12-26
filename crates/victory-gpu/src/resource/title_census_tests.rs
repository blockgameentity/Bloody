//! One address for each reason, `word_published` against the function it was before the reasons were split out, and
//! the sampled counters.

use victory_shader::emit::{TITLE_SPAN_BITS, TITLE_WINDOW_BASE};
use victory_vulkan::title_pages::{GRANULE, TitleTable, table_for_test};

use super::super::{WINDOWS, WINDOWS_GEN, active, set_test_table, window, word_published};
use super::*;
use crate::resource::overlay;

const BASE: u64 = TITLE_WINDOW_BASE + 0x4_0000_0000;
const LOW: u64 = 0xf470_0000;
const DEVICE: u64 = 0x6_0000_0000;

fn map(at: u64, len: u64, device: u64) {
    overlay::insert::<()>(&mut IMPORTS.write(), None, at, at + len, (device, device, 0));
}

fn unmap(at: u64, len: u64) {
    overlay::remove(&mut IMPORTS.write(), at, at + len);
}

fn at(title: u64, device: u64, len: u64) -> Why {
    refusal(&IMPORTS.read(), title, device, len, false).err().unwrap_or(Why::Ok)
}

#[test]
fn the_names_follow_the_discriminants() {
    for (i, why) in Why::ALL.iter().enumerate() {
        assert_eq!(*why as usize, i, "{}", why.name());
    }
}

#[test]
fn every_reason_has_its_address() {
    let _serial = crate::test_serial::lock();
    let size = 8 * GRANULE;
    // 4 KiB into its first granule and out of its last.
    map(BASE + 0x1000, size, DEVICE + 0x1000);
    assert_eq!(at(BASE + GRANULE + 0x20, DEVICE + GRANULE + 0x20, 256), Why::Ok);
    assert_eq!(at(BASE + GRANULE, DEVICE + GRANULE, 0), Why::Ok, "an empty view is one byte");
    assert_eq!(at(BASE + 0x2000, DEVICE + 0x2000, 256), Why::PartialFirst);
    assert_eq!(at(BASE + size + 0x100, DEVICE + size + 0x100, 256), Why::PartialLast);
    assert_eq!(at(BASE + size + 0x100, DEVICE + size + 0x100, 0x2000), Why::PastImport);
    assert_eq!(at(BASE + GRANULE, 0, 256), Why::NoImport, "no device address");
    assert_eq!(at(BASE + 2 * size, DEVICE, 256), Why::NoImport);
    assert_eq!(at(BASE + GRANULE, DEVICE, 256), Why::OtherDevice);
    assert_eq!(refusal(&IMPORTS.read(), BASE + GRANULE, DEVICE + GRANULE, 256, true).err(), Some(Why::Tile));

    // A shadow over one byte of the granule, not of the view.
    WINDOWS.lock().push((BASE + 2 * GRANULE - 1, BASE + 2 * GRANULE));
    assert_eq!(at(BASE + GRANULE, DEVICE + GRANULE, 256), Why::Shadow);
    assert_eq!(at(BASE + 2 * GRANULE, DEVICE + 2 * GRANULE, 256), Why::Ok);
    WINDOWS.lock().clear();
    unmap(BASE, 2 * size);

    map(BASE, size, DEVICE + 0x40);
    assert_eq!(at(BASE + GRANULE, DEVICE + GRANULE + 0x40, 256), Why::Misaligned);
    map(BASE, size, 1 << 44);
    assert_eq!(at(BASE, 1 << 44, 256), Why::Misaligned, "past what an entry can say");
    unmap(BASE, size);

    map(LOW, size, DEVICE);
    assert_eq!(at(LOW + 0x40, DEVICE + 0x40, 256), Why::Low);
    // What the second window alone would not lift is not called low.
    map(LOW, size, DEVICE + 0x40);
    assert_eq!(at(LOW, DEVICE + 0x40, 256), Why::Misaligned);
    unmap(LOW, size);

    let end = TITLE_WINDOW_BASE + (1 << TITLE_SPAN_BITS);
    map(end - GRANULE, 2 * GRANULE, DEVICE);
    assert_eq!(at(end - GRANULE, DEVICE, GRANULE), Why::Ok, "the window's last granule");
    assert_eq!(at(end - GRANULE, DEVICE, GRANULE + 1), Why::High);
    unmap(end - GRANULE, 2 * GRANULE);
    assert_eq!(at(u64::MAX - 8, DEVICE, 256), Why::High, "no end address");
}

/// `word_published` as it was before the reasons were split out of it.
fn word_published_before(table: &TitleTable, title: u64, device: u64, len: u64) -> Option<(u64, u64, u64, u64)> {
    if device == 0 {
        return None;
    }
    let len = len.max(1);
    let end = title.checked_add(len)?;
    let first = title & !(GRANULE - 1);
    let last = end.checked_add(GRANULE - 1)? & !(GRANULE - 1);
    if first < TITLE_WINDOW_BASE || (last - TITLE_WINDOW_BASE) > (1u64 << TITLE_SPAN_BITS) {
        return None;
    }
    let imports = IMPORTS.read();
    let (range, &(_, at_start, _)) = imports.get_key_value(&title)?;
    if at_start.wrapping_add(title - range.start) != device {
        return None;
    }
    if WINDOWS.lock().iter().any(|&(s, e)| s < last && e > first) {
        return None;
    }
    let tagged = table.publish(range, at_start, title, len)?;
    Some((tagged, first, last, WINDOWS_GEN.load(std::sync::atomic::Ordering::Acquire)))
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

#[test]
fn word_published_answers_as_before_on_random_maps() {
    let _serial = crate::test_serial::lock();
    let now: &'static TitleTable = Box::leak(Box::new(table_for_test(0x7900_0000)));
    let before = table_for_test(0x7900_0000);
    let mut rng = Rng(0x5eed);
    let mut seen = [0u32; Why::ALL.len()];
    let end = TITLE_WINDOW_BASE + (1 << TITLE_SPAN_BITS);
    // Below, at both ends of, and inside the table's window.
    let areas = [LOW, TITLE_WINDOW_BASE - 8 * GRANULE, BASE, BASE, BASE, end - 8 * GRANULE];
    for round in 0..300 {
        let area = areas[rng.below(areas.len() as u64) as usize];
        let mut windows = Vec::new();
        for i in 0..6u64 {
            let start = area + rng.below(256) * 0x1000;
            let odd = if rng.below(6) == 0 { 0x40 } else { 0 };
            let far = if rng.below(12) == 0 { 1 << 44 } else { 0 };
            // Mostly the same place in a granule on both sides, as the title's pages are.
            let device = DEVICE + far + (round * 8 + i) * 0x100_0000 + (start & (GRANULE - 1)) + odd;
            map(start, (1 + rng.below(80)) * 0x1000, device);
        }
        for _ in 0..rng.below(3) {
            let start = area + rng.below(0x10_0000);
            windows.push((start, start + 1 + rng.below(0x8000)));
        }
        WINDOWS.lock().clone_from(&windows);
        // The table under test is only set here: `map` above must not queue refreshes of it.
        set_test_table(Some(now));
        for _ in 0..200 {
            let title = area + rng.below(0x11_0000);
            let len = [0, 16, 256, 0x1000, GRANULE, 3 * GRANULE][rng.below(6) as usize];
            let device = match rng.below(16) {
                0 => 0,
                1 => DEVICE + rng.below(1 << 20),
                _ => IMPORTS.read().get_key_value(&title).map_or(DEVICE, |(r, v)| v.1 + (title - r.start)),
            };
            let old = word_published_before(&before, title, device, len);
            assert_eq!(word_published(title, device, len), old, "{title:#x}+{len:#x} -> {device:#x}");
            let why = at(title, device, len);
            assert_eq!(why == Why::Ok, old.is_some(), "{title:#x}+{len:#x} -> {device:#x}: {why:?}");
            seen[why as usize] += 1;
        }
        set_test_table(None);
        WINDOWS.lock().clear();
        unmap(area, 0x20_0000);
    }
    assert_eq!(now.set_words(), before.set_words(), "the same entries are published");
    for why in Why::ALL {
        assert!(why == Why::Tile || seen[why as usize] > 20, "{why:?} was hardly met: {seen:?}");
    }
}

#[test]
fn one_stamp_in_64_is_counted_by_class_and_nothing_is_tagged() {
    let _serial = crate::test_serial::lock();
    assert!(active().is_none());
    let count = |why: Why, class: Class| COUNTS[why as usize][class as usize].get();
    map(BASE, 4 * GRANULE, DEVICE);
    let start = [count(Why::Ok, Class::Constants), count(Why::Ok, Class::Buffers), count(Why::Shadow, Class::Buffers)];
    note(Class::Constants, BASE, DEVICE, 256);
    window(BASE, GRANULE, true);
    assert_eq!(count(Why::Ok, Class::Constants), start[0], "off: nothing is counted");
    assert!(WINDOWS.lock().is_empty(), "off: no window is kept");

    TEST_ON.with(|t| t.set(true));
    for _ in 0..64_000 {
        note(Class::Constants, BASE, DEVICE, 256);
    }
    let got = count(Why::Ok, Class::Constants) - start[0];
    assert!((900..1100).contains(&got), "{got} samples of 64,000");
    assert_eq!(count(Why::Ok, Class::Buffers), start[1]);

    // Shadows are known without the main switch.
    window(BASE, GRANULE, true);
    for _ in 0..6_400 {
        note(Class::Buffers, BASE + 0x100, DEVICE + 0x100, 256);
    }
    assert!(count(Why::Shadow, Class::Buffers) > start[2] + 50);
    assert_eq!(count(Why::Ok, Class::Buffers), start[1]);
    window(BASE, GRANULE, false);
    assert!(WINDOWS.lock().is_empty());
    TEST_ON.with(|t| t.set(false));

    assert_eq!(word_published(BASE, DEVICE, 256), None, "the census tags nothing");
    let mut out = Vec::new();
    fields(&mut out);
    assert_eq!(out.len(), 2 * Why::ALL.len());
    assert!(out.iter().any(|(n, v)| n == "title_addr.why.shadow.buffers" && *v > 0));
    unmap(BASE, 4 * GRANULE);
}
