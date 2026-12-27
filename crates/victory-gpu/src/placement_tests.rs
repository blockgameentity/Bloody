use super::*;

#[test]
fn reasons_map_to_why_and_every_why_has_a_distinct_slug() {
    assert_eq!(Why::from_reason("gpu_written"), Why::GpuWritten);
    assert_eq!(Why::from_reason("gpu_writable"), Why::GpuWritten);
    assert_eq!(Why::from_reason("va_excluded"), Why::Excluded);
    assert_eq!(Why::from_reason("view_rejected"), Why::Excluded);
    assert_eq!(Why::from_reason("import_pinned"), Why::Pinned);
    assert_eq!(Why::from_reason("no_memfd_run"), Why::NoRun);
    assert_eq!(Why::from_reason("host_banned"), Why::Banned);
    assert_eq!(Why::from_reason("cooling"), Why::Cooling);
    assert_eq!(Why::from_reason("none"), Why::Mixed);
    assert_eq!(Why::from_reason("unpromoted_other"), Why::NotPromoted);
    let mut slugs: Vec<_> = WHYS.iter().map(|w| w.slug()).collect();
    slugs.sort_unstable();
    slugs.dedup();
    assert_eq!(slugs.len(), WHYS.len());
    for (i, w) in WHYS.iter().enumerate() {
        assert_eq!(w.index(), i);
    }
}

#[test]
fn census_sums_view_bytes_by_access_and_cell() {
    let writes = [(0x10_0000u64, 6 << 20), (0x2000_0000, 4096)];
    let reads = [(0x3000_0000u64, 1 << 20), (0x4000_0000, 512), (0, 99), (0x5000_0000, 0)];
    let mut asked = Vec::new();
    let t = census(&writes, &reads, 1, &mut |a, n| {
        asked.push((a, n));
        match a {
            0x10_0000 => Class::Host(Why::Mixed),
            0x2000_0000 => Class::Tile,
            0x3000_0000 => Class::Host(Why::NotPromoted),
            _ => Class::Pool,
        }
    });
    // Ranges below 0x10000 (a null or constant root) and empty views are not asked about.
    assert_eq!(asked.len(), 4, "{asked:?}");
    assert_eq!(t.host_bytes(Access::Write), 6 << 20);
    assert_eq!(t.vram_bytes(Access::Write), 4096);
    assert_eq!(t.host_bytes(Access::Read), 1 << 20);
    assert_eq!(t.vram_bytes(Access::Read), 512);
    assert_eq!(t.bytes[Access::Write as usize][cell(Class::Host(Why::Mixed))], 6 << 20);
    assert_eq!(t.views[Access::Read as usize][cell(Class::Pool)], 1);
}

#[test]
fn a_sampled_draw_counts_with_its_weight() {
    let t = census(&[], &[(0x20_0000, 1000)], DRAW_SAMPLE, &mut |_, _| Class::Host(Why::TilesOff));
    assert_eq!(t.host_bytes(Access::Read), 1000 * DRAW_SAMPLE);
    assert_eq!(t.views[Access::Read as usize][cell(Class::Host(Why::TilesOff))], DRAW_SAMPLE);
}

#[test]
fn cell_names_are_the_counter_names() {
    assert_eq!(cell_name(0), "tile");
    assert_eq!(cell_name(1), "pool");
    assert_eq!(cell_name(cell(Class::Host(Why::Cooling))), "host.cooling");
    assert_eq!(cell_name(cell(Class::Host(Why::NotPromoted))), "host.not_promoted");
}

#[test]
fn census_frames_follow_the_switches() {
    assert_eq!(every_from(None, None), DEFAULT_EVERY);
    assert_eq!(every_from(Some("0"), Some("4")), 0, "STATS=0 wins");
    assert_eq!(every_from(None, Some("4")), 4);
    assert_eq!(every_from(None, Some("0")), 0);
    assert_eq!(every_from(None, Some("junk")), DEFAULT_EVERY);
    assert!(due(32, 16) && !due(33, 16));
    assert!(due(7, 1));
    assert!(!due(0, 0), "0 = off, not every frame");
    for e in [1u64, 2, 3, 10, 16, 17, 64] {
        let mask = if e.is_power_of_two() { e - 1 } else { u64::MAX };
        for f in 0..100u64 {
            let fast = if mask != u64::MAX { f & mask == 0 } else { f % e == 0 };
            assert_eq!(fast, due(f, e), "frame {f}, every {e}");
        }
    }
}

#[test]
fn a_range_with_no_tiles_is_a_host_view_that_says_tiles_are_off() {
    let _serial = crate::test_serial::lock();
    // No device in a unit test: the sparse window is not there, so nothing is a tile.
    assert_eq!(classify(0x7f00_0000_0000, 1 << 20), Class::Host(Why::TilesOff));
}

#[test]
fn flushed_tallies_show_up_in_the_counter_fields() {
    let _serial = crate::test_serial::lock();
    let before = field("placement.write.host.mixed_bytes");
    let mut t = Tally::default();
    t.add(Access::Write, Class::Host(Why::Mixed), 12_000_000, 1);
    flush(&t);
    assert_eq!(field("placement.write.host.mixed_bytes") - before, 12_000_000);
    assert!(field("placement.write.host.mixed_views") >= 1);
    // The counter set always carries the totals a report divides by.
    for k in ["placement.frames", "placement.every", "placement.dispatches", "placement.stamp.host_stamps"] {
        let mut out = Vec::new();
        fields(&mut out);
        assert!(out.iter().any(|(n, _)| n == k), "{k}");
    }
}

#[test]
fn stamps_batch_per_thread_and_flush_every_256() {
    let _serial = crate::test_serial::lock();
    let before = field("placement.stamp.host_stamps");
    let beforeb = field("placement.stamp.host_stamp_bytes");
    std::thread::spawn(|| {
        for _ in 0..300 {
            note_stamp(false, 4096);
        }
    })
    .join()
    .unwrap();
    let flushed = field("placement.stamp.host_stamps") - before;
    assert_eq!(flushed, 256, "the batch flushes at 256, the rest stays in the thread");
    assert_eq!(field("placement.stamp.host_stamp_bytes") - beforeb, 256 * 4096);
}

fn field(name: &str) -> u64 {
    let mut out = Vec::new();
    fields(&mut out);
    out.into_iter().find(|(n, _)| n == name).map_or(0, |(_, v)| v)
}

#[test]
fn bytes_are_split_by_the_title_memory_class_of_the_address() {
    // A reservation of our own far from any other test's addresses; bit 0x400 is write-combined.
    let at = 0x7_1234_0000_0000u64;
    crate::counters::memory::reserved(at, 1 << 20, 0x2404, 0x283);
    let t = census(&[(at + 0x100, 4096)], &[(at + 0x2000, 1000), (at + (1 << 21), 7)], 2, &mut |a, _| {
        if a == at + 0x100 { Class::Tile } else { Class::Host(Why::Cooling) }
    });
    crate::counters::memory::released(at);
    let wc = crate::counters::memory::Class::WriteCombined.index();
    let other = crate::counters::memory::Class::Other.index();
    assert_eq!(t.mem[Access::Write as usize][wc], [8192, 0]);
    assert_eq!(t.mem[Access::Read as usize][wc], [0, 2000]);
    assert_eq!(t.mem[Access::Read as usize][other], [0, 14]);
}

#[test]
fn a_raw_pointer_of_unknown_size_is_told_from_real_host_bytes() {
    let span = crate::taint::RAW_SPAN;
    let at = 0x7_2234_0000_0000u64;
    let t = census(&[(at, span)], &[(at + 8, span), (at + 16, 4096), (at + 24, span)], 2, &mut |a, _| {
        if a == at + 24 { Class::Tile } else { Class::Host(Why::Cooling) }
    });
    assert_eq!(t.unsized_host[Access::Write as usize], 2 * span);
    assert_eq!(t.unsized_host[Access::Read as usize], 2 * span, "the VRAM pointer and the sized view are not in it");
    assert_eq!(t.host_bytes(Access::Read), 2 * (span + 4096), "the totals stay what they were");
}

#[test]
fn a_pool_view_is_vram_only_where_something_serves_it() {
    assert_eq!(of_pool(true, || true), Class::Tile);
    assert_eq!(of_pool(true, || false), Class::Host(Why::Pool), "a reservation, no chunk while tiles are on");
    assert_eq!(of_pool(false, || unreachable!("tiles are off")), Class::Pool);
    assert_eq!(cell_name(cell(Class::Host(Why::Pool))), "host.pool");
}
