use super::*;

const END: usize = 0x11c;

/// A vertex-layout block with the words its neighbours really hold.
fn block() -> Vec<u32> {
    let mut words = vec![0u32; END / 4 + 26];
    words[(END - 124) / 4] = 0x20_1a42;
    words[(END - 100) / 4] = 0x0070_07e7;
    words[(END - 92) / 4] = 0x0100_ff00;
    words[(END - 76) / 4] = 0xe501_0504;
    words[(END - 72) / 4..(END - 44) / 4].fill(0x8000_0000);
    words
}

fn value(name: &str) -> u64 {
    counts().into_iter().find(|(n, _)| n == &format!("depth_census.{name}")).expect(name).1
}

#[test]
fn the_enable_bits_are_read_and_a_plain_block_has_no_offset_values() {
    let plain = asked(&block(), END, Some(0x0070_07e7), Some(0x20_1a42));
    assert_eq!(plain, Asked { bounds: false, offset: 0b011, values: None });
    let bounds = asked(&block(), END, Some(0x0070_07ef), Some(0x20_2240));
    assert_eq!((bounds.bounds, bounds.offset), (true, 0b100));
    assert_eq!(asked(&block(), END, None, None), Asked { bounds: false, offset: 0, values: None });
}

#[test]
fn offset_registers_are_found_wherever_the_block_keeps_them() {
    let (scale, offset) = ((-1.5f32).to_bits(), (-40.0f32).to_bits());
    for before in [120isize, 24, -40] {
        let mut words = block();
        let at = (END as isize - before) as usize / 4;
        words[at..at + 5].copy_from_slice(&[0, scale, offset, scale, offset]);
        assert_eq!(poly_offset(&words, END), Some((before, [0, scale, offset, scale, offset])));
        // Different pairs for the two faces are not this title's (D3D12 has one bias).
        words[at + 4] = 2.0f32.to_bits();
        assert_eq!(poly_offset(&words, END), None);
    }
}

#[test]
fn only_a_range_that_can_reject_is_narrow() {
    assert!(!narrow(0.0, 1.0));
    assert!(!narrow(-0.0, 1.0));
    for (min, max) in [(0.1, 1.0), (0.0, 0.9), (f32::NAN, 1.0)] {
        assert!(narrow(min, max), "{min} {max}");
    }
}

#[test]
fn each_value_set_has_one_line_and_there_are_at_most_sixteen() {
    let seen = Distinct::<u32>::new();
    assert!(seen.first(7));
    assert!(!seen.first(7));
    assert_eq!((0..1000).filter(|&n| seen.first(n)).count(), LINES - 1);
    assert!(seen.full.load(Relaxed));
}

#[test]
fn pipelines_and_calls_reach_the_counters() {
    let _serial = crate::test_serial::lock();
    let names =
        ["native.pipelines", "native.bounds_enable", "native.offset_front", "stream.bias_nonzero", "stream.bounds_enable", "bounds_calls", "bounds_calls_narrow"];
    let before = names.map(value);
    native(&block(), END, Some(0x0070_07ef), Some(0x20_1a42));
    stream_raster(0, 0, 0);
    stream_raster(-3i32 as u32, 0, 0);
    let mut desc = [0u32; 14];
    // SAFETY: a whole `D3D12_DEPTH_STENCIL_DESC1`, twice.
    unsafe { stream_depth1(desc.as_ptr().cast()) };
    desc[13] = 1;
    unsafe { stream_depth1(desc.as_ptr().cast()) };
    bounds(0.0, 1.0);
    bounds(0.25, 0.5);
    let grown: Vec<u64> = names.map(value).iter().zip(before).map(|(now, was)| now - was).collect();
    // At least: another test's pipelines may be counted meanwhile.
    for ((name, grown), want) in names.iter().zip(grown).zip([1, 1, 1, 1, 1, 2, 1]) {
        assert!(grown >= want, "{name}: {grown}");
    }
}
