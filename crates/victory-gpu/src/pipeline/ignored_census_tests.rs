use super::*;

fn value(name: &str) -> u64 {
    counts().into_iter().find(|(n, _)| n == &format!("ignored_census.{name}")).expect(name).1
}

#[test]
fn a_shading_rate_is_counted_by_its_value() {
    let _serial = crate::test_serial::lock();
    let names = ["shading_rate.1x1", "shading_rate.2x1", "shading_rate.2x2", "shading_rate.4x4", "shading_rate.other"];
    let before = names.map(value);
    let combined = value("shading_rate.combined");
    for rate in [0, 4, 5, 5, 10, 3, 77] {
        shading_rate(std::ptr::null(), rate, std::ptr::null());
    }
    shading_rate(std::ptr::null(), 0, &[0, 0]);
    shading_rate(std::ptr::null(), 0, &[0, 3]);
    let now = names.map(value);
    assert_eq!(std::array::from_fn(|i| now[i] - before[i]), [3, 1, 2, 1, 2]);
    assert_eq!(value("shading_rate.combined") - combined, 1);
}

#[test]
fn only_fields_that_are_left_out_count() {
    let _serial = crate::test_serial::lock();
    let read = || NAMES.map(value);
    let since = |before: [u64; 7]| -> [u64; 7] { std::array::from_fn(|i| read()[i] - before[i]) };
    let plain_target = [1, 0, 5, 6, 1, 2, 1, 1, 0, 0xf];
    let mut desc = [0u32; 82];
    for target in desc[2..].as_chunks_mut::<10>().0 {
        *target = plain_target;
    }
    // Independent, but every target blends as target 0; only the write mask differs.
    (desc[1], desc[2 + 10 + 9]) = (1, 0x7);
    let before = read();
    // SAFETY: whole descriptions.
    unsafe { blend(desc.as_ptr().cast()) };
    // Fill, cull, winding, bias x 3, depth clip on.
    let mut solid = [3u32, 3, 0, 0, 0, 0, 1, 0, 0, 0, 0];
    unsafe { raster(solid.as_ptr().cast()) };
    assert_eq!(since(before), [0; 7]);

    (desc[0], desc[3], desc[2 + 10]) = (1, 1, 0);
    unsafe { blend(desc.as_ptr().cast()) };
    solid[6..].copy_from_slice(&[0, 1, 0, 1, 1]);
    unsafe { raster(solid.as_ptr().cast()) };
    assert_eq!(since(before), [1; 7]);
}
