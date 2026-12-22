//! Structure views, from view words as `create_srv` records them.

use super::*;

/// A shader view description: format, dimension, mapping, padding, then the
/// union (a structure view's location in words 4 and 5).
fn desc(dimension: u32, w4: u32, w5: u32) -> [u32; 10] {
    [0, dimension, 0x1688, 0, w4, w5, 0, 0, 0, 0]
}

#[test]
fn a_dimension_11_view_names_its_top_level() {
    assert_eq!(title_address(&View::Shader(0, Some(desc(11, 0x4bd2_0000, 0x200)))), Some(0x200_4bd2_0000));
    // Location 0: no structure.
    assert_eq!(title_address(&View::Shader(0, Some(desc(11, 0, 0)))), None);
    // A buffer view (dimension 1) with the same words, a view with no
    // description, a UAV and a CBV are not structure views.
    assert_eq!(title_address(&View::Shader(0x1234, Some(desc(1, 0x4bd2_0000, 0x200)))), None);
    assert_eq!(title_address(&View::Shader(0x1234, None)), None);
    assert_eq!(title_address(&View::Unordered(0, 0, Some(desc(11, 1, 2)))), None);
    assert_eq!(title_address(&View::Constant(0x200_4bd2_0000, 256)), None);
}

#[test]
fn slots_are_noted_once_per_title_address_and_bounded() {
    let title = 0x77_0000_0000;
    note(0x1000, title);
    note(0x1000, title);
    note(0x1020, title);
    assert_eq!(slots_of(title), vec![0x1000, 0x1020]);
    for k in 0..100 {
        note(0x10_0000 + 32 * k, title + 1);
    }
    let kept = slots_of(title + 1);
    assert_eq!(kept.len(), SLOTS_PER_TOP);
    assert_eq!(kept.last(), Some(&(0x10_0000 + 32 * 99)), "the newest are kept");
    assert!(slots_of(title + 2).is_empty());
}

#[test]
fn only_a_slot_with_a_structure_carries_the_mark() {
    assert_eq!(slot_size(0x1_2345_6700, 0), victory_shader::rt_sites::cut::STRUCTURE_MARK);
    assert_eq!(slot_size(0, 64), 64);
}
