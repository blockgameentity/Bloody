use super::*;

fn list(n: usize) -> crate::object::This {
    n as crate::object::This
}

#[test]
fn a_snapshot_does_not_see_later_changes() {
    let _serial = crate::test_serial::lock();
    let a = list(0x1000);
    edit(a, |d| d.stride = Some(16));
    let before = snapshot(a);
    edit(a, |d| d.stride = Some(32));
    assert_eq!(before.stride, Some(16));
    assert_eq!(snapshot(a).stride, Some(32));
    assert_eq!(stride(a), Some(32));
    reset(a);
}

#[test]
fn a_pass_keeps_the_state_it_opened_with() {
    let _serial = crate::test_serial::lock();
    let a = list(0x2000);
    edit(a, |d| d.stride = Some(20));
    note_pass_open(a);
    edit(a, |d| d.stride = Some(24));
    note_pass_open(a);
    let now = snapshot(a);
    assert_eq!(now.stride, Some(24));
    assert_eq!(now.opens.iter().map(|s| s.stride).collect::<Vec<_>>(), [Some(20), Some(24)]);
    reset(a);
    assert!(snapshot(a).opens.is_empty());
}

#[test]
fn null_bind_history_keeps_its_original_state_and_is_taken_once() {
    let _serial = crate::test_serial::lock();
    let a = list(0x2800);
    edit(a, |d| d.topology = Some(4));
    note_null_bind(a);
    edit(a, |d| d.topology = Some(17));
    note_null_bind(a);
    let pending = take_null_binds(a);
    assert_eq!(pending.iter().map(|d| d.topology).collect::<Vec<_>>(), [Some(4), Some(17)]);
    assert!(take_null_binds(a).is_empty());
    reset(a);
}

#[test]
fn lists_do_not_share_state() {
    let _serial = crate::test_serial::lock();
    let (a, b) = (list(0x3000), list(0x3008));
    edit(a, |d| d.topology = Some(17));
    assert_eq!(snapshot(b).topology, None);
    edit(b, |d| d.stride = Some(8));
    assert_eq!(snapshot(a).stride, None);
    // An untouched list's empty state is shared, and changing one list
    // leaves it empty for the next.
    assert_eq!(snapshot(list(0x3010)).stride, None);
    reset(a);
    reset(b);
}

#[test]
fn set_formats_and_open_pass_reuses_unchanged_arc_and_opens_pass() {
    let _serial = crate::test_serial::lock();
    let a = list(0x4000);
    edit(a, |d| d.stride = Some(16));
    set_sent(a, None);

    // First call allocates and stores formats, records pass open, clears sent.
    set_formats_and_open_pass(a, &[37, 42], Some(45));
    let first = snapshot(a);
    let first_arc = Arc::clone(first.formats.as_ref().expect("formats set"));
    assert_eq!(first_arc.as_ref(), &(vec![37, 42], Some(45)));
    assert_eq!(first.opens.len(), 1);
    assert!(Arc::ptr_eq(first.opens[0].formats.as_ref().unwrap(), &first_arc));
    assert!(first.sent.is_none());
    assert!(first.sent_gen.is_none());

    // Second call with identical formats reuses the exact same Arc pointer.
    let gen_before = first.state_gen;
    set_formats_and_open_pass(a, &[37, 42], Some(45));
    let second = snapshot(a);
    let second_arc = Arc::clone(second.formats.as_ref().expect("formats set"));
    assert!(Arc::ptr_eq(&first_arc, &second_arc));
    assert_eq!(second.state_gen, gen_before);
    assert_eq!(second.opens.len(), 2);
    assert!(Arc::ptr_eq(second.opens[1].formats.as_ref().unwrap(), &first_arc));

    // Third call with changed formats allocates a new Arc, bumps state_gen, and opens pass.
    set_formats_and_open_pass(a, &[37], None);
    let third = snapshot(a);
    let third_arc = Arc::clone(third.formats.as_ref().expect("formats set"));
    assert!(!Arc::ptr_eq(&first_arc, &third_arc));
    assert_eq!(third_arc.as_ref(), &(vec![37], None));
    assert_eq!(third.state_gen, gen_before.wrapping_add(1));
    assert_eq!(third.opens.len(), 3);
    assert!(Arc::ptr_eq(third.opens[0].formats.as_ref().unwrap(), &first_arc));
    assert!(Arc::ptr_eq(third.opens[2].formats.as_ref().unwrap(), &third_arc));
    assert_eq!(third.opens[2].stride, Some(16));

    // Parity with edit + note_pass_open on a separate list.
    let b = list(0x4008);
    edit(b, |d| {
        d.stride = Some(16);
        d.formats = Some(Arc::new((vec![37, 42], Some(45))));
    });
    note_pass_open(b);
    edit(b, |d| d.formats = Some(Arc::new((vec![37], None))));
    note_pass_open(b);
    let ref_snap = snapshot(b);
    assert_eq!(ref_snap.formats.as_deref(), third.formats.as_deref());
    assert_eq!(ref_snap.opens.last().and_then(|s| s.formats.as_deref()), third.opens.last().and_then(|s| s.formats.as_deref()));

    reset(a);
    reset(b);
}

#[test]
fn snapshot_and_take_null_binds_matches_separate_calls_and_clears_nulls() {
    let _serial = crate::test_serial::lock();
    let a = list(0x5000);
    let b = list(0x5008);
    // Missing list returns default Draw and empty nulls.
    let (missing_draw, missing_nulls) = snapshot_and_take_null_binds(list(0x5010));
    assert!(missing_draw.bind.is_none() && missing_draw.stride.is_none() && missing_nulls.is_empty());

    for l in [a, b] {
        edit(l, |d| {
            d.topology = Some(4);
            d.stride = Some(16);
        });
        note_null_bind(l);
        edit(l, |d| {
            d.topology = Some(17);
            d.stride = Some(32);
        });
        note_null_bind(l);
        note_pass_open(l);
        edit(l, |d| d.stride = Some(48));
    }

    let (draw_a, nulls_a) = snapshot_and_take_null_binds(a);
    let nulls_b = take_null_binds(b);
    let draw_b = snapshot(b);

    assert_eq!(draw_a.topology, draw_b.topology);
    assert_eq!(draw_a.stride, draw_b.stride);
    assert_eq!(draw_a.state_gen, draw_b.state_gen);
    assert_eq!(draw_a.opens.len(), draw_b.opens.len());
    assert_eq!(draw_a.opens[0].stride, draw_b.opens[0].stride);
    assert_eq!(
        nulls_a.iter().map(|s| (s.topology, s.stride)).collect::<Vec<_>>(),
        nulls_b.iter().map(|s| (s.topology, s.stride)).collect::<Vec<_>>(),
    );
    assert!(draw_a.nulls.is_empty(), "snapshot returned after draining nulls");

    // Second call sees no remaining nulls and preserves current state.
    let (draw_a2, nulls_a2) = snapshot_and_take_null_binds(a);
    assert!(nulls_a2.is_empty());
    assert_eq!(draw_a2.stride, Some(48));

    reset(a);
    reset(b);
}
