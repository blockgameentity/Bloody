use super::*;

#[test]
fn slot4_map_retains_entries_across_presents_and_bounds_growth() {
    let _serial = crate::test_serial::lock();
    let mut st = FrameState::new();
    // Simulate frame N+1 recording slot-4 constants & address before Present(N).
    st.insert_slot4(0x100, Slot4Value::Constants([0xdead_beef, 0x1234_5678]));
    st.insert_slot4(0x200, Slot4Value::Address(0x2001_0000_0000));

    // Present(N) takes per-frame passes/dispatches/draw_inputs, NOT root_constants_slot4.
    let _passes = std::mem::take(&mut st.passes);
    let _dispatches = std::mem::take(&mut st.dispatches);
    let _draw_inputs = std::mem::take(&mut st.draw_inputs);

    assert_eq!(
        st.root_constants_slot4.get(&0x100),
        Some(&Slot4Value::Constants([0xdead_beef, 0x1234_5678]))
    );
    assert_eq!(
        st.root_constants_slot4.get(&0x200),
        Some(&Slot4Value::Address(0x2001_0000_0000))
    );

    // Updating an existing offset at capacity does not evict.
    for i in 0..MAX_SLOT4_ENTRIES as u64 {
        st.insert_slot4(i, Slot4Value::Address(i));
    }
    assert_eq!(st.root_constants_slot4.len(), MAX_SLOT4_ENTRIES);
    st.insert_slot4(0, Slot4Value::Constants([1, 2]));
    assert_eq!(st.root_constants_slot4.len(), MAX_SLOT4_ENTRIES);
    assert_eq!(
        st.root_constants_slot4.get(&0),
        Some(&Slot4Value::Constants([1, 2]))
    );

    // Inserting a new offset past capacity clears and stores the new entry.
    st.insert_slot4(MAX_SLOT4_ENTRIES as u64, Slot4Value::Address(0x9999));
    assert_eq!(st.root_constants_slot4.len(), 1);
    assert_eq!(
        st.root_constants_slot4.get(&(MAX_SLOT4_ENTRIES as u64)),
        Some(&Slot4Value::Address(0x9999))
    );
}
