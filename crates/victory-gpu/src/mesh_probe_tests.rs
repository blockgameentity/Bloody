//! `VICTORY_MESH_PROBE`: the emitter (`victory-spirv-emit`) and the host
//! (`victory-vulkan`) must agree on the slot, the layout and the buckets; this
//! crate is the one that sees both.

#[test]
fn the_mesh_probe_agrees_on_its_slot_and_layout() {
    let _serial = crate::test_serial::lock();
    use victory_spirv_emit::emitter::mesh_probe as emit;
    use victory_vulkan::mesh_probe as host;
    assert_eq!(emit::SLOT, host::SLOT);
    assert_eq!(emit::BUCKETS, host::BUCKETS);
    assert_eq!(emit::WORDS, host::WORDS);
    assert_eq!(victory_spirv_emit::emitter::loop_count::WORD as usize, host::LOOP_LIMIT_WORD);
    assert_eq!(emit::EMPTY_FIELDS, host::empty::FIELDS);
    for h in ["be45bb1201a39982", "17e639cc2b3098a6", "0"] {
        assert_eq!(emit::bucket(h), host::bucket(h));
    }
}
