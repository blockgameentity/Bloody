//! Unit and call-reduction tests for `VICTORY_CMD_STATE_DEDUP_EXT`.

use ash::vk::{self, Handle as _};

use super::*;

#[test]
fn ext_dedup_defaults_off_and_opts_in_explicitly() {
    assert!(!ext_enabled_with(None));
    assert!(!ext_enabled_with(Some("")));
    assert!(!ext_enabled_with(Some("0")));
    assert!(!ext_enabled_with(Some("off")));
    assert!(!ext_enabled_with(Some("false")));
    assert!(!ext_enabled_with(Some("2")));
    assert!(ext_enabled_with(Some("1")));
    assert!(ext_enabled_with(Some(" 1 ")));
    assert!(ext_enabled_with(Some("on")));
    assert!(ext_enabled_with(Some("true")));
}

#[test]
fn interleaved_descriptor_sets_measure_reduction_over_baseline() {
    let layout = vk::PipelineLayout::from_raw(10);
    let layout2 = vk::PipelineLayout::from_raw(20);
    let s0 = vk::DescriptorSet::from_raw(100);
    let s1 = vk::DescriptorSet::from_raw(101);
    let s2 = vk::DescriptorSet::from_raw(102);
    let cs = vk::PipelineBindPoint::COMPUTE;
    let gfx = vk::PipelineBindPoint::GRAPHICS;

    // Pattern matching live `ab-rt-cpu`: repeated draws/dispatches interleaving
    // set 0 (with parameter-ring dynamic offset) and unchanged set 1.
    let mut base = StateCache::new();
    let mut ext = StateCache::new();
    let mut base_emits = 0usize;
    let mut ext_emits = 0usize;
    for _ in 0..64 {
        if !base.same_or_set_desc_sets(cs, layout, 0, &[s0], &[256]) {
            base_emits += 1;
        }
        if !base.same_or_set_desc_sets(cs, layout, 1, &[s1], &[]) {
            base_emits += 1;
        }
        if !ext.same_or_set_desc_sets_ext(cs, layout, 0, &[s0], &[256]) {
            ext_emits += 1;
        }
        if !ext.same_or_set_desc_sets_ext(cs, layout, 1, &[s1], &[]) {
            ext_emits += 1;
        }
    }
    assert_eq!(base_emits, 128, "baseline misses every interleaved bind");
    assert_eq!(ext_emits, 2, "ext emits each set slot once (128 -> 2, 64x reduction)");

    // Dynamic offset change on set 0 re-emits set 0 while keeping set 1 cached.
    assert!(!ext.same_or_set_desc_sets_ext(cs, layout, 0, &[s0], &[512]));
    assert!(ext.same_or_set_desc_sets_ext(cs, layout, 1, &[s1], &[]));

    // Multi-set bind with no dynamic offsets populates individual slots cleanly.
    assert!(!ext.same_or_set_desc_sets_ext(cs, layout, 0, &[s0, s2], &[]));
    assert!(ext.same_or_set_desc_sets_ext(cs, layout, 0, &[s0], &[]));
    assert!(ext.same_or_set_desc_sets_ext(cs, layout, 1, &[s2], &[]));

    // Graphics bind point is completely independent from compute.
    assert!(!ext.same_or_set_desc_sets_ext(gfx, layout, 0, &[s0], &[]));
    assert!(ext.same_or_set_desc_sets_ext(cs, layout, 1, &[s2], &[]));

    // Layout change invalidates all slots on that bind point.
    assert!(!ext.same_or_set_desc_sets_ext(cs, layout2, 1, &[s2], &[]));
    assert!(!ext.same_or_set_desc_sets_ext(cs, layout2, 0, &[s0], &[]));
    // Graphics layout untouched.
    assert!(ext.same_or_set_desc_sets_ext(gfx, layout, 0, &[s0], &[]));

    // Multi-set dynamic offset bind falls back to contiguous DescBind and invalidates touched slots.
    assert!(!ext.same_or_set_desc_sets_ext(cs, layout2, 0, &[s0, s2], &[64]));
    assert!(ext.same_or_set_desc_sets_ext(cs, layout2, 0, &[s0, s2], &[64]));
    assert!(!ext.same_or_set_desc_sets_ext(cs, layout2, 0, &[s0, s2], &[128]));
    assert!(!ext.same_or_set_desc_sets_ext(cs, layout2, 0, &[s0], &[128]), "slot 0 was invalidated");

    // Invalidation hooks clear desc slots.
    ext.invalidate_desc_sets(cs);
    assert!(!ext.same_or_set_desc_sets_ext(cs, layout2, 0, &[s0], &[128]));
    assert!(ext.same_or_set_desc_sets_ext(gfx, layout, 0, &[s0], &[]));
    ext.invalidate_after_barrier();
    assert!(!ext.same_or_set_desc_sets_ext(gfx, layout, 0, &[s0], &[]));
    assert!(!ext.same_or_set_desc_sets_ext(cs, layout2, 0, &[s0], &[128]));
}

#[test]
fn vertex_index_and_vertex_input_dedup_and_invalidate() {
    let mut c = StateCache::new();
    let b0 = vk::Buffer::from_raw(1);
    let b1 = vk::Buffer::from_raw(2);

    // Vertex buffers: interleaved slot binds and range updates.
    assert!(!c.same_or_set_vertex_buffers(0, &[(b0, 0), (b1, 16)]));
    assert!(c.same_or_set_vertex_buffers(0, &[(b0, 0)]));
    assert!(c.same_or_set_vertex_buffers(1, &[(b1, 16)]));
    assert!(!c.same_or_set_vertex_buffers(1, &[(b1, 32)]));
    assert!(c.same_or_set_vertex_buffers(0, &[(b0, 0)]));
    // Out-of-range invalidates cleanly.
    assert!(!c.same_or_set_vertex_buffers(15, &[(b0, 0), (b1, 0)]));
    assert!(!c.same_or_set_vertex_buffers(0, &[(b0, 0)]));

    // bind_vertex_buffers2 invalidates cached vertex buffer slots.
    c.invalidate_vertex_buffers();
    assert!(!c.same_or_set_vertex_buffers(0, &[(b0, 0)]));

    // Index buffer: every field checked.
    assert!(!c.same_or_set_index_buffer(b0, 0, vk::IndexType::UINT16, 128));
    assert!(c.same_or_set_index_buffer(b0, 0, vk::IndexType::UINT16, 128));
    assert!(!c.same_or_set_index_buffer(b0, 0, vk::IndexType::UINT32, 128));
    assert!(!c.same_or_set_index_buffer(b0, 4, vk::IndexType::UINT32, 128));
    assert!(!c.same_or_set_index_buffer(b0, 4, vk::IndexType::UINT32, 256));
    assert!(!c.same_or_set_index_buffer(b1, 4, vk::IndexType::UINT32, 256));

    // Dynamic vertex input: identical slices skip; any field diff or p_next re-emits.
    let bind = [vk::VertexInputBindingDescription2EXT::default()
        .binding(0)
        .stride(24)
        .input_rate(vk::VertexInputRate::VERTEX)
        .divisor(1)];
    let attr = [vk::VertexInputAttributeDescription2EXT::default()
        .location(0)
        .binding(0)
        .format(vk::Format::R32G32B32_SFLOAT)
        .offset(0)];
    let attr_diff = [vk::VertexInputAttributeDescription2EXT::default()
        .location(0)
        .binding(0)
        .format(vk::Format::R32G32B32_SFLOAT)
        .offset(12)];

    let mut vi_emits = 0usize;
    for _ in 0..16 {
        if !c.same_or_set_vertex_input(&bind, &attr) {
            vi_emits += 1;
        }
    }
    assert_eq!(vi_emits, 1, "16 identical set_vertex_input calls -> 1 emit");
    assert!(!c.same_or_set_vertex_input(&bind, &attr_diff));
    let mut with_pnext = bind;
    with_pnext[0].p_next = std::ptr::dangling_mut();
    assert!(!c.same_or_set_vertex_input(&with_pnext, &attr_diff), "p_next bypasses cache");
    assert!(!c.same_or_set_vertex_input(&bind, &attr_diff));

    // invalidate_graphics clears vb, ib, vi.
    c.invalidate_graphics();
    assert!(!c.same_or_set_vertex_buffers(0, &[(b0, 0)]));
    assert!(!c.same_or_set_index_buffer(b1, 4, vk::IndexType::UINT32, 256));
    assert!(!c.same_or_set_vertex_input(&bind, &attr_diff));

    // reset clears everything and preserves the lazy allocation.
    assert!(c.ext.is_some());
    c.reset();
    assert!(c.ext.is_some(), "Box reused across command buffer resets");
    assert!(!c.same_or_set_vertex_buffers(0, &[(b0, 0)]));
    assert!(!c.same_or_set_index_buffer(b1, 4, vk::IndexType::UINT32, 256));
    assert!(!c.same_or_set_vertex_input(&bind, &attr_diff));
}

#[test]
fn state_cache_without_ext_never_allocates() {
    let mut c = StateCache::new();
    assert!(c.ext.is_none());
    c.reset();
    c.invalidate_graphics();
    c.invalidate_after_barrier();
    c.invalidate_desc_sets(vk::PipelineBindPoint::COMPUTE);
    assert!(c.ext.is_none());
}
