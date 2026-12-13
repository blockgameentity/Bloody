//! The recording layer. The pure tests need no driver; the one that
//! allocates a buffer skips cleanly on a machine with no Vulkan.

use ash::vk;
use ash::vk::Handle;

use crate::command::*;

fn serial() -> parking_lot::MutexGuard<'static, ()> {
    // `parking_lot`, so a test that fails with the lock held leaves the next
    // one a usable lock rather than a poison error (AGENTS.md).
    static LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    LOCK.lock()
}

/// A barrier as a caller states one: an undefined image into a colour
/// attachment, written by the fragment stage.
fn to_color_attachment(image: vk::Image) -> Barrier {
    Barrier::Image {
        image,
        aspect: vk::ImageAspectFlags::COLOR,
        from: vk::ImageLayout::UNDEFINED,
        to: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        src: vk::PipelineStageFlags2::TOP_OF_PIPE,
        dst: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        src_access: vk::AccessFlags2::empty(),
        dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    }
}

#[test]
fn an_image_barrier_keeps_the_layouts_it_was_given() {
    let image = vk::Image::from_raw(7);
    let barrier = to_color_attachment(image);
    assert_eq!(barrier.image(), Some(image));
    assert_eq!(
        barrier.layouts(),
        Some((
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        ))
    );
    assert_eq!(
        barrier.access(),
        (
            vk::AccessFlags2::empty(),
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
        )
    );
}

#[test]
fn a_memory_barrier_names_no_image() {
    let barrier = Barrier::Memory {
        src_access: vk::AccessFlags2::SHADER_WRITE,
        dst_access: vk::AccessFlags2::SHADER_READ,
    };
    assert_eq!(barrier.image(), None);
    assert_eq!(barrier.layouts(), None);
    assert_eq!(
        barrier.access(),
        (
            vk::AccessFlags2::SHADER_WRITE,
            vk::AccessFlags2::SHADER_READ
        )
    );
}

#[test]
fn an_image_barrier_to_the_same_layout_is_still_one_barrier() {
    let image = vk::Image::from_raw(1);
    let barrier = Barrier::Image {
        image,
        aspect: vk::ImageAspectFlags::COLOR,
        from: vk::ImageLayout::GENERAL,
        to: vk::ImageLayout::GENERAL,
        src: vk::PipelineStageFlags2::ALL_COMMANDS,
        dst: vk::PipelineStageFlags2::ALL_COMMANDS,
        src_access: vk::AccessFlags2::SHADER_WRITE,
        dst_access: vk::AccessFlags2::SHADER_READ,
    };
    assert_eq!(
        barrier.layouts(),
        Some((vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL))
    );
    assert_eq!(barrier.image(), Some(image));
}

/// A barrier covers mip 0 / slice 0 of an image, unless passes draw into sub-views of it: then
/// every transition covers all its mips and slices, so a re-open from `UNDEFINED` cannot discard
/// the other slices (`target_layout::widen_barriers`).
#[test]
fn barriers_of_an_image_with_sub_views_cover_all_its_subresources() {
    let plain = vk::Image::from_raw(0x6a01);
    let cascades = vk::Image::from_raw(0x6a02);
    crate::target_layout::forget(plain);
    crate::target_layout::forget(cascades);
    crate::target_layout::widen_barriers(cascades, 1, 4);
    let range = |image| to_color_attachment(image).image_barrier().unwrap().subresource_range;
    let r = range(plain);
    assert_eq!((r.level_count, r.layer_count), (1, 1));
    let r = range(cascades);
    assert_eq!((r.base_mip_level, r.level_count, r.base_array_layer, r.layer_count), (0, 1, 0, 4));
    crate::target_layout::forget(cascades);
}

#[test]
fn the_whole_image_range_covers_one_colour_level_and_layer() {
    let range = whole();
    assert_eq!(range.aspect_mask, vk::ImageAspectFlags::COLOR);
    assert_eq!(range.base_mip_level, 0);
    assert_eq!(range.level_count, 1);
    assert_eq!(range.base_array_layer, 0);
    assert_eq!(range.layer_count, 1);
}

#[test]
fn the_render_area_starts_at_the_origin_and_fills_the_extent() {
    let extent = vk::Extent2D {
        width: 1920,
        height: 1080,
    };
    let area = render_area(extent);
    assert_eq!(area.offset, vk::Offset2D { x: 0, y: 0 });
    assert_eq!(area.extent, extent);
}

#[test]
fn a_zero_extent_is_still_a_rect() {
    let area = render_area(vk::Extent2D {
        width: 0,
        height: 0,
    });
    assert_eq!(area.offset.x, 0);
    assert_eq!(area.extent.width, 0);
}

#[test]
fn an_attachment_clears_on_load_and_stores() {
    let view = vk::ImageView::from_raw(3);
    let clear = vk::ClearValue {
        color: vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 1.0],
        },
    };
    let info = attachment(view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, clear);
    assert_eq!(info.image_view, view);
    assert_eq!(info.image_layout, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
    assert_eq!(info.load_op, vk::AttachmentLoadOp::CLEAR);
    assert_eq!(info.store_op, vk::AttachmentStoreOp::STORE);
    // SAFETY: the clear value was built from `float32` just above, so
    // reading the same field back is defined.
    let written = unsafe { info.clear_value.color.float32 };
    assert_eq!(written[3], 1.0);
}

#[test]
fn a_buffer_image_copy_is_one_tightly_packed_level() {
    let copy = buffer_image_copy(vk::Extent2D {
        width: 64,
        height: 32,
    });
    assert_eq!(copy.buffer_offset, 0);
    // Zero means "tightly packed" to Vulkan, not "one texel".
    assert_eq!(copy.buffer_row_length, 0);
    assert_eq!(copy.buffer_image_height, 0);
    assert_eq!(copy.image_subresource.mip_level, 0);
    assert_eq!(copy.image_subresource.layer_count, 1);
    assert_eq!(copy.image_extent.depth, 1);
    assert_eq!(copy.image_extent.width, 64);
    assert_eq!(copy.image_extent.height, 32);
}

#[test]
fn the_whole_image_helper_agrees_with_the_range_it_wraps() {
    let helper = whole_image();
    let range = whole();
    assert_eq!(helper.aspect_mask, range.aspect_mask);
    assert_eq!(helper.level_count, range.level_count);
    assert_eq!(helper.layer_count, range.layer_count);
}

#[test]
fn a_pool_allocates_buffers_or_skips_cleanly() {
    let _serial = serial();
    let Ok(Some(device)) = crate::device::create(c"victory command test", &[]) else {
        return; // no loader or no adapter here
    };
    let pool = match device.pool() {
        Ok(pool) => pool,
        Err(e) => panic!("a device that exists must give a pool: {e}"),
    };
    assert_ne!(pool.raw(), vk::CommandPool::null());
    assert_eq!(pool.device().queue_family(), device.queue_family());

    // Zero asks for nothing and is an answer, not an empty failure.
    assert!(pool.buffers(0).unwrap().is_empty());

    let mut buffer = match pool.buffer() {
        Ok(buffer) => buffer,
        Err(e) => panic!("a live pool must allocate: {e}"),
    };
    assert_ne!(buffer.raw(), vk::CommandBuffer::null());
    assert!(!buffer.is_recording());
    assert!(buffer.begin().is_ok());
    assert!(buffer.is_recording());
    // An empty barrier list is a no-op, not a call Vulkan sees.
    buffer.barrier(&[]);
    // A barrier naming an image handle that no `vkCreateImage` produced is not
    // a barrier Vulkan can record: the driver dereferences the handle and takes
    // the process down with it. The encoding of a real barrier is what
    // `an_image_barrier_keeps_the_layouts_it_was_given` checks, on the barrier
    // itself, with no device call at all — so this test records only the memory
    // barrier, which names no handle.
    buffer.barrier(&[Barrier::Memory {
        src_access: vk::AccessFlags2::empty(),
        dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    }]);
    assert!(buffer.end().is_ok());
    assert!(!buffer.is_recording());
    assert!(buffer.reset().is_ok());

    // Two buffers are two distinct handles.
    let pair = pool.buffers(2).unwrap();
    assert_eq!(pair.len(), 2);
    assert_ne!(pair[0].raw(), pair[1].raw());
}

#[test]
fn null_pipeline_bind_suppresses_draws_and_dispatches_even_after_prior_bind() {
    use crate::command::next_bind_state;

    // Fresh command buffer: neither graphics nor compute is bound.
    let (mut g, mut m, mut c) = (false, false, false);
    assert!(!g && !m && !c);

    // Non-null graphics bind inside an open pass enables draws; compute stays false.
    let gfx = vk::Pipeline::from_raw(0x1111);
    (g, m, c) = next_bind_state(true, vk::PipelineBindPoint::GRAPHICS, gfx, false, g, m, c);
    assert_eq!((g, m, c), (true, false, false));

    // Non-null compute bind enables dispatches; graphics stays true.
    let cmp = vk::Pipeline::from_raw(0x2222);
    (g, m, c) = next_bind_state(true, vk::PipelineBindPoint::COMPUTE, cmp, false, g, m, c);
    assert_eq!((g, m, c), (true, false, true));

    // Subsequent null graphics bind clears graphics (and mesh) without touching compute.
    (g, m, c) = next_bind_state(
        true,
        vk::PipelineBindPoint::GRAPHICS,
        vk::Pipeline::null(),
        false,
        g,
        m,
        c,
    );
    assert_eq!((g, m, c), (false, false, true));

    // Subsequent null compute bind clears compute.
    (g, m, c) = next_bind_state(
        true,
        vk::PipelineBindPoint::COMPUTE,
        vk::Pipeline::null(),
        false,
        g,
        m,
        c,
    );
    assert_eq!((g, m, c), (false, false, false));
}
