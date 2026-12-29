use super::*;
use ash::vk::Handle;

#[test]
fn a_written_target_is_loaded_and_a_new_one_cleared() {
    let image = vk::Image::from_raw(0x5151_0001);
    forget(image);
    assert_eq!(get(image), vk::ImageLayout::UNDEFINED);
    assert_eq!(load_op(get(image)), vk::AttachmentLoadOp::CLEAR);
    set(image, vk::ImageLayout::GENERAL);
    assert_eq!(load_op(get(image)), vk::AttachmentLoadOp::LOAD);
    forget(image);
    assert_eq!(get(image), vk::ImageLayout::UNDEFINED);
}

#[test]
fn local_layouts_isolate_parallel_streams_and_commit_in_order() {
    let img = vk::Image::from_raw(0x5151_0002);
    forget(img);
    let (seed_a, seed_b) = plan_with(|snap| {
        let mut a = snap.start_stream();
        snap.touch_writer(&mut a, img, vk::ImageLayout::GENERAL, TargetWriter::COLOR);
        let mut b = snap.start_stream();
        snap.touch_writer(
            &mut b,
            img,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            TargetWriter::COLOR,
        );
        (a, b)
    });
    assert_eq!(seed_a.get(&img.as_raw()), Some(&vk::ImageLayout::UNDEFINED));
    assert_eq!(seed_a.writer(&img.as_raw()), Some(TargetWriter::NONE));
    assert_eq!(seed_b.get(&img.as_raw()), Some(&vk::ImageLayout::GENERAL));
    assert_eq!(seed_b.writer(&img.as_raw()), Some(TargetWriter::COLOR));
    // Global LAYOUTS is untouched until `commit_layouts` succeeds.
    assert_eq!(get(img), vk::ImageLayout::UNDEFINED);

    let ((), final_a) = with_local_layouts(seed_a, || {
        assert_eq!(get(img), vk::ImageLayout::UNDEFINED);
        set_writer(img, vk::ImageLayout::GENERAL, TargetWriter::COLOR);
    });
    let ((), final_b) = with_local_layouts(seed_b, || {
        assert_eq!(
            state_of(img),
            (vk::ImageLayout::GENERAL, TargetWriter::COLOR)
        );
        set_writer(
            img,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            TargetWriter::COLOR,
        );
    });
    commit_layouts(&[final_a, final_b]);
    assert_eq!(
        state_of(img),
        (
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            TargetWriter::COLOR
        )
    );
    forget(img);
}

#[test]
fn writer_stages_map_to_narrow_sync2_scopes() {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    assert_eq!(TargetWriter::NONE.src_scope(), (S::NONE, A::NONE));
    assert_eq!(
        TargetWriter::COLOR.src_scope(),
        (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE)
    );
    assert_eq!(
        TargetWriter::DEPTH_STENCIL.src_scope(),
        (
            S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
            A::DEPTH_STENCIL_ATTACHMENT_WRITE
        )
    );
    assert_eq!(
        TargetWriter::TRANSFER.src_scope(),
        (S::ALL_TRANSFER, A::TRANSFER_WRITE)
    );
    assert_eq!(
        TargetWriter::COMPUTE.src_scope(),
        (S::COMPUTE_SHADER, A::SHADER_WRITE)
    );
    assert_eq!(
        TargetWriter::ALL.src_scope(),
        (S::ALL_COMMANDS, A::MEMORY_WRITE)
    );
}

#[test]
fn compute_and_graphics_epochs_affect_only_general_images() {
    let color = vk::Image::from_raw(0x5151_0010);
    let depth = vk::Image::from_raw(0x5151_0011);
    let fresh = vk::Image::from_raw(0x5151_0012);
    let ((), _) = with_local_layouts(LayoutMap::default(), || {
        set_writer(color, vk::ImageLayout::GENERAL, TargetWriter::COLOR);
        set_writer(
            depth,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            TargetWriter::DEPTH_STENCIL,
        );
        assert_eq!(state_of(color).1, TargetWriter::COLOR);
        assert_eq!(state_of(depth).1, TargetWriter::DEPTH_STENCIL);
        assert_eq!(state_of(fresh).1, TargetWriter::NONE);

        note_compute_dispatch();
        assert_eq!(
            state_of(color).1,
            TargetWriter::COLOR.union(TargetWriter::COMPUTE)
        );
        assert_eq!(
            state_of(depth).1,
            TargetWriter::DEPTH_STENCIL,
            "depth attachment in DEPTH_STENCIL_ATTACHMENT_OPTIMAL is unaffected by compute"
        );
        assert_eq!(state_of(fresh).1, TargetWriter::NONE);

        // Re-writing via transfer resets the image's epoch to current.
        set_writer(color, vk::ImageLayout::GENERAL, TargetWriter::TRANSFER);
        assert_eq!(state_of(color).1, TargetWriter::TRANSFER);

        note_graphics_draw();
        assert_eq!(
            state_of(color).1,
            TargetWriter::TRANSFER.union(TargetWriter::GRAPHICS_SHADER)
        );
    });
}

#[test]
fn open_pass_close_barriers_and_clear_pre_barrier_avoid_all_commands() {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let img = vk::Image::from_raw(0x5151_0020);
    let ((), _) = with_local_layouts(LayoutMap::default(), || {
        let mut open = OpenPass {
            color: vec![(img, vk::Format::R8G8B8A8_UNORM)],
            depth: None,
            extent: vk::Extent2D {
                width: 64,
                height: 64,
            },
            ..Default::default()
        };
        let closed = open.close_barriers();
        assert_eq!(closed.len(), 1);
        let crate::command::Barrier::Image {
            src,
            dst,
            src_access,
            dst_access,
            from,
            to,
            ..
        } = closed[0]
        else {
            panic!("expected image barrier from close_barriers");
        };
        assert_eq!(from, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        assert_eq!(to, vk::ImageLayout::GENERAL);
        assert_eq!(src, S::COLOR_ATTACHMENT_OUTPUT);
        assert_eq!(src_access, A::COLOR_ATTACHMENT_WRITE);
        assert!(!dst.contains(S::ALL_COMMANDS));
        assert!(dst.contains(S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER));
        assert!(dst_access.contains(A::SHADER_READ | A::TRANSFER_READ | A::COLOR_ATTACHMENT_READ));

        let pre = clear_pre_barrier(img, vk::Format::R8G8B8A8_UNORM);
        let crate::command::Barrier::Image {
            src,
            dst,
            src_access,
            dst_access,
            ..
        } = pre
        else {
            panic!("expected image barrier from clear_pre_barrier");
        };
        assert_eq!(src, S::COLOR_ATTACHMENT_OUTPUT);
        assert_eq!(src_access, A::COLOR_ATTACHMENT_WRITE);
        assert_eq!(dst, S::ALL_TRANSFER);
        assert_eq!(dst_access, A::TRANSFER_WRITE);
    });
}

#[test]
fn a_depth_target_left_in_its_attachment_layout_is_loaded() {
    // Any defined layout keeps the depth at the next pass open (the depth
    // prepass and G-buffer depth were cleared to 0 at every later pass open
    // while a close left depth in its attachment layout; it now goes to
    // GENERAL, `open_pass_tests`).
    assert_eq!(depth_load_op(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL), vk::AttachmentLoadOp::LOAD);
    assert_eq!(depth_load_op(vk::ImageLayout::GENERAL), vk::AttachmentLoadOp::LOAD);
    assert_eq!(depth_load_op(vk::ImageLayout::UNDEFINED), vk::AttachmentLoadOp::CLEAR);
    let begin = [crate::stream::Command::EndRendering];
    let plan = crate::stream_opt::plan_fused_clears(
        &begin,
        0,
        &[],
        Some((vk::Image::from_raw(0x5151_0003), vk::ImageView::null(), vk::Format::D32_SFLOAT_S8_UINT)),
        &[],
        Some(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        [0.0; 4],
        0.0,
        true,
    );
    let (d, s, _, _) = plan.depth.expect("depth plan");
    assert_eq!((d, s), (vk::AttachmentLoadOp::LOAD, vk::AttachmentLoadOp::LOAD));
}

/// Handles as a driver hands them out (aligned addresses, small counters) spread over both halves of
/// the hash a table uses: the low bits pick the bucket, the top seven tag the slot.
#[test]
fn the_handle_hash_spreads_aligned_and_counted_handles() {
    use std::hash::{BuildHasher, BuildHasherDefault};
    use super::hash::HandleHasher;
    let build = BuildHasherDefault::<HandleHasher>::default();
    for step in [1u64, 16, 4096, 1 << 20] {
        let hashes: Vec<u64> = (0..1024).map(|i| build.hash_one(0x7f00_0000_0000 + i * step)).collect();
        let buckets: std::collections::HashSet<u64> = hashes.iter().map(|h| h & 1023).collect();
        let tags: std::collections::HashSet<u64> = hashes.iter().map(|h| h >> 57).collect();
        assert!(buckets.len() > 550, "step {step}: {} of 1024 buckets", buckets.len());
        assert!(tags.len() > 100, "step {step}: {} of 128 tags", tags.len());
    }
}

#[test]
fn blood_v2_batch_layout_helpers_match_scalar() {
    let n = 257usize;
    let old_l: Vec<u8> = (0..n).map(|i| (i % 6) as u8).collect();
    let mut new_l = old_l.clone();
    for i in (0..n).step_by(17) {
        new_l[i] = new_l[i].wrapping_add(1);
    }
    let mut idx = vec![0u32; n];
    let (total, written) = diff_layout_bytes(&old_l, &new_l, &mut idx);
    let expected: Vec<u32> = (0..n).filter(|&i| old_l[i] != new_l[i]).map(|i| i as u32).collect();
    assert_eq!((total, written), (expected.len(), expected.len()));
    assert_eq!(&idx[..written], expected.as_slice());

    let mut bits = vec![0u64; n.div_ceil(64)];
    assert_eq!(diff_layout_masks(&old_l, &new_l, &mut bits), expected.len());
    for &i in &expected {
        assert_ne!(bits[(i as usize) >> 6] & (1u64 << (i & 63)), 0);
    }

    let ma: Vec<u64> = (0..n)
        .map(|i| pack_state_meta(vk::ImageLayout::from_raw((i % 6) as i32), TargetWriter((1 << (i % 5)) as u8)))
        .collect();
    let mut mb = ma.clone();
    mb[5] = pack_state_meta(vk::ImageLayout::GENERAL, TargetWriter::TRANSFER);
    mb[200] = pack_state_meta(vk::ImageLayout::UNDEFINED, TargetWriter::NONE);
    let (dt, dw) = diff_packed_states(&ma, &mb, &mut idx);
    assert_eq!((dt, dw), (2, 2));
    assert_eq!(&idx[..dw], &[5, 200]);

    let mut subres = vec![1u8; n];
    assert_eq!(scan_subresource_layouts(&subres, 1, None), (n, 0));
    subres[130] = 5;
    subres[256] = 0;
    let mut sbits = vec![0u64; n.div_ceil(64)];
    assert_eq!(scan_subresource_layouts(&subres, 1, Some(&mut sbits)), (130, 2));
    assert_ne!(sbits[130 >> 6] & (1u64 << (130 & 63)), 0);
    assert_ne!(sbits[256 >> 6] & (1u64 << (256 & 63)), 0);

    let ce: Vec<u64> = (0..n).map(|i| (i % 10) as u64).collect();
    let ge: Vec<u64> = (0..n).map(|i| ((i * 3) % 10) as u64).collect();
    let mut eff = vec![0u8; n];
    resolve_effective_writers(&ma, &ce, &ge, 5, 6, &mut eff);
    for i in 0..n {
        let st = TargetState::new(vk::ImageLayout::from_raw((i % 6) as i32), TargetWriter((1 << (i % 5)) as u8), ce[i], ge[i]);
        assert_eq!(eff[i], st.effective_writer(5, 6).0);
    }
}
