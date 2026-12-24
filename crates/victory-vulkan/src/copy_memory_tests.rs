//! The copies that land in host memory, and the refresh of one mip, against a
//! real driver when there is one (they skip with a note on a machine with no
//! Vulkan).

use ash::vk;

use crate::copy_memory::{ImageToBuffer, MemoryCopy, Staging};
use crate::image::{Description, Image};
use crate::resource::Class;
use crate::stream::{Command, Stream};

fn device() -> Option<crate::device::Device> {
    match crate::device::create(c"copy_memory_tests", &[]) {
        Ok(Some(device)) => Some(device),
        Ok(None) => {
            eprintln!("no Vulkan device here; skipping");
            None
        }
        Err(e) => panic!("the device refused to be created: {e}"),
    }
}

/// Records `stream` into one command buffer, runs it and waits for the card.
fn run(device: &crate::device::Device, stream: &Stream) {
    let pool = device.pool().expect("a pool");
    let mut commands = pool.buffer().expect("a command buffer");
    commands.begin().expect("begin");
    stream.record(&commands).expect("record");
    commands.end().expect("end");
    device
        .submit(&commands, &[], &[], vk::Fence::null())
        .expect("submit");
    let _queue = device.queue_access();
    // SAFETY: the device is ours and idle is what a finished copy needs.
    unsafe { device.device().device_wait_idle() }.expect("idle");
}

/// A snapshot of one range of memory lands in a staging buffer in order, and
/// the host reads it back as it was: what the compressor's copies rely on.
#[test]
fn a_snapshot_of_memory_reaches_the_staging_buffer() {
    let Some(device) = device() else {
        return;
    };
    // SAFETY: destroyed below, before the device goes.
    let mut source = unsafe { device.heap(Class::Upload, 64 << 10) }.expect("a source heap");
    let pattern: Vec<u8> = (0..8192u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
        .collect();
    // SAFETY: inside the heap, nothing else uses it.
    unsafe { source.with(0, 8192, |bytes| bytes.copy_from_slice(&pattern)) }.expect("mapped");
    let staging = Staging::new(&device, 8192).expect("a staging buffer");
    let mut stream = Stream::new();
    // Two pieces, as an import boundary would make them.
    for (at, len) in [(0u64, 3000u64), (3000, 5192)] {
        stream.push(Command::CopyMemory(MemoryCopy {
            src: source.buffer().expect("a buffer"),
            src_offset: at,
            dst: staging.buffer(),
            dst_offset: at,
            size: len,
            note: 0,
        }));
    }
    run(&device, &stream);
    // SAFETY: the card is idle.
    assert_eq!(unsafe { staging.bytes(8192) }, &pattern[..]);
    drop(staging);
    // SAFETY: nothing names the heap any more.
    unsafe { source.destroy(device.device()) };
}

/// One mip of an image the host filled is replaced, and the others keep what
/// they had: the refresh of a sampled image after the card wrote its texture.
#[test]
fn a_refreshed_level_replaces_one_mip_and_leaves_the_rest() {
    let Some(device) = device() else {
        return;
    };
    if !device.extensions.host_image_copy {
        eprintln!("no host image copy here; skipping");
        return;
    }
    let mut description = Description::sampled_2d(vk::Format::R8G8B8A8_UNORM, 8, 8);
    description.mips = 3;
    // This test is the host-copy refresh path: ask for the usage even though
    // `VICTORY_HOST_IMAGE_COPY` now defaults off.
    description.usage |= vk::ImageUsageFlags::HOST_TRANSFER;
    let image = Image::new(&device, description).expect("an image");
    let level0 = vec![0x11u8; 8 * 8 * 4];
    crate::upload::upload(&device, &image, &level0).expect("mip 0");
    let level1: Vec<u8> = (0..4 * 4 * 4u32).map(|i| i as u8 ^ 0x5a).collect();
    crate::upload::refresh_level(&device, &image, 1, 0, &level1).expect("mip 1");
    assert!(
        crate::upload::refresh_level(&device, &image, 3, 0, &level1).is_err(),
        "mip 3 does not exist"
    );
    assert!(
        crate::upload::refresh_level(&device, &image, 1, 0, &level1[..16]).is_err(),
        "too few bytes"
    );
    let read = |mip: u32, bytes: usize| {
        let mut out = vec![0u8; bytes];
        let region = [vk::ImageToMemoryCopy::default()
            .host_pointer(out.as_mut_ptr().cast())
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(mip)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: (8 >> mip).max(1),
                height: (8 >> mip).max(1),
                depth: 1,
            })];
        let info = vk::CopyImageToMemoryInfo::default()
            .src_image(image.handle())
            .src_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .regions(&region);
        // SAFETY: `out` holds the level, the image is idle in the layout named.
        unsafe { device.device().copy_image_to_memory(&info) }.expect("host read");
        out
    };
    assert_eq!(read(1, 64), level1, "the refreshed mip holds the new rows");
    assert_eq!(read(0, 256), level0, "mip 0 is as it was");
}

/// The read back's copy region is the one `vkCmdCopyImageToBuffer` is given.
#[test]
fn a_read_back_lands_the_rows_where_the_footprint_puts_them() {
    let Some(device) = device() else {
        return;
    };
    if !device.extensions.host_image_copy {
        eprintln!("no host image copy here; skipping");
        return;
    }
    let mut description = Description::sampled_2d(vk::Format::R8G8B8A8_UNORM, 4, 4);
    description.usage |= vk::ImageUsageFlags::STORAGE;
    let image = Image::new(&device, description).expect("an image");
    let rows: Vec<u8> = (0..64u32).map(|i| (i * 3) as u8).collect();
    crate::upload::upload(&device, &image, &rows).expect("the texels");
    let staging = Staging::new(&device, 4096).expect("a buffer to read back into");
    let mut stream = Stream::new();
    // 2 rows of 3 texels from (1, 1), pitched at 8 texels (32 bytes), 256 in.
    stream.push(Command::CopyImageToBuffer(
        ImageToBuffer::rect(image.handle(), vk::Format::R8G8B8A8_UNORM, (3, 2), staging.buffer(), 256)
            .at(1, 1)
            .row_length(8),
    ));
    // The image was left in `SHADER_READ_ONLY_OPTIMAL` by the upload; the
    // title's targets are in `GENERAL`, which is what the copy states.
    crate::target_layout::set(image.handle(), vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    run(&device, &stream);
    // SAFETY: the card is idle.
    let got = unsafe { staging.bytes(4096) };
    let texel = |x: usize, y: usize| &rows[(y * 4 + x) * 4..(y * 4 + x) * 4 + 4];
    for (row, y) in [1usize, 2].into_iter().enumerate() {
        for (col, x) in [1usize, 2, 3].into_iter().enumerate() {
            let at = 256 + row * 32 + col * 4;
            assert_eq!(&got[at..at + 4], texel(x, y), "texel ({x}, {y})");
        }
    }
}

/// `image_rows::read_levels` returns each level's rows tightly packed, mip 0 and a small mip, in
/// one submission (the texture-release fault-back). Device test: `--run-ignored only` on the GPU runner.
#[test]
#[ignore = "uses the GPU; run through scripts/gpu"]
fn read_levels_returns_every_requested_level_tight() {
    let Some(device) = device() else {
        return;
    };
    let mut description = Description::sampled_2d(vk::Format::R8G8B8A8_UNORM, 8, 8);
    description.mips = 2;
    let image = Image::new(&device, description).expect("an image");
    let level0: Vec<u8> = (0..8 * 8 * 4u32).map(|i| (i * 7) as u8).collect();
    let level1: Vec<u8> = (0..4 * 4 * 4u32).map(|i| i as u8 ^ 0x33).collect();
    crate::upload::upload_levels(&device, &image, &[((0, 0), &level0[..]), ((1, 0), &level1[..])]).expect("both mips");
    crate::target_layout::set(image.handle(), vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let got = crate::image_rows::read_levels(&device, &image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, &[(1, 0, 64), (0, 0, 256)])
        .expect("the levels");
    assert_eq!(got[0], level1);
    assert_eq!(got[1], level0);
}

#[test]
fn for_each_batch_coalesces_contiguous_and_batches_same_pair() {
    use ash::vk::Handle as _;
    let (a, b, c) = (
        vk::Buffer::from_raw(1),
        vk::Buffer::from_raw(2),
        vk::Buffer::from_raw(3),
    );
    let m = |src, src_offset, dst, dst_offset, size| MemoryCopy {
        src,
        src_offset,
        dst,
        dst_offset,
        size,
        note: 0,
    };
    let copies = [
        // Three contiguous slices (with a zero-sized entry in the middle) -> 1 region.
        m(a, 0, b, 100, 16),
        m(a, 999, c, 999, 0),
        m(a, 16, b, 116, 32),
        m(a, 48, b, 148, 8),
        // Non-contiguous same pair -> same batch, 2nd region.
        m(a, 256, b, 512, 64),
        // Different pair -> new batch, never reordered.
        m(b, 0, c, 0, 128),
        // Back to (a, b) -> new batch after (b, c).
        m(a, 320, b, 576, 32),
    ];
    let refs: Vec<&MemoryCopy> = copies.iter().collect();
    let mut batches = Vec::new();
    crate::copy_memory::for_each_batch(&refs, |src, dst, regions| {
        batches.push((src, dst, regions.to_vec()));
    });
    assert_eq!(batches.len(), 3);
    assert_eq!((batches[0].0, batches[0].1), (a, b));
    assert_eq!(batches[0].2.len(), 2);
    assert_eq!(
        (batches[0].2[0].src_offset, batches[0].2[0].dst_offset, batches[0].2[0].size),
        (0, 100, 56)
    );
    assert_eq!(
        (batches[0].2[1].src_offset, batches[0].2[1].dst_offset, batches[0].2[1].size),
        (256, 512, 64)
    );
    assert_eq!((batches[1].0, batches[1].1), (b, c));
    assert_eq!(batches[1].2.len(), 1);
    assert_eq!(batches[1].2[0].size, 128);
    assert_eq!((batches[2].0, batches[2].1), (a, b));
    assert_eq!(batches[2].2.len(), 1);
    assert_eq!(
        (batches[2].2[0].src_offset, batches[2].2[0].dst_offset, batches[2].2[0].size),
        (320, 576, 32)
    );
}

#[test]
fn for_each_batch_splits_overlapping_self_copies() {
    use ash::vk::Handle as _;
    let buf = vk::Buffer::from_raw(7);
    let m = |src_offset, dst_offset, size| MemoryCopy {
        src: buf,
        src_offset,
        dst: buf,
        dst_offset,
        size,
        note: 0,
    };
    // Self-copy `0->8 (8)` then `8->16 (8)` must NOT coalesce or share a call.
    let overlapping = [m(0, 8, 8), m(8, 16, 8)];
    let refs: Vec<&MemoryCopy> = overlapping.iter().collect();
    let mut batches = Vec::new();
    crate::copy_memory::for_each_batch(&refs, |src, dst, regions| {
        batches.push((src, dst, regions.to_vec()));
    });
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].2[0].size, 8);
    assert_eq!(batches[1].2[0].size, 8);

    // Disjoint contiguous self-copy `0->100 (8)` + `8->108 (8)` DOES coalesce.
    let disjoint = [m(0, 100, 8), m(8, 108, 8)];
    let refs: Vec<&MemoryCopy> = disjoint.iter().collect();
    batches.clear();
    crate::copy_memory::for_each_batch(&refs, |src, dst, regions| {
        batches.push((src, dst, regions.to_vec()));
    });
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].2.len(), 1);
    assert_eq!(batches[0].2[0].size, 16);
}

