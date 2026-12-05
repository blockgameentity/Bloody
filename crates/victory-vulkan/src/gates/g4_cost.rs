//! G4's cost of writing a descriptor: `vkWriteResourceDescriptorsEXT` with no
//! GPU work, into the mapped (resizable-BAR) heap and into plain RAM, one per
//! call and in batches.

use std::time::Instant;

use ash::ext::descriptor_heap as ext;
use ash::vk;

use super::Gate;
use super::g4_heap::{Heap, Limits, buffer_resource, image_resource, make_image, range, view_info};

/// First index of the measured region, far from the ones the shader reads.
const FIRST: u64 = 400_000;
const COUNT: usize = 65_536;

/// Nanoseconds per descriptor for `kind`, written one by one or in batches of
/// 1024, at 32-byte spacing from `base`.
fn time(
    dev: &ext::Device,
    base: *mut u8,
    resources: &[vk::ResourceDescriptorInfoEXT<'_>],
    size: u64,
    batch: usize,
) -> f64 {
    let dests: Vec<_> = (0..COUNT)
        // SAFETY: inside the region the caller sized for `COUNT` 32-byte slots.
        .map(|i| range(unsafe { base.add(i * 32) }, size))
        .collect();
    let start = Instant::now();
    for (r, d) in resources.chunks(batch).zip(dests.chunks(batch)) {
        // SAFETY: every destination is inside the caller's mapped or RAM region.
        unsafe { dev.write_resource_descriptors(r, d) }.expect("write descriptors");
    }
    start.elapsed().as_nanos() as f64 / COUNT as f64
}

/// A one-line summary of the measurements, for the gate's verdict.
pub fn measure(g: &Gate, dev: &ext::Device, lim: &Limits, heap: &Heap) -> String {
    let (image, memory) = make_image(g, 0);
    let view = view_info(image);
    let info = vk::ImageDescriptorInfoEXT::default()
        .view(&view)
        .layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let (sbuf, smem) = g.buffer_with_memory(
        4096,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        vk::MemoryPropertyFlags::HOST_VISIBLE,
    );
    let span = vk::DeviceAddressRangeKHR {
        address: g.address(sbuf),
        size: 4096,
    };
    let images: Vec<_> = (0..COUNT)
        .map(|_| image_resource(&info, vk::DescriptorType::SAMPLED_IMAGE))
        .collect();
    let buffers: Vec<_> = (0..COUNT).map(|_| buffer_resource(&span)).collect();
    // SAFETY: region well inside the heap's user range (checked by the caller's sizes).
    let bar = unsafe { heap.ptr.add((FIRST * 32) as usize) };
    assert!(((FIRST as usize + COUNT) * 32) as u64 <= heap.reserved_offset);
    let mut ram = vec![0_u8; COUNT * 32 + 64];
    let ram_ptr = ram.as_mut_ptr().wrapping_add(ram.as_ptr().align_offset(64));
    let mut out = Vec::new();
    for (name, base) in [("BAR", bar), ("RAM", ram_ptr)] {
        for (kind, res, size) in [
            ("image", &images, lim.image_size),
            ("buffer", &buffers, lim.buffer_size),
        ] {
            let single = time(dev, base, res, size, 1);
            let batched = time(dev, base, res, size, 1024);
            out.push(format!(
                "{kind}->{name} {single:.0} ns single / {batched:.0} ns batched"
            ));
        }
    }
    // SAFETY: the GPU never used this image.
    unsafe {
        g.device.destroy_buffer(sbuf, None);
        g.device.free_memory(smem, None);
        g.device.destroy_image(image, None);
        g.device.free_memory(memory, None);
    }
    out.join(", ")
}
