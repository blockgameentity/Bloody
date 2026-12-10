//! G4: `VK_EXT_descriptor_heap`. An image descriptor, a sampler descriptor and
//! buffer descriptors (a device address range, no `VkBuffer` in the
//! descriptor) are written at chosen heap indices; a compute shader reaches
//! them through `ResourceHeapEXT` / `SamplerHeapEXT` and fetches, samples,
//! loads and stores. Run once with the driver's own descriptor size as the
//! array stride and once with the title's constant 32 bytes for every kind.

use std::marker::PhantomData;

use ash::ext::descriptor_heap as ext;
use ash::vk;

use super::g4_shader::{self, OUT_WORDS, Stride};
use super::{Gate, link, say};

pub(super) const IMG_A: u32 = 2;
pub(super) const SMP: u32 = 3;
pub(super) const BUF_IN: u32 = 100_000;
pub(super) const BUF_OUT: u32 = 100_001;
/// The highest descriptor index the title writes (`PLAN.md` Q5).
pub(super) const TITLE_HIGHEST: u32 = 341_410;
/// The title's heap: 1,245,184 descriptors of 32 bytes.
pub(super) const TITLE_COUNT: u64 = 1_245_184;
pub(super) const MAGIC: u32 = 0xCAFE_F00D;

/// The limits G4 reads (`VkPhysicalDeviceDescriptorHeapPropertiesEXT`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Limits {
    pub sampler_heap_alignment: u64,
    pub resource_heap_alignment: u64,
    pub max_sampler_heap: u64,
    pub max_resource_heap: u64,
    pub min_sampler_reserved: u64,
    pub min_resource_reserved: u64,
    pub sampler_size: u64,
    pub image_size: u64,
    pub buffer_size: u64,
    pub image_align: u64,
    pub buffer_align: u64,
    pub max_push: u64,
}

pub(super) fn limits(g: &Gate) -> Limits {
    let mut p = vk::PhysicalDeviceDescriptorHeapPropertiesEXT::default();
    let mut q = vk::PhysicalDeviceProperties2::default();
    q.p_next = std::ptr::from_mut(&mut p).cast();
    // SAFETY: locals outlive the call.
    unsafe {
        g.instance
            .get_physical_device_properties2(g.physical, &mut q)
    };
    Limits {
        sampler_heap_alignment: p.sampler_heap_alignment,
        resource_heap_alignment: p.resource_heap_alignment,
        max_sampler_heap: p.max_sampler_heap_size,
        max_resource_heap: p.max_resource_heap_size,
        min_sampler_reserved: p.min_sampler_heap_reserved_range,
        min_resource_reserved: p.min_resource_heap_reserved_range,
        sampler_size: p.sampler_descriptor_size,
        image_size: p.image_descriptor_size,
        buffer_size: p.buffer_descriptor_size,
        image_align: p.image_descriptor_alignment,
        buffer_align: p.buffer_descriptor_alignment,
        max_push: p.max_push_data_size,
    }
}

fn align_up(x: u64, a: u64) -> u64 {
    x.div_ceil(a.max(1)) * a.max(1)
}

/// A heap: a buffer of `size` bytes, mapped, with a reserved range at its end.
pub(super) struct Heap {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub ptr: *mut u8,
    pub address: u64,
    pub size: u64,
    pub reserved_offset: u64,
    pub reserved_size: u64,
}

impl Heap {
    pub fn new(g: &Gate, size: u64, reserved: u64, reserved_align: u64) -> Heap {
        let usage =
            vk::BufferUsageFlags::DESCRIPTOR_HEAP_EXT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let want = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let (buffer, memory) = g.buffer_with_memory(size, usage, want);
        // SAFETY: host-visible memory, mapped once for the heap's life.
        let ptr = unsafe {
            g.device
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .expect("map the heap")
        .cast::<u8>();
        let reserved_size = align_up(reserved, reserved_align);
        let reserved_offset =
            (size - reserved_size) / reserved_align.max(1) * reserved_align.max(1);
        Heap {
            buffer,
            memory,
            ptr,
            address: g.address(buffer),
            size,
            reserved_offset,
            reserved_size: size - reserved_offset,
        }
    }

    pub fn bind_info(&self) -> vk::BindHeapInfoEXT<'static> {
        vk::BindHeapInfoEXT::default()
            .heap_range(vk::DeviceAddressRangeKHR {
                address: self.address,
                size: self.size,
            })
            .reserved_range_offset(self.reserved_offset)
            .reserved_range_size(self.reserved_size)
    }

    pub fn free(&self, g: &Gate) {
        // SAFETY: the GPU is idle; the buffer and memory are ours.
        unsafe {
            g.device.unmap_memory(self.memory);
            g.device.destroy_buffer(self.buffer, None);
            g.device.free_memory(self.memory, None);
        }
    }
}

/// A 4x4 `R32_UINT` image whose texel (x, y) is `base + y * 4 + x`, sampled-only.
pub(super) fn make_image(g: &Gate, base: u32) -> (vk::Image, vk::DeviceMemory) {
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R32_UINT)
        .extent(vk::Extent3D {
            width: 4,
            height: 4,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST);
    // SAFETY: valid create infos on a live device; objects are kept by the caller.
    let (image, memory) = unsafe {
        let image = g.device.create_image(&info, None).expect("image");
        let req = g.device.get_image_memory_requirements(image);
        let ty = g
            .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .expect("device local type");
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty);
        let memory = g
            .device
            .allocate_memory(&alloc, None)
            .expect("image memory");
        g.device
            .bind_image_memory(image, memory, 0)
            .expect("bind image");
        (image, memory)
    };
    let (staging, smem) = g.buffer_with_memory(
        64,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    );
    // SAFETY: 64 mapped bytes of a host-visible allocation.
    unsafe {
        let p = g
            .device
            .map_memory(smem, 0, 64, vk::MemoryMapFlags::empty())
            .expect("map")
            .cast::<u32>();
        for i in 0..16 {
            p.add(i).write(base + i as u32);
        }
        g.device.unmap_memory(smem);
    }
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);
    let barrier = |from, to, src, dst| {
        vk::ImageMemoryBarrier::default()
            .old_layout(from)
            .new_layout(to)
            .src_access_mask(src)
            .dst_access_mask(dst)
            .image(image)
            .subresource_range(range)
    };
    g.submit_wait(|cb| {
        let region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: 4,
                height: 4,
                depth: 1,
            });
        // SAFETY: recording into a command buffer of this device.
        unsafe {
            let to_dst = [barrier(
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
            )];
            g.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_dst,
            );
            g.device.cmd_copy_buffer_to_image(
                cb,
                staging,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            let to_read = [barrier(
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
            )];
            g.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_read,
            );
        }
    })
    .expect("upload");
    // SAFETY: the upload finished.
    unsafe {
        g.device.destroy_buffer(staging, None);
        g.device.free_memory(smem, None);
    }
    (image, memory)
}

/// The view `image`'s descriptor is made from: a create info, not an object.
pub(super) fn view_info(image: vk::Image) -> vk::ImageViewCreateInfo<'static> {
    vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(vk::Format::R32_UINT)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
        )
}

pub(super) fn range(at: *mut u8, size: u64) -> vk::HostAddressRangeEXT<'static> {
    vk::HostAddressRangeEXT {
        address: at.cast(),
        size: size as usize,
        _marker: PhantomData,
    }
}

/// `info` as a sampled-image resource descriptor.
pub(super) fn image_resource<'a>(
    info: &'a vk::ImageDescriptorInfoEXT<'a>,
    ty: vk::DescriptorType,
) -> vk::ResourceDescriptorInfoEXT<'a> {
    let mut r = vk::ResourceDescriptorInfoEXT::default().ty(ty);
    r.data = vk::ResourceDescriptorDataEXT { p_image: info };
    r
}

/// `span` as a buffer resource descriptor.
pub(super) fn buffer_resource<'a>(
    span: &'a vk::DeviceAddressRangeKHR,
) -> vk::ResourceDescriptorInfoEXT<'a> {
    let mut r = vk::ResourceDescriptorInfoEXT::default().ty(vk::DescriptorType::STORAGE_BUFFER);
    r.data = vk::ResourceDescriptorDataEXT {
        p_address_range: span,
    };
    r
}

/// Heap, buffers and images of one run, and the pipeline.
fn run_once(
    g: &Gate,
    dev: &ext::Device,
    lim: &Limits,
    res: &Heap,
    smp: &Heap,
    stride: Stride,
    idx_b: u32,
    block: bool,
) -> Result<std::time::Duration, String> {
    let (stride_img, stride_smp, stride_buf) = match stride {
        Stride::SizeOf => (lim.image_size, lim.sampler_size, lim.buffer_size),
        Stride::Const32 => (32, 32, 32),
    };
    let (img_a, mem_a) = make_image(g, 0xA000);
    let (img_b, mem_b) = make_image(g, 0xB000);
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let (inb, inm) = g.buffer_with_memory(4096, usage, want);
    let (outb, outm) = g.buffer_with_memory(4096, usage, want);
    // SAFETY: 4096 mapped bytes each, host-coherent.
    let (inp, outp) = unsafe {
        (
            g.device
                .map_memory(inm, 0, 4096, vk::MemoryMapFlags::empty())
                .expect("map in")
                .cast::<u32>(),
            g.device
                .map_memory(outm, 0, 4096, vk::MemoryMapFlags::empty())
                .expect("map out")
                .cast::<u32>(),
        )
    };
    for i in 0..1024 {
        // SAFETY: inside the 4096-byte mappings.
        unsafe {
            inp.add(i).write(0x1234_5000 + i as u32);
            outp.add(i).write(0xFFFF_FFFF);
        }
    }

    // The descriptors: no VkImageView, no VkBuffer in any of them.
    let (va, vb) = (view_info(img_a), view_info(img_b));
    let (ia, ib) = (
        vk::ImageDescriptorInfoEXT::default()
            .view(&va)
            .layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        vk::ImageDescriptorInfoEXT::default()
            .view(&vb)
            .layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
    );
    let (in_span, out_span) = (
        vk::DeviceAddressRangeKHR {
            address: g.address(inb),
            size: 4096,
        },
        vk::DeviceAddressRangeKHR {
            address: g.address(outb),
            size: 4096,
        },
    );
    let at = |idx: u32, stride: u64| unsafe { res.ptr.add((idx as u64 * stride) as usize) };
    let resources = [
        image_resource(&ia, vk::DescriptorType::SAMPLED_IMAGE),
        image_resource(&ib, vk::DescriptorType::SAMPLED_IMAGE),
        buffer_resource(&in_span),
        buffer_resource(&out_span),
    ];
    let dests = [
        range(at(IMG_A, stride_img), lim.image_size),
        range(at(idx_b, stride_img), lim.image_size),
        range(at(BUF_IN, stride_buf), lim.buffer_size),
        range(at(BUF_OUT, stride_buf), lim.buffer_size),
    ];
    // SAFETY: the destinations are inside the mapped heap's user range.
    unsafe { dev.write_resource_descriptors(&resources, &dests) }
        .map_err(|e| format!("write resources: {e}"))?;
    let sampler = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
    let sdest = range(
        unsafe { smp.ptr.add((SMP as u64 * stride_smp) as usize) },
        lim.sampler_size,
    );
    // SAFETY: inside the mapped sampler heap's user range.
    unsafe { dev.write_sampler_descriptors(&[sampler], &[sdest]) }
        .map_err(|e| format!("write sampler: {e}"))?;

    let spv = g4_shader::assemble(&g4_shader::source_as(stride, block)).ok_or("spirv-as missing")?;
    let push_values = [IMG_A, idx_b, SMP, BUF_IN, BUF_OUT, 0_u32];
    let mut push = [0_u8; 24];
    for (i, v) in push_values.iter().enumerate() {
        push[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    // Block form: the six indices live in a storage buffer whose address is the
    // only push data (`PUSH_ADDRESS`), the way a translated block is reached.
    let (blkb, blkm) = g.buffer_with_memory(4096, usage, want);
    if block {
        // SAFETY: 4096 mapped bytes, host-coherent.
        unsafe {
            let p = g.device.map_memory(blkm, 0, 4096, vk::MemoryMapFlags::empty()).expect("map blk").cast::<u8>();
            std::ptr::copy_nonoverlapping(push.as_ptr(), p, 24);
        }
        push[..8].copy_from_slice(&g.address(blkb).to_le_bytes());
        push[8..].fill(0);
    }
    // SAFETY: a heap pipeline has no layout (flag in a flags2 node); the module
    // is only needed while the pipeline is made.
    let pipeline = unsafe {
        let module = g
            .device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv), None)
            .expect("module");
        if block {
            let made = crate::desc_heap::pipeline::make_raw(&g.device, module);
            g.device.destroy_shader_module(module, None);
            made?
        } else {
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let mut flags = vk::PipelineCreateFlags2CreateInfoKHR::default()
            .flags(vk::PipelineCreateFlags2KHR::DESCRIPTOR_HEAP_EXT);
        let mut info = vk::ComputePipelineCreateInfo::default().stage(stage);
        let mut tail = std::ptr::null_mut();
        link(&mut tail, &mut flags);
        info.p_next = tail;
        let made = g
            .device
            .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, e)| format!("create_compute_pipelines: {e}"));
        g.device.destroy_shader_module(module, None);
        made?[0]
        }
    };
    let took = g
        .submit_wait(|cb| {
            let push_info = vk::PushDataInfoEXT {
                offset: 0,
                data: vk::HostAddressRangeConstEXT {
                    address: push.as_ptr().cast(),
                    size: push.len(),
                    _marker: PhantomData,
                },
                ..Default::default()
            };
            // SAFETY: recording into a command buffer of this device.
            unsafe {
                g.device
                    .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                dev.cmd_bind_resource_heap(cb, &res.bind_info());
                dev.cmd_bind_sampler_heap(cb, &smp.bind_info());
                dev.cmd_push_data(cb, &push_info);
                g.device.cmd_dispatch(cb, 1, 1, 1);
            }
        })
        .map_err(|e| format!("submit: {e}"))?;

    let want = [
        0xA000 + 9,
        0xA000 + 9,
        0xB000 + 7,
        0x1234_5005,
        0x1234_5000 + 0x1234_5001,
        IMG_A,
        idx_b,
        MAGIC,
    ];
    let got: Vec<u32> = (0..OUT_WORDS)
        // SAFETY: inside the output mapping; the submission finished.
        .map(|i| unsafe { outp.add(i).read() })
        .collect();
    // SAFETY: the GPU is idle.
    unsafe {
        g.device.destroy_pipeline(pipeline, None);
        g.device.destroy_buffer(inb, None);
        g.device.destroy_buffer(outb, None);
        g.device.free_memory(inm, None);
        g.device.free_memory(outm, None);
        g.device.destroy_image(img_a, None);
        g.device.destroy_image(img_b, None);
        g.device.free_memory(mem_a, None);
        g.device.free_memory(mem_b, None);
    }
    let want = want.map(|w: u32| w);
    if got == want {
        Ok(took)
    } else {
        Err(format!(
            "{stride:?} idx_b {idx_b}: got {got:x?}, want {want:x?}"
        ))
    }
}

#[test]
fn g4_descriptor_heap() {
    let Some(g) = Gate::open(
        "G4",
        &[
            vk::EXT_DESCRIPTOR_HEAP_NAME,
            vk::KHR_SHADER_UNTYPED_POINTERS_NAME,
        ],
    ) else {
        return;
    };
    let mut feat = vk::PhysicalDeviceDescriptorHeapFeaturesEXT::default();
    let mut q = vk::PhysicalDeviceFeatures2::default();
    q.p_next = std::ptr::from_mut(&mut feat).cast();
    // SAFETY: locals outlive the call.
    unsafe { g.instance.get_physical_device_features2(g.physical, &mut q) };
    if feat.descriptor_heap != vk::TRUE {
        say("G4", "SKIP", "descriptorHeap is false");
        return;
    }
    if std::process::Command::new("spirv-as")
        .arg("--version")
        .output()
        .is_err()
    {
        say("G4", "SKIP", "no spirv-as on PATH");
        return;
    }
    let lim = limits(&g);
    let entry = crate::loader::entry().expect("loader");
    let dev = ext::Device::load(&g.instance, &g.device);
    let inst = ext::Instance::load(entry, &g.instance);
    let sizes: Vec<String> = [
        ("SAMPLER", vk::DescriptorType::SAMPLER),
        ("SAMPLED_IMAGE", vk::DescriptorType::SAMPLED_IMAGE),
        ("STORAGE_IMAGE", vk::DescriptorType::STORAGE_IMAGE),
        ("UNIFORM_BUFFER", vk::DescriptorType::UNIFORM_BUFFER),
        ("STORAGE_BUFFER", vk::DescriptorType::STORAGE_BUFFER),
        (
            "UNIFORM_TEXEL_BUFFER",
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        ),
    ]
    .iter()
    // SAFETY: a handle the instance listed.
    .map(|(n, t)| {
        format!("{n}={}", unsafe {
            inst.get_physical_device_descriptor_size(g.physical, *t)
        })
    })
    .collect();

    let res = Heap::new(&g, lim.max_resource_heap, lim.min_resource_reserved, 256);
    let smp = Heap::new(&g, lim.max_sampler_heap, lim.min_sampler_reserved, 256);
    let aligned = res.address.is_multiple_of(lim.resource_heap_alignment)
        && smp.address.is_multiple_of(lim.sampler_heap_alignment);
    let user32 = res.reserved_offset / 32;
    let user_last = (user32 - 1) as u32;
    let mut results = Vec::new();
    let mut failures = Vec::new();
    for (stride, idx_b) in [
        (Stride::SizeOf, TITLE_HIGHEST),
        (Stride::Const32, TITLE_HIGHEST),
        (Stride::Const32, user_last),
    ] {
        if stride == Stride::Const32
            && lim.image_size.max(lim.buffer_size).max(lim.sampler_size) > 32
        {
            results.push(format!(
                "{stride:?}@{idx_b} skipped: a descriptor is larger than 32 B"
            ));
            continue;
        }
        match run_once(&g, &dev, &lim, &res, &smp, stride, idx_b, false) {
            Ok(t) => results.push(format!("{stride:?}@{idx_b} ok {t:?}")),
            Err(e) => failures.push(e),
        }
    }
    // The block form (push-address mapping) must give the same eight words.
    if lim.image_size.max(lim.buffer_size).max(lim.sampler_size) <= 32 {
        match run_once(&g, &dev, &lim, &res, &smp, Stride::Const32, TITLE_HIGHEST, true) {
            Ok(t) => results.push(format!("block-push-address ok {t:?}")),
            Err(e) => failures.push(format!("block form: {e}")),
        }
    }
    let cost = super::g4_cost::measure(&g, &dev, &lim, &res);
    let ok = failures.is_empty() && aligned;
    say(
        "G4",
        if ok { "PASS" } else { "FAIL" },
        &format!(
            "limits {lim:?}; descriptor sizes [{}]; resource heap {:#x}+{:#x} reserved at {:#x} (+{:#x}), \
             user indices at 32 B = {user32} (title needs {TITLE_HIGHEST}+1 of {TITLE_COUNT}; whole heap needs \
             {} B, max {}); heap aligned {aligned}; runs [{}]; failures {failures:?}; write cost {cost}",
            sizes.join(", "),
            res.address,
            res.size,
            res.reserved_offset,
            res.reserved_size,
            TITLE_COUNT * 32,
            lim.max_resource_heap,
            results.join("; "),
        ),
    );
    res.free(&g);
    smp.free(&g);
    assert!(ok, "G4: {failures:?} aligned {aligned}");
}
