//! G5: a block-compressed image made with `BLOCK_TEXEL_VIEW_COMPATIBLE |
//! EXTENDED_USAGE`, a compute shader that writes known blocks through an
//! `R32G32B32A32_UINT` (BC7) or `R32G32_UINT` (BC1) storage view of every mip,
//! then the compressed view sampled and the image copied back, byte for byte.

use ash::vk;

use super::g5_blocks::{READER, bc1_colour, bc1_solid, bc7_colour, bc7_solid, writer};
use super::{Gate, glsl, link, say};

pub(super) const MIPS: usize = 3;
/// Texel size of mip 0 (a square); each mip halves it.
pub(super) const SIDE: u32 = 64;

/// One block format under test.
struct Case {
    name: &'static str,
    format: vk::Format,
    view_format: vk::Format,
    glsl_format: &'static str,
    block_bytes: usize,
    /// The words of the block at `(mip, bx, by)` and the packed RGBA8 it decodes to.
    block: fn(u32, u32, u32) -> (Vec<u32>, u32),
}

pub(super) fn bc7_block(mip: u32, bx: u32, by: u32) -> (Vec<u32>, u32) {
    let r = (bx * 7 + by * 3 + mip * 11 + 1) & 127;
    let g = (bx * 5 + by * 11 + mip * 3 + 17) & 127;
    let b = (bx * 13 + by * 2 + mip * 5 + 33) & 127;
    let a = 0x40 + ((bx + by + mip) & 31);
    let p = (bx + by + mip) & 1;
    (bc7_solid(r, g, b, a, p).to_vec(), bc7_colour(r, g, b, a, p))
}

pub(super) fn bc1_block(mip: u32, bx: u32, by: u32) -> (Vec<u32>, u32) {
    let c = (((bx * 2 + mip) & 31) << 11)
        | (((by * 4 + bx + mip * 9) & 63) << 5)
        | ((bx + by * 3 + mip * 5) & 31);
    (bc1_solid(c).to_vec(), bc1_colour(c))
}

pub(super) fn blocks_at(mip: usize) -> u32 {
    (SIDE >> mip) / 4
}

pub(super) fn mip_base(mip: usize) -> u32 {
    (0..mip).map(|m| blocks_at(m) * blocks_at(m)).sum()
}

fn view(
    g: &Gate,
    image: vk::Image,
    format: vk::Format,
    base: u32,
    levels: u32,
    usage: vk::ImageUsageFlags,
) -> vk::ImageView {
    let mut usage_info = vk::ImageViewUsageCreateInfo::default().usage(usage);
    let mut info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(base)
                .level_count(levels)
                .layer_count(1),
        );
    let mut tail = std::ptr::null_mut();
    link(&mut tail, &mut usage_info);
    info.p_next = tail;
    // SAFETY: a valid create info on a live device, the usage node is a local.
    unsafe { g.device.create_image_view(&info, None) }.expect("image view")
}

fn set_layout(g: &Gate, first: vk::DescriptorType) -> vk::DescriptorSetLayout {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(first)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    // SAFETY: a valid create info on a live device.
    unsafe { g.device.create_descriptor_set_layout(&info, None) }.expect("set layout")
}

fn run(g: &Gate, c: &Case) -> Result<String, String> {
    let usage = vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::STORAGE
        | vk::ImageUsageFlags::TRANSFER_SRC;
    let flags = vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE
        | vk::ImageCreateFlags::MUTABLE_FORMAT
        | vk::ImageCreateFlags::EXTENDED_USAGE;
    let info = vk::ImageCreateInfo::default()
        .flags(flags)
        .image_type(vk::ImageType::TYPE_2D)
        .format(c.format)
        .extent(vk::Extent3D {
            width: SIDE,
            height: SIDE,
            depth: 1,
        })
        .mip_levels(MIPS as u32)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .usage(usage);
    // SAFETY: a valid create info on a live device; everything below is freed at the end.
    let image =
        unsafe { g.device.create_image(&info, None) }.map_err(|e| format!("create_image: {e}"))?;
    // SAFETY: as above.
    let (memory, size) = unsafe {
        let req = g.device.get_image_memory_requirements(image);
        let ty = g
            .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .expect("type");
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty);
        let memory = g
            .device
            .allocate_memory(&alloc, None)
            .expect("image memory");
        g.device.bind_image_memory(image, memory, 0).expect("bind");
        (memory, req.size)
    };

    let total: u32 = (0..MIPS).map(|m| blocks_at(m) * blocks_at(m)).sum();
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let (blocks_b, blocks_m) = g.buffer_with_memory(u64::from(total) * 16, storage, host);
    let (out_b, out_m) = g.buffer_with_memory(u64::from(total) * 4, storage, host);
    let copy_bytes = u64::from(total) * c.block_bytes as u64;
    let (copy_b, copy_m) =
        g.buffer_with_memory(copy_bytes, vk::BufferUsageFlags::TRANSFER_DST, host);
    let mut expect_words = Vec::new();
    let mut expect_colour = Vec::new();
    // SAFETY: the mappings are exactly the sizes the buffers were made with.
    let (outp, copyp) = unsafe {
        let bp = g
            .device
            .map_memory(blocks_m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            .unwrap()
            .cast::<u32>();
        for m in 0..MIPS {
            for by in 0..blocks_at(m) {
                for bx in 0..blocks_at(m) {
                    let (words, colour) = (c.block)(m as u32, bx, by);
                    let slot = (mip_base(m) + by * blocks_at(m) + bx) as usize;
                    for k in 0..4 {
                        bp.add(slot * 4 + k)
                            .write(words.get(k).copied().unwrap_or(0));
                    }
                    expect_words.extend_from_slice(&words);
                    expect_colour.push(colour);
                }
            }
        }
        g.device.unmap_memory(blocks_m);
        let op = g
            .device
            .map_memory(out_m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            .unwrap()
            .cast::<u32>();
        for i in 0..total as usize {
            op.add(i).write(0xDEAD_BEEF);
        }
        let cp = g
            .device
            .map_memory(copy_m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            .unwrap()
            .cast::<u8>();
        std::ptr::write_bytes(cp, 0xCD, copy_bytes as usize);
        (op, cp)
    };

    let w_spv = glsl(&writer(c.glsl_format), "comp").ok_or("no glslangValidator")?;
    let r_spv = glsl(READER, "comp").ok_or("no glslangValidator")?;
    let w_layout = set_layout(g, vk::DescriptorType::STORAGE_IMAGE);
    let r_layout = set_layout(g, vk::DescriptorType::COMBINED_IMAGE_SAMPLER);
    let (w_pipe, w_pl) = g.compute(&w_spv, 16, &[w_layout], None);
    let (r_pipe, r_pl) = g.compute(&r_spv, 16, &[r_layout], None);
    let sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(MIPS as u32),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(MIPS as u32 + 1),
    ];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(MIPS as u32 + 1)
        .pool_sizes(&sizes);
    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .max_lod(MIPS as f32);
    // SAFETY: valid create infos on a live device.
    let (pool, sampler) = unsafe {
        (
            g.device
                .create_descriptor_pool(&pool_info, None)
                .expect("pool"),
            g.device
                .create_sampler(&sampler_info, None)
                .expect("sampler"),
        )
    };
    let mut layouts = vec![w_layout; MIPS];
    layouts.push(r_layout);
    let alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    // SAFETY: the pool has room for exactly these sets.
    let sets = unsafe { g.device.allocate_descriptor_sets(&alloc) }.expect("sets");
    let storage_views: Vec<_> = (0..MIPS as u32)
        .map(|m| view(g, image, c.view_format, m, 1, vk::ImageUsageFlags::STORAGE))
        .collect();
    let sampled = view(
        g,
        image,
        c.format,
        0,
        MIPS as u32,
        vk::ImageUsageFlags::SAMPLED,
    );
    let blocks_info = [vk::DescriptorBufferInfo::default()
        .buffer(blocks_b)
        .range(vk::WHOLE_SIZE)];
    let out_info = [vk::DescriptorBufferInfo::default()
        .buffer(out_b)
        .range(vk::WHOLE_SIZE)];
    let store_infos: Vec<_> = storage_views
        .iter()
        .map(|v| {
            [vk::DescriptorImageInfo::default()
                .image_view(*v)
                .image_layout(vk::ImageLayout::GENERAL)]
        })
        .collect();
    let sample_info = [vk::DescriptorImageInfo::default()
        .sampler(sampler)
        .image_view(sampled)
        .image_layout(vk::ImageLayout::GENERAL)];
    let mut writes = Vec::new();
    for m in 0..MIPS {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(sets[m])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&store_infos[m]),
        );
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(sets[m])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&blocks_info),
        );
    }
    writes.push(
        vk::WriteDescriptorSet::default()
            .dst_set(sets[MIPS])
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&sample_info),
    );
    writes.push(
        vk::WriteDescriptorSet::default()
            .dst_set(sets[MIPS])
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&out_info),
    );
    // SAFETY: every write names live objects and sets of this device.
    unsafe { g.device.update_descriptor_sets(&writes, &[]) };

    let took = g
        .submit_wait(|cb| {
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(MIPS as u32)
                .layer_count(1);
            let to_general = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .dst_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ)
                .image(image)
                .subresource_range(range)];
            let mem = |s, d| {
                [vk::MemoryBarrier::default()
                    .src_access_mask(s)
                    .dst_access_mask(d)]
            };
            let push = |layout, m: usize, lod: u32| {
                let w = blocks_at(m);
                let mut bytes = [0_u8; 16];
                for (i, v) in [w, w, mip_base(m), lod].iter().enumerate() {
                    bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
                // SAFETY: recording into the command buffer being built.
                unsafe {
                    g.device.cmd_push_constants(
                        cb,
                        layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        &bytes,
                    )
                };
            };
            // SAFETY: recording into a command buffer of this device.
            unsafe {
                g.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_general,
                );
                g.device
                    .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, w_pipe);
                for (m, &set) in sets.iter().enumerate().take(MIPS) {
                    g.device.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        w_pl,
                        0,
                        &[set],
                        &[],
                    );
                    push(w_pl, m, 0);
                    g.device.cmd_dispatch(
                        cb,
                        blocks_at(m).div_ceil(8),
                        blocks_at(m).div_ceil(8),
                        1,
                    );
                }
                g.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &mem(
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
                    ),
                    &[],
                    &[],
                );
                g.device
                    .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, r_pipe);
                g.device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    r_pl,
                    0,
                    &[sets[MIPS]],
                    &[],
                );
                for m in 0..MIPS {
                    push(r_pl, m, m as u32);
                    g.device.cmd_dispatch(
                        cb,
                        blocks_at(m).div_ceil(8),
                        blocks_at(m).div_ceil(8),
                        1,
                    );
                }
                for m in 0..MIPS {
                    let side = SIDE >> m;
                    let region = vk::BufferImageCopy::default()
                        .buffer_offset(u64::from(mip_base(m)) * c.block_bytes as u64)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .mip_level(m as u32)
                                .layer_count(1),
                        )
                        .image_extent(vk::Extent3D {
                            width: side,
                            height: side,
                            depth: 1,
                        });
                    g.device.cmd_copy_image_to_buffer(
                        cb,
                        image,
                        vk::ImageLayout::GENERAL,
                        copy_b,
                        &[region],
                    );
                }
                g.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &mem(
                        vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::HOST_READ,
                    ),
                    &[],
                    &[],
                );
            }
        })
        .map_err(|e| format!("submit: {e}"))?;

    // SAFETY: the submission finished; the mappings cover these reads.
    let (bad_sample, bad_bytes, first) = unsafe {
        let mut bad_sample = 0;
        let mut first = String::new();
        for (i, want) in expect_colour.iter().enumerate() {
            let got = outp.add(i).read();
            if got != *want {
                bad_sample += 1;
                if first.is_empty() {
                    first = format!("sample {i}: got {got:#010x} want {want:#010x}");
                }
            }
        }
        let mut bad_bytes = 0;
        for (i, want) in expect_words.iter().enumerate() {
            let got = copyp.cast::<u32>().add(i).read_unaligned();
            if got != *want {
                bad_bytes += 1;
                if first.is_empty() {
                    first = format!("copy word {i}: got {got:#010x} want {want:#010x}");
                }
            }
        }
        (bad_sample, bad_bytes, first)
    };
    // SAFETY: the GPU is idle.
    unsafe {
        for v in storage_views {
            g.device.destroy_image_view(v, None);
        }
        g.device.destroy_image_view(sampled, None);
        g.device.destroy_sampler(sampler, None);
        g.device.destroy_descriptor_pool(pool, None);
        g.device.destroy_pipeline(w_pipe, None);
        g.device.destroy_pipeline(r_pipe, None);
        g.device.destroy_pipeline_layout(w_pl, None);
        g.device.destroy_pipeline_layout(r_pl, None);
        g.device.destroy_descriptor_set_layout(w_layout, None);
        g.device.destroy_descriptor_set_layout(r_layout, None);
        for (b, m) in [(blocks_b, blocks_m), (out_b, out_m), (copy_b, copy_m)] {
            g.device.destroy_buffer(b, None);
            g.device.free_memory(m, None);
        }
        g.device.destroy_image(image, None);
        g.device.free_memory(memory, None);
    }
    let summary = format!(
        "{}: {total} blocks over {MIPS} mips, image {size} B, {took:?}; sampled {} of {total} wrong, copied bytes {} of {} words wrong",
        c.name,
        bad_sample,
        bad_bytes,
        expect_words.len()
    );
    if bad_sample == 0 && bad_bytes == 0 {
        Ok(summary)
    } else {
        Err(format!("{summary} ({first})"))
    }
}

#[test]
fn g5_block_texel_views() {
    let Some(g) = Gate::open("G5", &[]) else {
        return;
    };
    if std::process::Command::new("glslangValidator")
        .arg("--version")
        .output()
        .is_err()
    {
        say("G5", "SKIP", "no glslangValidator on PATH");
        return;
    }
    let cases = [
        Case {
            name: "BC7 via R32G32B32A32_UINT",
            format: vk::Format::BC7_UNORM_BLOCK,
            view_format: vk::Format::R32G32B32A32_UINT,
            glsl_format: "rgba32ui",
            block_bytes: 16,
            block: bc7_block,
        },
        Case {
            name: "BC1 via R32G32_UINT",
            format: vk::Format::BC1_RGBA_UNORM_BLOCK,
            view_format: vk::Format::R32G32_UINT,
            glsl_format: "rg32ui",
            block_bytes: 8,
            block: bc1_block,
        },
    ];
    let results: Vec<Result<String, String>> = cases.iter().map(|c| run(&g, c)).collect();
    let ok = results.iter().all(Result::is_ok);
    let text: Vec<String> = results
        .into_iter()
        .map(|r| r.unwrap_or_else(|e| format!("FAILED {e}")))
        .collect();
    say("G5", if ok { "PASS" } else { "FAIL" }, &text.join(" | "));
    assert!(ok, "G5: {text:?}");
}
