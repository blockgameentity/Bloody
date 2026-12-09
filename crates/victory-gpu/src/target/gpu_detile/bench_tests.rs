//! Device bench + byte-exactness check of the GPU detile path without the
//! title (`VICTORY_GATES=DETILE`, run through `scripts/gpu`): detiles
//! synthetic textures at real layouts on N threads and compares every Nth
//! result with the CPU detile. Env: `VICTORY_DETILE_BATCH`,
//! `VICTORY_DETILE_PUSH` pick the path; `DETILE_N` the texture count.

use std::time::Instant;

use ash::vk;
use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
use victory_vulkan::image::{Description, Image};

use super::*;

struct Buf {
    buf: vk::Buffer,
    ptr: *mut u8,
    bda: u64,
}

// SAFETY: a mapped host buffer, only read by the test thread after the device idles.
unsafe impl Sync for Buf {}
unsafe impl Send for Buf {}

fn host_buffer(device: &victory_vulkan::device::Device, size: u64, usage: vk::BufferUsageFlags) -> Buf {
    let dev = device.device();
    let info = vk::BufferCreateInfo::default().size(size).usage(usage);
    // SAFETY: plain buffer on a live device.
    let buf = unsafe { dev.create_buffer(&info, None) }.unwrap();
    let req = unsafe { dev.get_buffer_memory_requirements(buf) };
    let props = unsafe { device.instance().get_physical_device_memory_properties(device.physical()) };
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let ty = (0..props.memory_type_count)
        .find(|&i| req.memory_type_bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(want))
        .unwrap();
    let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
    alloc.p_next = std::ptr::from_mut(&mut flags).cast();
    let mem = unsafe { dev.allocate_memory(&alloc, None) }.unwrap();
    unsafe { dev.bind_buffer_memory(buf, mem, 0) }.unwrap();
    let ptr = unsafe { dev.map_memory(mem, 0, size, vk::MemoryMapFlags::empty()) }.unwrap().cast::<u8>();
    let bda = unsafe { dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
    Buf { buf, ptr, bda }
}

fn cpu_seconds() -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: valid out pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

struct Class {
    name: &'static str,
    dxgi: u32,
    side: u32,
    mips: u32,
    swizzle: Swizzle,
}

#[test]
fn gpu_detile_bench_and_exactness() {
    if !std::env::var("VICTORY_GATES").is_ok_and(|v| v == "all" || v.split(',').any(|w| w == "DETILE")) {
        eprintln!("DETILE SKIP: opt-in VICTORY_GATES=DETILE");
        return;
    }
    let device = match victory_vulkan::device::create(c"detile-bench", &[]) {
        Ok(Some(d)) => d,
        _ => {
            eprintln!("DETILE SKIP: no device");
            return;
        }
    };
    let total: usize = std::env::var("DETILE_N").ok().and_then(|v| v.parse().ok()).unwrap_or(2000);
    let classes = [
        Class { name: "BC7 512 64KB_S", dxgi: 98, side: 512, mips: 10, swizzle: Swizzle::SW_64KB_S },
        Class { name: "BC1 1024 64KB_S", dxgi: 71, side: 1024, mips: 11, swizzle: Swizzle::SW_64KB_S },
        Class { name: "RGBA8 256 4KB_S", dxgi: 28, side: 256, mips: 9, swizzle: Swizzle::SW_4KB_S },
    ];
    let shaders = shaders();
    struct Made {
        class: usize,
        image: Image,
    }
    let mut sources = Vec::new();
    let mut layouts = Vec::new();
    let mut tables = Vec::new();
    for c in &classes {
        let tex = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: c.side,
            height: c.side,
            depth_or_array: 1,
            mips: c.mips,
            format: c.dxgi,
            samples: 1,
            swizzle: c.swizzle,
        })
        .unwrap();
        let size = tex.size;
        let src = host_buffer(
            &device,
            size,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        );
        let mut x = 0x9e3779b97f4a7c15u64 ^ u64::from(c.dxgi);
        let bytes: Vec<u8> = (0..size)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 24) as u8
            })
            .collect();
        // SAFETY: the mapping is `size` bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), src.ptr, size as usize) };
        let layout = &tex.planes[0].layout;
        let t = layout.pattern_tables();
        let bw = layout.block[0].max(1) as usize;
        let bh = layout.block[1].max(1) as usize;
        let mut words = t[0][..bw].to_vec();
        words.extend_from_slice(&t[1][..bh]);
        let tbda = victory_vulkan::detile::upload_pattern_table(&device, shaders, &words).unwrap();
        sources.push((src, bytes));
        tables.push(tbda);
        layouts.push(tex);
    }
    let mut made = Vec::new();
    for i in 0..total {
        let k = i % classes.len();
        let c = &classes[k];
        let vk_fmt = victory_vulkan::format::from_console(c.dxgi).unwrap();
        let mut d = Description::sampled_2d(vk_fmt, c.side, c.side).with_block_view();
        d.mips = c.mips;
        made.push(Made { class: k, image: Image::new(&device, d).unwrap() });
    }
    let run_one = |m: &Made| {
        let c = &classes[m.class];
        let tex = &layouts[m.class];
        let layout = &tex.planes[0].layout;
        let d = m.image.description();
        let vf = victory_vulkan::image::detile_view_format(d.format).unwrap();
        let t = layout.pattern_tables();
        let mut dispatches = Vec::new();
        for mip in 0..c.mips {
            let p = layout.detile_params(mip, 0).unwrap();
            let push = PushParams::from_detile(sources[m.class].0.bda, tables[m.class], &p, t, false, 0);
            let mut push_bytes = [0u8; victory_vulkan::detile::PUSH_BYTES];
            push_bytes.copy_from_slice(bytemuck::bytes_of(&push));
            dispatches.push(victory_vulkan::detile::DetileDispatch {
                mip,
                layer: 0,
                width_blocks: p.width,
                height_blocks: p.height,
                push_bytes,
            });
        }
        victory_vulkan::detile::run_detile(&device, &m.image, vf, shaders, &dispatches, &[], None).unwrap();
    };
    // Warm the runner (pipelines) outside the timing.
    run_one(&made[0]);
    let threads = 8;
    let next = std::sync::atomic::AtomicUsize::new(1);
    let (cpu0, t0) = (cpu_seconds(), Instant::now());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= made.len() {
                        break;
                    }
                    run_one(&made[i]);
                }
            });
        }
    });
    let submitted = t0.elapsed().as_secs_f64();
    let cpu_submit = cpu_seconds() - cpu0;
    // SAFETY: idle the device before reading back.
    unsafe { device.device().device_wait_idle() }.unwrap();
    let wall = t0.elapsed().as_secs_f64();
    let n = made.len() as f64;
    eprintln!(
        "DETILE RESULT batch={} push={} n={} threads={} submit_wall={:.3}s total_wall={:.3}s tex/s={:.0} cpu_ms/tex={:.3}",
        std::env::var("VICTORY_DETILE_BATCH").unwrap_or_else(|_| "64".into()),
        std::env::var("VICTORY_DETILE_PUSH").unwrap_or_else(|_| "1".into()),
        made.len(),
        threads,
        submitted,
        wall,
        n / wall,
        cpu_submit * 1e3 / n
    );
    // Exactness: first image of each class, then every 37th.
    let mut checked = 0;
    let mut bad = 0;
    for (i, m) in made.iter().enumerate() {
        if i >= 3 && i % 37 != 0 {
            continue;
        }
        checked += 1;
        let c = &classes[m.class];
        let tex = &layouts[m.class];
        let layout = &tex.planes[0].layout;
        let n = layout.desc.element_bytes as usize;
        let mut want = Vec::new();
        let mut regions = Vec::new();
        for mip in 0..c.mips {
            let mp = layout.mips[mip as usize];
            let pitch = mp.width as usize * n;
            let mut out = vec![0u8; pitch * mp.height as usize];
            layout.detile(&sources[m.class].1, mip, 0, &mut out, pitch, 0).unwrap();
            let off = want.len().next_multiple_of(16);
            want.resize(off, 0);
            want.extend_from_slice(&out);
            let side = (c.side >> mip).max(1);
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(off as u64)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(mip)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D { width: side, height: side, depth: 1 }),
            );
        }
        let rb = host_buffer(&device, want.len() as u64, vk::BufferUsageFlags::TRANSFER_DST);
        let dev = device.device();
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(device.queue_family());
        let pool = unsafe { dev.create_command_pool(&pool_info, None) }.unwrap();
        let cb = unsafe {
            dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )
        }
        .unwrap()[0];
        let barrier = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(m.image.handle())
            .subresource_range(m.image.whole())];
        unsafe {
            dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
            dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&barrier));
            dev.cmd_copy_image_to_buffer(cb, m.image.handle(), vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb.buf, &regions);
            dev.end_command_buffer(cb).unwrap();
            let cbs = [cb];
            let info = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let _q = device.queue_access();
            dev.queue_submit(device.queue(), &info, vk::Fence::null()).unwrap();
            dev.device_wait_idle().unwrap();
        }
        // SAFETY: mapped for `want.len()` bytes and the device is idle.
        let got = unsafe { std::slice::from_raw_parts(rb.ptr, want.len()) };
        if got != want.as_slice() {
            bad += 1;
            let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap();
            eprintln!("DETILE MISMATCH image {i} class {} first diff at byte {at}", c.name);
        }
        unsafe { dev.destroy_command_pool(pool, None) };
    }
    eprintln!("DETILE EXACT checked={checked} mismatched={bad}");
    assert_eq!(bad, 0);
}
