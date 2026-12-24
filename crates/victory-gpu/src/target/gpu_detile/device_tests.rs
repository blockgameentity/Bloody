//! Device tests of the two ways a detile reaches its image: storage views
//! (old) and the scratch buffer plus `vkCmdCopyBufferToImage` (new). Same
//! source bytes, same dispatches, the images read back byte for byte.
//!
//! Opt-in (they drive the GPU): `scripts/gpu env VICTORY_DETILE_DEVICE_TEST=1
//! VICTORY_GATES=DETILE cargo nextest run -p victory-gpu detile_device --no-capture`.

use std::time::{Duration, Instant};

use ash::vk;
use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
use victory_vulkan::detile::{self, DetileDispatch};
use victory_vulkan::device::Device;
use victory_vulkan::image::{Description, Image};

use super::{PAGE_BYTES, PushParams, shaders};

fn opted_in() -> bool {
    std::env::var("VICTORY_DETILE_DEVICE_TEST").is_ok_and(|v| v == "1")
}

/// A host-visible buffer with a device address.
struct Host {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    bda: u64,
    size: usize,
}

impl Host {
    fn new(device: &Device, size: u64, usage: vk::BufferUsageFlags) -> Host {
        let dev = device.device();
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let props = device.memory_properties();
        let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        // SAFETY: valid create and allocate infos; the mapping covers the whole
        // allocation and lives until `drop`.
        unsafe {
            let buffer = dev.create_buffer(&info, None).expect("buffer");
            let req = dev.get_buffer_memory_requirements(buffer);
            let index = (0..props.memory_type_count)
                .find(|&i| {
                    req.memory_type_bits & (1 << i) != 0
                        && props.memory_types[i as usize].property_flags.contains(wanted)
                })
                .expect("host memory type");
            let mut flags =
                vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut ai = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(index);
            ai.p_next = std::ptr::from_mut(&mut flags).cast();
            let memory = dev.allocate_memory(&ai, None).expect("memory");
            dev.bind_buffer_memory(buffer, memory, 0).expect("bind");
            let ptr = dev
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .expect("map")
                .cast();
            let bda = dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            Host { buffer, memory, ptr, bda, size: size as usize }
        }
    }

    #[allow(clippy::mut_from_ref)]
    fn bytes(&self) -> &mut [u8] {
        // SAFETY: `ptr` maps `size` bytes; the test touches it only while the
        // GPU is idle on it.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) }
    }

    fn free(self, device: &Device) {
        // SAFETY: every submission using it was waited for.
        unsafe {
            device.device().destroy_buffer(self.buffer, None);
            device.device().free_memory(self.memory, None);
        }
    }
}

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    dxgi: u32,
    width: u32,
    height: u32,
    mips: u32,
    layers: u32,
    swizzle: Swizzle,
    scattered: bool,
}

impl Case {
    fn block(&self) -> u32 {
        if matches!(self.dxgi, 71 | 77 | 98) { 4 } else { 1 }
    }
}

const fn case(name: &'static str, dxgi: u32, width: u32, height: u32, mips: u32, layers: u32, swizzle: Swizzle) -> Case {
    Case { name, dxgi, width, height, mips, layers, swizzle, scattered: false }
}

const CASES: [Case; 14] = [
    case("BC1", 71, 140, 76, 8, 3, Swizzle::SW_4KB_S),
    case("BC1 square", 71, 512, 512, 10, 1, Swizzle::SW_64KB_S),
    case("BC3", 77, 132, 68, 8, 2, Swizzle::SW_4KB_S),
    case("BC7", 98, 260, 132, 9, 2, Swizzle::SW_64KB_S),
    case("BC7 linear", 98, 100, 60, 7, 1, Swizzle::LINEAR),
    case("RGBA8", 28, 131, 67, 8, 3, Swizzle::SW_4KB_S),
    case("RGBA8 linear", 28, 77, 33, 7, 2, Swizzle::LINEAR),
    case("R8", 61, 131, 67, 8, 3, Swizzle::SW_4KB_S),
    case("R8 linear", 61, 37, 19, 6, 1, Swizzle::LINEAR),
    case("RG16F", 34, 99, 45, 7, 2, Swizzle::SW_4KB_S),
    case("RGBA16F", 10, 131, 67, 8, 2, Swizzle::SW_64KB_S),
    Case { scattered: true, ..case("BC7 scattered", 98, 1024, 512, 11, 2, Swizzle::SW_64KB_S) },
    Case { scattered: true, ..case("R8 scattered", 61, 600, 300, 10, 2, Swizzle::SW_4KB_S) },
    Case { scattered: true, ..case("RGBA16F scattered", 10, 300, 200, 9, 1, Swizzle::SW_64KB_S) },
];

/// What one texture's detile needs, whichever path takes it.
struct Prepared {
    format: vk::Format,
    view: vk::Format,
    dispatches: Vec<DetileDispatch>,
    page_bdas: Vec<u64>,
    source: Host,
}

fn fill(bytes: &mut [u8], seed: u64) {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    for chunk in bytes.chunks_mut(8) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        chunk.copy_from_slice(&s.to_le_bytes()[..chunk.len()]);
    }
}

fn prepare(device: &Device, c: &Case) -> Prepared {
    let format = victory_vulkan::format::from_console(c.dxgi).expect("format");
    let view = victory_vulkan::image::detile_view_format(format).expect("view format");
    let tex = Texture::new(&TextureDesc {
        dimension: Dimension::Tex2d,
        width: c.width,
        height: c.height,
        depth_or_array: c.layers,
        mips: c.mips,
        format: c.dxgi,
        samples: 1,
        swizzle: c.swizzle,
    })
    .expect("layout");
    let layout = &tex.planes[0].layout;
    let pages = tex.size.div_ceil(PAGE_BYTES);
    let source = Host::new(device, pages * PAGE_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER);
    // Scattered: page `i` of the texture lives in buffer page `pages - 1 - i`.
    let page_bdas: Vec<u64> = if c.scattered {
        (0..pages).map(|i| source.bda + (pages - 1 - i) * PAGE_BYTES).collect()
    } else {
        Vec::new()
    };
    let tables = layout.pattern_tables();
    let words: Vec<u32> = if c.swizzle == Swizzle::LINEAR {
        vec![0, 0]
    } else {
        let (bw, bh) = (layout.block[0] as usize, layout.block[1] as usize);
        tables[0][..bw].iter().chain(&tables[1][..bh]).copied().collect()
    };
    let tables_bda = detile::upload_pattern_table(device, shaders(), &words).expect("tables");
    let mut dispatches = Vec::new();
    for layer in 0..c.layers {
        for mip in 0..c.mips {
            let p = layout.detile_params(mip, layer).expect("params");
            if p.width == 0 || p.height == 0 {
                continue;
            }
            let src = if c.scattered { 0 } else { source.bda };
            let push = PushParams::from_detile(src, tables_bda, &p, tables, c.scattered, 0);
            let mut push_bytes = [0u8; detile::PUSH_BYTES];
            push_bytes.copy_from_slice(bytemuck::bytes_of(&push));
            dispatches.push(DetileDispatch { mip, layer, width_blocks: p.width, height_blocks: p.height, push_bytes });
        }
    }
    Prepared { format, view, dispatches, page_bdas, source }
}

fn image(device: &Device, c: &Case, format: vk::Format) -> Image {
    let mut d = Description::sampled_2d(format, c.width, c.height).with_block_view();
    d.mips = c.mips;
    d.layers = c.layers;
    let image = Image::new(device, d).expect("image");
    assert!(image.description().block_view_compatible, "{}: no detile usage", c.name);
    assert_eq!((image.description().mips, image.description().array_layers()), (c.mips, c.layers), "{}", c.name);
    image
}

fn detile_into(device: &Device, image: &Image, p: &Prepared, buffer: bool, in_place: bool) {
    detile::set_buffer_path(buffer);
    let run = if in_place { detile::run_detile_in_place } else { detile::run_detile };
    let before = detile::buffer_stats().textures;
    run(device, image, p.view, shaders(), &p.dispatches, &p.page_bdas, None).expect("detile");
    assert_eq!(detile::buffer_stats().textures - before, u64::from(buffer), "the other path ran");
}

/// Copies every mip and layer out, tightly packed, and waits for it.
fn read_back(device: &Device, c: &Case, image: &Image, elem: u32) -> Vec<Vec<u8>> {
    let dev = device.device();
    let mut regions = Vec::new();
    let mut sizes = Vec::new();
    let mut at = 0u64;
    for layer in 0..c.layers {
        for mip in 0..c.mips {
            let (w, h) = ((c.width >> mip).max(1), (c.height >> mip).max(1));
            let bytes = u64::from(w.div_ceil(c.block())) * u64::from(h.div_ceil(c.block())) * u64::from(elem);
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(at)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(mip)
                            .base_array_layer(layer)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D { width: w, height: h, depth: 1 }),
            );
            sizes.push((at as usize, bytes as usize));
            at = (at + bytes).next_multiple_of(16);
        }
    }
    let out = Host::new(device, at, vk::BufferUsageFlags::TRANSFER_DST);
    let barrier = |from: vk::ImageLayout, to: vk::ImageLayout| {
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .old_layout(from)
            .new_layout(to)
            .image(image.handle())
            .subresource_range(image.whole())
    };
    use vk::ImageLayout as L;
    // SAFETY: the image is in SHADER_READ_ONLY_OPTIMAL after the detile, the
    // regions lie inside it and inside `out`, and everything is waited for
    // before it is destroyed.
    unsafe {
        let pool = dev
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(device.graphics_family()), None)
            .expect("pool");
        let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
        let cb = dev.allocate_command_buffers(&info).expect("cb")[0];
        dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).expect("begin");
        let into = [barrier(L::SHADER_READ_ONLY_OPTIMAL, L::TRANSFER_SRC_OPTIMAL)];
        dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&into));
        dev.cmd_copy_image_to_buffer(cb, image.handle(), L::TRANSFER_SRC_OPTIMAL, out.buffer, &regions);
        let back = [barrier(L::TRANSFER_SRC_OPTIMAL, L::SHADER_READ_ONLY_OPTIMAL)];
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&back).memory_barriers(&host));
        dev.end_command_buffer(cb).expect("end");
        let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
        let cbs = [cb];
        {
            let _queue = device.queue_access();
            dev.queue_submit(device.queue(), &[vk::SubmitInfo::default().command_buffers(&cbs)], fence)
                .expect("submit");
        }
        dev.wait_for_fences(&[fence], true, Duration::from_secs(5).as_nanos() as u64)
            .expect("readback fence");
        dev.destroy_fence(fence, None);
        dev.destroy_command_pool(pool, None);
    }
    let bytes = out.bytes();
    let read = sizes.iter().map(|&(at, n)| bytes[at..at + n].to_vec()).collect();
    out.free(device);
    read
}

fn wait_idle(device: &Device) {
    let _queue = device.queue_access();
    // SAFETY: the queue is only used under `queue_access`, held here.
    unsafe { device.device().queue_wait_idle(device.queue()) }.expect("idle");
}

fn same(c: &Case, what: &str, old: &[Vec<u8>], new: &[Vec<u8>]) {
    assert_eq!(old.len(), new.len());
    for (i, (a, b)) in old.iter().zip(new).enumerate() {
        let (layer, mip) = (i as u32 / c.mips, i as u32 % c.mips);
        let wrong = a.iter().zip(b).filter(|(x, y)| x != y).count();
        assert!(a == b, "{} {what}: layer {layer} mip {mip}: {wrong} of {} bytes differ", c.name, a.len());
    }
}

#[test]
fn detile_device_buffer_path_matches_storage_views() {
    if !opted_in() {
        eprintln!("SKIP detile device test: set VICTORY_DETILE_DEVICE_TEST=1 (through scripts/gpu)");
        return;
    }
    let _serial = crate::test_serial::lock();
    let device = victory_vulkan::device::create(c"victory-detile-test", &[])
        .expect("device")
        .expect("a Vulkan device");
    let mut total = 0usize;
    for (n, c) in CASES.iter().enumerate() {
        let p = prepare(&device, c);
        let elem = victory_vulkan::image::detile_view_bytes(p.view).expect("elem");
        let old = image(&device, c, p.format);
        let new = image(&device, c, p.format);
        fill(p.source.bytes(), 1 + n as u64);
        detile_into(&device, &old, &p, false, false);
        detile_into(&device, &new, &p, true, false);
        let first_old = read_back(&device, c, &old, elem);
        let first_new = read_back(&device, c, &new, elem);
        same(c, "fresh", &first_old, &first_new);
        assert!(first_old.iter().any(|m| m.iter().any(|&b| b != 0)), "{}: nothing written", c.name);

        fill(p.source.bytes(), 1000 + n as u64);
        detile_into(&device, &old, &p, false, true);
        detile_into(&device, &new, &p, true, true);
        let second_old = read_back(&device, c, &old, elem);
        let second_new = read_back(&device, c, &new, elem);
        same(c, "in place", &second_old, &second_new);
        assert!(second_old != first_old, "{}: the refresh changed nothing", c.name);

        let bytes: usize = second_old.iter().map(Vec::len).sum();
        total += bytes;
        eprintln!(
            "detile device: {:<18} {}x{} mips {} layers {}: {} subresources, {bytes} bytes equal (fresh, in place)",
            c.name, c.width, c.height, c.mips, c.layers, second_old.len()
        );
        wait_idle(&device);
        p.source.free(&device);
    }
    let s = detile::buffer_stats();
    eprintln!("detile device: all equal, {total} bytes a pass; buffer path {s:?}");
    assert_eq!((s.fallback_full, s.fallback_too_big), (0, 0));
    detile::set_buffer_path(true);
    // The runner's process-wide state holds handles of this device.
    std::mem::forget(device);
}

/// Images per thread and round, and rounds per path.
const TEXTURES: usize = 64;
const ROUNDS: usize = 7;

/// `(cpu, gpu)` microseconds per texture of one round: the calls that record and
/// submit, and until the queue is idle. `threads` share the textures' count.
fn round(device: &Device, p: &Prepared, images: &[Vec<Image>], buffer: bool) -> (f64, f64) {
    detile::set_buffer_path(buffer);
    wait_idle(device);
    let count = images.iter().map(Vec::len).sum::<usize>() as f64;
    let t = Instant::now();
    let (view, dispatches, page_bdas) = (p.view, p.dispatches.as_slice(), p.page_bdas.as_slice());
    std::thread::scope(|s| {
        for set in images {
            s.spawn(move || {
                for chunk in set.chunks(16) {
                    detile::begin_batch();
                    for image in chunk {
                        detile::run_detile(device, image, view, shaders(), dispatches, page_bdas, None)
                            .expect("detile");
                    }
                    detile::end_batch(device).expect("flush");
                }
            });
        }
    });
    let cpu = t.elapsed();
    wait_idle(device);
    let all = t.elapsed();
    (cpu.as_secs_f64() * 1e6 / count, all.as_secs_f64() * 1e6 / count)
}

fn median(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], v[0], v[v.len() - 1])
}

#[test]
fn detile_device_time_per_texture() {
    if !opted_in() {
        eprintln!("SKIP detile device bench: set VICTORY_DETILE_DEVICE_TEST=1 (through scripts/gpu)");
        return;
    }
    let _serial = crate::test_serial::lock();
    let device = victory_vulkan::device::create(c"victory-detile-bench", &[])
        .expect("device")
        .expect("a Vulkan device");
    let shapes = [
        case("BC7 256x256, 9 mips", 98, 256, 256, 9, 1, Swizzle::SW_64KB_S),
        case("BC1 512x512, 10 mips", 71, 512, 512, 10, 1, Swizzle::SW_4KB_S),
        case("RGBA8 64x64, 7 mips", 28, 64, 64, 7, 1, Swizzle::SW_4KB_S),
    ];
    for c in &shapes {
        let p = prepare(&device, c);
        fill(p.source.bytes(), 7);
        for threads in [1usize, 4] {
            // New images every round: the game detiles each image as it is made.
            let mut results: [(Vec<f64>, Vec<f64>); 2] = Default::default();
            for r in 0..=ROUNDS {
                for buffer in [false, true] {
                    let images: Vec<Vec<Image>> = (0..threads)
                        .map(|_| (0..TEXTURES).map(|_| image(&device, c, p.format)).collect())
                        .collect();
                    let (cpu, all) = round(&device, &p, &images, buffer);
                    // Round 0 warms pools, pipelines and the ring.
                    if r > 0 {
                        results[usize::from(buffer)].0.push(cpu);
                        results[usize::from(buffer)].1.push(all);
                    }
                    wait_idle(&device);
                }
            }
            for (i, name) in ["old", "new"].iter().enumerate() {
                let (cpu, cmin, cmax) = median(std::mem::take(&mut results[i].0));
                let (all, amin, amax) = median(std::mem::take(&mut results[i].1));
                eprintln!(
                    "detile bench: {} threads {threads} {name}: record+submit {cpu:.1} us/texture ({cmin:.1}..{cmax:.1}), GPU done {all:.1} us/texture ({amin:.1}..{amax:.1})",
                    c.name
                );
            }
        }
        p.source.free(&device);
    }
    eprintln!("detile bench: buffer path {:?}", detile::buffer_stats());
    detile::set_buffer_path(true);
    std::mem::forget(device);
}

/// The game's shape: batches of textures sharing a command buffer and a ring
/// that wraps. Run with `VICTORY_DETILE_BUFFER_MIB=2` so that it also fills and
/// the storage-view path is taken inside the same batch.
#[test]
fn detile_device_batched_ring_reuse_matches_storage_views() {
    if !opted_in() {
        eprintln!("SKIP detile device test: set VICTORY_DETILE_DEVICE_TEST=1 (through scripts/gpu)");
        return;
    }
    let _serial = crate::test_serial::lock();
    let device = victory_vulkan::device::create(c"victory-detile-batch", &[])
        .expect("device")
        .expect("a Vulkan device");
    let c = case("BC7 512x256", 98, 512, 256, 10, 1, Swizzle::SW_64KB_S);
    let sources: Vec<Prepared> = (0..5)
        .map(|n| {
            let p = prepare(&device, &c);
            fill(p.source.bytes(), 40 + n);
            p
        })
        .collect();
    let want: Vec<_> = sources
        .iter()
        .map(|p| {
            let reference = image(&device, &c, p.format);
            detile_into(&device, &reference, p, false, false);
            read_back(&device, &c, &reference, 16)
        })
        .collect();
    detile::set_buffer_path(true);
    let before = detile::buffer_stats();
    let images: Vec<Image> = (0..96).map(|_| image(&device, &c, sources[0].format)).collect();
    for (b, chunk) in images.chunks(16).enumerate() {
        detile::begin_batch();
        for (i, image) in chunk.iter().enumerate() {
            let p = &sources[(b * 16 + i) % sources.len()];
            detile::run_detile(&device, image, p.view, shaders(), &p.dispatches, &p.page_bdas, None).expect("detile");
        }
        detile::end_batch(&device).expect("flush");
    }
    wait_idle(&device);
    for (i, image) in images.iter().enumerate() {
        same(&c, &format!("batched texture {i}"), &want[i % want.len()], &read_back(&device, &c, image, 16));
    }
    let s = detile::buffer_stats();
    eprintln!(
        "detile device batched: {} textures equal; {} through the ring, {} fell back (ring full)",
        images.len(),
        s.textures - before.textures,
        s.fallback_full - before.fallback_full
    );
    assert!(s.textures > before.textures);
    for p in sources {
        p.source.free(&device);
    }
    std::mem::forget(device);
}
