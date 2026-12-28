//! G30: does it matter **how a load is spelled**? NVIDIA makes `LDG.E.*.STRONG.SM` of nearly every load of ours.
//!
//! Three loads of `390928c0ae771245` are `LDG.E.64.CONSTANT` instead: those of the parameter block, the module's only
//! `StorageBuffer` variable, whose member is `NonWritable` (`VICTORY_ROOT_NONWRITABLE`). All others go through
//! `PhysicalStorageBuffer` pointers. The same kernel here, on the same 16 KiB of video memory, in six spellings:
//!
//! - `psb`: a computed address, as the emitter writes it; `psb-ro`: its member `NonWritable`; `psb-ro-restrict`: and
//!   `RestrictPointer`;
//! - `ssbo`, `ssbo-ro`: a storage-buffer descriptor without and with `NonWritable`; `ubo`: a uniform-buffer descriptor.
//!
//! `chain`: each load names the next one's row (latency). `free`: 32 loads that do not depend on each other, summed (how
//! freely the compiler may order them). `1 warp`: ns per load of a lone warp. `4096 warps`: ns in which all of them make one
//! load each (throughput). The device has no robust buffer access; a live descriptor load also pays a bounds check.
//!
//! `scripts/gpu env VICTORY_GATES=G30 cargo nextest run -p victory-vulkan g30_load --no-capture`
//!
//! Which instruction each load became: add `VICTORY_GATE_SASS=<dir>` (absolute, outside the repository: `scripts/sass`
//! searches with `fd`, which skips ignored folders). The gate then keeps the binaries of the very pipelines it timed and
//! prints the `scripts/sass` line that disassembles them, which needs no GPU.

use std::ffi::CStr;
use std::path::{Path, PathBuf};

use ash::vk::{self, AccessFlags as A, PipelineStageFlags as S};

use super::g30_kernels::{LANES, Pattern, ROWS, SPELLINGS, expected, row, source};
use super::{Gate, glsl, say};

const BYTES: u64 = ROWS as u64 * 16;
/// Rounds that are not counted (the clocks come up), and rounds that are.
const WARM: usize = 6;
const ROUNDS: usize = 24;
/// Groups of one warp, and the loads each lane makes.
const SIZES: [(&str, u32, u32); 2] = [("1 warp", 1, 131_072), ("4096 warps", 4096, 16_384)];
const MOST: u32 = 4096;

/// The descriptors and the image every kernel stores its results in.
struct Shared {
    data: (vk::Buffer, vk::DeviceMemory),
    back: (vk::Buffer, vk::DeviceMemory),
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    queries: vk::QueryPool,
}

fn color() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)
}

fn shared(g: &Gate) -> Shared {
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let data = g.buffer_with_memory(BYTES, usage, host | vk::MemoryPropertyFlags::DEVICE_LOCAL);
    let back = g.buffer_with_memory(u64::from(LANES * MOST) * 4, vk::BufferUsageFlags::TRANSFER_DST, host | vk::MemoryPropertyFlags::HOST_CACHED);
    let kinds = [vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::UNIFORM_BUFFER, vk::DescriptorType::STORAGE_IMAGE];
    let bindings = [0, 1, 2].map(|i: usize| {
        vk::DescriptorSetLayoutBinding::default()
            .binding(i as u32)
            .descriptor_type(kinds[i])
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
    });
    let sizes = kinds.map(|ty| vk::DescriptorPoolSize { ty, descriptor_count: 1 });
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R32_UINT)
        .extent(vk::Extent3D { width: LANES, height: MOST, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
    // SAFETY: valid create infos on a live device; the mapped range is the fresh allocation, unmapped when it is freed.
    unsafe {
        let at = g.device.map_memory(data.1, 0, BYTES, vk::MemoryMapFlags::empty()).expect("map").cast::<[u32; 4]>();
        for r in 0..ROWS {
            at.add(r as usize).write(row(r));
        }
        let image = g.device.create_image(&info, None).expect("image");
        let req = g.device.get_image_memory_requirements(image);
        let ty = g.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).expect("a memory type");
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        let memory = g.device.allocate_memory(&alloc, None).expect("memory");
        g.device.bind_image_memory(image, memory, 0).expect("bind");
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R32_UINT)
            .subresource_range(color());
        let view = g.device.create_image_view(&view_info, None).expect("view");
        let layout = g.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).expect("set layout");
        let pool = g.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).expect("pool");
        let layouts = [layout];
        let set = g.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)).expect("set")[0];
        let buffer = [vk::DescriptorBufferInfo::default().buffer(data.0).range(BYTES)];
        let target = [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)];
        let write = |i: usize| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_type(kinds[i]);
        g.device.update_descriptor_sets(&[write(0).buffer_info(&buffer), write(1).buffer_info(&buffer), write(2).image_info(&target)], &[]);
        let asked = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 * SPELLINGS.len() as u32);
        let queries = g.device.create_query_pool(&asked, None).expect("a timestamp pool");
        Shared { data, back, image, memory, view, layout, pool, set, queries }
    }
}

type Kernel = (vk::Pipeline, vk::PipelineLayout);

fn dispatch(g: &Gate, on: &Shared, cb: vk::CommandBuffer, kernel: Kernel, trips: u32, groups: u32) {
    let mut push = [0u8; 16];
    push[..8].copy_from_slice(&g.address(on.data.0).to_ne_bytes());
    push[8..12].copy_from_slice(&trips.to_ne_bytes());
    // SAFETY: a live command buffer; every row a kernel forms is below `ROWS`, every texel inside the image.
    unsafe {
        g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, kernel.0);
        g.device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, kernel.1, 0, &[on.set], &[]);
        g.device.cmd_push_constants(cb, kernel.1, vk::ShaderStageFlags::COMPUTE, 0, &push);
        g.device.cmd_dispatch(cb, groups, 1, 1);
    }
}

fn barrier(g: &Gate, cb: vk::CommandBuffer, from: (S, A), to: (S, A)) {
    let b = [vk::MemoryBarrier::default().src_access_mask(from.1).dst_access_mask(to.1)];
    // SAFETY: a live command buffer outside a render pass.
    unsafe { g.device.cmd_pipeline_barrier(cb, from.0, to.0, vk::DependencyFlags::empty(), &b, &[], &[]) };
}

/// Runs `kernel` once on a cleared image and counts the lanes whose result is not the CPU's.
fn wrong_lanes(g: &Gate, on: &Shared, kernel: Kernel, trips: u32, groups: u32, want: &[u32]) -> usize {
    let (compute, transfer) = (S::COMPUTE_SHADER, S::TRANSFER);
    g.submit_wait(|cb| {
        let fresh = [vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .dst_access_mask(A::TRANSFER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(on.image)
            .subresource_range(color())];
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
        let copy = [vk::BufferImageCopy::default().image_subresource(layers).image_extent(vk::Extent3D { width: LANES, height: MOST, depth: 1 })];
        let blank = vk::ClearColorValue { uint32: [0xdead_beef; 4] };
        // SAFETY: a live command buffer; the buffer holds the whole image.
        unsafe {
            g.device.cmd_pipeline_barrier(cb, S::TOP_OF_PIPE, transfer, vk::DependencyFlags::empty(), &[], &[], &fresh);
            g.device.cmd_clear_color_image(cb, on.image, vk::ImageLayout::GENERAL, &blank, &[color()]);
            barrier(g, cb, (transfer, A::TRANSFER_WRITE), (compute, A::SHADER_WRITE));
            dispatch(g, on, cb, kernel, trips, groups);
            barrier(g, cb, (compute, A::SHADER_WRITE), (transfer, A::TRANSFER_READ));
            g.device.cmd_copy_image_to_buffer(cb, on.image, vk::ImageLayout::GENERAL, on.back.0, &copy);
            barrier(g, cb, (transfer, A::TRANSFER_WRITE), (S::HOST, A::HOST_READ));
        }
    })
    .expect("the checked submission");
    let lanes = (LANES * groups) as usize;
    // SAFETY: the finished submission filled the buffer; it is host visible and coherent, and unmapped again here.
    unsafe {
        let at = g.device.map_memory(on.back.1, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).expect("map").cast::<u32>();
        let wrong = (0..lanes).filter(|i| at.add(*i).read_volatile() != want[i % want.len()]).count();
        g.device.unmap_memory(on.back.1);
        wrong
    }
}

/// One submission that times every kernel once, in `order`; ns by kernel.
fn round(g: &Gate, on: &Shared, period: f64, kernels: &[Kernel], order: &[usize], trips: u32, groups: u32) -> Vec<f64> {
    let count = 2 * kernels.len() as u32;
    g.submit_wait(|cb| {
        // SAFETY: a live command buffer and the pool's own queries.
        unsafe { g.device.cmd_reset_query_pool(cb, on.queries, 0, count) };
        for &k in order {
            // SAFETY: as above; each query is written once.
            let mark = |q: u32| unsafe { g.device.cmd_write_timestamp(cb, S::ALL_COMMANDS, on.queries, 2 * k as u32 + q) };
            barrier(g, cb, (S::COMPUTE_SHADER, A::SHADER_WRITE), (S::COMPUTE_SHADER, A::SHADER_READ | A::SHADER_WRITE | A::UNIFORM_READ));
            mark(0);
            dispatch(g, on, cb, kernels[k], trips, groups);
            mark(1);
        }
    })
    .expect("the timed submission");
    let mut t = vec![0u64; count as usize];
    // SAFETY: every query was written by the finished submission above.
    unsafe { g.device.get_query_pool_results(on.queries, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.expect("timestamps");
    t.as_chunks::<2>().0.iter().map(|p| p[1].saturating_sub(p[0]) as f64 * period).collect()
}

/// Lower quartile, median, upper quartile.
fn quartiles(mut v: Vec<f64>) -> [f64; 3] {
    v.sort_by(f64::total_cmp);
    [v.len() / 4, v.len() / 2, v.len() * 3 / 4].map(|i| v[i])
}

/// Writes the binaries the driver made of `pipe` where `scripts/sass <dir> <name>` looks for them.
pub(super) fn keep_binaries(g: &Gate, pipe: vk::Pipeline, dir: &Path, name: &str) -> Result<(), String> {
    let store = dir.join(format!("store-{name}"));
    std::fs::create_dir_all(&store).map_err(|e| format!("{}: {e}", store.display()))?;
    let api = ash::khr::pipeline_binary::Device::load(&g.instance, &g.device);
    let (fp, dev) = (api.fp(), g.device.handle());
    let ok = |what: &str, r: vk::Result| if r == vk::Result::SUCCESS { Ok(()) } else { Err(format!("{what}: {r}")) };
    let from = vk::PipelineBinaryCreateInfoKHR::default().pipeline(pipe);
    let mut count = vk::PipelineBinaryHandlesInfoKHR::default();
    // SAFETY: `pipe` was made with `CAPTURE_DATA`; without an array the call counts.
    ok("count", unsafe { (fp.create_pipeline_binaries_khr)(dev, &from, std::ptr::null(), &mut count) })?;
    let mut handles = vec![vk::PipelineBinaryKHR::null(); count.pipeline_binary_count as usize];
    let mut out = vk::PipelineBinaryHandlesInfoKHR::default().pipeline_binaries(&mut handles);
    // SAFETY: the array holds the number just counted.
    ok("export", unsafe { (fp.create_pipeline_binaries_khr)(dev, &from, std::ptr::null(), &mut out) })?;
    for (i, &binary) in handles.iter().enumerate() {
        let info = vk::PipelineBinaryDataInfoKHR::default().pipeline_binary(binary);
        let (mut key, mut size) = (vk::PipelineBinaryKeyKHR::default(), 0usize);
        // SAFETY: a null pointer asks for the size; the second call gets that many bytes; the handle is used no more after.
        let data = unsafe {
            ok("size", (fp.get_pipeline_binary_data_khr)(dev, &info, &mut key, &mut size, std::ptr::null_mut()))?;
            let mut data = vec![0u8; size];
            ok("data", (fp.get_pipeline_binary_data_khr)(dev, &info, &mut key, &mut size, data.as_mut_ptr().cast()))?;
            (fp.destroy_pipeline_binary_khr)(dev, binary, std::ptr::null());
            data
        };
        let file = store.join(format!("{i}.bin"));
        std::fs::write(&file, data).map_err(|e| format!("{}: {e}", file.display()))?;
    }
    Ok(())
}

#[test]
fn g30_load_spelling() {
    let keep = std::env::var_os("VICTORY_GATE_SASS").map(PathBuf::from);
    let extensions: &[&'static CStr] = if keep.is_some() { &[vk::KHR_PIPELINE_BINARY_NAME] } else { &[] };
    let Some(g) = Gate::open("G30", extensions) else { return };
    if glsl(&source(&SPELLINGS[0], Pattern::Chain, 32), "comp").is_none() {
        return say("G30", "SKIP", "no glslangValidator");
    }
    // SAFETY: a plain properties query on the gate's adapter.
    let period = f64::from(unsafe { g.instance.get_physical_device_properties(g.physical) }.limits.timestamp_period);
    let on = shared(&g);
    let flags = keep.as_ref().map(|_| vk::PipelineCreateFlags2::CAPTURE_DATA_KHR);
    let (mut wrong, mut names) = (0, Vec::new());
    say("G30", "INFO", &format!("median [quartiles] of {ROUNDS} alternating rounds; (%) = median of the ratio to psb in the same round"));
    for pattern in [Pattern::Chain, Pattern::Free] {
        for bits in [32, 128] {
            let kernels: Vec<Kernel> = SPELLINGS
                .iter()
                .map(|s| {
                    let kernel = g.compute(&glsl(&source(s, pattern, bits), "comp").expect("the kernel compiles"), 16, &[on.layout], flags);
                    if let Some(dir) = &keep {
                        let name = format!("g30-{}{bits}-{}", pattern.name(), s.name);
                        match keep_binaries(&g, kernel.0, dir, &name) {
                            Ok(()) => names.push(name),
                            Err(why) => say("G30", "INFO", &format!("{name}: no binary kept, {why}")),
                        }
                    }
                    kernel
                })
                .collect();
            for (size, groups, loads) in SIZES {
                let trips = loads / pattern.loads_a_trip();
                // Eight groups differ, the rest repeat them.
                let want: Vec<u32> = (0..LANES * groups.min(8)).map(|start| expected(pattern, trips, start)).collect();
                for (s, kernel) in SPELLINGS.iter().zip(&kernels) {
                    let bad = wrong_lanes(&g, &on, *kernel, trips, groups, &want);
                    if bad > 0 {
                        wrong += 1;
                        say("G30", "INFO", &format!("{} {bits} bit {}, {size}: {bad} lanes read something else", pattern.name(), s.name));
                    }
                }
                let mut ns = vec![Vec::new(); kernels.len()];
                for r in 0..WARM + ROUNDS {
                    // Another kernel first each time, and every second round backwards: no spelling has a fixed neighbour.
                    let mut order: Vec<usize> = (0..kernels.len()).map(|k| (k + r / 2) % kernels.len()).collect();
                    if r % 2 == 1 {
                        order.reverse();
                    }
                    let took = round(&g, &on, period, &kernels, &order, trips, groups);
                    if r >= WARM {
                        ns.iter_mut().zip(took).for_each(|(all, t)| all.push(t / f64::from(loads)));
                    }
                }
                let cells: Vec<String> = SPELLINGS
                    .iter()
                    .zip(&ns)
                    .map(|(s, mine)| {
                        let [low, mid, high] = quartiles(mine.clone());
                        let ratio = quartiles(mine.iter().zip(&ns[0]).map(|(a, b)| a / b).collect())[1];
                        format!("{} {mid:.2} [{low:.2} {high:.2}] ({:+.1} %)", s.name, (ratio - 1.0) * 100.0)
                    })
                    .collect();
                say("G30", "INFO", &format!("{:<5} {bits:>3} bit, {size:<10} ns/load: {}", pattern.name(), cells.join(" | ")));
            }
            for (pipe, layout) in kernels {
                // SAFETY: every submission using them was waited for.
                unsafe {
                    g.device.destroy_pipeline(pipe, None);
                    g.device.destroy_pipeline_layout(layout, None);
                }
            }
        }
    }
    // SAFETY: as above.
    unsafe {
        g.device.destroy_query_pool(on.queries, None);
        g.device.destroy_descriptor_pool(on.pool, None);
        g.device.destroy_descriptor_set_layout(on.layout, None);
        g.device.destroy_image_view(on.view, None);
        g.device.destroy_image(on.image, None);
        g.device.free_memory(on.memory, None);
        for (buffer, memory) in [on.data, on.back] {
            g.device.destroy_buffer(buffer, None);
            g.device.free_memory(memory, None);
        }
    }
    match &keep {
        Some(dir) => {
            let dir = dir.display();
            say("G30", "INFO", &format!("instructions: scripts/sass {dir} {}", names.join(" ")));
            say("G30", "INFO", &format!("then: for f in {dir}/g30-*.sass; do echo $f; rg -o '(LDG|LDC|ULDC)[A-Z0-9.]*' $f | sort | uniq -c; done"));
        }
        None => say("G30", "INFO", "which LDG each became: run again with VICTORY_GATE_SASS=$HOME/.cache/victory/g30-sass, then the line it prints"),
    }
    say("G30", if wrong == 0 { "PASS" } else { "FAIL" }, &format!("{wrong} cases with wrong results"));
    assert_eq!(wrong, 0, "a spelling read something else");
}
