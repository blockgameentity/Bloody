//! Gate tests of `PLAN.md` phase 0 (G1-G6): device tests that answer, with
//! numbers, whether this driver does what the memory-home design needs.
//!
//! They are tests, not library code: each opens its own raw device with
//! exactly the extensions it names (the backend's `Device` enables none of
//! them), prints one `GATE Gn PASS|FAIL|SKIP ...` line to stderr (read with
//! `--no-capture`) and skips cleanly on a machine with no driver, no
//! adapter, or no extension. Shaders are GLSL compiled with
//! `glslangValidator` at run time (the asset policy keeps SPIR-V words out
//! of the tree); a missing compiler is a SKIP, not a failure.
//!
//! Linux only: placed maps, dma-buf and memfd are host-specific, which is why
//! this module is not part of the portable build.

mod g1_placed;
mod g2_reserve;
mod g3_dmabuf;
mod g4_cost;
mod g4_heap;
mod g4_shader;
mod g5_blocks;
mod g5_cpu;
mod g5_view;
mod g6_import;
mod g7_sparse;
mod g7_window;
mod g11_vram_scatter;
mod g12_sparse_tiles;
mod g13_dispatch_cost;
mod g13_draw_cost;
mod g14_host_vram;
mod g14_real;
mod g14_spv;
mod g15_host_seam;
mod g16_byte_stores;
mod g16_barrier_shapes;
mod g16_shadow;
mod g19_sparse_scatter;
mod g20_driver_host_mem;
mod g21_fixture;
mod g21_table_chain;
mod g22_dispatch_shape;
mod g22_modules;
mod g22_plan;
mod g23_wait_any;
mod g24_cpu;
mod g24_placed_title;
mod g24_plan;
mod g24_probes;
mod g25_barrier_prices;
mod g25_host_commands;
mod g26_stencil_copy;
mod g27_counter_prices;
mod g28_list_boundary;
mod g29_constant_home;
mod g30_kernels;
mod g30_load_spelling;
mod g32_memory;
mod g32_pipeline_routes;
mod g33_draw_separators;
mod g33_fixture;
mod g34_first_touch;
mod g35_dispatch_param;
mod g36_mesh_width;
mod g37_lockstep_cull;
mod g38_ordered_copy;
mod g8_clamp;
mod g9_cache_probe;
mod g10_direct;
mod grt;
mod host;
mod p4_bar1;
mod p4_blocks;

use std::ffi::{CStr, c_void};
use std::io::Write;
use std::time::Instant;

use ash::vk;

/// `pNext` nodes all start with `(sType, pNext)`.
#[repr(C)]
struct Header {
    s_type: vk::StructureType,
    p_next: *mut c_void,
}

/// Whether `VICTORY_GATES` names this gate (or `all`).
pub(crate) fn opted_in(name: &str) -> bool {
    let wanted = std::env::var("VICTORY_GATES").unwrap_or_default();
    wanted == "all" || wanted.split(',').any(|w| w.trim() == name)
}

/// Puts `node` at the head of the chain whose head is `tail`.
pub(crate) fn link<T>(tail: &mut *mut c_void, node: &mut T) {
    let header = std::ptr::from_mut(node).cast::<Header>();
    // SAFETY: every Vulkan structure that can be chained starts with the two
    // header fields; `node` is a live `&mut` to one.
    unsafe { (*header).p_next = *tail };
    *tail = header.cast();
}

/// A raw device for one gate, with the helpers the gates share.
pub(crate) struct Gate {
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub family: u32,
    pub mem: vk::PhysicalDeviceMemoryProperties,
    /// Which of the asked extensions the adapter listed (all of them, or the
    /// gate is skipped).
    #[allow(dead_code)]
    pub name: &'static str,
}

/// Prints the gate's verdict line, the thing a reader of `--no-capture` greps.
pub(crate) fn say(gate: &str, verdict: &str, text: &str) {
    let line = format!("GATE {gate} {verdict} {text}");
    eprintln!("{line}");
    let _ = std::io::stderr().flush();
}

impl Gate {
    /// Opens an instance and a device with `extensions`, or `None` (after a
    /// SKIP line) when the machine has no driver or lacks one of them.
    ///
    /// Opt-in (`VICTORY_GATES=G1,G2` or `all`): gates drive the desktop's own
    /// GPU through placed maps, dma-buf aliases and raw compute on them. G3
    /// MMU-faulted the RTX 4090 and its rerun was followed by a lockup of the
    /// whole card (2026-12-04, desktop session lost), so a plain
    /// `cargo nextest run -p victory-vulkan` must never reach one.
    pub fn open(name: &'static str, extensions: &[&'static CStr]) -> Option<Gate> {
        let wanted = std::env::var("VICTORY_GATES").unwrap_or_default();
        if wanted != "all" && !wanted.split(',').any(|w| w.trim() == name) {
            say(
                name,
                "SKIP",
                "opt-in: VICTORY_GATES=<name>[,...] (check `victory-soak gpu-check` first)",
            );
            return None;
        }
        let entry = crate::loader::entry().ok()?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"victory-gate")
            .api_version(crate::instance::requested_version());
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: a plain instance with no layers or extensions.
        let instance = unsafe { entry.create_instance(&info, None) }.ok()?;
        // SAFETY: the instance was just made.
        let physicals = unsafe { instance.enumerate_physical_devices() }.ok()?;
        let physical = physicals.into_iter().find(|p| {
            // SAFETY: a handle the instance listed.
            let props = unsafe { instance.get_physical_device_properties(*p) };
            props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
        });
        let Some(physical) = physical else {
            say(name, "SKIP", "no discrete GPU");
            // SAFETY: nothing was made from the instance.
            unsafe { instance.destroy_instance(None) };
            return None;
        };
        // SAFETY: as above.
        let listed = unsafe { instance.enumerate_device_extension_properties(physical) }.ok()?;
        let has = |want: &CStr| {
            listed
                .iter()
                .any(|p| p.extension_name_as_c_str().is_ok_and(|n| n == want))
        };
        if let Some(missing) = extensions.iter().find(|e| !has(e)) {
            say(
                name,
                "SKIP",
                &format!("the adapter lacks {}", missing.to_string_lossy()),
            );
            // SAFETY: nothing was made from the instance.
            unsafe { instance.destroy_instance(None) };
            return None;
        }
        // SAFETY: a handle the instance listed.
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let family = families.iter().position(|f| {
            f.queue_flags
                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
        })? as u32;
        let device = match Self::make_device(&instance, physical, family, extensions) {
            Ok(made) => made,
            Err(e) => {
                say(name, "FAIL", &format!("vkCreateDevice: {e}"));
                // SAFETY: nothing was made from the instance.
                unsafe { instance.destroy_instance(None) };
                panic!("{name}: vkCreateDevice failed: {e}");
            }
        };
        // SAFETY: family 0 queue of the family the device asked for.
        let queue = unsafe { device.get_device_queue(family, 0) };
        // SAFETY: a handle the instance listed.
        let mem = unsafe { instance.get_physical_device_memory_properties(physical) };
        Some(Gate {
            instance,
            physical,
            device,
            queue,
            family,
            mem,
            name,
        })
    }

    /// The device: the named extensions, and the features each one and the
    /// shaders here need, enabled where the adapter offers them.
    fn make_device(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        family: u32,
        extensions: &[&'static CStr],
    ) -> Result<ash::Device, vk::Result> {
        let want = |name: &CStr| extensions.contains(&name);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut v14 = vk::PhysicalDeviceVulkan14Features::default();
        let mut placed = vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT::default();
        let mut heap = vk::PhysicalDeviceDescriptorHeapFeaturesEXT::default();
        let mut untyped = vk::PhysicalDeviceShaderUntypedPointersFeaturesKHR::default();
        let mut tail: *mut c_void = std::ptr::null_mut();
        link(&mut tail, &mut v12);
        link(&mut tail, &mut v13);
        link(&mut tail, &mut v14);
        if want(vk::EXT_MAP_MEMORY_PLACED_NAME) {
            link(&mut tail, &mut placed);
        }
        if want(vk::EXT_DESCRIPTOR_HEAP_NAME) {
            link(&mut tail, &mut heap);
        }
        if want(vk::KHR_SHADER_UNTYPED_POINTERS_NAME) {
            link(&mut tail, &mut untyped);
        }
        let mut query = vk::PhysicalDeviceFeatures2 {
            p_next: tail,
            ..Default::default()
        };
        // SAFETY: the chain is locals that outlive the call.
        unsafe { instance.get_physical_device_features2(physical, &mut query) };
        let offered = query.features;
        // Enable exactly what the adapter offers of the bits the gates use.
        let mut core = vk::PhysicalDeviceFeatures::default()
            .shader_int64(offered.shader_int64 == vk::TRUE)
            .texture_compression_bc(offered.texture_compression_bc == vk::TRUE)
            .shader_storage_image_write_without_format(
                offered.shader_storage_image_write_without_format == vk::TRUE,
            )
            .shader_storage_image_read_without_format(
                offered.shader_storage_image_read_without_format == vk::TRUE,
            );
        core.vertex_pipeline_stores_and_atomics = vk::FALSE;
        // G7: sparse buffers (NVIDIA's graphics family can bind them).
        core.sparse_binding = offered.sparse_binding;
        core.sparse_residency_buffer = offered.sparse_residency_buffer;
        core.sparse_residency_aliased = offered.sparse_residency_aliased;
        let mut e12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(v12.buffer_device_address == vk::TRUE)
            .buffer_device_address_capture_replay(v12.buffer_device_address_capture_replay == vk::TRUE)
            .runtime_descriptor_array(v12.runtime_descriptor_array == vk::TRUE)
            .timeline_semaphore(v12.timeline_semaphore == vk::TRUE)
            .draw_indirect_count(v12.draw_indirect_count == vk::TRUE)
            .descriptor_indexing(v12.descriptor_indexing == vk::TRUE);
        let mut e13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(v13.dynamic_rendering == vk::TRUE)
            .synchronization2(v13.synchronization2 == vk::TRUE)
            .maintenance4(v13.maintenance4 == vk::TRUE);
        let mut e14 = vk::PhysicalDeviceVulkan14Features::default()
            .maintenance5(v14.maintenance5 == vk::TRUE)
            .host_image_copy(v14.host_image_copy == vk::TRUE)
            .push_descriptor(v14.push_descriptor == vk::TRUE);
        let mut eplaced = vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT {
            memory_map_placed: placed.memory_map_placed,
            memory_map_range_placed: placed.memory_map_range_placed,
            memory_unmap_reserve: placed.memory_unmap_reserve,
            ..Default::default()
        };
        let mut eheap = vk::PhysicalDeviceDescriptorHeapFeaturesEXT {
            descriptor_heap: heap.descriptor_heap,
            ..Default::default()
        };
        let mut euntyped = vk::PhysicalDeviceShaderUntypedPointersFeaturesKHR {
            shader_untyped_pointers: untyped.shader_untyped_pointers,
            ..Default::default()
        };
        let mut tail: *mut c_void = std::ptr::null_mut();
        link(&mut tail, &mut e12);
        link(&mut tail, &mut e13);
        link(&mut tail, &mut e14);
        if want(vk::EXT_MAP_MEMORY_PLACED_NAME) {
            link(&mut tail, &mut eplaced);
        }
        if want(vk::EXT_DESCRIPTOR_HEAP_NAME) {
            link(&mut tail, &mut eheap);
        }
        if want(vk::KHR_SHADER_UNTYPED_POINTERS_NAME) {
            link(&mut tail, &mut euntyped);
        }
        // G26: colour to stencil image copies. A listed extension offers its one feature.
        let mut maintenance8 = vk::PhysicalDeviceMaintenance8FeaturesKHR::default().maintenance8(true);
        if want(vk::KHR_MAINTENANCE8_NAME) {
            link(&mut tail, &mut maintenance8);
        }
        // G30: the machine code of its pipelines.
        let mut binaries = vk::PhysicalDevicePipelineBinaryFeaturesKHR::default().pipeline_binaries(true);
        if want(vk::KHR_PIPELINE_BINARY_NAME) {
            link(&mut tail, &mut binaries);
        }
        // G33: a listed extension offers `meshShader`.
        let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(true);
        if want(vk::EXT_MESH_SHADER_NAME) {
            link(&mut tail, &mut mesh);
        }
        // G35: a listed extension offers `descriptorBuffer`.
        let mut edb = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);
        if want(vk::EXT_DESCRIPTOR_BUFFER_NAME) {
            link(&mut tail, &mut edb);
        }
        let priorities = [1.0_f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let names: Vec<*const std::ffi::c_char> = extensions.iter().map(|e| e.as_ptr()).collect();
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&names)
            .enabled_features(&core);
        info.p_next = tail;
        // SAFETY: every struct the chain names is a local alive for the call,
        // and every extension was listed by the adapter.
        let device = unsafe { instance.create_device(physical, &info, None) }?;
        Ok(device)
    }

    /// A memory type allowed by `bits` with exactly these properties (plus any
    /// extra bits), preferring the type on the largest heap.
    pub fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem.memory_type_count)
            .filter(|i| bits & (1 << i) != 0)
            .filter(|i| {
                self.mem.memory_types[*i as usize]
                    .property_flags
                    .contains(want)
            })
            .max_by_key(|i| {
                let heap = self.mem.memory_types[*i as usize].heap_index as usize;
                self.mem.memory_heaps[heap].size
            })
    }

    /// The resizable-BAR type of `PLAN.md` section 2: device local and host
    /// visible and coherent.
    pub fn rebar_type(&self, bits: u32) -> Option<u32> {
        self.memory_type(
            bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
    }

    /// A buffer of `size` with `usage`, bound to freshly allocated memory of
    /// `want` properties (with a device address when the usage asks for it).
    pub fn buffer_with_memory(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        want: vk::MemoryPropertyFlags,
    ) -> (vk::Buffer, vk::DeviceMemory) {
        let info = vk::BufferCreateInfo::default().size(size).usage(usage);
        // SAFETY: a valid create info on a live device.
        let buffer = unsafe { self.device.create_buffer(&info, None) }.expect("create_buffer");
        // SAFETY: as above.
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let ty = self
            .memory_type(req.memory_type_bits, want)
            .expect("a memory type");
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty);
        if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
            alloc.p_next = std::ptr::from_mut(&mut flags).cast();
        }
        // SAFETY: the allocation info and its flags node are locals.
        let memory = unsafe { self.device.allocate_memory(&alloc, None) }.expect("allocate");
        // SAFETY: the memory is at least the requirement's size.
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }.expect("bind");
        (buffer, memory)
    }

    /// A buffer's device address.
    pub fn address(&self, buffer: vk::Buffer) -> u64 {
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: a buffer made with `SHADER_DEVICE_ADDRESS` on this device.
        unsafe { self.device.get_buffer_device_address(&info) }
    }

    /// Records `f` into a one-time command buffer, submits it and waits.
    pub fn submit_wait(
        &self,
        f: impl FnOnce(vk::CommandBuffer),
    ) -> Result<std::time::Duration, vk::Result> {
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(self.family);
        // SAFETY: objects made and destroyed in this call, on a live device.
        unsafe {
            let pool = self.device.create_command_pool(&pool_info, None)?;
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1);
            let cb = self.device.allocate_command_buffers(&alloc)?[0];
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device.begin_command_buffer(cb, &begin)?;
            f(cb);
            self.device.end_command_buffer(cb)?;
            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cbs = [cb];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let start = Instant::now();
            self.device.queue_submit(self.queue, &submit, fence)?;
            let waited = self.device.wait_for_fences(&[fence], true, 20_000_000_000);
            let took = start.elapsed();
            if waited.is_ok() {
                self.device.destroy_fence(fence, None);
                self.device.destroy_command_pool(pool, None);
            }
            waited.map(|()| took)
        }
    }

    /// A compute pipeline from `spv`, with `push` bytes of push constants and
    /// `sets` descriptor set layouts.
    pub fn compute(
        &self,
        spv: &[u32],
        push: u32,
        sets: &[vk::DescriptorSetLayout],
        flags2: Option<vk::PipelineCreateFlags2KHR>,
    ) -> (vk::Pipeline, vk::PipelineLayout) {
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(push)];
        let mut layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(sets);
        if push > 0 {
            layout_info = layout_info.push_constant_ranges(&ranges);
        }
        // SAFETY: valid create infos on a live device; the module is only
        // needed during pipeline creation.
        unsafe {
            let layout = self
                .device
                .create_pipeline_layout(&layout_info, None)
                .expect("layout");
            let module_info = vk::ShaderModuleCreateInfo::default().code(spv);
            let module = self
                .device
                .create_shader_module(&module_info, None)
                .expect("module");
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let mut flags_node = vk::PipelineCreateFlags2CreateInfoKHR::default();
            let mut info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout);
            if let Some(flags) = flags2 {
                flags_node = flags_node.flags(flags);
                info.p_next = std::ptr::from_ref(&flags_node).cast();
            }
            let made = self
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
                .map_err(|(_, e)| e)
                .expect("create_compute_pipelines");
            self.device.destroy_shader_module(module, None);
            (made[0], layout)
        }
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        // SAFETY: the gate owns the device and instance; the tests free their
        // own objects before it drops (a failed test leaks them, which is fine
        // for a process that is about to exit).
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// GLSL to SPIR-V with `glslangValidator`, or `None` when it is not on `PATH`.
pub(crate) fn glsl(source: &str, stage: &str) -> Option<Vec<u32>> {
    use std::process::{Command, Stdio};
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let out = std::env::temp_dir().join(format!(
        "victory-gate-{}-{seq}-{:x}.spv",
        std::process::id(),
        source.len()
            ^ source
                .bytes()
                .fold(0usize, |h, b| h.wrapping_mul(31).wrapping_add(b as usize))
    ));
    let mut child = Command::new("glslangValidator")
        .args([
            "-V",
            "--target-env",
            "vulkan1.4",
            "--stdin",
            "-S",
            stage,
            "-o",
        ])
        .arg(&out)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    child.stdin.take()?.write_all(source.as_bytes()).ok()?;
    let done = child.wait_with_output().ok()?;
    assert!(
        done.status.success(),
        "glslangValidator refused the shader:\n{}\n{}\n{source}",
        String::from_utf8_lossy(&done.stdout),
        String::from_utf8_lossy(&done.stderr)
    );
    let bytes = std::fs::read(&out).ok()?;
    let _ = std::fs::remove_file(&out);
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect(),
    )
}

/// A fill that is cheap to check: word `i` of region `salt` is `i * K + salt`.
pub(crate) fn pattern(i: u64, salt: u64) -> u64 {
    i.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(salt)
}
