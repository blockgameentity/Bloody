//! G13 graphics companion. A vertex-only pipeline with rasterizer discard
//! isolates the cost of issuing draws, including zero-count indirect draws.
//! It does not model mesh shaders, fragment work, or render-pass transitions.

use super::{Gate, g13_dispatch_cost::timed, glsl, say};
use ash::vk;
use std::cell::Cell;
use std::time::Instant;

const N: u32 = 4096;
const VERT: &str = "#version 450
layout(push_constant) uniform P { uint salt; } p;
void main() { gl_Position = vec4(float(gl_VertexIndex), float(p.salt), 0.0, 1.0); }
";

#[test]
fn g13_draw_cost() {
    let Some(g) = Gate::open("G13", &[]) else { return };
    let Some(words) = glsl(VERT, "vert") else {
        return say("G13", "SKIP", "no glslangValidator");
    };
    let mut features = vk::PhysicalDeviceVulkan13Features::default();
    let mut query = vk::PhysicalDeviceFeatures2 {
        p_next: (&raw mut features).cast(),
        ..Default::default()
    };
    // SAFETY: the query chain points to the live local above.
    unsafe { g.instance.get_physical_device_features2(g.physical, &mut query) };
    if features.dynamic_rendering != vk::TRUE {
        return say("G13", "SKIP", "no dynamic rendering");
    }
    // SAFETY: the gate selected this physical device from the live instance.
    let props = unsafe { g.instance.get_physical_device_properties(g.physical) };
    let period = f64::from(props.limits.timestamp_period);
    let dev = &g.device;
    let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::VERTEX).size(4)];
    let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push);
    let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
    // SAFETY: the gate owns both handles and the source slices live through creation.
    let (layout, module) = unsafe {
        (dev.create_pipeline_layout(&layout_info, None).unwrap(),
         dev.create_shader_module(&module_info, None).unwrap())
    };
    let stages = [vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::VERTEX).module(module).name(c"main")];
    let input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .rasterizer_discard_enable(true).line_width(1.0);
    let mut rendering = vk::PipelineRenderingCreateInfo::default();
    let mut info = vk::GraphicsPipelineCreateInfo::default().stages(&stages)
        .vertex_input_state(&input).input_assembly_state(&assembly)
        .rasterization_state(&raster).layout(layout);
    info.p_next = (&raw mut rendering).cast();
    // SAFETY: rasterization is discarded, with no attachments or fragment stage.
    let pipeline = unsafe {
        dev.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None).unwrap()[0]
    };
    let (args, mem) = g.buffer_with_memory(
        32, vk::BufferUsageFlags::INDIRECT_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    );
    // SAFETY: two 16-byte draw records in the mapped coherent allocation.
    unsafe {
        let p = dev.map_memory(mem, 0, 32, vk::MemoryMapFlags::empty()).unwrap();
        p.cast::<u32>().copy_from_nonoverlapping([3u32, 1, 0, 0, 0, 1, 0, 0].as_ptr(), 8);
        dev.unmap_memory(mem);
    }
    let area = vk::Rect2D::default().extent(vk::Extent2D { width: 1, height: 1 });
    let pass = vk::RenderingInfo::default().render_area(area).layer_count(1);
    let measure = |count: u32, indirect: Option<u64>, per_draw: bool| {
        let best = Cell::new(f64::MAX);
        let ns = timed(&g, period, &|cb| {
            // SAFETY: the pipeline and render info both have zero attachments. Indirect
            // offsets refer to one of the two initialized records. No vertex buffers.
            unsafe {
                dev.cmd_begin_rendering(cb, &pass);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
                let start = Instant::now();
                for i in 0..count {
                    if per_draw || i == 0 {
                        dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX, 0, &i.to_ne_bytes());
                    }
                    match indirect {
                        Some(off) => dev.cmd_draw_indirect(cb, args, off, 1, 16),
                        None => dev.cmd_draw(cb, 3, 1, 0, 0),
                    }
                }
                best.set(best.get().min(start.elapsed().as_nanos() as f64));
                dev.cmd_end_rendering(cb);
            }
        });
        (ns, best.get())
    };
    let empty = measure(0, None, false).0;
    for (label, offset, per_draw) in [
        ("direct shared push", None, false),
        ("direct", None, true),
        ("indirect", Some(0), true),
        ("zero vertices indirect", Some(16), true),
    ] {
        let (gpu, cpu) = measure(N, offset, per_draw);
        let gpu = (gpu - empty).max(0.0) / f64::from(N);
        let cpu = cpu / f64::from(N);
        say("G13", "PASS", &format!("{label}: {gpu:.1} GPU ns/draw, {cpu:.1} CPU ns/draw, N={N}"));
    }
    // SAFETY: all submissions completed before timed returned.
    unsafe {
        dev.destroy_buffer(args, None);
        dev.free_memory(mem, None);
        dev.destroy_pipeline(pipeline, None);
        dev.destroy_shader_module(module, None);
        dev.destroy_pipeline_layout(layout, None);
    }
}
