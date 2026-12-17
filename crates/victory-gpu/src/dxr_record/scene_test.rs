//! Exercise the actual title list, replay, queue preparation, publication and
//! retirement. Opt-in because it submits on the desktop GPU.
use super::*;
use crate::{
    dxr,
    dxr_host::{CopyMode, Job},
    dxr_record::{self, submit},
    dxr_vk,
};
use ash::vk;
use victory_vulkan::{
    mirror::Mirror,
    stream::{Command, Stream},
};

#[path = "../../../victory-vulkan/src/gates/grt_walk.rs"]
mod walk;

fn issue(shared: &'static crate::record::Shared, mut streams: Vec<Stream>) {
    let submission = submit::prepare(shared.device(), &mut streams).expect("pending host builds");
    let value = shared.lock().execute_streams(&streams).unwrap();
    submission.finish(value);
    shared.lock().wait(value).unwrap();
    submit::retire(value);
}

fn archive_site() -> Option<victory_spirv_emit::rt_site::Binding<'static>> {
    use victory_shader::{Container, FourCC, native::native_programs, rt_sites};
    let path = std::env::var("VICTORY_RPF").ok()?;
    let data = std::fs::read(path).unwrap();
    let table = &rt_sites::SHADOW32[0];
    for src in victory_shaders::sources::sources(&data) {
        let Some(bytes) = src.bytes() else { continue };
        if u64::from_str_radix(&victory_shaders::names::hash16(&bytes), 16).unwrap() != table.ours {
            continue;
        }
        let container = Container::parse(&bytes).unwrap();
        let programs = native_programs(container.part(FourCC::DXIL).unwrap().data).unwrap();
        let p = &programs[0];
        let ir = victory_shader::ir::build(&p.code, p.wave64, p.vgprs).unwrap();
        let raw = victory_shader::gfx10::decode(&p.code).unwrap();
        let site = &table.sites[0];
        let checked = rt_sites::check_site(site, &ir, &raw).unwrap();
        eprintln!("GRT site {} entry {:#x} ray {:?}", table.name, site.entry, checked.ray);
        return Some(victory_spirv_emit::rt_site::Binding::new(site, table.views, &checked).unwrap());
    }
    panic!("missing shadow fixture")
}

#[test]
fn grt_title_scene() {
    if !std::env::var("VICTORY_GATES").is_ok_and(|s| s.split(',').any(|g| g == "GRT")) {
        return;
    }
    let _guard = crate::test_serial::lock();
    assert!(crate::dxr_host::enabled(), "set VICTORY_HOST_RT=1");
    let Some(shared) = crate::record::shared() else {
        eprintln!("GRT scene SKIP no adapter");
        return;
    };
    let d = shared.device();
    if !d.extensions.ray_tracing.ray_query {
        eprintln!("GRT scene SKIP no ray queries");
        return;
    }
    let binding = archive_site();
    let mut memory = Mirror::new(d, 65536).unwrap();
    let p = memory.placement();
    let a = p.pointer as u64;
    let (src, copy, top) = (a + 8192, a + 16384, a + 24576);
    let one = 1f32.to_bits();
    let two = 2f32.to_bits();
    let mut write = |offset: u64, words: &[u32]| {
        // SAFETY: disjoint fixture inputs, before any submission.
        unsafe { memory.slice(offset, words.len() as u64 * 4) }
            .unwrap()
            .copy_from_slice(bytemuck::cast_slice(words));
    };
    write(0, &[0, 0, 0, 2, one, one, one, 0, 0, 0, 256, 0, 1, 0]);
    write(64, &[1, 1, 0, 0, 0, 0, 0, (1 << 7) | (2 << 14), 65536, 2]);
    write(128, &[one, 0, 0, 0, 0, one, 0, 0, 0, 0, one, two]);
    write(
        256,
        &[
            one,
            0,
            0,
            0,
            0,
            one,
            0,
            0,
            0,
            0,
            one,
            0,
            0xff000007,
            0xf0000017,
            copy as u32,
            (copy >> 32) as u32,
        ],
    );
    crate::resource::hold_import(a, p.size, p.buffer, p.device_address);
    let list = boxed(0, std::ptr::null(), false);
    let ptr = std::ptr::from_ref(list.as_ref()) as usize;
    let make = |dest, top, geometry: &[dxr::Geometry]| {
        let inputs = dxr::Inputs {
            top,
            count: 1,
            descs: a + 256,
            pointers: false,
            flags: if top { 0 } else { 3 },
        };
        let plan = dxr_vk::plan(&inputs, geometry, &dxr_vk::Options::default()).unwrap();
        Job {
            dest,
            plan,
            source: 0,
            scratch: 0,
            rehydrate: false,
        }
    };
    let geometry = dxr::Geometry::Triangles {
        flags: 0,
        transform: a + 128,
        index_format: 53,
        vertex_format: 16,
        indices: 3,
        vertices: 3,
        index_buffer: a + 64,
        vertex_buffer: a + 32,
        vertex_stride: 8,
    };
    let other = a + 32768;
    write(384, &[0, 0, 0, one, 0, 0, 0, one, 0]);
    let direct = dxr::Geometry::Triangles {
        flags: 1,
        transform: 0,
        index_format: 0,
        vertex_format: 6,
        indices: 0,
        vertices: 3,
        index_buffer: 0,
        vertex_buffer: a + 384,
        vertex_stride: 12,
    };
    let mut update = make(src, false, &[geometry]);
    update.source = src;
    update.plan.mode = vk::BuildAccelerationStructureModeKHR::UPDATE;
    update.plan.d3d12_flags |= 0x20;
    dxr_record::builds(
        ptr,
        vec![
            (other, Some(make(other, false, &[direct]))),
            (src, Some(make(src, false, &[geometry]))),
            (src, Some(update)),
        ],
        &[],
    );
    dxr_record::copy(ptr, copy, src, CopyMode::Compact);
    dxr_record::builds(ptr, vec![(top, Some(make(top, true, &[])))], &[]);
    let stream = list.vulkan.lock().stream().clone();
    assert_eq!(stream.len(), 3);
    list.vulkan.lock().reset();
    // The title can overwrite its call-local matrix before issuing a list.
    write(128, &[0; 12]);
    assert_eq!(submit::address(top), 0);
    let mut rejected = [stream.clone()];
    drop(submit::prepare(d, &mut rejected).unwrap());
    assert_eq!(
        rejected[0]
            .commands()
            .iter()
            .filter(|c| matches!(c, Command::Accel(_)))
            .count(),
        4,
        "expected one combined BLAS batch, a separate refit, copy and TLAS"
    );
    assert_eq!(submit::address(top), 0, "abandoned submission published a TLAS");
    for pass in 0..2 {
        let previous = submit::address(top);
        issue(shared, vec![stream.clone()]);
        let address = submit::address(top);
        assert_ne!(address, 0, "TLAS creation failed");
        assert_ne!(address, previous, "list replay kept stale storage");
        assert!(
            submit::compacted_size(other) > 0,
            "no compacted size after timeline retirement"
        );
        assert_eq!(submit::compacted_size(src), 0, "queried a refit");
        let later = a + 40960;
        dxr_record::copy(ptr, later, other, CopyMode::Compact);
        issue(shared, vec![list.vulkan.lock().stream().clone()]);
        list.vulkan.lock().reset();
        dxr_record::copy(ptr, later, 0, CopyMode::Clone);
        // Forget all BLAS mappings. The published TLAS must pin its children.
        dxr_record::copy(ptr, other, 0, CopyMode::Clone);
        dxr_record::copy(ptr, src, 0, CopyMode::Clone);
        dxr_record::copy(ptr, copy, 0, CopyMode::Clone);
        issue(shared, vec![list.vulkan.lock().stream().clone()]);
        list.vulkan.lock().reset();
        let site = if pass == 1 { binding } else { None };
        let words = if site.is_some() {
            walk::grid(address, p.device_address + 1024, true, site)
        } else {
            walk::module(address, p.device_address + 1024, pass == 1)
        };
        let module = d.shader_module(bytemuck::cast_slice(&words)).unwrap();
        let layout = victory_vulkan::pipeline::Layout::new(d).unwrap();
        let pipeline =
            victory_vulkan::pipeline::Pipeline::compute(d, &layout, &module, vk::PipelineCache::null()).unwrap();
        let query = Stream::from_commands(vec![
            Command::BindPipeline {
                point: vk::PipelineBindPoint::COMPUTE,
                pipeline: pipeline.handle(),
                layout: layout.handle(),
            },
            Command::Dispatch { x: 1, y: 1, z: 1 },
        ]);
        let value = shared.lock().execute_streams(&[query]).unwrap();
        shared.lock().wait(value).unwrap();
        let pixels: &[u32] = bytemuck::cast_slice(&memory.bytes().unwrap()[1024..2048]);
        for (i, pixel) in pixels.chunks_exact(4).enumerate() {
            let inside = i % 8 + i / 8 < 8;
            let hit = inside && (pass == 0 || i % 8 < 4);
            assert_eq!(
                pixel,
                [
                    if hit { 7 } else { 0 },
                    if hit {
                        two
                    } else if site.is_some() {
                        4096f32.to_bits()
                    } else {
                        10f32.to_bits()
                    },
                    u32::from(hit),
                    u32::from(inside && pass == 1)
                ],
                "pass {pass} ray {i}"
            );
        }
    }
    dxr_record::builds(ptr, vec![(top, None)], &[]);
    issue(shared, vec![list.vulkan.lock().stream().clone()]);
    assert_eq!(submit::address(top), 0);
    crate::resource::drop_windows_of_buffer(p.buffer);
    eprintln!(
        "GRT scene PASS snapshot, batched builds, refit, compact, delayed issue, replay, retirement and 128 translated rays"
    );
}
