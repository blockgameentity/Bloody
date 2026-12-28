//! VICTORY_GATES=GRT: exercise the backend's actual device, decoder words,
//! structure placement, build recording and inline ray queries without a title.
#[path = "grt_walk.rs"]
mod grt_walk;
use super::{Gate, glsl, opted_in, say};
use crate::accel::{self, AccelCommand, Build, Geometry};
use crate::accel_passes::{Decode, Decoders, InstancesArgs, PackedIndexArgs, QuantisedArgs, STATS_WORDS};
use ash::vk;

const QUERY: &str = r#"#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x=64) in;
layout(buffer_reference,std430,buffer_reference_align=4) buffer Out { uint v[]; };
layout(push_constant) uniform Args { uint64_t tlas; Out result; } a;
void main() {
    uint i = gl_GlobalInvocationID.x;
    vec2 p = (vec2(i & 7u, i >> 3u) + 0.25) / 8.0;
    rayQueryEXT q;
    rayQueryInitializeEXT(q, accelerationStructureEXT(a.tlas), gl_RayFlagsOpaqueEXT,
        255, vec3(p,0), 0.01, vec3(0,0,1), 10.0);
    while (rayQueryProceedEXT(q)) {}
    bool hit = rayQueryGetIntersectionTypeEXT(q,true) == gl_RayQueryCommittedIntersectionTriangleEXT;
    a.result.v[2*i] = hit ? rayQueryGetIntersectionInstanceCustomIndexEXT(q,true) : 0u;
    a.result.v[2*i+1] = hit ? floatBitsToUint(rayQueryGetIntersectionTEXT(q,true)) : 0u;
}
"#;

fn dispatch(g: &Gate, words: &[u32], args: [u64; 4]) {
    let (pipeline, layout) = g.compute(words, 32, &[], None);
    let bytes: Vec<_> = args.into_iter().flat_map(u64::to_ne_bytes).collect();
    // SAFETY: all four pipelines use device addresses within the live test
    // allocations. Each dispatch retires before its pipeline is destroyed.
    unsafe {
        g.submit_wait(|cb| {
            g.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            g.device
                .cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            g.device.cmd_dispatch(cb, 1, 1, 1);
        })
        .unwrap();
        g.device.destroy_pipeline(pipeline, None);
        g.device.destroy_pipeline_layout(layout, None);
    }
}

#[test]
fn grt_decode_build_trace() {
    if !opted_in("GRT") {
        return;
    }
    let Some(d) = crate::device::create(c"grt", &[]).unwrap() else {
        return say("GRT", "SKIP", "no device");
    };
    if d.accel().is_none() || !d.extensions.ray_tracing.ray_query {
        return say("GRT", "SKIP", "ray query unavailable");
    }
    let Some(query) = glsl(QUERY, "comp") else {
        return say("GRT", "SKIP", "glslangValidator unavailable");
    };
    // Borrow the raw gate helpers. Only d owns the device and instance.
    let g = std::mem::ManuallyDrop::new(Gate {
        instance: d.instance().clone(),
        physical: d.physical(),
        device: d.device().clone(),
        queue: d.queue(),
        family: d.queue_family(),
        name: "GRT",
        // SAFETY: the adapter belongs to d's live instance.
        mem: unsafe {
            d.instance()
                .get_physical_device_memory_properties(d.physical())
        },
    });
    let usage = vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::STORAGE_BUFFER;
    let (buf, mem) = g.buffer_with_memory(
        4096,
        usage | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    );
    let a = g.address(buf);
    assert_eq!(a % 16, 0);
    // SAFETY: coherent, aligned mapping. Host access is confined to the gaps
    // between fence waits, and the mapping remains live until cleanup.
    let ptr = unsafe {
        g.device
            .map_memory(mem, 0, 4096, vk::MemoryMapFlags::empty())
            .unwrap()
            .cast::<u32>()
    };
    let write = |offset: usize, data: &[u32]| {
        assert!(offset % 4 == 0 && offset + data.len() * 4 <= 4096);
        // SAFETY: bounded by the mapping, source is independent host memory.
        unsafe {
            ptr.add(offset / 4)
                .copy_from_nonoverlapping(data.as_ptr(), data.len())
        };
    };
    let read = |offset: usize, n: usize| {
        assert!(offset % 4 == 0 && offset + n * 4 <= 4096);
        // SAFETY: bounded, initialized and copied before GPU work resumes.
        unsafe { std::slice::from_raw_parts(ptr.add(offset / 4), n).to_vec() }
    };
    write(0, &[u32::MAX; 1024]);
    let one = 1f32.to_bits();
    let two = 2f32.to_bits();
    write(0, &[0, 0, 0, 2, one, one, one, 0, 0, 0, 256, 0, 1, 0]);
    write(64, &[1, 1, 0, 0, 0, 0, 0, (1 << 7) | (2 << 14), 65536, 2]);
    write(128, &[one, 0, 0, 0, 0, one, 0, 0, 0, 0, one, two]);
    let tri = Geometry::Triangles {
        flags: vk::GeometryFlagsKHR::OPAQUE,
        vertex_format: vk::Format::R32G32B32_SFLOAT,
        vertex_data: a + 192,
        vertex_stride: 12,
        max_vertex: 2,
        index_type: vk::IndexType::UINT16,
        index_data: a + 256,
        transform_data: a + 128,
    };
    let instances = Geometry::Instances {
        flags: vk::GeometryFlagsKHR::empty(),
        data: a + 512,
    };
    let flags = vk::BuildAccelerationStructureFlagsKHR::empty();
    let bs = accel::build_sizes(&d, false, flags, &[tri], &[1]).unwrap();
    let ts = accel::build_sizes(&d, true, flags, &[instances], &[2]).unwrap();
    let align = d.accel_scratch_alignment().unwrap();
    let top_offset = bs.result.next_multiple_of(256);
    let end = top_offset + ts.result;
    let (storage, backing) = g.buffer_with_memory(
        end + align + bs.scratch.max(ts.scratch),
        usage | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    );
    let scratch = (g.address(storage) + end).next_multiple_of(align);
    // SAFETY: disjoint ranges sized by this driver's own prebuild query.
    let (blas, tlas) = unsafe {
        (
            d.place_structure(storage, 0, bs.result, false).unwrap(),
            d.place_structure(storage, top_offset, ts.result, true)
                .unwrap(),
        )
    };
    for i in 0..2 {
        write(
            320 + 64 * i,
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
                0xf0000000,
                0x1000 + i as u32,
                1,
            ],
        );
    }
    let lo = blas.address as u32;
    let hi = (blas.address >> 32) as u32;
    write(448, &[0x1000, 1, lo, hi]);
    write(3072, &[0; STATS_WORDS]);
    let decoders = Decoders::new(&d).unwrap();
    let pool = d.pool().unwrap();
    let mut decode = pool.buffer().unwrap();
    decode.begin().unwrap();
    let batch = [
        Decode::Positions(QuantisedArgs {
            header: a,
            src: a + 32,
            dst: a + 192,
            vertices: 3,
            stride: 8,
        }),
        Decode::Indices(PackedIndexArgs {
            src: a + 64,
            dst: a + 256,
            bytes: 40,
            triangles: 1,
            vertices: 3,
            swap: 0,
        }),
        Decode::Instances(InstancesArgs {
            src: a + 320,
            dst: a + 512,
            table: a + 448,
            count: 2,
            entries: 1,
            stats: a + 3072,
        }),
    ];
    // SAFETY: disjoint ranges of the live mapping. Retire this batch
    // before comparing the data that the build will dereference.
    assert!(unsafe { decoders.record(&decode, &batch) });
    decode.end().unwrap();
    d.submit(&decode, &[], &[], vk::Fence::null()).unwrap();
    {
        let _queue = d.queue_access();
        // SAFETY: exclusive access to this test device.
        unsafe { d.device().device_wait_idle() }.unwrap();
    }
    assert_eq!(read(192, 9), [0, 0, 0, one, 0, 0, 0, one, 0]);
    assert_eq!(read(256, 3), [65536, 2, 0]);
    assert_eq!(read(512, 12), read(320, 12));
    assert_eq!(read(560, 4), [0xff000007, 0, lo, hi]);
    assert_eq!(read(624, 4), [7, 0, 0, 0]);
    // Two records, one of them missed.
    assert_eq!(read(3072, 4), [2, 1, 0, 0]);
    let mut cb = pool.buffer().unwrap();
    cb.begin().unwrap();
    for (top, dst, geometry, count) in [
        (false, blas.handle, tri, 1),
        (true, tlas.handle, instances, 2),
    ] {
        assert!(accel::record(
            &cb,
            &AccelCommand::Build(vec![Build {
                top,
                flags,
                mode: vk::BuildAccelerationStructureModeKHR::BUILD,
                src: vk::AccelerationStructureKHR::null(),
                dst,
                scratch,
                geometries: vec![geometry],
                primitives: vec![count],
            }])
        ));
    }
    cb.end().unwrap();
    d.submit(&cb, &[], &[], vk::Fence::null()).unwrap();
    // SAFETY: this test is the sole queue user. The query's fence covers both builds.
    dispatch(&g, &query, [tlas.address, a + 1024, 0, 0]);
    let results = read(1024, 128);
    for candidates in [false, true] {
        let shader = grt_walk::module(tlas.address, a + 2048, candidates);
        write(2048, &[u32::MAX; 256]);
        dispatch(&g, &shader, [0; 4]);
        for (i, &pixel) in read(2048, 256).as_chunks::<4>().0.iter().enumerate() {
            let inside = i % 8 + i / 8 < 8;
            let hit = inside && (!candidates || i % 8 < 4);
            let expected = [
                if hit { 7 } else { 0 },
                if hit { two } else { 10f32.to_bits() },
                u32::from(hit),
                u32::from(inside && candidates),
            ];
            assert_eq!(
                pixel, expected,
                "emitted walk ray {i}, candidates={candidates}"
            );
        }
    }
    drop(tlas);
    drop(blas);
    // SAFETY: the queue is idle and the structures have been destroyed.
    unsafe {
        g.device.unmap_memory(mem);
        for (buffer, memory) in [(buf, mem), (storage, backing)] {
            g.device.destroy_buffer(buffer, None);
            g.device.free_memory(memory, None);
        }
    }
    for (i, &pair) in results.as_chunks::<2>().0.iter().enumerate() {
        // Interior iff (column + .25 + row + .25) / 8 < 1.
        let expected = if i % 8 + i / 8 < 8 { [7, two] } else { [0, 0] };
        assert_eq!(pair, expected, "ray {i}");
    }
    say(
        "GRT",
        "PASS",
        "batched decode, BLAS + TLAS, 64 oracle rays and 128 translated opaque/cutout rays",
    );
}
