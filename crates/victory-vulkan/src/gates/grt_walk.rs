//! Exercise the real SPIR-V walk against the same grid as the GLSL oracle.
use victory_spirv::builder::Builder;
use victory_spirv::enums::{BuiltIn, StorageClass};
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel};
use victory_spirv_emit::rt_walk::{self, Meaning, Walk, flags};
use victory_spirv_emit::validate::{Validity, validate};

pub fn module(tlas: u64, output: u64, candidates: bool) -> Vec<u32> {
    grid(tlas, output, candidates, None)
}

pub fn grid(
    tlas: u64,
    output: u64,
    candidates: bool,
    site: Option<victory_spirv_emit::rt_site::Binding<'_>>,
) -> Vec<u32> {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    rt_walk::declare(&mut b, false);
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);
    let rq = b.type_ray_query();
    let query = b.variable(rq, StorageClass::Private, None);
    let (u, i, f, wide) = (b.int(32, false), b.int(32, true), b.float(32), b.int(64, false));
    let lane = b.variable(u, StorageClass::Input, None);
    b.decorate_builtin(lane, BuiltIn::LocalInvocationIndex);
    let void = b.void();
    let function = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, function.id, "main", &[query, lane]);
    b.execution_mode(function.id, ExecutionMode::LocalSize, &[64, 1, 1]);
    let index = b.load(u, lane);
    let seven = b.constant_u32(7);
    let three = b.constant_u32(3);
    let column = b.bitwise_and(u, index, seven);
    let row = b.shift_right_logical(u, index, three);
    let mut coord = |n| {
        let v = b.convert_u_to_f(f, n);
        let bias = b.constant_f32(0.25);
        let v = b.fadd(f, v, bias);
        let scale = b.constant_f32(0.125);
        b.fmul(f, v, scale)
    };
    let (x, y) = (coord(column), coord(row));
    let zero = b.constant_f32(0.);
    let walk = Walk {
        query,
        structure: b.constant_u64(tlas),
        flags: b.constant_u32(if candidates { flags::NO_OPAQUE } else { flags::OPAQUE }),
        mask: b.constant_u32(255),
        origin: [x, y, zero],
        direction: [zero, zero, b.constant_f32(1.)],
        tmin: b.constant_f32(-1.),
        tmax: b.constant_f32(10.),
        cap: Some(0xffff),
        accept_first: true,
    };
    // A cutout at x >= 0.5 exercises both outcomes of candidate confirmation.
    let mut alpha = |b: &mut Builder, query| {
        let boolean = b.bool();
        let half = b.constant_f32(0.5);
        let mut accept = b.ford_less_than(boolean, x, half);
        if site.is_some() {
            use victory_spirv_emit::rt_site::{Candidate, Node::*};
            let candidate = Candidate(query);
            // Exercise the same loads the title's alpha branch makes. The
            // fixture uses a nonzero custom index and contribution to detect
            // a mix-up with the Vulkan instance ordinal.
            for (node, offset, want) in [
                (Instance, 48, 7),
                (Instance, 52, 23),
                (Instance, 60, 0),
                (Triangle, 48, 0),
                (Triangle, 52, 0),
                (Triangle, 56, 0),
            ] {
                let v = candidate.word(b, node, offset).unwrap();
                let expected = b.constant_u32(want);
                let equal = b.iequal(boolean, v, expected);
                accept = b.logical_and(boolean, accept, equal);
            }
            let t = candidate.t(b);
            let two = b.constant_f32(2.);
            let equal = b.ford_equal(boolean, t, two);
            accept = b.logical_and(boolean, accept, equal);
        }
        accept
    };
    let (traced, t, hit) = if let Some(binding) = site {
        let coords = binding
            .origin
            .into_iter()
            .zip(walk.origin)
            .chain(binding.direction.into_iter().zip(walk.direction))
            .collect::<Vec<_>>();
        let (traced, writes) = binding.lower(
            &mut b,
            query,
            walk.structure,
            |b, r| {
                if let Some((_, v)) = coords.iter().find(|(reg, _)| *reg == r) {
                    b.bitcast(i, *v)
                } else {
                    b.constant_i32(0)
                }
            },
            &mut alpha,
        );
        let value = |m| writes.iter().find(|(r, _)| binding.meaning(*r) == Some(m)).unwrap().1;
        (traced, value(Meaning::CommittedTOrEntry), value(Meaning::Hit))
    } else {
        let traced = rt_walk::trace(&mut b, &walk, if candidates { Some(&mut alpha) } else { None });
        let entry = b.constant_i32(10f32.to_bits() as i32);
        let t = rt_walk::output(&mut b, i, Meaning::CommittedTOrEntry, &traced, entry);
        let hit = rt_walk::output(&mut b, i, Meaning::Hit, &traced, entry);
        (traced, t, hit)
    };
    let t = b.bitcast(u, t);
    let stride = b.constant_u32(16);
    let offset = b.imul(u, index, stride);
    let offset = b.uconvert(wide, offset);
    let ptr = b.pointer(StorageClass::PhysicalStorageBuffer, u);
    let hit = b.bitcast(u, hit);
    for (j, v) in [traced.instance_custom, t, hit, traced.count].into_iter().enumerate() {
        let base = b.constant_u64(output + 4 * j as u64);
        let addr = b.iadd(wide, base, offset);
        let p = b.convert_u_to_ptr(ptr, addr);
        b.store_aligned(p, v, 4);
    }
    b.return_void();
    b.end_function(function);
    let bytes = b.module.finish();
    if let Validity::Invalid(why) = validate(&bytes) {
        panic!("{why}")
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&w| u32::from_le_bytes(w))
        .collect()
}
