//! `rt_walk.rs` through `spirv-val` (Vulkan 1.4): a walk lowered with and
//! without a candidate body, a cap and accept-first, and every meaning's
//! output stored, as a program would.

use super::*;
use crate::validate::{validate, Validity};
use victory_spirv::enums::StorageClass;
use victory_spirv::ops::{AddressingModel, ExecutionMode, ExecutionModel, MemoryModel};

fn module(cap: Option<u32>, accept_first: bool, with_body: bool, position_fetch: bool) -> Vec<u8> {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    declare(&mut b, position_fetch);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let rq = b.type_ray_query();
    let query = b.variable(rq, StorageClass::Private, None);
    let i32_ty = b.int(32, true);
    let sink = b.variable(i32_ty, StorageClass::Private, None);
    let void = b.void();
    let function = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, function.id, "main", &[query, sink]);
    b.execution_mode(function.id, ExecutionMode::LocalSize, &[32, 1, 1]);

    let structure = b.constant_u64(0x7f00_0000_0100);
    let f = |b: &mut Builder, v: f32| b.constant_f32(v);
    let origin = [f(&mut b, 1.0), f(&mut b, 2.0), f(&mut b, 3.0)];
    let direction = [f(&mut b, 0.0), f(&mut b, -1.0), f(&mut b, 0.0)];
    let walk = Walk {
        query,
        structure,
        flags: b.constant_u32(flags::ACCEPT_FIRST_HIT_AND_END_SEARCH | flags::CULL_BACK_FACING_TRIANGLES),
        mask: b.constant_u32(0xe5),
        origin,
        direction,
        tmin: f(&mut b, -0.5),
        tmax: f(&mut b, 3000.0),
        cap,
        accept_first,
    };
    let mut alpha = |b: &mut Builder, q: Id| {
        // A stand-in for the title's alpha test: commit when the candidate's
        // t is past 0.5.
        let f32_ty = b.float(32);
        let bool_ty = b.bool();
        let t = b.ray_query_get(Op::RayQueryGetIntersectionTKHR, f32_ty, q, Intersection::Candidate);
        let half = b.constant_f32(0.5);
        b.ford_greater_than(bool_ty, t, half)
    };
    let traced = trace(&mut b, &walk, if with_body { Some(&mut alpha) } else { None });
    let entry = b.constant_i32(0x4000_0000);
    for m in [
        Meaning::Hit,
        Meaning::Instance,
        Meaning::CommittedTOrEntry,
        Meaning::BaryI,
        Meaning::BaryJ,
        Meaning::HitKind,
        Meaning::Count,
        Meaning::Scratch,
    ] {
        let v = output(&mut b, i32_ty, m, &traced, entry);
        b.store(sink, v);
    }
    for v in [traced.instance_id, traced.instance_custom, traced.contribution, traced.geometry, traced.primitive] {
        let v = b.bitcast(i32_ty, v);
        b.store(sink, v);
    }
    if position_fetch {
        let positions = committed_positions(&mut b, query);
        let f32_ty = b.float(32);
        let x = b.module.id();
        b.module.op(Op::CompositeExtract, Some(f32_ty), Some(x), &[positions.0, 2, 1]);
        let x = b.bitcast(i32_ty, x);
        b.store(sink, x);
    }
    b.return_void();
    b.end_function(function);
    b.module.finish()
}

fn assert_valid(bytes: &[u8]) {
    match validate(bytes) {
        Validity::Valid | Validity::Unavailable => {}
        Validity::Invalid(why) => panic!("{why}"),
    }
}

#[test]
fn a_walk_without_a_body_validates() {
    assert_valid(&module(None, true, false, false));
}

#[test]
fn a_walk_with_a_candidate_body_and_the_consoles_cap_validates() {
    assert_valid(&module(Some(0xffff), true, true, false));
    assert_valid(&module(Some(0xffff), false, true, false));
}

#[test]
fn position_fetch_validates() {
    assert_valid(&module(Some(0xffff), true, true, true));
}

#[test]
fn the_shadow_sites_flags() {
    // vodka's RTShadowTrace32 headers: near sites accept-first, mask 0xE5;
    // far sites 0x204 | cull (16 or 32) | (0x80 or 0), mask 0xA0.
    assert_eq!(flags::ACCEPT_FIRST_HIT_AND_END_SEARCH | flags::SKIP_AABBS, 0x204);
    assert_eq!(flags::CULL_BACK_FACING_TRIANGLES, 16);
    assert_eq!(flags::CULL_FRONT_FACING_TRIANGLES, 32);
    assert_eq!(flags::CULL_NO_OPAQUE, 0x80);
}
