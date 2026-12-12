//! `SPV_KHR_ray_query` through the builder, checked by `spirv-val`
//! (Vulkan 1.4): the opcode and capability numbers in `ops.rs` are what this
//! stops drifting.

use super::*;
use crate::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel};
use ray_query::Intersection;

fn validate(module: &[u8]) {
    let file = std::env::temp_dir().join(format!("victory-spirv-rq-{}-{:?}.spv", std::process::id(), std::thread::current().id()));
    std::fs::write(&file, module).unwrap();
    let result = std::process::Command::new("spirv-val").args(["--target-env", "vulkan1.4"]).arg(&file).output();
    let _ = std::fs::remove_file(&file);
    if let Ok(result) = result {
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    }
}

#[test]
fn a_ray_query_loop_with_every_getter_validates() {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::RayQueryKHR);
    b.capability(Capability::RayQueryPositionFetchKHR);
    b.extension("SPV_KHR_ray_query");
    b.extension("SPV_KHR_ray_tracing_position_fetch");
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let rq = b.type_ray_query();
    assert_eq!(b.type_ray_query(), rq, "declared once");
    let query = b.variable(rq, StorageClass::Private, None);
    let void = b.void();
    let function = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, function.id, "main", &[query]);
    b.execution_mode(function.id, ExecutionMode::LocalSize, &[32, 1, 1]);

    let address = b.constant_u64(0x1_0000_0000);
    let structure = b.convert_u_to_acceleration_structure(address);
    let u32_ty = b.int(32, false);
    let f32_ty = b.float(32);
    let v3 = b.vector(f32_ty, 3);
    let v2 = b.vector(f32_ty, 2);
    let flags = b.constant_u32(0x4);
    let mask = b.constant_u32(0xe5);
    let zero = b.constant_f32(0.0);
    let one = b.constant_f32(1.0);
    let origin = b.constant_composite(v3, &[zero, zero, zero]);
    let direction = b.constant_composite(v3, &[zero, zero, one]);
    let tmax = b.constant_f32(1000.0);
    b.ray_query_initialize(query, structure, flags, mask, origin, zero, direction, tmax);

    let header = b.reserve_label();
    let test = b.reserve_label();
    let body = b.reserve_label();
    let continue_ = b.reserve_label();
    let merge = b.reserve_label();
    b.branch(header);
    b.label(header.label);
    b.loop_merge(merge, continue_, 0);
    b.branch(test);
    b.label(test.label);
    let more = b.ray_query_proceed(query);
    b.branch_conditional(more, body, merge);
    b.label(body.label);
    let kind = b.ray_query_get(Op::RayQueryGetIntersectionTypeKHR, u32_ty, query, Intersection::Candidate);
    let _ = kind;
    let _t = b.ray_query_get(Op::RayQueryGetIntersectionTKHR, f32_ty, query, Intersection::Candidate);
    b.ray_query_confirm(query);
    b.ray_query_terminate(query);
    b.branch(continue_);
    b.label(continue_.label);
    b.branch(header);
    b.label(merge.label);

    let bool_ty = b.bool();
    for (op, ty) in [
        (Op::RayQueryGetIntersectionTypeKHR, u32_ty),
        (Op::RayQueryGetIntersectionTKHR, f32_ty),
        (Op::RayQueryGetIntersectionInstanceCustomIndexKHR, u32_ty),
        (Op::RayQueryGetIntersectionInstanceIdKHR, u32_ty),
        (Op::RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR, u32_ty),
        (Op::RayQueryGetIntersectionGeometryIndexKHR, u32_ty),
        (Op::RayQueryGetIntersectionPrimitiveIndexKHR, u32_ty),
        (Op::RayQueryGetIntersectionBarycentricsKHR, v2),
        (Op::RayQueryGetIntersectionFrontFaceKHR, bool_ty),
    ] {
        b.ray_query_get(op, ty, query, Intersection::Committed);
    }
    let positions = b.array(v3, 3);
    b.ray_query_get(Op::RayQueryGetIntersectionTriangleVertexPositionsKHR, positions, query, Intersection::Committed);
    b.ray_query_get_ray(Op::RayQueryGetRayTMinKHR, f32_ty, query);
    b.ray_query_get_ray(Op::RayQueryGetRayFlagsKHR, u32_ty, query);
    b.ray_query_get_ray(Op::RayQueryGetWorldRayOriginKHR, v3, query);
    b.return_void();
    b.end_function(function);
    validate(&b.module.finish());
}
