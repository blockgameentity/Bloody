//! Tests for `compute_slim` (`VICTORY_COMPUTE_SLIM=1`): edge-word simulation against
//! `spirv-val`, safety checks, and an env-gated sweep over cached `.spv` modules
//! (`COMPUTE_SLIM_SPV=<dir> [COMPUTE_SLIM_OUT=<dir>] ... compute_slim_sweep --no-capture`).

use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};

use super::super::guard_spv::{find_functions, to_words};
use super::super::late_fold::tests::{EDGES, T, count, module, same_by};

struct TRaw {
    u32_: Id,
    f32_: Id,
    x: Id,
}

/// Builds a compute module with `b.module.finish()` (no `victory_spirv::opt` pre-fold).
fn module_raw(body: impl FnOnce(&mut Builder, &TRaw) -> Id) -> Vec<u8> {
    let mut b = Builder::new();
    for c in [Capability::Shader, Capability::Int64, Capability::PhysicalStorageBufferAddresses] {
        b.capability(c);
    }
    b.extension("SPV_KHR_physical_storage_buffer");
    b.ext_inst_import("GLSL.std.450");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);
    let (void, _bool_) = (b.void(), b.bool());
    let (u32_, _i32_, u64_, f32_) = (b.int(32, false), b.int(32, true), b.int(64, false), b.float(32));
    let words = b.runtime_array(u64_);
    let block = b.struct_of(&[words]);
    b.decorate(block, Decoration::Block, &[]);
    b.member_decorate(block, 0, Decoration::Offset, &[0]);
    b.decorate(words, Decoration::ArrayStride, &[8]);
    let to_u64 = b.pointer(StorageClass::StorageBuffer, u64_);
    let to_u32 = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    let var = b.variable(block, StorageClass::StorageBuffer, None);
    b.decorate(var, Decoration::DescriptorSet, &[0]);
    b.decorate(var, Decoration::Binding, &[0]);
    let at: Vec<Id> = (0..4).map(|k| b.constant_u32(k)).collect();
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let mut word = |b: &mut Builder, k: usize| {
        let p = b.access_chain(to_u64, var, &[at[0], at[k]]);
        b.load(u64_, p)
    };
    let out = word(&mut b, 0);
    let [x, _y, _z] = [1, 2, 3].map(|k| {
        let v = word(&mut b, k);
        b.uconvert(u32_, v)
    });
    let r = body(&mut b, &TRaw { u32_, f32_, x });
    let p = b.convert_u_to_ptr(to_u32, out);
    b.store_aligned(p, r, 4);
    b.return_void();
    b.end_function(main);
    b.module.finish()
}

const GLSL_UMIN: u32 = 38;
const GLSL_SMAX: u32 = 42;

fn raw(b: &mut Builder, op: Op, ty: Id, args: &[Id]) -> Id {
    let id = b.module.id();
    let ops: Vec<u32> = args.iter().map(|x| x.0).collect();
    b.module.op(op, Some(ty), Some(id), &ops);
    id
}

fn glsl(b: &mut Builder, ty: Id, ext: u32, args: &[Id]) -> Id {
    let imp = Id(1); // `ext_inst_import("GLSL.std.450")` is the first id in `module`
    let id = b.module.id();
    let mut ops = Vec::with_capacity(2 + args.len());
    ops.push(imp.0);
    ops.push(ext);
    ops.extend(args.iter().map(|x| x.0));
    b.module.op(Op::ExtInst, Some(ty), Some(id), &ops);
    id
}

fn same(spv: &[u8]) -> Vec<u8> {
    same_by(spv, super::run, &EDGES)
}

#[test]
fn smax_zero_on_nonneg_is_removed_but_maybe_neg_is_kept() {
    let new = same(&module(|b, t| {
        let zero = b.constant_u32(0);
        let fifteen = b.constant_u32(15);
        let a = glsl(b, t.u32_, GLSL_SMAX, &[t.x, zero]);
        let a2 = glsl(b, t.u32_, GLSL_SMAX, &[a, zero]);
        let d = b.isub(t.u32_, a2, fifteen);
        glsl(b, t.u32_, GLSL_SMAX, &[d, zero])
    }));
    // Inner `SMax(x, 0)` and outer `SMax(d, 0)` remain; redundant `SMax(a, 0)` is gone.
    let smax_cnt = to_words(&new).unwrap().1.iter().filter(|i| i.op == Op::ExtInst as u32).count();
    assert_eq!(smax_cnt, 2, "expected 2 SMax ops after dropping redundant middle SMax");

    // `UMin(x, 0x7fff_ffff)` guarantees `[0, i32::MAX]`, so `SMax(u, 0)` disappears.
    let new2 = same(&module(|b, t| {
        let zero = b.constant_u32(0);
        let cap = b.constant_u32(0x7fff_ffff);
        let u = glsl(b, t.u32_, GLSL_UMIN, &[t.x, cap]);
        glsl(b, t.u32_, GLSL_SMAX, &[u, zero])
    }));
    assert_eq!(
        to_words(&new2).unwrap().1.iter().filter(|i| i.op == Op::ExtInst as u32).count(),
        1,
        "UMin capped at i32::MAX makes SMax(_, 0) redundant"
    );

    // Negative inputs must NOT drop `SMax(x, 0)`.
    let kept = module(|b, t| {
        let zero = b.constant_u32(0);
        glsl(b, t.u32_, GLSL_SMAX, &[t.x, zero])
    });
    assert!(super::run(&kept).is_none());
}

#[test]
fn uconvert_const_and_identities_fold() {
    let new = same(&module_raw(|b, t| {
        let u64_ = b.int(64, false);
        let k64 = b.constant_u32(64);
        let k28 = b.constant_u64(28);
        let w = b.uconvert(u64_, k64);
        let sum = b.iadd(u64_, w, k28);
        let back = b.uconvert(t.u32_, sum);
        let z = b.constant_u32(0);
        let tmp = b.iadd(t.u32_, t.x, z);
        b.iadd(t.u32_, tmp, back)
    }));
    assert_eq!(count(&new, Op::UConvert), 1, "only the used x input load remains");
}

#[test]
fn copy_object_and_bitcast_roundtrip_removed() {
    let new = same(&module_raw(|b, t| {
        let c = raw(b, Op::CopyObject, t.u32_, &[t.x]);
        let f = b.bitcast(t.f32_, c);
        let back = b.bitcast(t.u32_, f);
        let zero = b.constant_u32(0);
        b.iadd(t.u32_, back, zero)
    }));
    assert_eq!(count(&new, Op::CopyObject), 0);
    assert_eq!(count(&new, Op::Bitcast), 0);
}

#[test]
fn logical_not_cmp_inverts_integer_and_float_with_nan_exactness() {
    // Integer: `!(x < y)` -> `x >= y`.
    let new = same(&module(|b, t| {
        let c = raw(b, Op::ULessThan, t.bool_, &[t.x, t.y]);
        let n = raw(b, Op::LogicalNot, t.bool_, &[c]);
        b.select(t.u32_, n, t.x, t.y)
    }));
    assert_eq!(count(&new, Op::LogicalNot), 0);
    assert_eq!(count(&new, Op::UGreaterThanEqual), 1, "!(x < y) -> x >= y");

    // Non-select consumer: `!(x < y)` becomes `x >= y` (FUnordGreaterThanEqual for float).
    let words = [0u32, 0x3f80_0000, 0x4000_0000, 0x7fc0_0000, 0x8000_0000, 0xbf80_0000];
    let fnew = same_by(
        &module(|b, t| {
            let fx = b.bitcast(t.f32_, t.x);
            let fy = b.bitcast(t.f32_, t.y);
            let c1 = raw(b, Op::FOrdLessThan, t.bool_, &[fx, fy]);
            let n1 = raw(b, Op::LogicalNot, t.bool_, &[c1]);
            let c2 = raw(b, Op::FOrdGreaterThan, t.bool_, &[fx, fy]);
            let n2 = raw(b, Op::LogicalNot, t.bool_, &[c2]);
            let both = raw(b, Op::LogicalAnd, t.bool_, &[n1, n2]);
            let one = b.constant_u32(1);
            let zero = b.constant_u32(0);
            b.select(t.u32_, both, one, zero)
        }),
        super::run,
        &words,
    );
    assert_eq!(count(&fnew, Op::LogicalNot), 0);
    assert_eq!(count(&fnew, Op::FUnordGreaterThanEqual), 1);
    assert_eq!(count(&fnew, Op::FUnordLessThanEqual), 1);
}

#[test]
fn duplicate_umul_extended_and_constants_collapse() {
    let new = same(&module(|b, t| {
        let pair = b.struct_of(&[t.u32_, t.u32_]);
        let m1 = raw(b, Op::UMulExtended, pair, &[t.x, t.y]);
        let m2 = raw(b, Op::UMulExtended, pair, &[t.y, t.x]);
        let h1 = b.composite_extract(t.u32_, m1, 1);
        let h2 = b.composite_extract(t.u32_, m2, 1);
        b.iadd(t.u32_, h1, h2)
    }));
    assert_eq!(count(&new, Op::UMulExtended), 1);
    assert_eq!(count(&new, Op::CompositeExtract), 1);

    // Duplicate `OpConstant` with identical type/value merges cleanly (decorated stays separate).
    let spv = module(|b, t| {
        let a = b.module.id();
        b.module.op(Op::Constant, Some(t.u32_), Some(a), &[4096]);
        let c = b.module.id();
        b.module.op(Op::Constant, Some(t.u32_), Some(c), &[4096]);
        let s1 = b.iadd(t.u32_, t.x, a);
        let s2 = b.iadd(t.u32_, t.x, c);
        b.iadd(t.u32_, s1, s2)
    });
    let new_c = same(&spv);
    assert_eq!(count(&new_c, Op::IAdd), 2, "duplicate 4096 merges so x+4096 is computed once");
}

#[test]
fn folded_root_access_chain_loads_deduplicate() {
    let mut b = Builder::new();
    for c in [Capability::Shader, Capability::Int64, Capability::PhysicalStorageBufferAddresses] {
        b.capability(c);
    }
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);
    let void = b.void();
    let (u32_, u64_) = (b.int(32, false), b.int(64, false));
    let words = b.runtime_array(u64_);
    let block = b.struct_of(&[words]);
    b.decorate(block, Decoration::Block, &[]);
    b.member_decorate(block, 0, Decoration::Offset, &[0]);
    b.member_decorate(block, 0, Decoration::NonWritable, &[]);
    b.decorate(words, Decoration::ArrayStride, &[8]);
    let to_u64 = b.pointer(StorageClass::StorageBuffer, u64_);
    let to_u32 = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    let var = b.variable(block, StorageClass::StorageBuffer, None);
    b.decorate(var, Decoration::DescriptorSet, &[0]);
    b.decorate(var, Decoration::Binding, &[0]);
    let k0 = b.constant_u32(0);
    let k1 = b.constant_u32(1);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let p0 = b.access_chain(to_u64, var, &[k0, k0]);
    let out = b.load(u64_, p0);
    let p1a = b.access_chain(to_u64, var, &[k0, k1]);
    let v1a = b.load(u64_, p1a);
    let p1b = b.access_chain(to_u64, var, &[k0, k1]);
    let v1b = b.load(u64_, p1b);
    let sum = b.iadd(u64_, v1a, v1b);
    let res = b.uconvert(u32_, sum);
    let p = b.convert_u_to_ptr(to_u32, out);
    b.store_aligned(p, res, 4);
    b.return_void();
    b.end_function(main);
    let spv = b.module.finish();
    let new = same(&spv);
    assert_eq!(count(&new, Op::Load), 2, "duplicate folded root-slot load removed");
}

#[test]
fn decorated_results_are_preserved() {
    let spv = module(|b, t| {
        let c = raw(b, Op::CopyObject, t.u32_, &[t.x]);
        b.decorate(c, Decoration::RelaxedPrecision, &[]);
        c
    });
    assert!(super::run(&spv).is_none());
}

fn body_len(spv: &[u8]) -> usize {
    const LEFT_OUT: [Op; 4] = [Op::Label, Op::SelectionMerge, Op::LoopMerge, Op::Function];
    let insts = to_words(spv).unwrap().1;
    let counted = |r: &(usize, usize)| {
        insts[r.0..r.1]
            .iter()
            .filter(|i| i.op != 56 && !LEFT_OUT.iter().any(|&o| o as u32 == i.op))
            .count()
    };
    find_functions(&insts).iter().map(counted).sum()
}

#[test]
#[ignore = "sweep over extracted .spv modules when COMPUTE_SLIM_SPV is set"]
fn compute_slim_sweep() {
    let dir = std::env::var_os("COMPUTE_SLIM_SPV").expect("set COMPUTE_SLIM_SPV");
    let out_dir = std::env::var_os("COMPUTE_SLIM_OUT").map(std::path::PathBuf::from);
    if let Some(d) = &out_dir {
        std::fs::create_dir_all(d).unwrap();
    }
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "spv"))
        .collect();
    files.sort();
    let (mut sum_b, mut sum_a, mut changed) = (0usize, 0usize, 0usize);
    println!("{:<12} {:>7} {:>7} {:>7} {:>6} {:>7}", "shader", "before", "after", "delta", "pct", "val");
    for path in files {
        let bytes = std::fs::read(&path).unwrap();
        let before = body_len(&bytes);
        let new = super::run(&bytes);
        let after_bytes = new.as_deref().unwrap_or(&bytes);
        let after = body_len(after_bytes);
        let val = crate::validate::validate_subprocess(after_bytes);
        assert_eq!(val.reason(), None, "spirv-val failed on {}: {:?}", path.display(), val.reason());
        if let Some(d) = &out_dir {
            std::fs::write(d.join(path.file_name().unwrap()), after_bytes).unwrap();
        }
        if after < before {
            changed += 1;
        }
        sum_b += before;
        sum_a += after;
        let name = path.file_stem().unwrap().to_string_lossy();
        let pct = if before > 0 { (after as f64 - before as f64) * 100.0 / before as f64 } else { 0.0 };
        println!("{name:<12} {before:7} {after:7} {:+7} {pct:+5.1}% {:>7}", after as isize - before as isize, "OK");
    }
    let pct = if sum_b > 0 { (sum_a as f64 - sum_b as f64) * 100.0 / sum_b as f64 } else { 0.0 };
    println!("{:<12} {sum_b:7} {sum_a:7} {:+7} {pct:+5.1}% changed={changed}", "TOTAL", sum_a as isize - sum_b as isize);
}
