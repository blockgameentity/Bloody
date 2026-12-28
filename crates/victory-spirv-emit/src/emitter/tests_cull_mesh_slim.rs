//! Tests for `VICTORY_CULL_MESH_SLIM` (`emitter/cull_mesh_slim.rs`).

use std::sync::atomic::{AtomicU64, Ordering};

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};

use super::super::guard_spv::to_words;
use super::{Stats, enabled, run};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn spirv_val_path() -> String {
    std::env::var("SPIRV_VAL").unwrap_or_else(|_| {
        "/nix/store/2077gjwvya4qyvhw28jjvas4s4zf4z6i-spirv-tools-1.4.363.0/bin/spirv-val".into()
    })
}

fn validate(bytes: &[u8]) {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("cull_mesh_slim_{}_{seq}.spv", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let out = std::process::Command::new(spirv_val_path())
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output()
        .expect("spirv-val must execute");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "spirv-val failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn count_op(bytes: &[u8], op: Op) -> usize {
    let (_, insts) = to_words(bytes).unwrap();
    insts.iter().filter(|i| i.op == op as u32).count()
}

fn body_ops(bytes: &[u8]) -> usize {
    let (_, insts) = to_words(bytes).unwrap();
    let mut in_fn = false;
    insts
        .iter()
        .filter(|i| {
            if i.op == Op::Function as u32 {
                in_fn = true;
            }
            in_fn && !matches!(i.op, 54 | 55 | 56 | 248)
        })
        .count()
}

#[test]
fn switch_is_default_on() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::remove_var("VICTORY_CULL_MESH_SLIM") };
    assert!(enabled());
    unsafe { std::env::set_var("VICTORY_CULL_MESH_SLIM", "0") };
    assert!(!enabled());
    unsafe { std::env::remove_var("VICTORY_CULL_MESH_SLIM") };
}

#[test]
fn fn_var_forward_and_dse_works_and_validates() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let bool_t = b.bool();
    let u32_t = b.int(32, false);
    let sb_s = b.struct_of(&[u32_t]);
    b.decorate(sb_s, Decoration::Block, &[]);
    b.member_decorate(sb_s, 0, Decoration::Offset, &[0]);
    let ptr_sb = b.pointer(StorageClass::StorageBuffer, u32_t);
    let sb_var = b.variable(sb_s, StorageClass::StorageBuffer, None);
    b.decorate(sb_var, Decoration::DescriptorSet, &[0]);
    b.decorate(sb_var, Decoration::Binding, &[0]);
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c2 = b.constant_u32(2);
    let c3 = b.constant_u32(3);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[sb_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[64, 1, 1]);
    let v = b.function_variable(main.entry, u32_t, StorageClass::Function, None);
    b.store(v, c1); // dead (overwritten before load)
    b.store(v, c2); // forwarded to load below, then dead
    let lv = b.load(u32_t, v);
    let sum = b.iadd(u32_t, lv, c3);
    let ac = b.access_chain(ptr_sb, sb_var, &[c0]);
    let cond = b.iequal(bool_t, lv, c2);
    let l_then = b.reserve_label();
    let l_else = b.reserve_label();
    let l_merge = b.reserve_label();
    b.selection_merge(l_merge, 0);
    b.branch_conditional(cond, l_then, l_else);
    b.label(l_then.label);
    b.store(v, sum);
    b.branch(l_merge);
    b.label(l_else.label);
    b.store(v, sum);
    b.branch(l_merge);
    b.label(l_merge.label);
    let lv2 = b.load(u32_t, v);
    b.store(ac, lv2);
    b.store(v, c1); // dead at exit
    b.return_void();
    b.end_function(main);
    let spv = b.finish();
    validate(&spv);
    let (opt, st): (Vec<u8>, Stats) = run(&spv).expect("expected fn_var_fwd_and_dse to fire");
    validate(&opt);
    assert!(st.fn_fwd >= 1, "expected fn_var fwd: {st:?}");
    assert!(st.fn_dse >= 2, "expected dead stores eliminated: {st:?}");
    assert_eq!(count_op(&opt, Op::Store), 1, "only the SB store should remain");
}

#[test]
fn scoped_sb_and_psb_gvn_respects_stores() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);
    let void = b.void();
    let u32_t = b.int(32, false);
    let u64_t = b.int(64, false);
    let rarr = b.runtime_array(u64_t);
    b.decorate(rarr, Decoration::ArrayStride, &[8]);
    let sb_s = b.struct_of(&[rarr]);
    b.decorate(sb_s, Decoration::Block, &[]);
    b.member_decorate(sb_s, 0, Decoration::Offset, &[0]);
    b.member_decorate(sb_s, 0, Decoration::NonWritable, &[]);
    let ptr_sb_u64 = b.pointer(StorageClass::StorageBuffer, u64_t);
    let ptr_psb_u32 = b.pointer(StorageClass::PhysicalStorageBuffer, u32_t);
    let sb_var = b.variable(sb_s, StorageClass::StorageBuffer, None);
    b.decorate(sb_var, Decoration::DescriptorSet, &[0]);
    b.decorate(sb_var, Decoration::Binding, &[0]);
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[sb_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[64, 1, 1]);
    let ac1 = b.access_chain(ptr_sb_u64, sb_var, &[c0, c0]);
    let addr1 = b.load(u64_t, ac1);
    let ac2 = b.access_chain(ptr_sb_u64, sb_var, &[c0, c0]);
    let addr2 = b.load(u64_t, ac2);
    let p1 = b.convert_u_to_ptr(ptr_psb_u32, addr1);
    let v1 = b.load_aligned(u32_t, p1, 4);
    let p2 = b.convert_u_to_ptr(ptr_psb_u32, addr2);
    let v2 = b.load_aligned(u32_t, p2, 4);
    let sum1 = b.iadd(u32_t, v1, v2);
    b.store_aligned(p1, sum1, 4);
    let v3 = b.load_aligned(u32_t, p1, 4);
    let v4 = b.load_aligned(u32_t, p2, 4);
    let sum2 = b.iadd(u32_t, v3, v4);
    let ac_out = b.access_chain(ptr_sb_u64, sb_var, &[c0, c1]);
    let out_addr = b.load(u64_t, ac_out);
    let p_out = b.convert_u_to_ptr(ptr_psb_u32, out_addr);
    b.store_aligned(p_out, sum2, 4);
    b.return_void();
    b.end_function(main);
    let spv = b.finish();
    validate(&spv);
    let (opt, st) = run(&spv).expect("expected scoped_mem_gvn to fire");
    validate(&opt);
    assert_eq!(st.sb_gvn, 1, "NonWritable SB load should CSE: {st:?}");
    assert_eq!(st.psb_gvn, 2, "1 pre-store + 1 post-store PSB load should CSE: {st:?}");
    assert_eq!(count_op(&opt, Op::Load), 4, "must keep post-store PSB reload: {st:?}");
}

#[test]
#[ignore = "sweep over extracted target .spv modules when CULL_MESH_SLIM_SPV is set"]
fn cull_mesh_slim_sweep() {
    let dir = std::env::var_os("CULL_MESH_SLIM_SPV").expect("set CULL_MESH_SLIM_SPV");
    let out_dir = std::env::var_os("CULL_MESH_SLIM_OUT").map(std::path::PathBuf::from);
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
    println!(
        "{:<18} {:>6} {:>6} {:>6} | {:>6} {:>6} | stats",
        "shader", "base", "alone", "delta", "stack", "+cms"
    );
    let (mut tb, mut ta, mut ts, mut tsc) = (0usize, 0usize, 0usize, 0usize);
    for p in files {
        let bytes = std::fs::read(&p).unwrap();
        let name = p.file_stem().unwrap().to_string_lossy();
        let base = body_ops(&bytes);
        tb += base;
        let (alone_bytes, st_a) = match run(&bytes) {
            Some((b, s)) => (b, s),
            None => (bytes.clone(), Stats::default()),
        };
        validate(&alone_bytes);
        let alone = body_ops(&alone_bytes);
        ta += alone;
        let mut stacked = bytes.clone();
        if let Some((m, _)) = super::super::mesh_opt_v2::run(&stacked) {
            stacked = m;
        }
        if let Some(c) = super::super::compute_slim::run(&stacked) {
            stacked = c;
        }
        let s_before = body_ops(&stacked);
        ts += s_before;
        let (s_after_bytes, st_s) = match run(&stacked) {
            Some((b, s)) => (b, s),
            None => (stacked.clone(), Stats::default()),
        };
        validate(&s_after_bytes);
        let s_after = body_ops(&s_after_bytes);
        tsc += s_after;
        if let Some(d) = &out_dir {
            std::fs::write(d.join(format!("{name}.alone.spv")), &alone_bytes).unwrap();
            std::fs::write(d.join(format!("{name}.stack.spv")), &s_after_bytes).unwrap();
        }
        println!(
            "{name:<18} {base:6} {alone:6} {:+6} | {s_before:6} {s_after:6} ({:+5}) | dd={} cf={} mm={} fwd={} dse={} sb={} psb={} gvn={} lca={} dce={} | +s: fwd={} dse={} sb={} psb={} gvn={} lca={} dce={}",
            alone as isize - base as isize,
            s_after as isize - s_before as isize,
            st_a.const_dedup, st_a.const_folded, st_a.minmax_folded, st_a.fn_fwd, st_a.fn_dse,
            st_a.sb_gvn, st_a.psb_gvn, st_a.pure_gvn, st_a.lca_hoisted, st_a.dce_removed,
            st_s.fn_fwd, st_s.fn_dse, st_s.sb_gvn, st_s.psb_gvn, st_s.pure_gvn, st_s.lca_hoisted, st_s.dce_removed,
        );
    }
    println!(
        "{:<18} {tb:6} {ta:6} {:+6} ({:+.2}%) | {ts:6} {tsc:6} ({:+6}, {:+.2}%)",
        "TOTAL",
        ta as isize - tb as isize,
        100.0 * (ta as f64 - tb as f64) / tb as f64,
        tsc as isize - ts as isize,
        100.0 * (tsc as f64 - ts as f64) / ts as f64,
    );
}
