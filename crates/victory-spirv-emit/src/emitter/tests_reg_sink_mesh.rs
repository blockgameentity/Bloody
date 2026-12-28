//! Tests for `VICTORY_REG_SINK_MESH` (`emitter/reg_sink_mesh.rs`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::super::guard_spv::{OP_DECORATE, ops_of, to_words};
use super::super::hoist_gate::{Gate, Widths};
use super::super::reg_sink_mesh_live::{Block, Cfg};
use super::super::sim::{self, mem::Hooks};
use super::{Stats, enabled, run};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn spirv_val_path() -> String {
    std::env::var("SPIRV_VAL").unwrap_or_else(|_| {
        "/nix/store/2077gjwvya4qyvhw28jjvas4s4zf4z6i-spirv-tools-1.4.363.0/bin/spirv-val".into()
    })
}

fn validate(bytes: &[u8]) {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("reg_sink_mesh_{}_{seq}.spv", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let out = std::process::Command::new(spirv_val_path())
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output()
        .expect("spirv-val must execute");
    if !out.status.success() {
        let dis = std::process::Command::new(
            "/nix/store/2077gjwvya4qyvhw28jjvas4s4zf4z6i-spirv-tools-1.4.363.0/bin/spirv-dis",
        )
        .arg(&path)
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).lines().take(45).collect::<Vec<_>>().join("\n"))
        .unwrap_or_default();
        let _ = std::fs::remove_file(&path);
        panic!(
            "spirv-val failed:\n{}\nhead:\n{dis}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let _ = std::fs::remove_file(&path);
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

fn hoist_gate_peak(bytes: &[u8]) -> u32 {
    let (w, insts) = to_words(bytes).unwrap();
    let widths = Widths::of(&w, &insts);
    let mut blocks: Vec<Block> = Vec::new();
    let mut in_fn = false;
    for &i in &insts {
        if i.op == Op::Function as u32 {
            in_fn = true;
        }
        if !in_fn {
            continue;
        }
        if i.op == Op::FunctionEnd as u32 {
            break;
        }
        let words = w[i.at..i.at + i.len].to_vec();
        if i.op == Op::Label as u32 {
            blocks.push(Block { label: words[1], label_words: words, insts: Vec::new() });
        } else if let Some(b) = blocks.last_mut() {
            b.insts.push(words);
        }
    }
    let cfg = Cfg::build(&blocks);
    let views: Vec<_> = blocks.iter().map(|b| (b.label, b.insts.iter().map(Vec::as_slice))).collect();
    Gate::new(&widths, &views, cfg.preds, None).peak().iter().copied().max().unwrap_or(0)
}

struct SimMem {
    mem: HashMap<u64, u32>,
    storage: Vec<u64>,
}

impl Hooks for SimMem {
    fn storage(&mut self, _s: u32, _b: u32) -> Option<Vec<u64>> {
        Some(self.storage.clone())
    }
    fn load(&mut self, a: u64, _b: u32) -> u64 {
        u64::from(self.mem.get(&a).copied().unwrap_or(0))
    }
    fn store(&mut self, a: u64, _b: u32, v: u64) {
        self.mem.insert(a, v as u32);
    }
    fn lane(&self) -> u32 {
        0
    }
}

fn run_psb(spv: &[u8], addr_in: u64, val_in: u32) -> u32 {
    let mut mem = SimMem { mem: HashMap::new(), storage: vec![addr_in] };
    mem.mem.insert(addr_in, val_in);
    let _ = sim::run_hooked(spv, &[], &mut mem);
    mem.mem.get(&(addr_in + 4)).copied().unwrap_or(0xDEAD_BEEF)
}

#[test]
fn switch_is_default_off() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::remove_var("VICTORY_REG_SINK_MESH") };
    assert!(!enabled());
    unsafe { std::env::set_var("VICTORY_REG_SINK_MESH", "1") };
    assert!(enabled());
    unsafe { std::env::set_var("VICTORY_REG_SINK_MESH", "0") };
    assert!(!enabled());
    unsafe { std::env::remove_var("VICTORY_REG_SINK_MESH") };
}

fn build_pressure_shader(split_early: bool, no_contraction: bool, psb_across_store: bool) -> Vec<u8> {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);
    let void = b.void();
    let bool_t = b.bool();
    let u32_t = b.int(32, false);
    let f32_t = b.float(32);
    let u64_t = b.int(64, false);
    let rt = b.runtime_array(u64_t);
    b.decorate(rt, Decoration::ArrayStride, &[8]);
    let sb_s = b.struct_of(&[rt]);
    b.decorate(sb_s, Decoration::Block, &[]);
    b.member_decorate(sb_s, 0, Decoration::Offset, &[0]);
    let ptr_sb = b.pointer(StorageClass::StorageBuffer, u64_t);
    let ptr_psb = b.pointer(StorageClass::PhysicalStorageBuffer, u32_t);
    let sb_var = b.variable(sb_s, StorageClass::StorageBuffer, None);
    b.decorate(sb_var, Decoration::DescriptorSet, &[0]);
    b.decorate(sb_var, Decoration::Binding, &[0]);
    let c0 = b.constant_u32(0);
    let c4 = b.constant_u64(4);
    let c8 = b.constant_u64(8);
    let c99 = b.constant_u32(99);
    let f1 = b.constant_f32(1.0);
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[sb_var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[64, 1, 1]);

    let ac0 = b.access_chain(ptr_sb, sb_var, &[c0, c0]);
    let addr = b.load(u64_t, ac0);
    let p_in = b.convert_u_to_ptr(ptr_psb, addr);
    let base = b.load_aligned(u32_t, p_in, 4);
    let addr_out = b.iadd(u64_t, addr, c4);
    let p_out = b.convert_u_to_ptr(ptr_psb, addr_out);
    let addr_side = b.iadd(u64_t, addr, c8);
    let p_side = b.convert_u_to_ptr(ptr_psb, addr_side);

    // Optional PSB load defined before a store (must NEVER be moved across the store!).
    let guarded_psb = if psb_across_store {
        let v = b.load_aligned(u32_t, p_in, 4);
        b.store_aligned(p_in, c99, 4);
        Some(v)
    } else {
        None
    };

    let mut vals = Vec::new();
    for k in 0..145u32 {
        let ck = b.constant_u32(k + 3);
        vals.push(b.iadd(u32_t, base, ck));
    }
    let nc_val = if no_contraction {
        let bf = b.bitcast(f32_t, base);
        let fv = b.fadd(f32_t, bf, f1); // Builder::fadd decorates fv with NoContraction.
        Some(fv)
    } else {
        None
    };
    let mut early_acc = base;
    if split_early {
        for &v in vals.iter().take(20) {
            early_acc = b.iadd(u32_t, early_acc, v);
        }
    }
    let cond = b.iequal(bool_t, base, c0);
    let l_mid = b.reserve_label();
    let l_end = b.reserve_label();
    b.selection_merge(l_end, 0);
    b.branch_conditional(cond, l_mid, l_end);
    b.label(l_mid.label);
    let mut locals = Vec::new();
    for k in 0..20u32 {
        let ck = b.constant_u32(k + 500);
        locals.push(b.iadd(u32_t, early_acc, ck));
    }
    let mut lacc = early_acc;
    for lv in locals {
        lacc = b.iadd(u32_t, lacc, lv);
    }
    b.store_aligned(p_side, lacc, 4);
    if psb_across_store {
        let scope = b.constant_u32(2); // Scope::Workgroup
        let sem = b.constant_u32(0);
        b.control_barrier(scope, scope, sem);
    }
    b.branch(l_end);
    b.label(l_end.label);
    let mut acc = base;
    for v in vals {
        acc = b.iadd(u32_t, acc, v);
    }
    if let Some(fv) = nc_val {
        let bi = b.bitcast(u32_t, fv);
        acc = b.iadd(u32_t, acc, bi);
    }
    if let Some(gv) = guarded_psb {
        acc = b.iadd(u32_t, acc, gv);
    }
    b.store_aligned(p_out, acc, 4);
    b.return_void();
    b.end_function(main);
    b.finish()
}

#[test]
fn high_pressure_pure_sink_lowers_peak_and_matches_sim() {
    let spv = build_pressure_shader(false, false, false);
    validate(&spv);
    let ref_out = run_psb(&spv, 0x1000_0000, 7);
    let (opt, st): (Vec<u8>, Stats) = run(&spv).expect("expected reg_sink_mesh to lower peak");
    validate(&opt);
    assert!(st.final_peak < st.initial_peak, "peak must drop: {st:?}");
    assert!(st.sunk > 0 || st.remat > 0, "expected sink/remat: {st:?}");
    assert_eq!(run_psb(&opt, 0x1000_0000, 7), ref_out, "sim mismatch after pure sink");
    let (opt2, st2) = run(&spv).unwrap();
    assert_eq!(st, st2);
    assert_eq!(opt, opt2);
}

#[test]
fn split_range_remat_lowers_peak_and_matches_sim() {
    let spv = build_pressure_shader(true, true, false);
    validate(&spv);
    let ref_out = run_psb(&spv, 0x1000_0000, 11);
    let (opt, st) = run(&spv).expect("expected split-range remat to lower peak");
    validate(&opt);
    assert!(st.final_peak < st.initial_peak, "peak must drop: {st:?}");
    assert_eq!(run_psb(&opt, 0x1000_0000, 11), ref_out, "sim mismatch after split remat");
    // Verify every OpFAdd in the output carries NoContraction.
    let (w, insts) = to_words(&opt).unwrap();
    let nc: std::collections::HashSet<u32> = insts
        .iter()
        .filter(|i| i.op == OP_DECORATE)
        .filter_map(|i| {
            let o = ops_of(&w, *i);
            (o.len() >= 2 && o[1] == Decoration::NoContraction as u32).then_some(o[0])
        })
        .collect();
    for i in insts.iter().filter(|i| i.op == Op::FAdd as u32) {
        let rid = ops_of(&w, *i)[1];
        assert!(nc.contains(&rid), "cloned FAdd %{rid} lost NoContraction");
    }
}

#[test]
fn psb_load_refused_across_store_and_barrier() {
    let spv = build_pressure_shader(false, false, true);
    validate(&spv);
    let ref_out = run_psb(&spv, 0x1000_0000, 42);
    let (opt, st) = run(&spv).expect("pure ops still lower peak");
    validate(&opt);
    assert!(st.final_peak < st.initial_peak, "peak must drop: {st:?}");
    // Critical soundness check: output must still observe pre-store value (42), never post-store (99)!
    assert_eq!(run_psb(&opt, 0x1000_0000, 42), ref_out, "PSB load moved across store/barrier!");
}

#[test]
#[ignore = "sweep over extracted target .spv modules when REG_SINK_MESH_SPV is set"]
fn reg_sink_mesh_sweep() {
    let dir = std::env::var_os("REG_SINK_MESH_SPV").expect("set REG_SINK_MESH_SPV");
    let out_dir = std::env::var_os("REG_SINK_MESH_OUT").map(std::path::PathBuf::from);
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
        "{:<22} {:>6} {:>6} {:>6} | {:>5} -> {:>5} | {:>5} -> {:>5} | {:>4} {:>4} {:>5} {:>4}",
        "shader", "before", "after", "delta", "pk_in", "pk_out", "hg_in", "hg_out", "sunk", "rem",
        "clone", "dce"
    );
    for p in files {
        let bytes = std::fs::read(&p).unwrap();
        let name = p.file_stem().unwrap().to_string_lossy();
        let before = body_ops(&bytes);
        let hg_in = hoist_gate_peak(&bytes);
        let (res, st) = match run(&bytes) {
            Some((b, s)) => (b, s),
            None => (bytes.clone(), Stats::default()),
        };
        validate(&res);
        let after = body_ops(&res);
        let hg_out = hoist_gate_peak(&res);
        if let Some(d) = &out_dir {
            std::fs::write(d.join(format!("{name}.sink.spv")), &res).unwrap();
        }
        println!(
            "{name:<22} {before:6} {after:6} {:+6} | {:5} -> {:5} | {:5} -> {:5} | {:4} {:4} {:5} {:4}",
            after as isize - before as isize,
            st.initial_peak,
            st.final_peak,
            hg_in,
            hg_out,
            st.sunk,
            st.remat,
            st.cloned_ops,
            st.dce_removed,
        );
    }
}
