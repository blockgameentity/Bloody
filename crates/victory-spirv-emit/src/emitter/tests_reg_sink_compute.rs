//! Tests and sweep for `VICTORY_REG_SINK_COMPUTE` (`emitter/reg_sink_compute.rs`).

use std::sync::atomic::{AtomicU64, Ordering};

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};

use super::*;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn spirv_val_path() -> String {
    std::env::var("SPIRV_VAL").unwrap_or_else(|_| {
        "/nix/store/2077gjwvya4qyvhw28jjvas4s4zf4z6i-spirv-tools-1.4.363.0/bin/spirv-val".into()
    })
}

fn validate(bytes: &[u8]) {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("reg_sink_compute_{}_{seq}.spv", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let out = std::process::Command::new(spirv_val_path())
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output()
        .expect("spirv-val must execute");
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success(), "spirv-val failed:\n{}", String::from_utf8_lossy(&out.stderr));
}

fn body_ops(bytes: &[u8]) -> usize {
    let Some((_w, insts)) = to_words(bytes) else { return 0 };
    find_functions(&insts)
        .into_iter()
        .map(|(s, e)| {
            insts[s..=e]
                .iter()
                .filter(|i| !matches!(i.op, 54 | 55 | 56 | 248))
                .count()
        })
        .sum()
}

fn peak_of(bytes: &[u8]) -> u32 {
    let (w, insts) = to_words(bytes).unwrap();
    let widths = Widths::of(&w, &insts);
    find_functions(&insts)
        .into_iter()
        .filter_map(|(fs, fe)| {
            let fn_words: Vec<Vec<u32>> = insts[fs..=fe]
                .iter()
                .filter(|i| i.op != OP_FUNCTION_END)
                .map(|i| w[i.at..i.at + i.len].to_vec())
                .collect();
            FnIr::parse(&fn_words, &widths).map(|fi| fi.max_peak())
        })
        .max()
        .unwrap_or(0)
}

#[test]
fn enabled_is_default_off() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::remove_var("VICTORY_REG_SINK_COMPUTE") };
    assert!(!enabled());
    unsafe { std::env::set_var("VICTORY_REG_SINK_COMPUTE", "0") };
    assert!(!enabled());
    unsafe { std::env::set_var("VICTORY_REG_SINK_COMPUTE", "1") };
    assert!(enabled());
    unsafe { std::env::remove_var("VICTORY_REG_SINK_COMPUTE") };
}

#[test]
fn folds_all_const_composite_construct() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let u32_t = b.int(32, false);
    let vec_t = b.vector(u32_t, 4);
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
    let cc = b.composite_construct(vec_t, &[c0, c1, c2, c3]);
    let ex = b.composite_extract(u32_t, cc, 2);
    let ac = b.access_chain(ptr_sb, sb_var, &[c0]);
    b.store(ac, ex);
    b.return_void();
    b.end_function(main);
    let bytes = b.finish();
    validate(&bytes);
    let (out, st) = run(&bytes).expect("should fold constant OpCompositeConstruct");
    validate(&out);
    assert_eq!(st.const_composites, 1, "{st:?}");
    let (_, insts) = to_words(&out).unwrap();
    assert!(insts.iter().any(|i| i.op == OP_CONSTANT_COMPOSITE));
    assert!(!insts.iter().any(|i| i.op == OP_COMPOSITE_CONSTRUCT));
}

#[test]
#[ignore = "sweep over target .spv modules when REG_SINK_SPV is set"]
fn reg_sink_compute_sweep() {
    let dir = std::env::var_os("REG_SINK_SPV").expect("set REG_SINK_SPV");
    let out_dir = std::env::var_os("REG_SINK_OUT").map(std::path::PathBuf::from);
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
        "{:<18} {:>6} {:>6} {:>6} | {:>7} {:>7} {:>7} | stats",
        "shader", "pk_in", "pk_out", "delta", "ops_in", "ops_out", "op_d"
    );
    for p in files {
        let bytes = std::fs::read(&p).unwrap();
        let name = p.file_stem().unwrap().to_string_lossy();
        let pk_in = peak_of(&bytes);
        let ops_in = body_ops(&bytes);
        let (out, st) = match run(&bytes) {
            Some((b, s)) => (b, s),
            None => (bytes.clone(), Stats::default()),
        };
        validate(&out);
        let pk_out = peak_of(&out);
        let ops_out = body_ops(&out);
        if let Some(d) = &out_dir {
            std::fs::write(d.join(format!("{name}.spv")), &out).unwrap();
        }
        println!(
            "{name:<18} {pk_in:6} {pk_out:6} {:+6} | {ops_in:7} {ops_out:7} {:+7} | cc={} sunk={} remat={} clones={} dce={}",
            pk_out as isize - pk_in as isize,
            ops_out as isize - ops_in as isize,
            st.const_composites,
            st.sunk,
            st.remat,
            st.clones,
            st.dce_removed,
        );
    }
}
