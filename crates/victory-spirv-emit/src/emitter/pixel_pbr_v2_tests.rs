//! Unit tests and W12-13 5-target shader sweep for `pixel_pbr_v2` upgrades
//! (LICM, LCA hoisting, integer range / `SMax` / no-wrap folding,
//! `NoContraction`-safe `legacy_mul`, and `OpSampledImage` locality).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::super::guard_spv::to_words;
use super::run;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn spirv_val_path() -> Option<String> {
    if let Ok(p) = std::env::var("VICTORY_SPIRV_VAL").or_else(|_| std::env::var("SPIRV_VAL")) {
        return Some(p);
    }
    if std::process::Command::new("spirv-val").arg("--version").output().is_ok() {
        return Some("spirv-val".into());
    }
    for cand in [
        "/nix/store/waldv9c4122pcbdf6n6600jmfhkm1nwp-spirv-tools-1.4.363.0/bin/spirv-val",
        "/nix/store/2077gjwvya4qyvhw28jjvas4s4zf4z6i-spirv-tools-1.4.363.0/bin/spirv-val",
    ] {
        if std::path::Path::new(cand).exists() {
            return Some(cand.into());
        }
    }
    None
}

fn assert_valid(bytes: &[u8], label: &str) {
    let tool = spirv_val_path().expect("spirv-val required");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("pbr_v2_w12_{}_{seq}.spv", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let out = std::process::Command::new(tool)
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&path)
        .output()
        .expect("spirv-val must execute");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "{label}: spirv-val failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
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

fn count_op(bytes: &[u8], op: Op) -> usize {
    let (_, insts) = to_words(bytes).unwrap();
    insts.iter().filter(|i| i.op == op as u32).count()
}

fn count_psb_loads(bytes: &[u8]) -> usize {
    let (w, insts) = to_words(bytes).unwrap();
    let mut psb_ptrs = victory_spirv::det::HashSet::default();
    for i in &insts {
        if (i.op == Op::ConvertUToPtr as u32 && i.len == 4)
            || ((i.op == Op::AccessChain as u32 || i.op == Op::InBoundsAccessChain as u32)
                && i.len >= 4
                && psb_ptrs.contains(&w[i.at + 3]))
        {
            psb_ptrs.insert(w[i.at + 2]);
        }
    }
    insts
        .iter()
        .filter(|i| i.op == Op::Load as u32 && i.len >= 4 && psb_ptrs.contains(&w[i.at + 3]))
        .count()
}

fn count_loop_ops(bytes: &[u8]) -> usize {
    let (w, insts) = to_words(bytes).unwrap();
    let mut depth = 0usize;
    let mut merge_stack: Vec<u32> = Vec::new();
    let mut total = 0usize;
    for i in &insts {
        if i.op == Op::Label as u32 {
            let lbl = w[i.at + 1];
            while merge_stack.last().copied() == Some(lbl) {
                merge_stack.pop();
                depth = depth.saturating_sub(1);
            }
            continue;
        }
        if i.op == Op::LoopMerge as u32 && i.len >= 3 {
            merge_stack.push(w[i.at + 1]);
            depth += 1;
        }
        if depth > 0 && !matches!(i.op, 54 | 55 | 56 | 248) {
            total += 1;
        }
    }
    total
}

fn simple_ps_builder() -> (Builder, victory_spirv::builder::Function) {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let func = b.function("main", void, &[], 0);
    b.execution_mode(func.id, ExecutionMode::OriginUpperLeft, &[]);
    (b, func)
}

#[test]
fn dom_smax_zero_and_nowrap_add_fold() {
    let (mut b, main_fn) = simple_ps_builder();
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let inp = b.variable(u32_ty, StorageClass::Input, None);
    let out = b.variable(u32_ty, StorageClass::Output, None);
    b.decorate(inp, Decoration::Flat, &[]);
    b.decorate(inp, Decoration::Location, &[0]);
    b.decorate(out, Decoration::Location, &[0]);
    b.entry_point(ExecutionModel::Fragment, main_fn.id, "main", &[inp, out]);

    let c0 = b.constant_u32(0);
    let c3 = b.constant_u32(3);
    let cm = b.constant_u32(0xff);
    let _ct = b.constant_bool(true);
    let _cf = b.constant_bool(false);
    let glsl = b.ext_inst_import("GLSL.std.450");

    let x = b.load(u32_ty, inp);
    let masked = b.bitwise_and(u32_ty, x, cm);
    let sm = b.ext_inst(u32_ty, glsl, 42, &[masked, c0]); // SMax(masked, 0) -> masked
    let sum = b.iadd(u32_ty, sm, c3);
    let nw = b.uge(bool_ty, sum, sm); // always true!
    let sel = b.select(u32_ty, nw, sum, c0);
    b.store(out, sel);
    b.return_void();
    b.end_function(main_fn);

    let before = b.module.finish();
    assert_valid(&before, "smax/nowrap before");
    let (after, st) = run(&before).expect("expected fold");
    assert_valid(&after, "smax/nowrap after");
    assert_eq!(count_op(&after, Op::ExtInst), 0);
    assert_eq!(count_op(&after, Op::UGreaterThanEqual), 0);
    assert_eq!(count_op(&after, Op::Select), 0);
    assert!(st.dom_cmps_folded >= 1 && st.dom_logic_folded >= 1, "st={st:?}");
}

#[test]
fn lca_hoists_duplicate_sibling_ops() {
    let (mut b, main_fn) = simple_ps_builder();
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let inp = b.variable(u32_ty, StorageClass::Input, None);
    let out = b.variable(u32_ty, StorageClass::Output, None);
    b.decorate(inp, Decoration::Flat, &[]);
    b.decorate(inp, Decoration::Location, &[0]);
    b.decorate(out, Decoration::Location, &[0]);
    b.entry_point(ExecutionModel::Fragment, main_fn.id, "main", &[inp, out]);

    let c0 = b.constant_u32(0);
    let c5 = b.constant_u32(5);
    let c7 = b.constant_u32(7);
    let x = b.load(u32_ty, inp);
    let cond = b.iequal(bool_ty, x, c0);
    let t = b.reserve_label();
    let f = b.reserve_label();
    let m = b.reserve_label();
    b.selection_merge(m, 0);
    b.branch_conditional(cond, t, f);

    let t = b.label(t.label);
    let at = b.iadd(u32_ty, x, c5);
    let bt = b.iadd(u32_ty, at, c7);
    b.branch(m);

    let f = b.label(f.label);
    let af = b.iadd(u32_ty, x, c5);
    b.branch(m);

    b.label(m.label);
    let p = b.phi(u32_ty, &[(bt, t), (af, f)]);
    b.store(out, p);
    b.return_void();
    b.end_function(main_fn);

    let before = b.module.finish();
    assert_valid(&before, "lca before");
    let (after, st) = run(&before).expect("expected hoist/dedup");
    assert_valid(&after, "lca after");
    assert_eq!(count_op(&after, Op::IAdd), 2, "st={st:?}");
}

#[test]
fn licm_hoists_invariant_chain_out_of_loop() {
    let (mut b, main_fn) = simple_ps_builder();
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let inp = b.variable(u32_ty, StorageClass::Input, None);
    let out = b.variable(u32_ty, StorageClass::Output, None);
    b.decorate(inp, Decoration::Flat, &[]);
    b.decorate(inp, Decoration::Location, &[0]);
    b.decorate(out, Decoration::Location, &[0]);
    b.entry_point(ExecutionModel::Fragment, main_fn.id, "main", &[inp, out]);

    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c4 = b.constant_u32(4);
    let c9 = b.constant_u32(9);
    let x = b.load(u32_ty, inp);
    let hdr = b.reserve_label();
    let body = b.reserve_label();
    let cont = b.reserve_label();
    let merge = b.reserve_label();
    b.branch(hdr);

    let hdr_l = b.label(hdr.label);
    let iv = b.phi(u32_ty, &[(c0, main_fn.entry), (c0, cont)]);
    let acc = b.phi(u32_ty, &[(c0, main_fn.entry), (c0, cont)]);
    let cmp = b.ult(bool_ty, iv, c4);
    b.loop_merge(merge, cont, 0);
    b.branch_conditional(cmp, body, merge);

    b.label(body.label);
    let inv1 = b.iadd(u32_ty, x, c9);
    let inv2 = b.bitwise_and(u32_ty, inv1, c9);
    let acc2 = b.iadd(u32_ty, acc, inv2);
    let iv2 = b.iadd(u32_ty, iv, c1);
    b.branch(cont);

    let cont_l = b.label(cont.label);
    b.branch(hdr);
    // Patch phi backedge operands.
    let _ = (hdr_l, cont_l, acc2, iv2);

    b.label(merge.label);
    b.store(out, acc);
    b.return_void();
    b.end_function(main_fn);

    let mut before = b.module.finish();
    // Patch phi backedge values directly in words.
    let words_mut = unsafe {
        std::slice::from_raw_parts_mut(before.as_mut_ptr() as *mut u32, before.len() / 4)
    };
    let mut phi_idx = 0usize;
    for at in 5..words_mut.len() {
        let len = (words_mut[at] >> 16) as usize;
        let op = words_mut[at] & 0xffff;
        if op == Op::Phi as u32 && len == 7 {
            words_mut[at + 5] = if phi_idx == 0 { iv2.0 } else { acc2.0 };
            phi_idx += 1;
        }
        if len == 0 {
            break;
        }
    }
    assert_valid(&before, "licm before");
    let loop_before = count_loop_ops(&before);
    let (after, st) = run(&before).expect("expected licm");
    assert_valid(&after, "licm after");
    assert!(count_loop_ops(&after) < loop_before, "loop ops did not drop: st={st:?}");
    assert!(st.licm_hoisted >= 1, "st={st:?}");
}

fn decode_cached_spv(cache: &str, hash: &str) -> Option<Vec<u8>> {
    let path = format!("{cache}/{}/{hash}.zst", &hash[..2]);
    if !std::path::Path::new(&path).exists() {
        return None;
    }
    let zout = std::process::Command::new("zstd")
        .args(["-dc", &path])
        .output()
        .expect("zstd decode");
    assert!(zout.status.success(), "zstd failed on {hash}");
    let raw = zout.stdout;
    let magic = [0x03u8, 0x02, 0x23, 0x07];
    let start = raw.windows(4).position(|w| w == magic).expect("SPIR-V magic");
    let mut pos = start + 20;
    let mut last_end = pos;
    while pos + 4 <= raw.len() {
        let hdr = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
        let cnt = (hdr >> 16) as usize;
        let op = hdr & 0xffff;
        if cnt == 0 || pos + cnt * 4 > raw.len() {
            break;
        }
        pos += cnt * 4;
        if op == Op::FunctionEnd as u32 {
            last_end = pos;
        }
    }
    Some(raw[start..last_end].to_vec())
}

#[test]
fn mem_forwards_readonly_fn_var_across_loop() {
    let (mut b, main_fn) = simple_ps_builder();
    let u32_ty = b.int(32, false);
    let bool_ty = b.bool();
    let inp = b.variable(u32_ty, StorageClass::Input, None);
    let out = b.variable(u32_ty, StorageClass::Output, None);
    b.decorate(inp, Decoration::Flat, &[]);
    b.decorate(inp, Decoration::Location, &[0]);
    b.decorate(out, Decoration::Location, &[0]);
    b.entry_point(ExecutionModel::Fragment, main_fn.id, "main", &[inp, out]);

    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c4 = b.constant_u32(4);
    let slot = b.function_variable(main_fn.entry, u32_ty, StorageClass::Function, None);
    let x = b.load(u32_ty, inp);
    b.store(slot, x);
    let hdr = b.reserve_label();
    let body = b.reserve_label();
    let cont = b.reserve_label();
    let merge = b.reserve_label();
    b.branch(hdr);

    b.label(hdr.label);
    let iv = b.phi(u32_ty, &[(c0, main_fn.entry), (c0, cont)]);
    let acc = b.phi(u32_ty, &[(c0, main_fn.entry), (c0, cont)]);
    let cmp = b.ult(bool_ty, iv, c4);
    b.loop_merge(merge, cont, 0);
    b.branch_conditional(cmp, body, merge);

    b.label(body.label);
    let v = b.load(u32_ty, slot);
    let acc2 = b.iadd(u32_ty, acc, v);
    let iv2 = b.iadd(u32_ty, iv, c1);
    b.branch(cont);

    b.label(cont.label);
    b.branch(hdr);

    b.label(merge.label);
    let after_v = b.load(u32_ty, slot);
    let res = b.iadd(u32_ty, acc, after_v);
    b.store(out, res);
    b.return_void();
    b.end_function(main_fn);

    let mut before = b.module.finish();
    let words_mut = unsafe {
        std::slice::from_raw_parts_mut(before.as_mut_ptr() as *mut u32, before.len() / 4)
    };
    let mut phi_idx = 0usize;
    for at in 5..words_mut.len() {
        let len = (words_mut[at] >> 16) as usize;
        let op = words_mut[at] & 0xffff;
        if op == Op::Phi as u32 && len == 7 {
            words_mut[at + 5] = if phi_idx == 0 { iv2.0 } else { acc2.0 };
            phi_idx += 1;
        }
        if len == 0 {
            break;
        }
    }
    assert_valid(&before, "mem loop before");
    let (after, st) = run(&before).expect("expected mem loop fwd");
    assert_valid(&after, "mem loop after");
    assert_eq!(st.mem_loads_fwd, 2, "st={st:?}");
    assert_eq!(count_op(&after, Op::Variable), 2);
}

#[test]
fn w12_13_five_targets_validate_and_measure() {
    let caches = [
        ("C3182", "/home/desu/.cache/victory/cache/spirv-3182e4ca0a3c44ba-w32-fc788-sf7f-il-p8ffa09e63da848cc"),
        ("FC774", "/home/desu/.cache/victory/cache/spirv-fc77475f3038e8b5-w32-fc788-sf7f-il-pef5839e1921dcbf1"),
    ];
    let targets = [
        ("7989d90bd6d04b9c", "ps_light_proxy_conservative"),
        ("000d0757f026318b", "TL_PS_NoDir_PBR_MATERIAL_STANDARD"),
        ("ed39f2d03ec43980", "TL_PS_NoDir_PBR_MATERIAL_SKIN"),
        ("2b01576397e1cc14", "PS_CompositeNMBNoise"),
        ("a08d5dedcc10d0b7", "PS_DeferredPedTexturedNC"),
    ];
    for (label, cache) in caches {
        if !std::path::Path::new(cache).exists() {
            continue;
        }
        for (hash, name) in targets {
            let Some(spv) = decode_cached_spv(cache, hash) else { continue };
            let b_ops = body_ops(&spv);
            let b_lp = count_loop_ops(&spv);
            let b_psb = count_psb_loads(&spv);
            let b_st = count_op(&spv, Op::Store);
            let b_pk = super::super::pbr_slim::max_peak_dwords(&spv).expect("pk");
            let t0 = Instant::now();
            let res = run(&spv);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            match res {
                None => {
                    eprintln!(
                        "{label} {hash} ({name}): UNCHANGED | ops={b_ops} lp={b_lp} psb={b_psb} st={b_st} pk={b_pk} | {ms:.1} ms | {}",
                        super::diagnose(&spv)
                    );
                }
                Some((after, st)) => {
                    assert_valid(&after, &format!("{label}_{hash}"));
                    assert!(
                        st.after_peak <= st.initial_peak,
                        "{label} {hash}: peak grew {} -> {}",
                        st.initial_peak,
                        st.after_peak
                    );
                    let a_ops = body_ops(&after);
                    let a_lp = count_loop_ops(&after);
                    let a_psb = count_psb_loads(&after);
                    let a_st = count_op(&after, Op::Store);
                    let diag = if (b_ops - a_ops) * 100 < b_ops {
                        format!(" | {}", super::diagnose(&spv))
                    } else {
                        String::new()
                    };
                    eprintln!(
                        "{label} {hash} ({name}): ops {b_ops}->{a_ops} ({:+.1}%) | lp {b_lp}->{a_lp} | psb {b_psb}->{a_psb} | st {b_st}->{a_st} | pk {b_pk}->{} | {ms:.1} ms | {st:?}{diag}",
                        (a_ops as f64 - b_ops as f64) * 100.0 / b_ops as f64,
                        st.after_peak
                    );
                }
            }
        }
    }
}
