use std::io::Write;
use std::process::{Command, Stdio};

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{
    AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
};

use super::guard_spv::to_words;
use super::{cfg_simplify, late_gvn, private_promote};

fn spirv_val(bytes: &[u8]) {
    let mut child = Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn spirv-val");
    child.stdin.take().unwrap().write_all(bytes).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "spirv-val failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn count_op(bytes: &[u8], target: Op) -> usize {
    let (_, insts) = to_words(bytes).expect("valid spv");
    insts.iter().filter(|i| i.op == target as u32).count()
}

/// Entry-diamond `Private` global: stored in entry (`0`) and `init`, reloaded twice after merge.
/// Also tests a helper-read `Private` var (stores kept!) and a helper-written var (untouched!).
#[test]
fn private_promote_diamond_and_single_store() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let u32_ = b.int(32, false);
    let bool_ = b.bool();
    let c0 = b.constant_u32(0);
    let c1 = b.constant_u32(1);
    let c7 = b.constant_u32(7);
    let p_diamond = b.variable(u32_, StorageClass::Private, None);
    let p_single = b.variable(u32_, StorageClass::Private, None);
    let p_helper_rd = b.variable(u32_, StorageClass::Private, None);
    let p_helper_wr = b.variable(u32_, StorageClass::Private, None);
    let out_v = b.variable(u32_, StorageClass::Output, None);
    b.decorate_location(out_v, 0);

    // Helper reads p_helper_rd and writes p_helper_wr.
    let hf = b.function("helper", u32_, &[], 0);
    let hr = b.load(u32_, p_helper_rd);
    b.store(p_helper_wr, c7);
    b.return_value(hr);
    b.end_function(hf);

    let f = b.function("main", void, &[], 0);
    b.entry_point(
        ExecutionModel::Fragment,
        f.id,
        "main",
        &[p_diamond, p_single, p_helper_rd, p_helper_wr, out_v],
    );
    b.execution_mode(f.id, ExecutionMode::OriginUpperLeft, &[]);
    b.store(p_single, c7);
    b.store(p_diamond, c0);
    b.store(p_helper_rd, c0);
    let cond = b.inotequal(bool_, c1, c0);
    let init_l = b.reserve_label().label;
    let merge_l = b.reserve_label().label;
    let init_b = b.at(init_l);
    let merge_b = b.at(merge_l);
    b.selection_merge(merge_b, 0);
    b.branch_conditional(cond, init_b, merge_b);

    b.label(init_l);
    b.store(p_diamond, c7);
    b.store(p_helper_rd, c1);
    b.branch(merge_b);

    b.label(merge_l);
    let a1 = b.load(u32_, p_diamond);
    let a2 = b.load(u32_, p_diamond);
    let s1 = b.load(u32_, p_single);
    let r1 = b.load(u32_, p_helper_rd);
    let r2 = b.load(u32_, p_helper_rd);
    let w1 = b.load(u32_, p_helper_wr);
    let hv = b.call(u32_, hf.id, &[]);
    let t0 = b.iadd(u32_, a1, a2);
    let t1 = b.iadd(u32_, t0, s1);
    let t2 = b.iadd(u32_, t1, r1);
    let t3 = b.iadd(u32_, t2, r2);
    let t4 = b.iadd(u32_, t3, w1);
    let t5 = b.iadd(u32_, t4, hv);
    b.store(out_v, t5);
    b.return_void();
    b.end_function(f);

    let before = b.finish();
    spirv_val(&before);
    let after = private_promote::run(&before).expect("should promote");
    spirv_val(&after);

    // Original: 6 loads in main + 1 in helper = 7.
    // After: p_diamond(2), p_single(1), p_helper_rd(2) promoted -> only p_helper_wr(1) + helper(1) = 2.
    assert_eq!(count_op(&before, Op::Load), 7);
    assert_eq!(count_op(&after, Op::Load), 2);
    // p_diamond and p_single removed (no helper reads); p_helper_rd kept for helper!
    assert_eq!(count_op(&after, Op::Phi), 2);
    // p_helper_rd still has its 2 stores in main, p_helper_wr still has its 1 store in helper.
    assert_eq!(count_op(&after, Op::Store), 4); // 2 helper_rd + 1 helper_wr + 1 out_v
}

/// `late_gvn` deduplicates commutative exact int ops and identical float ops,
/// but refuses to merge `NoContraction` with undecorated or reordered float operands.
#[test]
fn late_gvn_respects_nocontraction_and_float_order() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let u32_ = b.int(32, false);
    let f32_ = b.float(32);
    let in_a = b.variable(u32_, StorageClass::Input, None);
    let in_b = b.variable(u32_, StorageClass::Input, None);
    let in_x = b.variable(f32_, StorageClass::Input, None);
    let in_y = b.variable(f32_, StorageClass::Input, None);
    let out_u = b.variable(u32_, StorageClass::Output, None);
    let out_f = b.variable(f32_, StorageClass::Output, None);
    b.decorate_location(in_a, 0);
    b.decorate(in_a, Decoration::Flat, &[]);
    b.decorate_location(in_b, 1);
    b.decorate(in_b, Decoration::Flat, &[]);
    b.decorate_location(in_x, 2);
    b.decorate_location(in_y, 3);
    b.decorate_location(out_u, 0);
    b.decorate_location(out_f, 1);

    let f = b.function("main", void, &[], 0);
    b.entry_point(
        ExecutionModel::Fragment,
        f.id,
        "main",
        &[in_a, in_b, in_x, in_y, out_u, out_f],
    );
    b.execution_mode(f.id, ExecutionMode::OriginUpperLeft, &[]);
    let a = b.load(u32_, in_a);
    let c = b.load(u32_, in_b);
    let add1 = b.iadd(u32_, a, c);
    let add2 = b.iadd(u32_, c, a); // commutative duplicate -> CSE!
    let sum_u = b.iadd(u32_, add1, add2);
    b.store(out_u, sum_u);

    let x = b.load(f32_, in_x);
    let y = b.load(f32_, in_y);
    let fx1 = b.fadd(f32_, x, y); // NoContraction (from Builder)
    let fx2 = b.fadd(f32_, x, y); // exact duplicate -> CSE!
    let fx3 = b.fadd(f32_, y, x); // reversed operands -> MUST NOT CSE!
    let s1 = b.fadd(f32_, fx1, fx2);
    let s2 = b.fadd(f32_, s1, fx3);
    b.store(out_f, s2);
    b.return_void();
    b.end_function(f);

    let mut before = b.finish();
    // Strip NoContraction from `fx2` so we can verify it won't merge with `fx1`.
    let (w, insts) = to_words(&before).unwrap();
    let fx2_id = fx2.0;
    let stripped: Vec<u32> = insts
        .iter()
        .filter(|i| {
            !(i.op == Op::Decorate as u32
                && w[i.at + 1] == fx2_id
                && w[i.at + 2] == Decoration::NoContraction as u32)
        })
        .flat_map(|i| w[i.at..i.at + i.len].iter().copied())
        .collect();
    before = [w[..5].to_vec(), stripped]
        .concat()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    spirv_val(&before);

    let after = late_gvn::run(&before).expect("should CSE add2");
    spirv_val(&after);
    // Only `add2` should be CSE'd (2 -> 1); `fx2` (NoContraction mismatch) and `fx3` (operand order) stay!
    assert_eq!(count_op(&before, Op::IAdd), 3);
    assert_eq!(count_op(&after, Op::IAdd), 2);
    assert_eq!(count_op(&after, Op::FAdd), count_op(&before, Op::FAdd));
}

/// `cfg_simplify` collapses same-target branch, threads trampoline, and merges adjacent 1-pred blocks.
#[test]
fn cfg_simplify_threads_and_merges() {
    let mut b = Builder::new();
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let u32_ = b.int(32, false);
    let out_v = b.variable(u32_, StorageClass::Output, None);
    b.decorate_location(out_v, 0);
    let c1 = b.constant_u32(1);

    let f = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::Fragment, f.id, "main", &[out_v]);
    b.execution_mode(f.id, ExecutionMode::OriginUpperLeft, &[]);
    let l1 = b.reserve_label().label;
    let l2 = b.reserve_label().label;
    let l3 = b.reserve_label().label;
    let b1 = b.at(l1);
    let b2 = b.at(l2);
    let b3 = b.at(l3);
    b.branch(b1);

    b.label(l1);
    b.branch(b2); // trampoline -> l2

    b.label(l2);
    b.branch(b3); // trampoline -> l3

    b.label(l3);
    b.store(out_v, c1);
    b.return_void();
    b.end_function(f);

    let before = b.finish();
    spirv_val(&before);
    let after = cfg_simplify::run(&before).expect("should simplify");
    spirv_val(&after);

    assert_eq!(count_op(&before, Op::Label), 4);
    assert_eq!(count_op(&after, Op::Label), 1);
    assert_eq!(count_op(&after, Op::Branch), 0);
}

#[test]
#[ignore = "reads local post-Wave-23-B SPIR-V cache"]
fn bench_real_gta6_top10_and_giant() {
    use std::time::Instant;
    let cache = "/home/desu/.cache/victory/cache/spirv-f7b46300a9890f7b-w32-fc788-sf3f-il";
    let shaders = [
        ("b2c93c42", "b2/b2c93c42aec7b260.zst"),
        ("0c9f3d9e", "0c/0c9f3d9ebbfdbfb6.zst"),
        ("af41f5f8", "af/af41f5f825a9a42f.zst"),
        ("f5ee6f5f", "f5/f5ee6f5f09a0dc08.zst"),
        ("e93df671", "e9/e93df6716fe499af.zst"),
        ("8301c3da", "83/8301c3dac2f4a732.zst"),
        ("4f426e1f", "4f/4f426e1f77fd88be.zst"),
        ("5f4a8014", "5f/5f4a8014ca7c61c7.zst"),
        ("606e9bee", "60/606e9beec814e224.zst"),
        ("30c0886e", "30/30c0886eacc6b1a1.zst"),
        ("02765e48", "02/02765e480405d562.zst"),
        ("7989d90b", "79/7989d90bd6d04b9c.zst"),
    ];
    let extract_spv = |raw: &[u8]| -> Vec<u8> {
        let words: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut i = 5;
        let mut last_end = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = words[i] & 0xffff;
            if wc == 0 || op > 6000 || i + wc > words.len() {
                break;
            }
            if op == Op::FunctionEnd as u32 && wc == 1 {
                last_end = i + 1;
            }
            i += wc;
        }
        raw[..last_end * 4].to_vec()
    };
    let stats_of = |b: &[u8]| -> (usize, usize, usize, usize, usize, usize, usize) {
        let (_, insts) = to_words(b).unwrap();
        let ops = insts.len();
        let words = b.len() / 4;
        let loads = insts.iter().filter(|i| i.op == Op::Load as u32).count();
        let stores = insts.iter().filter(|i| i.op == Op::Store as u32).count();
        let bcs = insts.iter().filter(|i| i.op == Op::Bitcast as u32).count();
        let sels = insts.iter().filter(|i| i.op == Op::Select as u32).count();
        let lbls = insts.iter().filter(|i| i.op == Op::Label as u32).count();
        (ops, words, loads, stores, bcs, sels, lbls)
    };

    let (mut t10_ob, mut t10_oa, mut t10_wb, mut t10_wa) = (0usize, 0usize, 0usize, 0usize);
    let (mut t10_lb, mut t10_la, mut t10_lblb, mut t10_lbla) = (0usize, 0usize, 0usize, 0usize);
    for (name, rel) in shaders {
        let path = format!("{cache}/{rel}");
        let raw = Command::new("zstd").args(["-dc", &path]).output().unwrap().stdout;
        let before = extract_spv(&raw);
        let sb = stats_of(&before);

        let mut cur = before.clone();
        let t0 = Instant::now();
        if let Some(n) = private_promote::run(&cur) { cur = n; }
        let dt_priv = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        if let Some(n) = late_gvn::run(&cur) { cur = n; }
        let dt_gvn = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        if let Some(n) = cfg_simplify::run(&cur) { cur = n; }
        let dt_cfg = t2.elapsed().as_secs_f64() * 1000.0;

        let sa = stats_of(&cur);
        spirv_val(&cur);
        let dops = sa.0 as isize - sb.0 as isize;
        let pct = 100.0 * dops as f64 / sb.0 as f64;
        println!(
            "{name}: ops {:6} -> {:6} ({:+6}, {:+5.2}%) | words {:6} -> {:6} | ld {:5}->{:5} st {:5}->{:5} bc {:5}->{:5} lbl {:5}->{:5} | ms: priv={dt_priv:5.2} gvn={dt_gvn:5.2} cfg={dt_cfg:5.2} | VAL OK",
            sb.0, sa.0, dops, pct, sb.1, sa.1, sb.2, sa.2, sb.3, sa.3, sb.4, sa.4, sb.6, sa.6
        );
        if name != "02765e48" && name != "7989d90b" {
            t10_ob += sb.0; t10_oa += sa.0;
            t10_wb += sb.1; t10_wa += sa.1;
            t10_lb += sb.2; t10_la += sa.2;
            t10_lblb += sb.6; t10_lbla += sa.6;
        }
    }
    println!(
        "TOP-10 TOTAL: ops {t10_ob} -> {t10_oa} ({:+}, {:+.2}%) | words {t10_wb} -> {t10_wa} | ld {t10_lb}->{t10_la} | lbl {t10_lblb}->{t10_lbla}",
        t10_oa as isize - t10_ob as isize,
        100.0 * (t10_oa as isize - t10_ob as isize) as f64 / t10_ob as f64
    );
}

