//! Tests for `VICTORY_FTZ_SLIM` (`ftz_slim.rs`):
//! - Every rewrite rule verified bit-for-bit over IEEE-754 edge values (`±0`,
//!   subnormals, `MIN_POSITIVE`, normals, `±MAX`, `±Inf`, `qNaN`, `-qNaN`) in the
//!   SPIR-V simulator + `spirv-val`.
//! - Soundness checks for NaN branches, `-0.0`, `±Inf`, and raw non-FTZ loads.
//! - Switch gating & stage filtering (`Compute` + `Pixel` only).
//! - Real-shader `spirv-val` + delta sweep (`FTZ_SLIM_SPV=<cache_dir>`).
//! - Real-shader `archdiff` sweep (`FTZ_SLIM_ARCHIVE=<game_data_dir>`).

use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::ops::Op;

use super::super::guard_spv::{ops_of, to_words};
use super::super::late_fold::tests::{count, module};
use super::super::sim::{self, mem::Hooks};
use super::{RunReport, apply, enabled, run, with_test_mode};
use crate::module::Stage;

const GLSL_FABS: u32 = 4;
const GLSL_SQRT: u32 = 31;
const GLSL_FMA: u32 = 50;
const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;

const EDGES: &[u32] = &[
    0x0000_0000, // +0.0
    0x8000_0000, // -0.0
    0x0000_0001, // smallest +subnormal
    0x8000_0001, // smallest -subnormal
    0x007f_ffff, // largest +subnormal
    0x807f_ffff, // largest -subnormal
    0x0080_0000, // f32::MIN_POSITIVE
    0x8080_0000, // -f32::MIN_POSITIVE
    0x3586_37bd, // 1e-6
    0x3f00_0000, // 0.5
    0x3f80_0000, // 1.0
    0xbf80_0000, // -1.0
    0x4000_0000, // 2.0
    0x7f7f_ffff, // f32::MAX
    0xff7f_ffff, // -f32::MAX
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // qNaN
    0xffc0_0001, // -qNaN payload
];

struct Mem {
    storage: Vec<u64>,
    out: u32,
}

impl Hooks for Mem {
    fn storage(&mut self, _s: u32, _b: u32) -> Option<Vec<u64>> {
        Some(self.storage.clone())
    }
    fn load(&mut self, _a: u64, _b: u32) -> u64 {
        0
    }
    fn store(&mut self, _a: u64, _b: u32, v: u64) {
        self.out = v as u32;
    }
    fn lane(&self) -> u32 {
        0
    }
}

fn glsl_id(b: &mut Builder) -> Id {
    b.ext_inst_import("GLSL.std.450")
}

fn raw_op(b: &mut Builder, op: Op, ty: Id, args: &[Id]) -> Id {
    let id = b.id();
    let ops: Vec<u32> = args.iter().map(|x| x.0).collect();
    b.module.op(op, Some(ty), Some(id), &ops);
    id
}

fn count_glsl(spv: &[u8], ext: u32) -> usize {
    let (w, insts) = to_words(spv).unwrap();
    insts
        .iter()
        .filter(|&&i| i.op == Op::ExtInst as u32 && ops_of(&w, i).get(3) == Some(&ext))
        .count()
}

fn count_flt_min_lt(spv: &[u8]) -> usize {
    let (w, insts) = to_words(spv).unwrap();
    let mut f32_ty = 0u32;
    let mut flt_min_ids = std::collections::HashSet::new();
    for &i in &insts {
        let o = ops_of(&w, i);
        if i.op == Op::TypeFloat as u32 && o.len() == 2 && o[1] == 32 {
            f32_ty = o[0];
        } else if i.op == Op::Constant as u32 && o.len() == 3 && o[0] == f32_ty && o[2] == f32::MIN_POSITIVE.to_bits() {
            flt_min_ids.insert(o[1]);
        }
    }
    insts
        .iter()
        .filter(|&&i| {
            let o = ops_of(&w, i);
            i.op == Op::FOrdLessThan as u32 && o.len() == 4 && flt_min_ids.contains(&o[3])
        })
        .count()
}

fn run_spv(spv: &[u8], x: u32, y: u32) -> u32 {
    let mut mem = Mem { storage: vec![0x2000_0000, x.into(), y.into(), 0], out: 0xdead_beef };
    sim::run_hooked(spv, &[], &mut mem);
    assert_ne!(mem.out, 0xdead_beef, "module stored nothing");
    mem.out
}

fn bits_eq(a: u32, b: u32) -> bool {
    let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
    if fa.is_nan() && fb.is_nan() { true } else { a == b }
}

fn spirv_val(bytes: &[u8]) -> Result<(), String> {
    if let Some(reason) = crate::validate::validate(bytes).reason() {
        return Err(reason.to_owned());
    }
    if let Ok(val) = std::env::var("VICTORY_SPIRV_VAL").or_else(|_| std::env::var("SPIRV_VAL")) {
        let path = std::env::temp_dir().join(format!("ftz_slim_{}_{}.spv", std::process::id(), bytes.len()));
        std::fs::write(&path, bytes).map_err(|e| e.to_string())?;
        let out = std::process::Command::new(val)
            .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
            .arg(&path)
            .output();
        let _ = std::fs::remove_file(&path);
        let out = out.map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).into_owned());
        }
    }
    Ok(())
}

static ENV_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

fn check_equiv(spv: &[u8], ftz: bool) -> (Vec<u8>, RunReport) {
    let _g = ENV_LOCK.lock();
    if ftz {
        // SAFETY: serialized by ENV_LOCK.
        unsafe { std::env::set_var("ARCHDIFF_HOST_FTZ", "1") };
    } else {
        // SAFETY: serialized by ENV_LOCK.
        unsafe { std::env::remove_var("ARCHDIFF_HOST_FTZ") };
    }
    assert_eq!(spirv_val(spv), Ok(()), "input invalid");
    let (new, report) = run(spv).expect("expected ftz_slim to modify module");
    assert_eq!(spirv_val(&new), Ok(()), "output invalid");
    assert!(report.peak_after <= report.peak_before, "peak grew: {report:?}");
    for &x in EDGES {
        for &y in EDGES {
            let want = run_spv(spv, x, y);
            let got = run_spv(&new, x, y);
            assert!(
                bits_eq(want, got),
                "mismatch at x={x:#x} y={y:#x} ftz={ftz}: got {got:#x} want {want:#x}"
            );
        }
    }
    (new, report)
}

#[test]
fn switch_is_default_off_and_stage_gated() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::remove_var("VICTORY_FTZ_SLIM") };
    assert!(!enabled());
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let x = b.bitcast(t.f32_, t.x);
        let nx = raw_op(b, Op::FNegate, t.f32_, &[x]);
        let ax = b.ext_inst(t.f32_, glsl, GLSL_FABS, &[nx]);
        b.bitcast(t.u32_, ax)
    });
    let mut out = spv.clone();
    apply(Stage::Compute, &mut out);
    assert_eq!(out, spv, "must be no-op when default off");
    with_test_mode(true, || {
        assert!(enabled());
        for skip_stage in [Stage::Vertex, Stage::Mesh] {
            let mut m = spv.clone();
            apply(skip_stage, &mut m);
            assert_eq!(m, spv, "must skip {skip_stage:?}");
        }
        for run_stage in [Stage::Compute, Stage::Pixel] {
            let mut m = spv.clone();
            apply(run_stage, &mut m);
            assert_ne!(m, spv, "must run on {run_stage:?}");
        }
    });
}

#[test]
fn strict_no_subnorm_lowers_flt_min_without_ftz() {
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let fx = raw_op(b, Op::ConvertUToF, t.f32_, &[t.x]);
        let minp = b.constant_f32(f32::MIN_POSITIVE);
        let ax = b.ext_inst(t.f32_, glsl, GLSL_FABS, &[fx]);
        let lt = b.ford_less_than(t.bool_, ax, minp);
        let one = b.constant_u32(1);
        let zero = b.constant_u32(0);
        b.select(t.u32_, lt, one, zero)
    });
    let (new, report) = check_equiv(&spv, false);
    assert_eq!(report.stats.flt_min_to_eq0, 1);
    assert_eq!(count(&new, Op::FOrdLessThan), 0);
    assert_eq!(count(&new, Op::FOrdEqual), 1);
    assert_eq!(count_glsl(&new, GLSL_FABS), 0);
}

#[test]
fn raw_bitcast_flt_min_not_lowered_without_ftz32() {
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let fx = b.bitcast(t.f32_, t.x);
        let minp = b.constant_f32(f32::MIN_POSITIVE);
        let ax = b.ext_inst(t.f32_, glsl, GLSL_FABS, &[fx]);
        let lt = b.ford_less_than(t.bool_, ax, minp);
        let one = b.constant_u32(1);
        let zero = b.constant_u32(0);
        b.select(t.u32_, lt, one, zero)
    });
    assert!(run(&spv).is_none(), "must NOT lower raw bitcast without DenormFlushToZero 32");
}

#[test]
fn ftz_alu_lowers_flt_min_under_host_ftz() {
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let x = b.bitcast(t.f32_, t.x);
        let y = b.bitcast(t.f32_, t.y);
        let s = raw_op(b, Op::FSub, t.f32_, &[x, y]);
        let minp = b.constant_f32(f32::MIN_POSITIVE);
        let ax = b.ext_inst(t.f32_, glsl, GLSL_FABS, &[s]);
        let lt = b.ford_less_than(t.bool_, ax, minp);
        let one = b.constant_u32(1);
        let zero = b.constant_u32(0);
        b.select(t.u32_, lt, one, zero)
    });
    let (new, report) = check_equiv(&spv, true);
    assert_eq!(report.stats.flt_min_to_eq0, 1);
    assert_eq!(count(&new, Op::FOrdEqual), 1);
    assert_eq!(count_glsl(&new, GLSL_FABS), 0);
}

#[test]
fn redundant_fabs_and_bitand_eliminated() {
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let x = b.bitcast(t.f32_, t.x);
        let zero = b.constant_f32(0.0);
        let one_f = b.constant_f32(1.0);
        let nn = b.ext_inst(t.f32_, glsl, GLSL_NMAX, &[x, one_f]);
        let a_nn = b.ext_inst(t.f32_, glsl, GLSL_FABS, &[nn]);
        let mask = b.constant_u32(0x7fff_ffff);
        let bc = b.bitcast(t.u32_, nn);
        let masked = b.bitwise_and(t.u32_, bc, mask);
        let f_masked = b.bitcast(t.f32_, masked);
        let sum = raw_op(b, Op::FAdd, t.f32_, &[a_nn, f_masked]);
        let neg = raw_op(b, Op::FNegate, t.f32_, &[zero]);
        let total = raw_op(b, Op::FAdd, t.f32_, &[sum, neg]);
        let _ = b.ext_inst(t.f32_, glsl, GLSL_SQRT, &[nn]);
        b.bitcast(t.u32_, total)
    });
    let (new, report) = check_equiv(&spv, false);
    assert!(report.stats.fabs_elim >= 1);
    assert_eq!(report.stats.bitand_drop, 1);
    assert_eq!(count_glsl(&new, GLSL_FABS), 0);
    assert_eq!(count(&new, Op::BitwiseAnd), 0);
}

#[test]
fn nmin_nmax_and_fma_identities_are_bit_exact() {
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let x = b.bitcast(t.f32_, t.x);
        let y = b.bitcast(t.f32_, t.y);
        let one = b.constant_f32(1.0);
        let neg1 = b.constant_f32(-1.0);
        let m1 = b.ext_inst(t.f32_, glsl, GLSL_NMIN, &[x, x]);
        let m2 = b.ext_inst(t.f32_, glsl, GLSL_NMAX, &[m1, one]);
        let m3 = b.ext_inst(t.f32_, glsl, GLSL_NMAX, &[m2, one]);
        let f1 = b.ext_inst(t.f32_, glsl, GLSL_FMA, &[m3, one, y]);
        let f2 = b.ext_inst(t.f32_, glsl, GLSL_FMA, &[f1, neg1, y]);
        let inner_neg = raw_op(b, Op::FNegate, t.f32_, &[f2]);
        let dneg = raw_op(b, Op::FNegate, t.f32_, &[inner_neg]);
        let nz = b.constant_f32(-0.0);
        let s = raw_op(b, Op::FSub, t.f32_, &[nz, dneg]);
        b.bitcast(t.u32_, s)
    });
    let (new, report) = check_equiv(&spv, false);
    assert!(report.stats.nmm_fold >= 2);
    assert!(report.stats.alg_fold >= 4);
    assert_eq!(count_glsl(&new, GLSL_NMIN), 0);
    assert_eq!(count_glsl(&new, GLSL_NMAX), 1);
    assert_eq!(count_glsl(&new, GLSL_FMA), 0);
    assert_eq!(count(&new, Op::FAdd), 1);
    assert_eq!(count(&new, Op::FSub), 1);
    assert_eq!(count(&new, Op::FNegate), 1);
}

#[test]
fn fsub_pos_zero_preserved_for_zero_input() {
    let spv = module(|b, t| {
        let x = b.bitcast(t.f32_, t.x);
        let pz = b.constant_f32(0.0);
        let r = raw_op(b, Op::FSub, t.f32_, &[pz, x]);
        b.bitcast(t.u32_, r)
    });
    // `+0.0 - (+0.0) = +0.0`, whereas `-(+0.0) = -0.0`.
    assert!(run(&spv).is_none(), "must NOT fold +0.0 - x to -x when x may be +0.0");
}

#[test]
fn guard_cse_across_fneg_and_fabs() {
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let x = b.bitcast(t.f32_, t.x);
        let nx = raw_op(b, Op::FNegate, t.f32_, &[x]);
        let minp = b.constant_f32(f32::MIN_POSITIVE);
        let ax1 = b.ext_inst(t.f32_, glsl, GLSL_FABS, &[x]);
        let ax2 = b.ext_inst(t.f32_, glsl, GLSL_FABS, &[nx]);
        let c1 = b.ford_less_than(t.bool_, ax1, minp);
        let c2 = b.ford_less_than(t.bool_, ax2, minp);
        let both = b.logical_or(t.bool_, c1, c2);
        let c_one = b.constant_u32(1);
        let c_zero = b.constant_u32(0);
        b.select(t.u32_, both, c_one, c_zero)
    });
    let (new, report) = check_equiv(&spv, false);
    assert!(report.stats.guard_cse >= 1);
    assert_eq!(count(&new, Op::FOrdLessThan), 1);
    assert_eq!(count(&new, Op::LogicalOr), 0);
}

#[test]
fn branch_fact_does_not_assume_non_nan_for_ge_in_false_arm() {
    let spv = module(|b, t| {
        let glsl = glsl_id(b);
        let x = b.bitcast(t.f32_, t.x);
        let minp = b.constant_f32(f32::MIN_POSITIVE);
        let ax = b.ext_inst(t.f32_, glsl, GLSL_FABS, &[x]);
        let lt = b.ford_less_than(t.bool_, ax, minp);
        let t_lbl = b.id();
        let f_lbl = b.id();
        let m_lbl = b.id();
        b.module.op(Op::SelectionMerge, None, None, &[m_lbl.0, 0]);
        b.module.op(Op::BranchConditional, None, None, &[lt.0, t_lbl.0, f_lbl.0]);
        b.module.op(Op::Label, None, Some(t_lbl), &[]);
        let t_val = b.constant_u32(1);
        b.module.op(Op::Branch, None, None, &[m_lbl.0]);
        b.module.op(Op::Label, None, Some(f_lbl), &[]);
        let ge = raw_op(b, Op::FOrdGreaterThanEqual, t.bool_, &[ax, minp]);
        let c_two = b.constant_u32(2);
        let c_three = b.constant_u32(3);
        let f_val = b.select(t.u32_, ge, c_two, c_three);
        b.module.op(Op::Branch, None, None, &[m_lbl.0]);
        b.module.op(Op::Label, None, Some(m_lbl), &[]);
        let phi = b.id();
        b.module.op(Op::Phi, Some(t.u32_), Some(phi), &[t_val.0, t_lbl.0, f_val.0, f_lbl.0]);
        phi
    });
    // For NaN: lt=false, goes to f_lbl, where ge must stay false -> returns 3 (not 2!).
    assert_eq!(run_spv(&spv, 0x7fc0_0000, 0), 3);
    if let Some((new, _)) = run(&spv) {
        assert_eq!(spirv_val(&new), Ok(()));
        assert_eq!(run_spv(&new, 0x7fc0_0000, 0), 3, "NaN must still return 3");
    }
}

fn extract_spv(raw: &[u8]) -> Option<Vec<u8>> {
    if raw.len() < 20 || &raw[..4] != b"\x03\x02\x23\x07" {
        return None;
    }
    let mut off = 20usize;
    while off + 4 <= raw.len() {
        let w = u32::from_le_bytes(raw[off..off + 4].try_into().ok()?);
        let wc = (w >> 16) as usize;
        if wc == 0 || off + wc * 4 > raw.len() {
            break;
        }
        off += wc * 4;
    }
    Some(raw[..off].to_vec())
}

#[test]
#[ignore = "requires cached SPIR-V directory via FTZ_SLIM_SPV=<dir>"]
fn ftz_slim_spv_sweep() {
    let dir = std::env::var("FTZ_SLIM_SPV").expect("set FTZ_SLIM_SPV=<cache_dir>");
    let targets = [
        "4105abc0", "3476ab18", "4411bf2b", "737053ae", "5e360aed",
        "30c0886e", "e93df671", "151fe94a", "b2c93c42", "0c9f3d9e",
        "000d0757", "51a1d44a",
    ];
    for prefix in targets {
        let sub = format!("{dir}/{}", &prefix[..2]);
        let entry = std::fs::read_dir(&sub)
            .unwrap()
            .filter_map(Result::ok)
            .find(|e| e.file_name().to_string_lossy().starts_with(prefix))
            .unwrap_or_else(|| panic!("missing {prefix} in {sub}"));
        let out = std::process::Command::new("zstd")
            .args(["-d", "-c"])
            .arg(entry.path())
            .output()
            .expect("zstd failed");
        assert!(out.status.success());
        let before = extract_spv(&out.stdout).expect("bad spv");
        let n_before = to_words(&before).unwrap().1.len();
        let lt_before = count_flt_min_lt(&before);
        let fabs_before = count_glsl(&before, GLSL_FABS);
        let t0 = std::time::Instant::now();
        let res = run(&before);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        match res {
            None => eprintln!("{prefix}: unchanged ({ms:.2} ms) insts={n_before} lt={lt_before} fabs={fabs_before}"),
            Some((after, r)) => {
                assert_eq!(spirv_val(&after), Ok(()), "spirv-val failed on {prefix}");
                let n_after = to_words(&after).unwrap().1.len();
                let lt_after = count_flt_min_lt(&after);
                let fabs_after = count_glsl(&after, GLSL_FABS);
                eprintln!(
                    "{prefix}: {ms:6.2} ms insts {n_before:5}->{n_after:5} ({:+5}) lt {lt_before:4}->{lt_after:4} ({:+5}) fabs {fabs_before:4}->{fabs_after:4} ({:+5}) peak {}->{} rej={} {:?}",
                    n_after as isize - n_before as isize,
                    lt_after as isize - lt_before as isize,
                    fabs_after as isize - fabs_before as isize,
                    r.peak_before,
                    r.peak_after,
                    r.pressure_rejected,
                    r.stats
                );
            }
        }
    }
}

#[test]
#[ignore = "requires game data via FTZ_SLIM_ARCHIVE=<dir> and FTZ_SLIM_SPV=<cache_dir>"]
fn ftz_slim_archdiff_sweep() {
    use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
    let Some(data) = archive::open() else {
        panic!("shaders.rpf not found");
    };
    let cache = std::env::var("FTZ_SLIM_SPV").expect("set FTZ_SLIM_SPV");
    let targets = ["4105abc0", "3476ab18", "4411bf2b", "737053ae", "5e360aed", "30c0886e", "e93df671", "151fe94a", "b2c93c42"];
    // SAFETY: ignored test runs single-threaded.
    unsafe {
        std::env::set_var("ARCHDIFF_HOST_FTZ", "1");
        std::env::set_var("ARCHDIFF_STAGE", "cs");
    }
    let entries = archive::compute(&data, "", usize::MAX);
    let set = |on: bool| {
        // SAFETY: ignored test runs single-threaded.
        unsafe {
            std::env::set_var("VICTORY_FTZ_SLIM", if on { "1" } else { "0" });
        }
    };
    for prefix in targets {
        let Some(e) = entries.iter().find(|e| e.hash.starts_with(prefix)) else {
            eprintln!("archdiff {prefix}: not in archive");
            continue;
        };
        let sub = format!("{cache}/{}", &prefix[..2]);
        let path = std::fs::read_dir(&sub)
            .unwrap()
            .filter_map(Result::ok)
            .find(|de| de.file_name().to_string_lossy().starts_with(prefix))
            .unwrap()
            .path();
        let o = std::process::Command::new("zstd").args(["-d", "-c"]).arg(&path).output().unwrap();
        let before = extract_spv(&o.stdout).unwrap();
        let Some((after, _)) = run(&before) else {
            eprintln!("archdiff {prefix}: unchanged");
            continue;
        };
        for upper in ["0", "1"] {
            // SAFETY: ignored test runs single-threaded.
            unsafe { std::env::set_var("ARCHDIFF_UPPER_FIRST", upper) };
            for seed in 1u64..=3 {
                match wg_ab::compare_sides(&e.program, seed, 32, &set, [Some(&before), Some(&after)]) {
                    WgVerdict::Match { .. } => eprintln!("archdiff {prefix} upper={upper} seed={seed}: MATCH"),
                    WgVerdict::Skip(s) => eprintln!("archdiff {prefix} upper={upper} seed={seed}: SKIP ({s})"),
                    WgVerdict::Mismatch(m) => panic!("archdiff {prefix} upper={upper} seed={seed}: MISMATCH {m:?}"),
                }
            }
        }
    }
    // SAFETY: restore env vars.
    unsafe {
        std::env::remove_var("ARCHDIFF_UPPER_FIRST");
        std::env::remove_var("ARCHDIFF_HOST_FTZ");
        std::env::remove_var("VICTORY_FTZ_SLIM");
    }
}
