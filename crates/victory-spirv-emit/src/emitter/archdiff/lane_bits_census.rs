//! Which archive programs `lane_bits.rs` changes: every program with a planned site is translated
//! with `VICTORY_MASK_LANE_BITS=0` and without, at host wave 32, and the new module validated.
//!
//! `[LANE_BITS_OUT=<tsv>] cargo nextest run -p victory-spirv-emit --lib lane_bits_census
//! --run-ignored all --no-capture` (`RAYON_NUM_THREADS` cores). The list has `hash stage sites
//! halves verdict name`: `same` (nothing reads the bit), `CHANGED`, `INVALID`, `error`.

use std::collections::BTreeMap;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};

use rayon::prelude::*;
use victory_game::sgd5;
use victory_shader::native::{NativeProgram, native_programs};
use victory_shader::{Container, FourCC, structure};

use super::archive;
use crate::emitter::{lane_bits, literal_mask};

/// Planned sites and half writes of EXEC.
fn sites(program: &NativeProgram) -> Option<(usize, usize)> {
    let p = victory_shader::spill::build(program).ok()?;
    let st = structure::structure(&p).ok()?;
    Some(lane_bits::LaneBits::plan(&p, &st, &literal_mask::constant_words(&p)).census())
}

fn module(program: &NativeProgram) -> Result<Vec<u8>, String> {
    victory_shader::emit::with_host_max_wave(32, || {
        catch_unwind(AssertUnwindSafe(|| crate::driver::translate_program(program)))
            .map_err(|_| "panic".to_owned())?
            .map(|t| t.spirv)
            .map_err(|e| e.to_string())
    })
}

#[test]
#[ignore = "reads the whole of shaders.rpf"]
fn lane_bits_census() {
    let Some(data) = archive::open() else { return };
    let records: Vec<_> = sgd5::records(&data).filter(|r| r.name.is_some()).collect();
    let mut found: Vec<(String, String, NativeProgram, usize, usize)> = records
        .par_iter()
        .flat_map_iter(|r| {
            let Some(bytes) = r.unpack() else { return Vec::new() };
            let Ok(container) = Container::parse(&bytes) else { return Vec::new() };
            let Some(dxil) = container.part(FourCC::DXIL) else { return Vec::new() };
            let hash = archive::hash16(&bytes);
            native_programs(dxil.data)
                .unwrap_or_default()
                .into_iter()
                .filter_map(|p| {
                    let (n, halves) = sites(&p)?;
                    (n + halves > 0).then(|| (hash.clone(), r.name.unwrap_or("?").to_owned(), p, n, halves))
                })
                .collect()
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found.dedup_by(|a, b| a.0 == b.0 && a.2.stage == b.2.stage);
    found.sort_by_key(|f| std::cmp::Reverse(f.2.code.len()));
    println!("{} records, {} programs with a site", records.len(), found.len());
    let run = || found.par_iter().with_max_len(1).map(|f| module(&f.2)).collect::<Vec<_>>();
    // SAFETY: the pool is idle between the passes, and the test is alone in its process.
    unsafe { std::env::set_var("VICTORY_MASK_LANE_BITS", "0") };
    let old = run();
    // SAFETY: as above.
    unsafe { std::env::remove_var("VICTORY_MASK_LANE_BITS") };
    let new = run();
    let mut out = std::env::var("LANE_BITS_OUT").ok().and_then(|f| std::fs::File::create(f).ok());
    let mut tally: BTreeMap<String, usize> = BTreeMap::new();
    for ((f, old), new) in found.iter().zip(&old).zip(&new) {
        let verdict = match (old, new) {
            (Ok(a), Ok(b)) if a == b => "same".to_owned(),
            (_, Ok(b)) => match crate::validate::validate(b).reason() {
                None if old.is_ok() => "CHANGED".to_owned(),
                None => "NEW".to_owned(),
                Some(_) => "INVALID".to_owned(),
            },
            (Ok(_), Err(_)) => "LOST".to_owned(),
            (Err(_), Err(_)) => "error".to_owned(),
        };
        *tally.entry(format!("{:?} {verdict}", f.2.stage)).or_default() += 1;
        if let Some(out) = &mut out {
            let _ = writeln!(out, "{}\t{:?}\t{}\t{}\t{verdict}\t{}", f.0, f.2.stage, f.3, f.4, f.1);
        }
    }
    println!("{tally:#?}");
    assert!(!tally.keys().any(|k| k.contains("INVALID") || k.contains("LOST")));
}

/// Every archive program (all stages) where `lane_bits_after` still gets `None` for a value in `fix`
/// with `VICTORY_MASK_LANE_BITS_QUAD=1`, bound shaders (`hot-shaders.txt`) first.
#[test]
#[ignore = "reads the whole of shaders.rpf"]
fn lane_bits_quad_skip_census() {
    let Some(data) = archive::open() else { return };
    let hot_path = std::env::var("HOT_SHADERS")
        .unwrap_or_else(|_| "/home/desu/proj/Bloody/target/loop/w371-marks/hot-shaders.txt".to_owned());
    let hot: std::collections::HashSet<String> = std::fs::read_to_string(&hot_path)
        .unwrap_or_default()
        .lines()
        .map(|l| l.trim().to_owned())
        .filter(|l| !l.is_empty())
        .collect();
    // SAFETY: alone in its process before Rayon work begins.
    unsafe { std::env::set_var("VICTORY_MASK_LANE_BITS_QUAD", "1") };
    lane_bits::reset_skip_counts();

    let records: Vec<_> = sgd5::records(&data).filter(|r| r.name.is_some()).collect();
    struct Row {
        hash: String,
        stage: String,
        bound: bool,
        name: String,
        quad_fix: usize,
        skips: Vec<(usize, String, &'static str)>,
        program: NativeProgram,
    }
    let mut rows: Vec<Row> = records
        .par_iter()
        .flat_map_iter(|r| {
            let Some(bytes) = r.unpack() else { return Vec::new() };
            let Ok(container) = Container::parse(&bytes) else { return Vec::new() };
            let Some(dxil) = container.part(FourCC::DXIL) else { return Vec::new() };
            let hash = archive::hash16(&bytes);
            let bound = hot.contains(&hash);
            native_programs(dxil.data)
                .unwrap_or_default()
                .into_iter()
                .filter_map(|p| {
                    let has_wqm = victory_shader::gfx10::decode(&p.code)
                        .is_ok_and(|l| l.iter().any(|i| i.name().is_some_and(|n| n.contains("s_wqm"))));
                    if !has_wqm {
                        return None;
                    }
                    let ir = victory_shader::spill::build(&p).ok()?;
                    let st = structure::structure(&ir).ok()?;
                    let lb = lane_bits::LaneBits::plan(&ir, &st, &literal_mask::constant_words(&ir));
                    let (quad_fix, raw_skips) = lb.quad_census();
                    let mut defs = std::collections::HashMap::new();
                    for b in &ir.blocks {
                        for inst in &b.insts {
                            for &(_, v) in &inst.writes {
                                defs.insert(v, (inst.machine.offset, inst.name().to_owned()));
                            }
                        }
                    }
                    let skips: Vec<_> = raw_skips
                        .into_iter()
                        .map(|(v, why)| {
                            let (off, op) = defs.get(&v).cloned().unwrap_or((0, "?".to_owned()));
                            (off, op, why)
                        })
                        .collect();
                    Some(Row {
                        hash: hash.clone(),
                        stage: format!("{:?}", p.stage),
                        bound,
                        name: r.name.unwrap_or("?").to_owned(),
                        quad_fix,
                        skips,
                        program: p,
                    })
                })
                .collect()
        })
        .collect();
    rows.sort_by(|a, b| a.hash.cmp(&b.hash).then(a.stage.cmp(&b.stage)));
    rows.dedup_by(|a, b| a.hash == b.hash && a.stage == b.stage);

    let total_wqm = rows.len();
    let total_qfix: usize = rows.iter().map(|r| r.quad_fix).sum();
    let programs_with_qfix = rows.iter().filter(|r| r.quad_fix > 0).count();
    let mut skip_rows: Vec<&Row> = rows.iter().filter(|r| !r.skips.is_empty()).collect();
    skip_rows.sort_by(|a, b| b.bound.cmp(&a.bound).then(a.hash.cmp(&b.hash)));

    println!(
        "quad-skip-census: {total_wqm} programs with s_wqm, {programs_with_qfix} with quad_fix ({total_qfix} sites), {} with plan skips (hot list: {} hashes)",
        skip_rows.len(),
        hot.len()
    );
    let mut by_why: BTreeMap<&'static str, usize> = BTreeMap::new();
    for r in &skip_rows {
        let tag = if r.bound { "BOUND" } else { "unbound" };
        let detail: Vec<String> = r
            .skips
            .iter()
            .map(|(off, op, why)| {
                *by_why.entry(*why).or_default() += 1;
                format!("{off:#x}:{op}({why})")
            })
            .collect();
        println!("{tag}\t{}\t{}\tqf={}\t{}\t{}", r.hash, r.stage, r.quad_fix, r.name, detail.join(", "));
    }
    println!("plan-skip tally: {by_why:?}");

    // Also run actual emit on every program that has quad_fix or plan skips, to catch emit-time None skips.
    let emit_targets: Vec<&Row> = rows.iter().filter(|r| r.quad_fix > 0 || !r.skips.is_empty()).collect();
    let mut emit_errs = Vec::new();
    let results: Vec<_> = emit_targets
        .par_iter()
        .map(|r| {
            let before = lane_bits::skip_counts();
            let res = module(&r.program);
            let after = lane_bits::skip_counts();
            let delta = (
                after.quad_fix_none.saturating_sub(before.quad_fix_none),
                after.wqm.saturating_sub(before.wqm),
                after.cselect.saturating_sub(before.cselect),
                after.word.saturating_sub(before.word),
                after.quad_bad.saturating_sub(before.quad_bad),
                after.non_sgpr.saturating_sub(before.non_sgpr),
                after.other.saturating_sub(before.other),
            );
            (r, res, delta)
        })
        .collect();
    for (r, res, _) in &results {
        if let Err(e) = res {
            emit_errs.push(format!("{} {}: {e}", r.hash, r.stage));
        }
    }
    println!(
        "emit-skip counts (over {} translated programs, {} errs): {:?}",
        emit_targets.len(),
        emit_errs.len(),
        lane_bits::skip_counts()
    );
    if !emit_errs.is_empty() {
        for e in emit_errs.iter().take(20) {
            println!("  emit-err: {e}");
        }
    }
}

/// Census of every `*_saveexec_*` / `*_wrexec_*` site across all stages of `shaders.rpf`,
/// classifying when `scalar.rs`'s wrong word (`S0 op S0` or raw bitwise) can survive and what
/// reads the stored `EXEC` word (guard, saved copy, ballot, v_cndmask, later bitwise, other).
#[test]
#[ignore = "reads the whole of shaders.rpf"]
fn saveexec_census() {
    use victory_shader::gfx10::{Fields, Operand};
    use victory_shader::ir::{EXEC, Reg, Value};
    use victory_shader::structure::{Atom, Bool};

    let Some(data) = archive::open() else { return };
    let hot_path = std::env::var("HOT_SHADERS")
        .unwrap_or_else(|_| "/home/desu/proj/Bloody/target/loop/w371-marks/hot-shaders.txt".to_owned());
    let hot: std::collections::HashSet<String> = std::fs::read_to_string(&hot_path)
        .unwrap_or_default()
        .lines()
        .map(|l| l.trim().to_owned())
        .filter(|l| !l.is_empty())
        .collect();
    // Run with QUAD=0 semantics to measure what survived before QUAD too, and also track Atom::Quad.
    // SAFETY: alone in its process before Rayon work begins.
    unsafe { std::env::set_var("VICTORY_MASK_LANE_BITS_QUAD", "0") };

    let records: Vec<_> = sgd5::records(&data).filter(|r| r.name.is_some()).collect();
    struct PerProg {
        hash: String,
        stage: String,
        bound: bool,
        name: String,
        op_counts: BTreeMap<String, usize>,
        survive_counts: BTreeMap<&'static str, usize>,
        use_counts: BTreeMap<&'static str, usize>,
        samples: Vec<String>,
        ptfx_dump: String,
    }
    let ptfx_watch = ["c758e27261b19279", "0572e98ebd382d21", "ea0cf0f259d8a593", "86cec122bdc345c8", "ecd280c730526c2d"];

    let mut rows: Vec<PerProg> = records
        .par_iter()
        .flat_map_iter(|r| {
            let Some(bytes) = r.unpack() else { return Vec::new() };
            let Ok(container) = Container::parse(&bytes) else { return Vec::new() };
            let Some(dxil) = container.part(FourCC::DXIL) else { return Vec::new() };
            let hash = archive::hash16(&bytes);
            let bound = hot.contains(&hash);
            native_programs(dxil.data)
                .unwrap_or_default()
                .into_iter()
                .filter_map(|p| {
                    let has_any = victory_shader::gfx10::decode(&p.code).is_ok_and(|l| {
                        l.iter().any(|i| i.name().is_some_and(|n| n.contains("_saveexec_") || n.contains("_wrexec_")))
                    });
                    if !has_any {
                        return None;
                    }
                    let ir = victory_shader::spill::build(&p).ok()?;
                    let st = structure::structure(&ir).ok()?;
                    let lb = lane_bits::LaneBits::plan(&ir, &st, &literal_mask::constant_words(&ir));

                    let is_exec = |reg: Reg| matches!(reg, Reg::S(c) if c == EXEC || (ir.wave64 && c == EXEC + 1));
                    let guard_atoms: std::collections::HashSet<Value> = st
                        .bools
                        .atoms()
                        .iter()
                        .filter_map(|a| match *a {
                            Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Opaque(v) => Some(v),
                            _ => None,
                        })
                        .collect();
                    let mut phi_uses: std::collections::HashMap<Value, Vec<Value>> = std::collections::HashMap::new();
                    let mut inst_uses: std::collections::HashMap<Value, Vec<(&victory_shader::ir::Inst, usize)>> =
                        std::collections::HashMap::new();
                    for b in &ir.blocks {
                        for phi in &b.phis {
                            for &arg in &phi.args {
                                phi_uses.entry(arg).or_default().push(phi.value);
                            }
                        }
                        for inst in &b.insts {
                            for (idx, &(_, v)) in inst.reads.iter().enumerate() {
                                inst_uses.entry(v).or_default().push((inst, idx));
                            }
                        }
                    }

                    let mut op_counts: BTreeMap<String, usize> = BTreeMap::new();
                    let mut survive_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
                    let mut use_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
                    let mut samples = Vec::new();
                    let mut ptfx_dump = String::new();

                    for (bi, b) in ir.blocks.iter().enumerate() {
                        for (ii, inst) in b.insts.iter().enumerate() {
                            let name = inst.name();
                            if !name.contains("_saveexec_") && !name.contains("_wrexec_") {
                                continue;
                            }
                            *op_counts.entry(name.to_owned()).or_default() += 1;
                            if hash == "c758e27261b19279" && inst.machine.offset == 0x258 {
                                let lo = ii.saturating_sub(14);
                                let hi = (ii + 8).min(b.insts.len());
                                ptfx_dump.push_str(&format!("--- {hash} block {bi} around {:#x} (wave64={}) ---\n", inst.machine.offset, ir.wave64));
                                #[allow(clippy::needless_range_loop)] for k in lo..hi {
                                    let mark = if k == ii { ">>>" } else { "   " };
                                    let x = &b.insts[k];
                                    ptfx_dump.push_str(&format!(
                                        "{mark} {:#06x} {} fields={:?} reads={:?} writes={:?} fixed={}\n",
                                        x.machine.offset,
                                        x.name(),
                                        x.fields,
                                        x.reads,
                                        x.writes,
                                        x.write(Reg::S(EXEC)).is_some_and(|v| lb.is_fixed(v))
                                    ));
                                }
                            } else if ptfx_watch.contains(&hash.as_str()) && name == "s_and_saveexec_b64" {
                                ptfx_dump.push_str(&format!(
                                    "  {hash} b{bi}:{:#x} {name} fixed={}\n",
                                    inst.machine.offset,
                                    inst.write(Reg::S(EXEC)).is_some_and(|v| lb.is_fixed(v))
                                ));
                            }

                            let Some(exec_lo) = inst.write(Reg::S(EXEC)) else { continue };
                            let exec_hi = ir.wave64.then(|| inst.write(Reg::S(EXEC + 1))).flatten();
                            let mask = if ir.wave64 && exec_hi.is_none() {
                                None
                            } else {
                                st.mask_bits(exec_lo, exec_hi)
                            };
                            let has_quad = mask
                                .is_some_and(|m| st.bools.support(m).iter().any(|at| matches!(at, Atom::Quad(_))));
                            let is_and_save = name.starts_with("s_and_saveexec_");
                            let is_or_save = name.starts_with("s_or_saveexec_");
                            let is_wrexec = name.contains("_wrexec_");
                            let src0 = match &inst.fields {
                                Fields::Sop { src, .. } => src.first().copied(),
                                _ => None,
                            };
                            let src_is_neg1 = matches!(src0, Some(Operand::Const(193)));
                            let src_is_zero = matches!(src0, Some(Operand::Const(128)));
                            let source_mask = match src0 {
                                Some(Operand::Const(193)) => Some(Bool::TRUE),
                                Some(Operand::Const(128)) => Some(Bool::FALSE),
                                Some(Operand::Scalar { code, .. }) => {
                                    let high = inst.read(Reg::S(code + 1)).filter(|_| ir.wave64);
                                    inst.read(Reg::S(code)).and_then(|lo| st.mask_bits(lo, high))
                                }
                                _ => None,
                            };

                            let class = if is_or_save && src_is_neg1 {
                                "or_neg1_harmless"
                            } else if is_and_save && src_is_zero {
                                "and_zero_harmless"
                            } else if is_and_save && mask.is_some() && source_mask == mask && !has_quad {
                                "and_subset_harmless"
                            } else if is_or_save && mask.is_some() && source_mask == mask && !has_quad {
                                "or_superset_harmless"
                            } else if is_wrexec {
                                if mask.is_none() {
                                    "wrexec_no_mask"
                                } else if has_quad {
                                    "wrexec_quad"
                                } else if lb.is_fixed(exec_lo) {
                                    "wrexec_repaired"
                                } else {
                                    "wrexec_unrepaired"
                                }
                            } else if mask.is_none() {
                                "saveexec_no_mask"
                            } else if has_quad {
                                if lb.is_fixed(exec_lo) { "saveexec_quad_in_fix" } else { "saveexec_quad_not_in_fix" }
                            } else if lb.is_fixed(exec_lo) {
                                "saveexec_repaired"
                            } else {
                                "saveexec_unrepaired"
                            };
                            *survive_counts.entry(class).or_default() += 1;

                            // For sites where the wrong word can survive (not harmless and not repaired), classify uses.
                            let can_survive = matches!(
                                class,
                                "saveexec_no_mask"
                                    | "saveexec_quad_in_fix"
                                    | "saveexec_quad_not_in_fix"
                                    | "saveexec_unrepaired"
                                    | "wrexec_no_mask"
                                    | "wrexec_quad"
                                    | "wrexec_unrepaired"
                            );
                            if can_survive {
                                let mut work = vec![exec_lo];
                                if let Some(h) = exec_hi {
                                    work.push(h);
                                }
                                let mut seen = std::collections::HashSet::new();
                                let mut kinds: Vec<&'static str> = Vec::new();
                                while let Some(v) = work.pop() {
                                    if !seen.insert(v) {
                                        continue;
                                    }
                                    if guard_atoms.contains(&v) {
                                        kinds.push("guard");
                                    }
                                    if let Some(ps) = phi_uses.get(&v) {
                                        work.extend(ps.iter().copied());
                                    }
                                    if let Some(us) = inst_uses.get(&v) {
                                        for &(u, idx) in us {
                                            let un = u.name();
                                            let kind = if un.starts_with("s_cbranch_exec") {
                                                "guard"
                                            } else if un.contains("_saveexec_") {
                                                if idx >= u.src_reads { "saved_copy" } else { "bitwise" }
                                            } else if un.starts_with("s_mov_") {
                                                "saved_copy"
                                            } else if un.starts_with("v_readfirstlane")
                                                || un.starts_with("v_cmpx")
                                                || un.starts_with("s_ff1")
                                                || un.starts_with("s_bcnt")
                                                || un.starts_with("v_mbcnt")
                                                || un.starts_with("s_quadmask")
                                            {
                                                "ballot"
                                            } else if un.starts_with("v_cndmask") || un.starts_with("s_cselect") {
                                                "cndmask"
                                            } else if un.starts_with("s_and")
                                                || un.starts_with("s_or")
                                                || un.starts_with("s_xor")
                                                || un.starts_with("s_not")
                                                || un.starts_with("s_nand")
                                                || un.starts_with("s_nor")
                                                || un.starts_with("s_xnor")
                                            {
                                                "bitwise"
                                            } else if idx >= u.src_reads {
                                                // Implicit EXEC guard on VALU/mem/etc.
                                                continue;
                                            } else {
                                                "other"
                                            };
                                            if !is_exec(Reg::S(0)) {
                                                kinds.push(kind);
                                            }
                                        }
                                    }
                                }
                                kinds.sort_unstable();
                                kinds.dedup();
                                if kinds.is_empty() {
                                    *use_counts.entry("no_data_use").or_default() += 1;
                                } else {
                                    for k in &kinds {
                                        *use_counts.entry(k).or_default() += 1;
                                    }
                                }
                                if samples.len() < 4 && kinds.iter().any(|&k| k != "guard") {
                                    samples.push(format!("{:#x}:{name}[{class}]->{kinds:?}", inst.machine.offset));
                                }
                            }
                        }
                    }

                    Some(PerProg {
                        hash: hash.clone(),
                        stage: format!("{:?}", p.stage),
                        bound,
                        name: r.name.unwrap_or("?").to_owned(),
                        op_counts,
                        survive_counts,
                        use_counts,
                        samples,
                        ptfx_dump,
                    })
                })
                .collect()
        })
        .collect();
    rows.sort_by(|a, b| a.hash.cmp(&b.hash).then(a.stage.cmp(&b.stage)));
    rows.dedup_by(|a, b| a.hash == b.hash && a.stage == b.stage);

    let mut ops_all: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut surv_all: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    let mut uses_all: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    for r in &rows {
        for (k, &v) in &r.op_counts {
            let e = ops_all.entry(k.clone()).or_default();
            e.0 += v;
            if r.bound { e.1 += v; }
        }
        for (k, &v) in &r.survive_counts {
            let e = surv_all.entry(*k).or_default();
            e.0 += v;
            if r.bound { e.1 += v; }
        }
        for (k, &v) in &r.use_counts {
            let e = uses_all.entry(*k).or_default();
            e.0 += v;
            if r.bound { e.1 += v; }
        }
    }
    println!("saveexec-census: {} programs with *_saveexec/*_wrexec (hot list: {})", rows.len(), hot.len());
    println!("opcodes (total, bound): {ops_all:#?}");
    println!("survival classes (total, bound): {surv_all:#?}");
    println!("consumer kinds on surviving sites (total, bound): {uses_all:#?}");

    let mut interesting: Vec<&PerProg> = rows.iter().filter(|r| !r.samples.is_empty()).collect();
    interesting.sort_by(|a, b| b.bound.cmp(&a.bound).then(a.hash.cmp(&b.hash)));
    println!("sample surviving programs ({} total, showing first 40, bound first):", interesting.len());
    for r in interesting.iter().take(40) {
        let tag = if r.bound { "BOUND" } else { "unbound" };
        println!("{tag}\t{}\t{}\t{}\t{}", r.hash, r.stage, r.name, r.samples.join(", "));
    }
    for r in &rows {
        if !r.ptfx_dump.is_empty() {
            print!("{}", r.ptfx_dump);
        }
    }
}
