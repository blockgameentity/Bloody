//! vodka's per-program rules against our translation (`docs/vodka-rules.md`).
//!
//! vodka (GPL-3.0, a fork of larp; `crates/larp-shader/src/emit/by_hash/*.rs`) keeps lists
//! of programs that its lowering treats specially. `docs/vodka-map.md` maps each of their
//! hashes to ours. This census translates every program a rule or a code patch names, as a
//! run does on a 32-lane host, and prints what decides whether the rule is ours to port:
//!
//! * `tr`: translated, or the refusal (with `machine` when the module is the state machine);
//! * `exact`: the exact cross-half plan (`lane_exact`) ran, `forced` when only because the
//!   plain plan refused the program (the plan enters every `s_cbranch_execz` skip region with
//!   all lanes: vodka's "stripped" form);
//! * `skips`: the `mask_skip` regions, and of those walked by all lanes (skip-free), how many
//!   hold a loop block, a scalar store/atomic, or a scalar load whose offset is a register
//!   (what vodka's `stripped_gone` keeps a wave with no lane from running);
//! * `hazards`: split-wave hazards not shown wave-uniform (`split_hazard`), by kind: where a
//!   console wave64 split in two host subgroups computes another answer than the console.
//!
//! `ARCHDIFF_VODKA=1 scripts/shell cargo nextest run -p victory-spirv-emit vodka_census --no-capture`
//! (`ARCHDIFF_VODKA=<substring>` keeps the rows whose rule list or name contains it).

use std::collections::{BTreeMap, HashMap};

use victory_game::sgd5;
use victory_shader::ir::Program;
use victory_shader::native::{NativeProgram, StageIo, native_programs};
use victory_shader::structure::mask_skip;
use victory_shader::{Container, FourCC};

use super::archive;
use crate::emitter::split_hazard::collect;

/// (ours, rules, name) of every `docs/vodka-map.md` row that names a rule, a code patch or a
/// lowering table (replacement-only rows are another path's).
///
/// `ARCHDIFF_VODKA_LIST=<file>`: the rows of that file instead, `<hash> <name>` a line as `victory
/// shader-names` prints them (a run's `hot-shaders.txt` through it: what a frame really ran).
fn rows() -> Vec<(String, String, String)> {
    if let Some(list) = std::env::var_os("ARCHDIFF_VODKA_LIST") {
        let text = std::fs::read_to_string(list).expect("ARCHDIFF_VODKA_LIST");
        let row = |l: &str| l.split_once(char::is_whitespace).map(|(h, n)| (h.to_owned(), "listed".to_owned(), n.trim().to_owned()));
        return text.lines().filter_map(row).filter(|r| r.0.len() == 16).collect();
    }
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/vodka-map.md");
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let mut out = Vec::new();
    for line in text.lines().filter(|l| l.starts_with("| ")) {
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        if cells.len() < 5 {
            continue;
        }
        let what: Vec<&str> =
            cells[2].split(", ").filter(|w| !w.starts_with("replace:")).map(|w| w.split('(').next().unwrap_or(w)).collect();
        if what.is_empty() || cells[3].len() != 16 {
            continue;
        }
        let name = cells[4].trim_end_matches("_Wrapped").to_owned();
        out.push((cells[3].to_owned(), what.join(","), name));
    }
    out.sort();
    out.dedup();
    out
}

/// Of `p`'s `mask_skip` regions: (all, with a loop block, with a scalar store or atomic,
/// with a scalar load at a register offset).
fn skip_regions(p: &Program) -> (usize, usize, usize, usize) {
    let succ: Vec<Vec<usize>> = p.blocks.iter().map(|b| b.exit.successors()).collect();
    let cyc = crate::emitter::lds_barrier::blocks_in_cycles(succ.len(), &succ);
    let (mut all, mut looped, mut stores, mut reg_loads) = (0, 0, 0, 0);
    for b in (0..p.blocks.len()).filter(|&b| mask_skip(p, b)) {
        let victory_shader::ir::Exit::Branch { taken, .. } = p.blocks[b].exit else { continue };
        let (from, to) = (p.blocks[b].offset, p.blocks[taken].offset);
        let inside: Vec<usize> = (0..p.blocks.len()).filter(|&k| p.blocks[k].offset > from && p.blocks[k].offset < to).collect();
        all += 1;
        looped += usize::from(inside.iter().any(|&k| cyc[k]));
        let insts = || inside.iter().flat_map(|&k| p.blocks[k].insts.iter());
        stores += usize::from(insts().any(|i| {
            let n = i.name();
            n.starts_with("s_store") || n.starts_with("s_buffer_store") || n.starts_with("s_atomic") || n.starts_with("s_buffer_atomic")
        }));
        reg_loads += usize::from(insts().any(|i| {
            let n = i.name();
            (n.starts_with("s_load") || n.starts_with("s_buffer_load")) && i.machine.text(p.wave64).split(',').nth(2).is_some_and(|o| o.trim().starts_with('s'))
        }));
    }
    (all, looped, stores, reg_loads)
}

fn translate(p: &NativeProgram, hash: &str) -> Result<bool, String> {
    let t = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        victory_shader::emit::with_host_max_wave(32, || {
            victory_shader::emit::with_program(hash, || crate::driver::translate_program(p))
        })
    }));
    match t {
        Ok(Ok(t)) => match crate::validate::validate(&t.spirv) {
            crate::validate::Validity::Invalid(e) => Err(format!("invalid SPIR-V: {e}")),
            crate::validate::Validity::Unavailable if strict() => Err("spirv-val unavailable".into()),
            _ => Ok(t.machine),
        },
        Ok(Err(e)) => Err(e.to_string()),
        Err(_) => Err("panic".into()),
    }
}

fn set(var: &str, value: Option<&str>) {
    // SAFETY: nextest runs each test in its own process; no other thread reads the variable.
    unsafe {
        match value {
            Some(v) => std::env::set_var(var, v),
            None => std::env::remove_var(var),
        }
    }
}

/// Opt in to a failing gate while retaining the diagnostic census for partial archives.
fn strict() -> bool {
    std::env::var_os("ARCHDIFF_VODKA_STRICT").is_some_and(|v| v == "1")
}

#[test]
fn vodka_census() {
    let Ok(want) = std::env::var("ARCHDIFF_VODKA") else { return };
    let Some(data) = archive::open() else {
        assert!(!strict(), "cannot open shaders.rpf (set ARCHDIFF_ARCHIVE)");
        return;
    };
    let mut failures = Vec::new();
    let rows: Vec<_> = rows().into_iter().filter(|(h, w, n)| want == "1" || h.contains(&want) || w.contains(&want) || n.contains(&want)).collect();
    let by_hash: HashMap<&str, (&str, &str)> = rows.iter().map(|(h, w, n)| (h.as_str(), (w.as_str(), n.as_str()))).collect();
    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    // A run's own `VICTORY_LANE_EXACT` (e.g. `all`) is the plain side; `0` only asks whether it was forced.
    let plain = std::env::var("VICTORY_LANE_EXACT").ok();
    for record in sgd5::records(&data) {
        let Some(bytes) = record.unpack() else { continue };
        let hash = archive::hash16(&bytes);
        let Some(&(what, name)) = by_hash.get(hash.as_str()) else { continue };
        let Ok(c) = Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(FourCC::DXIL) else { continue };
        let Ok(programs) = native_programs(dxil.data) else { continue };
        if programs.is_empty() { continue; }
        let mut line = format!("{hash} {name} [{what}]");
        for p in &programs {
            let threads = match &p.io {
                StageIo::Cs(cs) => format!(" {}x{}x{} lds {}", cs.threads[0], cs.threads[1], cs.threads[2], (cs.rsrc2 >> 15 & 0x1ff) * 512),
                _ => String::new(),
            };
            let key = (p.code.len(), victory_shader::code_patch::code_key(&p.code));
            line.push_str(&format!("\n    {:?} w{}{threads} code {} fnv {:#018x}", p.stage, if p.wave64 { 64 } else { 32 }, key.0, key.1));
            // `ARCHDIFF_VODKA_AT=<from>:<to>` (hex byte offsets): the code there, as stored.
            if let Some((from, to)) = std::env::var("ARCHDIFF_VODKA_AT").ok().and_then(|v| {
                let (a, b) = v.split_once(':')?;
                let hex = |s: &str| usize::from_str_radix(s.trim_start_matches("0x"), 16).ok();
                Some((hex(a)?, hex(b)?))
            }) {
                for i in victory_shader::gfx10::decode(&p.code).unwrap_or_default().iter().filter(|i| (from..to).contains(&i.offset)) {
                    let words: Vec<String> = i.words.iter().map(|w| format!("{w:08x}")).collect();
                    line.push_str(&format!("\n      {:#06x} {:<40} {}", i.offset, i.text(p.wave64), words.join(" ")));
                }
            }
            set("VICTORY_LANE_EXACT", plain.as_deref());
            let (tr, hz) = collect(|| translate(p, &hash));
            if let Err(e) = &tr {
                failures.push(format!("{hash} {:?}: {e}", p.stage));
            }
            line.push_str(&match &tr {
                Ok(machine) => format!(" tr ok{}", if *machine { " machine" } else { "" }),
                Err(e) => format!(" tr REFUSED: {}", e.lines().next().unwrap_or("")),
            });
            let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
            hz.iter().filter(|h| !h.uniform).for_each(|h| *kinds.entry(h.kind).or_default() += 1);
            if !kinds.is_empty() {
                line.push_str(&format!(" hazards {kinds:?}"));
            }
            // `ARCHDIFF_VODKA_HZ=1`: each hazard's instruction.
            if std::env::var_os("ARCHDIFF_VODKA_HZ").is_some() {
                for h in hz.iter().filter(|h| !h.uniform) {
                    line.push_str(&format!("\n      {} {}", h.kind, h.detail.lines().next().unwrap_or("")));
                }
            }
            let Ok(ir) = victory_shader::spill::build(p) else { continue };
            let kept = crate::emitter::lane_exact::KEPT_DESCRIPTOR_BRANCHES.get();
            if kept { line.push_str(" descriptor-branches"); }
            let wanted = !kept && victory_shader::emit::with_host_max_wave(32, || crate::emitter::lane_exact_wanted(p, &ir));
            let forced = !wanted && {
                set("VICTORY_LANE_EXACT", Some("0"));
                let off = translate(p, &hash);
                set("VICTORY_LANE_EXACT", plain.as_deref());
                off.is_err_and(|e| e.contains("is two host waves")) && tr.is_ok()
            };
            if wanted || forced {
                line.push_str(if forced { " exact(forced)" } else { " exact" });
            }
            let (all, looped, stores, reg_loads) = skip_regions(&ir);
            if all > 0 {
                let free = if wanted || forced { "skip-free" } else { "kept" };
                line.push_str(&format!(" skips {all} {free} (loop {looped}, s-store {stores}, s-load@reg {reg_loads})"));
            }
        }
        seen.insert(hash, line);
    }
    for line in seen.values() {
        println!("{line}");
    }
    let missing: Vec<&str> = rows.iter().map(|r| r.0.as_str()).filter(|h| !seen.contains_key(*h)).collect();
    println!("vodka census: {} of {} rows found; missing {missing:?}", seen.len(), rows.len());
    if strict() {
        assert!(!rows.is_empty(), "no mapped shaders matched {want:?}");
        assert!(missing.is_empty(), "missing shaders: {missing:?}");
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}

/// `ARCHDIFF_VODKA_SKIPS=1`: over every compute program of the archive, the ones the exact plan
/// translates (wanted by default, or forced by a refusal of the plain plan) whose skip-free
/// regions hold a loop or a scalar store: what vodka's `stripped_gone` guards against (a wave
/// with no lane in EXEC walking a loop whose exit needs one). Prints each and the totals.
#[test]
fn vodka_skip_census() {
    use rayon::prelude::*;
    let (Some(data), Some(_)) = (archive::open(), std::env::var_os("ARCHDIFF_VODKA_SKIPS")) else { return };
    let records: Vec<_> = sgd5::records(&data).filter(|r| r.name.is_some()).collect();
    let programs: Vec<(String, String, NativeProgram, Program, bool, bool)> = records
        .par_iter()
        .filter_map(|r| {
            let bytes = r.unpack()?;
            let c = Container::parse(&bytes).ok()?;
            let p = native_programs(c.part(FourCC::DXIL)?.data).ok()?.into_iter().find(|p| p.stage == victory_shader::native::HwStage::Cs)?;
            let StageIo::Cs(cs) = &p.io else { return None };
            let shape = p.wave64
                && cs.threads.iter().map(|t| (*t).max(1)).product::<u32>() == 64;
            let ir = victory_shader::spill::build(&p).ok()?;
            let shape = shape && ir.blocks.iter().flat_map(|b| &b.insts).any(crate::emitter::lane_rendezvous::is_collective_kind);
            if !shape {
                return None;
            }
            let wanted = victory_shader::emit::with_host_max_wave(32, || crate::emitter::lane_exact_wanted(&p, &ir));
            Some((archive::hash16(&bytes), r.name.unwrap_or("").to_owned(), p, ir, wanted, false))
        })
        .collect();
    set("VICTORY_LANE_EXACT", Some("0"));
    let rows: Vec<_> = programs
        .into_par_iter()
        .map(|(hash, name, p, ir, wanted, _)| {
            let forced = !wanted && translate(&p, &hash).is_err_and(|e| e.contains("is two host waves"));
            (hash, name, skip_regions(&ir), wanted, forced)
        })
        .collect();
    let (mut exact, mut bad) = (0, 0);
    for (hash, name, (all, looped, stores, reg_loads), wanted, forced) in &rows {
        if !(wanted | forced) {
            continue;
        }
        exact += 1;
        if *looped > 0 || *stores > 0 {
            bad += 1;
            println!("{hash} {name} {} skips {all} (loop {looped}, s-store {stores}, s-load@reg {reg_loads})", if *forced { "forced" } else { "wanted" });
        }
    }
    println!("vodka skip census: {} wave64 64-thread programs with a collective, {exact} on the exact plan, {bad} with a loop or scalar store in a skip-free region", rows.len());
}
