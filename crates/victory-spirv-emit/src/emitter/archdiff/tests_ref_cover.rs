//! Reference coverage: how far the console reference (`native.rs` over `victory-isa-ref`) gets
//! through every compute, mesh and pixel program of the archive, with no translation at all.
//! A program the reference cannot finish can never be proved end to end, so the reasons it
//! stops, ranked by the programs they block, are the reference's own to-do list.
//!
//! Two modes per distinct program (one per code hash): `lane` (the one-lane model of `run.rs`,
//! EXEC = lane 0) and `wave` (the whole-workgroup model of `wg.rs`, every wave with its EXEC,
//! DPP and swizzles across lanes). Pixel programs run as `archive::ps_as_cs` makes them
//! (interpolants per lane, exports dropped), as the pixel comparisons do.
//!
//! `ARCHDIFF_COVER=1 [ARCHDIFF_COVER_OUT=<file>] [ARCHDIFF_LIMIT=n] [ARCHDIFF_COVER_STAGES=cs,ms,ps]
//! RAYON_NUM_THREADS=8 nice -n 19 scripts/shell cargo nextest run -p victory-spirv-emit
//! ref_cover --no-capture` (archive-wide: run it through `HEAVY_EXCLUSIVE=1 scripts/heavy`).
//! The file gets one line per program and mode: `stage hash name mode verdict reason`.
//! `ARCHDIFF_COVER_COMPARE=<an earlier run's file>` then compares the programs newly run to the
//! end with their translations (`tests_ref_cover_cmp.rs`).

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::Write;

use rayon::prelude::*;
use victory_game::sgd5;
use victory_shader::native::{HwStage, NativeProgram, native_programs};
use victory_shader::{Container, FourCC, io, ir};

use super::archive;
use super::fake::{Mem, Side};
use super::native::{self, CODE_BASE};
use super::run::setup;
use super::wg::{console_waves, native_group};

/// One program's outcome in one mode: `None` = ran to `s_endpgm`, else the reason it stopped.
type Outcome = Option<String>;

fn lane_mode(program: &NativeProgram, seed: u64) -> Outcome {
    let list = match victory_shader::gfx10::decode(&program.code) {
        Ok(l) => l,
        Err(e) => return Some(format!("ref: decode {e}")),
    };
    let p = match ir::build(&program.patched_code(), program.wave64, program.vgprs) {
        Ok(p) => p,
        Err(e) => return Some(format!("harness: ir {e}")),
    };
    let io = match io::raise(&p, program) {
        Ok(io) => io,
        Err(e) => return Some(format!("harness: io {e}")),
    };
    let s = match setup(program, &p, &io, seed, 0) {
        Ok(s) => s,
        Err(e) => return Some(format!("harness: {e}")),
    };
    let mut mem = Mem::new(seed, Side::Native, s.windows.clone());
    mem.shifted = program.stage == HwStage::Ms;
    for (k, &byte) in program.code.iter().enumerate() {
        mem.poke(CODE_BASE + k as u64, 1, u64::from(byte));
    }
    native::run(&list, program.wave64, s.wave, s.lane, &mut mem, 200_000, s.pointers).err()
}

fn wave_mode(program: &NativeProgram, seed: u64) -> Outcome {
    let list = match victory_shader::gfx10::decode(&program.code) {
        Ok(l) => l,
        Err(e) => return Some(format!("ref: decode {e}")),
    };
    let t = match &program.io {
        victory_shader::native::StageIo::Cs(cs) => cs.threads.map(|t| t.max(1)),
        victory_shader::native::StageIo::Ms(ms) => [ms.threads.max(1), 1, 1],
        _ => return Some("harness: no thread counts".into()),
    };
    let total = (t[0] * t[1] * t[2]) as usize;
    if total > 256 {
        return Some(format!("harness: workgroup of {total} over 256"));
    }
    let width = if program.wave64 { 64 } else { 32 };
    let p = match ir::build(&program.patched_code(), program.wave64, program.vgprs) {
        Ok(p) => p,
        Err(e) => return Some(format!("harness: ir {e}")),
    };
    let io = match io::raise(&p, program) {
        Ok(io) => io,
        Err(e) => return Some(format!("harness: io {e}")),
    };
    let s = match setup(program, &p, &io, seed, 0) {
        Ok(s) => s,
        Err(e) => return Some(format!("harness: {e}")),
    };
    let waves = match console_waves(program, &p, &io, &s, t, total, width) {
        Ok(w) => w,
        Err(e) => return Some(format!("harness: {e}")),
    };
    let mut mem = Mem::new(seed, Side::Native, s.windows.clone());
    mem.shifted = program.stage == HwStage::Ms;
    for (k, &byte) in program.code.iter().enumerate() {
        mem.poke(CODE_BASE + k as u64, 1, u64::from(byte));
    }
    native_group(&list, program.wave64, waves, &mut mem, &s.pointers, &mut BTreeMap::new()).err()
}

/// The reason with its opcode replaced by the opcode's family, for the ranked class table.
fn class(reason: &str) -> String {
    let words: Vec<&str> = reason.split_whitespace().collect();
    let family = |w: &str| -> String {
        let w = w.trim_end_matches(',');
        if w.contains('_') && w.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            let mut parts = w.split('_');
            let a = parts.next().unwrap_or("");
            let b = parts.next().unwrap_or("");
            match a {
                "v" | "s" => format!("{a}_{b}*"),
                _ => format!("{a}_*"),
            }
        } else {
            w.to_owned()
        }
    };
    words.iter().map(|w| if w.contains('_') { family(w) } else { (*w).to_owned() }).collect::<Vec<_>>().join(" ")
}

#[test]
fn ref_cover() {
    if std::env::var_os("ARCHDIFF_COVER").is_none() {
        return;
    }
    let Some(data) = archive::open() else { return };
    // SAFETY: nextest runs each test in its own process; set before the workers start.
    unsafe { std::env::set_var("ARCHDIFF_STEPS", std::env::var("ARCHDIFF_STEPS").unwrap_or_else(|_| "200000".into())) };
    super::run::silence_panics();
    let stages: Vec<String> = std::env::var("ARCHDIFF_COVER_STAGES")
        .unwrap_or_else(|_| "cs,ms,ps".into())
        .split(',')
        .map(str::to_owned)
        .collect();
    let want = |s: HwStage| match s {
        HwStage::Cs => stages.iter().any(|x| x == "cs"),
        HwStage::Ms => stages.iter().any(|x| x == "ms"),
        HwStage::Ps => stages.iter().any(|x| x == "ps"),
        _ => false,
    };
    let limit = std::env::var("ARCHDIFF_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let records: Vec<_> = sgd5::records(&data).filter(|r| r.name.is_some()).collect();
    let found: Vec<Vec<(String, String, NativeProgram)>> = records
        .par_iter()
        .map(|r| {
            let Some(bytes) = r.unpack() else { return Vec::new() };
            let Ok(c) = Container::parse(&bytes) else { return Vec::new() };
            let Some(dxil) = c.part(FourCC::DXIL) else { return Vec::new() };
            let Ok(programs) = native_programs(dxil.data) else { return Vec::new() };
            let hash = archive::hash16(&bytes);
            programs.into_iter().filter(|p| want(p.stage)).map(|p| (hash.clone(), r.name.unwrap_or("").to_owned(), p)).collect()
        })
        .collect();
    let mut seen = HashSet::new();
    let mut programs = Vec::new();
    for (hash, name, p) in found.into_iter().flatten() {
        if seen.insert((p.stage, victory_core::hash::hash(&p.code).to_hex())) {
            programs.push((hash, name, p));
        }
    }
    if let Ok(only) = std::env::var("ARCHDIFF_HASH") {
        programs.retain(|(hash, ..)| only.split(',').any(|h| h == hash));
    }
    programs.truncate(limit);
    println!("{} distinct programs", programs.len());
    let seed = 7;
    let rows: Vec<super::tests_ref_cover_cmp::Row> = programs
        .par_iter()
        .map(|(hash, name, p)| {
            let tag = match p.stage {
                HwStage::Ms => "ms",
                HwStage::Ps => "ps",
                _ => "cs",
            };
            let p = archive::ps_as_cs(p.clone());
            let catch = |f: &dyn Fn() -> Outcome| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
                    .unwrap_or_else(|e| Some(format!("panic: {}", super::run::panic_text(e))))
            };
            let lane = catch(&|| lane_mode(&p, seed));
            let wave = catch(&|| wave_mode(&p, seed));
            (tag, hash.clone(), name.clone(), lane, wave)
        })
        .collect();
    let mut out = std::env::var("ARCHDIFF_COVER_OUT").ok().and_then(|p| std::fs::File::create(p).ok());
    for mode in ["lane", "wave"] {
        let mut done: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        let mut reasons: BTreeMap<String, (usize, BTreeSet<&str>, String)> = BTreeMap::new();
        let mut classes: BTreeMap<String, usize> = BTreeMap::new();
        for (tag, hash, name, lane, wave) in &rows {
            let o = if mode == "lane" { lane } else { wave };
            let e = done.entry(tag).or_default();
            e.1 += 1;
            if let Some(f) = out.as_mut() {
                let (v, r) = match o {
                    None => ("done", ""),
                    Some(r) => ("stop", r.as_str()),
                };
                let _ = writeln!(f, "{tag}\t{hash}\t{name}\t{mode}\t{v}\t{}", r.chars().take(160).collect::<String>());
            }
            match o {
                None => e.0 += 1,
                Some(r) => {
                    let r: String = r.chars().take(90).collect();
                    *classes.entry(class(&r)).or_default() += 1;
                    let x = reasons.entry(r).or_insert((0, BTreeSet::new(), format!("{hash} {name}")));
                    x.0 += 1;
                    x.1.insert(tag);
                }
            }
        }
        let total: (usize, usize) = done.values().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        println!("== mode {mode}: {} of {} programs run to the end {done:?}", total.0, total.1);
        let mut cl: Vec<_> = classes.into_iter().collect();
        cl.sort_by_key(|a| std::cmp::Reverse(a.1));
        for (c, n) in cl.iter().take(40) {
            println!("  class {n:6}  {c}");
        }
        let mut rs: Vec<_> = reasons.into_iter().collect();
        rs.sort_by_key(|a| std::cmp::Reverse(a.1.0));
        for (r, (n, tags, ex)) in rs.iter().take(80) {
            println!("  {n:6} {tags:?}  {r}   e.g. {ex}");
        }
    }
    drop(out);
    super::tests_ref_cover_cmp::compare_new(&programs, &rows, seed);
}
