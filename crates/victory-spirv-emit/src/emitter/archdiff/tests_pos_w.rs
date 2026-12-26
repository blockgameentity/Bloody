//! Which pixel programs of the archive read the position's w, and what they do against the console with `VICTORY_POS_W` off and
//! on: `POS_W_CENSUS=1 ARCHDIFF_STAGE=ps cargo nextest run -p victory-spirv-emit --lib pos_w_census --no-capture`
//! (`ARCHDIFF_HASH`, `ARCHDIFF_SHARD`, `ARCHDIFF_FLOATS` as elsewhere; `POS_W_CENSUS=list` = only the list).

use rayon::prelude::*;
use victory_shader::io::{self, Input};

use super::archive;
use super::run::{Verdict, compare};

/// Whether some instruction reads the register the hardware leaves w in.
fn reads_w(e: &archive::Entry) -> bool {
    let code = e.program.patched_code();
    let Ok(p) = victory_shader::ir::build(&code, e.program.wave64, e.program.vgprs) else { return false };
    let Ok(io) = io::raise(&p, &e.program) else { return false };
    io.inputs.iter().filter(|(_, i)| matches!(i, Input::Position(3))).any(|(w, _)| {
        p.blocks.iter().any(|b| b.insts.iter().any(|i| i.reads.iter().any(|r| r.1 == *w)))
    })
}

#[test]
fn pos_w_census() {
    let Ok(kind) = std::env::var("POS_W_CENSUS") else { return };
    let Some(data) = archive::open() else { return };
    let all = archive::compute(&data, "", usize::MAX);
    let read = all.len();
    let programs: Vec<_> = all.into_par_iter().filter(reads_w).collect();
    println!("{read} pixel programs, {} read the position's w", programs.len());
    let mut names = std::collections::BTreeMap::<&str, usize>::new();
    for e in &programs {
        *names.entry(e.name.as_str()).or_default() += 1;
    }
    for (name, n) in names {
        println!("  {n:5} {name}");
    }
    if kind == "list" {
        return programs.iter().for_each(|e| println!("w {} {}", e.hash, e.name));
    }
    for on in ["0", "1"] {
        // SAFETY: nextest runs each test in its own process; no translation runs while the switch changes.
        unsafe { std::env::set_var("VICTORY_POS_W", on) };
        let verdicts: Vec<_> = programs.par_iter().map(|e| [7, 8].map(|seed| compare(&e.program, seed, 0))).collect();
        let count = |f: fn(&Verdict) -> bool| verdicts.iter().filter(|v| v.iter().any(f)).count();
        let (wrong, right) = (count(|v| matches!(v, Verdict::Mismatch(_))), count(|v| matches!(v, Verdict::Match { .. })));
        println!("VICTORY_POS_W={on}: {right} programs match on some seed, {wrong} differ on some seed");
        for (e, v) in programs.iter().zip(&verdicts).filter(|(_, v)| v.iter().any(|v| matches!(v, Verdict::Mismatch(_)))).take(12) {
            println!("  {} {}: {}", e.hash, e.name, format!("{v:?}").chars().take(200).collect::<String>());
        }
    }
}
