//! `ARCHDIFF_VIEW_CENSUS=1`: every compute program of the archive (`ARCHDIFF_FILTER`, `ARCHDIFF_LIMIT`)
//! translated as a run does (host wave 32), and the static cost of the pointer guard counted in the
//! modules: function-body instructions, and calls by callee (`guarded_*` = the guarded load/store
//! helpers, `ptr_check_*` = the range-table scans, `resolve_*` = table resolves). Run it once per side
//! (`VICTORY_VIEW_DIRECT=0` / `=1`, one environment per process) and compare the `census` lines;
//! `ARCHDIFF_CENSUS_OUT=<file>` also writes one `hash name insts guarded checks resolves` row each.

use rayon::prelude::*;
use victory_spirv::ops::Op;
use victory_spirv::parse::{parse, read_string};

use super::archive;

#[derive(Default, Clone, Copy, Debug)]
pub(super) struct Cost {
    pub insts: usize,
    pub guarded: usize,
    pub checks: usize,
    pub resolves: usize,
    /// Every `OpFunctionCall`.
    pub calls: usize,
}

pub(super) fn cost(module: &[u8]) -> Option<Cost> {
    let list = parse(module)?;
    let mut names = std::collections::HashMap::new();
    for i in &list {
        if i.op == Op::Name as u32
            && let Some(n) = read_string(&i.operands()[1..])
        {
            names.insert(i.operands()[0], n);
        }
    }
    let mut c = Cost::default();
    let mut inside = false;
    for i in &list {
        match i.op {
            x if x == Op::Function as u32 => inside = true,
            x if x == Op::FunctionEnd as u32 => inside = false,
            x if !inside || x == Op::Label as u32 || x == Op::Line as u32 || x == 317 => {}
            x if x == Op::LoopMerge as u32 || x == Op::SelectionMerge as u32 => {}
            x => {
                c.insts += 1;
                if x == Op::FunctionCall as u32 {
                    c.calls += 1;
                    let name = names.get(&i.operands()[2]).map_or("", String::as_str);
                    if name.starts_with("guarded_") {
                        c.guarded += 1;
                    } else if name.starts_with("ptr_check_") {
                        c.checks += 1;
                    } else if name.starts_with("resolve_") {
                        c.resolves += 1;
                    }
                }
            }
        }
    }
    Some(c)
}

#[test]
fn view_census() {
    let (Some(data), Some(_)) = (archive::open(), std::env::var_os("ARCHDIFF_VIEW_CENSUS")) else { return };
    let filter = std::env::var("ARCHDIFF_FILTER").unwrap_or_default();
    let limit = std::env::var("ARCHDIFF_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let entries = archive::compute(&data, &filter, limit);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().expect("a pool");
    let rows: Vec<(String, String, Option<Cost>)> = pool.install(|| {
        entries
            .par_iter()
            .map(|e| {
                let t = victory_shader::emit::with_host_max_wave(32, || {
                    victory_shader::emit::with_program(&e.hash, || crate::driver::translate_program(&e.program))
                });
                (e.hash.clone(), e.name.clone(), t.ok().and_then(|t| cost(&t.spirv)))
            })
            .collect()
    });
    let mut total = Cost::default();
    let (mut ok, mut with_guarded) = (0usize, 0usize);
    let mut out = String::new();
    for (hash, name, c) in &rows {
        let Some(c) = c else { continue };
        ok += 1;
        with_guarded += usize::from(c.guarded > 0);
        total.insts += c.insts;
        total.guarded += c.guarded;
        total.checks += c.checks;
        total.resolves += c.resolves;
        out += &format!("{hash} {name} {} {} {} {}\n", c.insts, c.guarded, c.checks, c.resolves);
    }
    if let Ok(path) = std::env::var("ARCHDIFF_CENSUS_OUT") {
        std::fs::write(path, out).expect("census rows");
    }
    let side = std::env::var("VICTORY_VIEW_DIRECT").unwrap_or_else(|_| "unset".into());
    println!(
        "census VICTORY_VIEW_DIRECT={side}: {ok} of {} programs translated; insts {}, calls guarded {} ptr_check {} resolve {}; programs with a guarded call {with_guarded}",
        rows.len(),
        total.insts,
        total.guarded,
        total.checks,
        total.resolves
    );
}
