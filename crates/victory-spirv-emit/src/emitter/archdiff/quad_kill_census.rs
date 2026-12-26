//! Archive census of `VICTORY_QUAD_KILL` (`emitter::quad_kill`): every pixel program of `shaders.rpf`, what
//! its kills become, why a program keeps them per lane, and what past a kill needs the quad: samples with
//! implicit derivatives and quad reads (`quad_perm`: `ddx`, `ddy`). Structure only.
//!
//! `[PIXEL_EVERY=n] QUAD_KILL_OUT=<tsv> cargo nextest run -p victory-spirv-emit quad_kill_census --run-ignored all
//! --no-capture`. The modules' sizes: `pixel_digest` under `VICTORY_QUAD_KILL=0`, `1`, `all`, with the changed hashes.

use std::collections::BTreeMap;
use std::io::Write as _;

use rayon::prelude::*;
use victory_shader::gfx10::{Dpp, Fields};
use victory_shader::ir::{Inst, Program};
use victory_shader::native::NativeProgram;
use victory_shader::structure::quad_live::{self, Exit, Mode};

use super::{archive, pixel_digest};
use crate::emitter::image_sample::parse_sample_mods;
use crate::emitter::quad_kill::{Kept, with_quads};

/// Whether `inst` takes its level from the quad.
fn samples(inst: &Inst) -> bool {
    let m = parse_sample_mods(inst.name());
    let implicit = inst.name().starts_with("image_sample") && !(m.derivs || m.lod || m.lod_zero);
    implicit || inst.name().starts_with("image_get_lod")
}

/// Whether `inst` reads another lane of the quad.
fn swaps(inst: &Inst) -> bool {
    matches!(&inst.fields, Fields::Valu(v) if match v.dpp {
        Some(Dpp::Row { ctrl, .. }) => ctrl < 0x100 && ctrl != 0xE4,
        Some(Dpp::Lanes { .. }) => true,
        None => false,
    })
}

#[derive(Default)]
struct Row {
    kind: String,
    /// Kills that ask the quad, kills that go on.
    exits: [usize; 2],
    /// Implicit samples and quad reads past some kill.
    past: [usize; 2],
}

fn row(program: &NativeProgram) -> Row {
    let kept = |kind: &str| Row { kind: kind.to_owned(), ..Row::default() };
    let Ok(p) = victory_shader::spill::build(program) else { return kept("not built") };
    let Ok(io) = victory_shader::io::raise(&p, program) else { return kept("not raised") };
    let Ok(st) = crate::emitter::exact_structure(program, &p, &io) else { return kept("not structured") };
    let q = match with_quads(&p, &st, Mode::Ask) {
        Ok(q) => q,
        Err(Kept::NoKill) => return kept("no kill"),
        Err(why) => return kept(&format!("{why:?}")),
    };
    let exits = [Exit::Ask, Exit::GoOn].map(|e| q.quad.kills.values().filter(|k| k.exit == e).count());
    let past = [samples as fn(&Inst) -> bool, swaps].map(|f| count_past(&p, &q.quad, f));
    Row { kind: "changed".into(), exits, past }
}

fn count_past(p: &Program, plan: &quad_live::Plan, of: fn(&Inst) -> bool) -> usize {
    let mut past = vec![false; p.blocks.len()];
    for &b in plan.kills.keys() {
        for (to, seen) in quad_live::past(p, b).into_iter().enumerate() {
            past[to] |= seen;
        }
    }
    p.blocks.iter().zip(past).filter(|b| b.1).flat_map(|b| &b.0.insts).filter(|i| of(i)).count()
}

#[test]
#[ignore = "reads the whole of shaders.rpf"]
fn quad_kill_census() {
    let Some(data) = archive::open() else { return };
    let programs = pixel_digest::programs(&data);
    let rows: Vec<Row> = programs.par_iter().map(|(_, _, program)| row(program)).collect();
    let mut out = std::env::var("QUAD_KILL_OUT").ok().map(|f| std::fs::File::create(f).expect("creates"));
    let (mut kinds, mut exits) = (BTreeMap::<&str, usize>::new(), [0usize; 2]);
    // Changed programs: with an implicit sample, a quad read, either, neither past a kill.
    let mut need = [0usize; 4];
    for (r, (name, hash, _)) in rows.iter().zip(&programs) {
        *kinds.entry(r.kind.split(|c: char| c.is_ascii_digit()).next().unwrap_or("")).or_default() += 1;
        (exits[0], exits[1]) = (exits[0] + r.exits[0], exits[1] + r.exits[1]);
        if r.kind == "changed" {
            let (s, w) = (r.past[0] > 0, r.past[1] > 0);
            for (n, is) in need.iter_mut().zip([s, w, s || w, !(s || w)]) {
                *n += usize::from(is);
            }
        }
        if let Some(f) = &mut out {
            writeln!(f, "{hash}\t{name}\t{}\t{}\t{}\t{}\t{}", r.kind, r.exits[0], r.exits[1], r.past[0], r.past[1]).expect("writes");
        }
    }
    println!("{} pixel programs: {kinds:?}", rows.len());
    println!("kills: {} ask the quad, {} go on", exits[0], exits[1]);
    println!("changed programs with, past a kill: implicit sample {}, quad read {}, either {}, neither {}", need[0], need[1], need[2], need[3]);
}
