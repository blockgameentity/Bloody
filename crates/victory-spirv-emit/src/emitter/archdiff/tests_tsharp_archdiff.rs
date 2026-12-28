//! Proof for `tsharp.rs` on the title's programs: every program the census finds reading
//! words 1..=5 of an 8-dword T# as numbers runs on both sides with the T# slot laid over its
//! table window: the reference reads a real GFX10 T# of a chosen shape, the translation the
//! host's stamp (tag, Set 1 slot with the dimension tag) whose image query answers the same
//! shape. Each program is cut after every numeric read (`archive::end_after`), so the value
//! the read made is compared directly (an image read zero on both sides, so the bounds the
//! size feeds would not show at the end of the whole program).
//!
//! `[ARCHDIFF_HASH=f85a2c19] cargo nextest run -p victory-spirv-emit tsharp_programs_match
//! --run-ignored all --no-capture`; `TSHARP_OFF=1` runs the old translation
//! (`VICTORY_TSHARP_FIELDS=0`) to show the cuts tell the two apart.

use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_shader::native::NativeProgram;

use super::archive;
use super::fake::{MAGIC, TSHARP_SHAPE, TSHARP_SLOTS};
use super::run::{self, Verdict};
use crate::emitter::tsharp_reads::{DescLoad, analyse};
use crate::emitter::{ImageDim, ImageOp};

/// The Set 1 slot the stamp names.
const SLOT: u32 = 4;

/// `(query answer w, h, d, levels)` and the T#'s own `(width, height, depth field + 1)` for a
/// MIMG `dim`: what the image the slot names is.
fn shape(dim: u8) -> ([u32; 4], [u32; 3]) {
    match dim & 7 {
        0 => ([700, 1, 1, 9], [700, 1, 1]),
        2 => ([64, 32, 16, 7], [64, 32, 16]),
        // Cube: 12 layers on the host's 2D-array alias, 2 cubes in the T#.
        3 => ([128, 128, 12, 8], [128, 128, 2]),
        // 1D array: the query's second component is the layer count.
        4 => ([300, 5, 5, 4], [300, 1, 5]),
        5 => ([256, 128, 7, 6], [256, 128, 7]),
        6 => ([640, 360, 1, 1], [640, 360, 1]),
        7 => ([640, 360, 3, 1], [640, 360, 3]),
        _ => ([1000, 600, 1, 10], [1000, 600, 1]),
    }
}

/// A GFX10 T# (`sid.h` GFX10 image descriptor layout), written here independently of the
/// emitter: base address `0x12_3400`, format and tiling 0, `DST_SEL` xyzw, base level 0.
pub(super) fn native_tsharp(dim: u8, size: [u32; 3], levels: u32) -> [u32; 8] {
    let [w, h, d] = size.map(|x| x - 1);
    let l = levels - 1;
    [
        0x1234,
        (w & 3) << 30,
        (w >> 2) | h << 14 | 1 << 31,
        4 | 5 << 3 | 6 << 6 | 7 << 9 | l << 16 | (8 + u32::from(dim & 7)) << 28,
        d,
        l << 8,
        0,
        0,
    ]
}

fn stamped(dim: u8) -> [u32; 8] {
    let tag = ImageDim::for_op(dim, ImageOp::Query).encoded_bits();
    [MAGIC, 3, 0x55, 0, 0x5201_9000, 5, SLOT | tag, 0x1234]
}

/// Lays the T# slots of `program` whose address is static, for a run of the whole program: every image is 256x128x12
/// with 6 levels, as the query answers one shape. Takes away the slots of the program before.
pub(super) fn lay(program: &NativeProgram, seed: u64) {
    let query = [256, 128, 12, 6];
    let laid = std::panic::catch_unwind(|| {
        let (p, loads) = planned(program)?;
        let each = loads.iter().filter_map(|l| slots(program, &p, std::slice::from_ref(l), seed));
        Some(each.flatten().collect::<Vec<_>>())
    });
    let mut laid = laid.ok().flatten().unwrap_or_default();
    for (_, native, _) in &mut laid {
        let dim = (native[3] >> 28) as u8 - 8;
        let size = match dim {
            2 | 5 | 7 => [256, 128, 12],
            3 => [256, 128, 2],
            4 => [256, 1, 128],
            _ => [256, 128, 1],
        };
        *native = native_tsharp(dim, size, query[3]);
    }
    TSHARP_SHAPE.with(|s| s.set((!laid.is_empty()).then_some(query)));
    TSHARP_SLOTS.with(|s| *s.borrow_mut() = laid);
}

/// The T# loads of `program` the emitter rewrites.
fn planned(program: &NativeProgram) -> Option<(victory_shader::ir::Program, Vec<DescLoad>)> {
    let p = victory_shader::spill::build(program).ok()?;
    let loads: Vec<DescLoad> = analyse(&p)
        .into_iter()
        .filter(|l| l.dwords == 8 && l.is_tsharp() && l.numeric_words() & 0b11_1110 != 0)
        .collect();
    (!loads.is_empty()).then_some((p, loads))
}

/// Lays the T# slots of `loads` over the windows: `(address, native, stamped)`.
#[allow(clippy::type_complexity)] fn slots(program: &NativeProgram, p: &victory_shader::ir::Program, loads: &[DescLoad], seed: u64) -> Option<Vec<(u64, [u32; 8], [u32; 8])>> {
    let io = victory_shader::io::raise(p, program).ok()?;
    let s = run::setup(program, p, &io, seed, 0).ok()?;
    let res = victory_shader::resource::track(p, &program.layout, program.stage, None).ok()?;
    let mut out = Vec::new();
    for l in loads {
        let site = p.blocks.iter().enumerate().find_map(|(b, block)| {
            block.insts.iter().position(|i| i.machine.offset == l.offset).map(|i| (b, i))
        })?;
        let (_, a) = res.scalar.iter().find(|(at, _)| *at == site)?;
        if a.dynamic.is_some() || a.param >= program.layout.len() {
            return None;
        }
        let at = s.block[program.layout[a.param].slot as usize] + u64::from(a.offset);
        let dim = l.image_dim.unwrap_or(1);
        let (query, size) = shape(dim);
        out.push((at, native_tsharp(dim, size, query[3]), stamped(dim)));
    }
    Some(out)
}

#[derive(Default)]
struct Tally {
    programs: usize,
    cuts: usize,
    matched: usize,
    mismatched: BTreeMap<String, Vec<String>>,
    skipped: BTreeMap<String, usize>,
}

#[test]
#[ignore = "reads the whole of shaders.rpf"]
fn tsharp_programs_match_the_reference() {
    let Some(data) = archive::open() else { return };
    let off = std::env::var("TSHARP_OFF").is_ok_and(|v| v == "1");
    // SAFETY: set once, before any translation of this process.
    unsafe { std::env::set_var("VICTORY_TSHARP_FIELDS", if off { "0" } else { "1" }) };
    let hashes: Option<Vec<String>> =
        std::env::var("ARCHDIFF_HASH").ok().map(|v| v.split(',').map(str::to_owned).collect());
    // `ARCHDIFF_FILTER=<name substring>`: only those records are unpacked (one program in seconds).
    let filter = std::env::var("ARCHDIFF_FILTER").unwrap_or_default();
    let records: Vec<_> =
        victory_game::sgd5::records(&data).filter(|r| r.name.is_some_and(|n| n.contains(filter.as_str()))).collect();
    let found: Vec<_> = records
        .par_iter()
        .flat_map_iter(|r| {
            let mut out = Vec::new();
            let Some(bytes) = r.unpack() else { return out };
            let hash = archive::hash16(&bytes);
            if hashes.as_ref().is_some_and(|h| !h.iter().any(|x| hash.starts_with(x.as_str()))) {
                return out;
            }
            let Ok(container) = victory_shader::Container::parse(&bytes) else { return out };
            let Some(dxil) = container.part(victory_shader::FourCC::DXIL) else { return out };
            let Ok(programs) = victory_shader::native::native_programs(dxil.data) else { return out };
            for program in programs {
                use victory_shader::native::HwStage;
                if !matches!(program.stage, HwStage::Cs | HwStage::Ms | HwStage::Ps) {
                    continue;
                }
                if let Ok(Some((p, l))) = std::panic::catch_unwind(|| planned(&program)) {
                    let name = r.name.unwrap_or("").to_owned();
                    out.push((archive::Entry { name, hash: hash.clone(), program }, p, l));
                }
            }
            out
        })
        .collect();
    let results: Vec<(String, Vec<(usize, Verdict)>)> = found
        .par_iter()
        .map(|(e, p, loads)| {
            let label = format!("{}({})", e.hash, e.name.split(':').nth(1).unwrap_or(&e.name));
            let seed = 7;
            let Some(slots) = slots(&e.program, p, loads, seed) else {
                return (label, vec![(0, Verdict::Skip("input: T# slot address not static".into()))]);
            };
            TSHARP_SLOTS.with(|s| *s.borrow_mut() = slots);
            TSHARP_SHAPE.with(|s| s.set(Some(shape(loads[0].image_dim.unwrap_or(1)).0)));
            let Ok(list) = victory_shader::gfx10::decode(&e.program.code) else { return (label, Vec::new()) };
            let mut cuts: Vec<usize> = loads
                .iter()
                .flat_map(|l| &l.reads)
                .filter(|r| (1..=5).contains(&r.word))
                .filter_map(|r| list.iter().position(|i| i.offset == r.offset))
                .collect();
            cuts.sort_unstable();
            cuts.dedup();
            let verdicts = cuts
                .into_iter()
                .flat_map(|k| {
                    let cut = archive::end_after(&e.program, &list, k);
                    [0usize, 37].map(|lane| (list[k].offset, run::compare(&cut, seed, lane)))
                })
                .collect();
            (label, verdicts)
        })
        .collect();
    let mut t = Tally { programs: results.len(), ..Tally::default() };
    for (label, verdicts) in results {
        for (at, v) in verdicts {
            t.cuts += 1;
            match v {
                Verdict::Match { .. } => t.matched += 1,
                Verdict::Mismatch(classes) => {
                    let what = classes.iter().map(|c| format!("{} {}", c.0, c.1)).collect::<Vec<_>>().join("; ");
                    t.mismatched.entry(label.clone()).or_default().push(format!("cut {at:#x}: {what}"));
                }
                Verdict::Skip(why) => *t.skipped.entry(why.split(':').next().unwrap_or("").to_owned()).or_default() += 1,
            }
        }
    }
    println!(
        "tsharp archdiff ({}): {} programs, {} cuts x lanes, {} match, {} mismatch in {} programs, skipped {:?}",
        if off { "VICTORY_TSHARP_FIELDS=0" } else { "on" },
        t.programs,
        t.cuts,
        t.matched,
        t.mismatched.values().map(Vec::len).sum::<usize>(),
        t.mismatched.len(),
        t.skipped
    );
    for (label, lines) in t.mismatched.iter().take(40) {
        println!("  {label}");
        for line in lines.iter().take(3) {
            println!("    {}", line.chars().take(220).collect::<String>());
        }
    }
    if !off {
        assert!(t.mismatched.is_empty(), "{} programs differ from the reference", t.mismatched.len());
    }
}
