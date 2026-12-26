//! Which archive programs use a dword as a lane mask that nothing made as one.
//!
//! The emitter keeps a lane mask as the lane's own bit and tests its register against zero. A word whose *bits*
//! are lanes (`1 << s_ff1(vcc)`, a mask loaded from memory, a mask read back from a VGPR lane) is on in every
//! lane by that test. This census follows each mask an instruction consumes (a write of EXEC, the selector of
//! `v_cndmask_b32`, a carry-in, the VCC of `v_div_fmas` and of `s_cbranch_vcc*`) back by value through mask
//! operations, `s_mov`, joins and spill slots, dword by dword, and names what is at the end when it is no
//! compare, no carry, no EXEC of the program's entry and no `0` / `-1`.
//!
//! A slot of a pure spill VGPR (`spill_lanes.rs`) is followed: the emitter keeps it as a variable of each lane, so
//! a lane's bit stays one. A lane of any other VGPR is not (`impure`: some `v_writelane_b32` of that VGPR
//! stores a dword that holds lane bits).
//!
//! `[HOT_SHADERS=<list>] [WORD_MASK_OUT=<tsv>] cargo nextest run -p victory-spirv-emit --lib word_mask_census
//! --run-ignored all --no-capture` (static, no translation). A row: `bound hash stage wave program producer uses`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use rayon::prelude::*;
use victory_game::sgd5;
use victory_shader::gfx10::{Fields, NULL, Operand};
use victory_shader::ir::{EXEC, Inst, Program, Reg, Value};
use victory_shader::native::{NativeProgram, native_programs};
use victory_shader::{Container, FourCC};

use super::archive;
use crate::emitter::{operands::const_value, spill_lanes, wave};

const VCC: u8 = 106;

/// Where a word that is no lane bit comes from: `(block, instruction)`.
type Site = (usize, usize);

/// What a dword can be made of.
#[derive(Clone, Default, PartialEq)]
struct From {
    words: BTreeSet<Site>,
    /// Some of it is a compare's, a carry's or EXEC.
    bits: bool,
}

impl From {
    fn join(&mut self, other: &From) -> bool {
        let (n, bits) = (self.words.len(), self.bits);
        self.words.extend(&other.words);
        self.bits |= other.bits;
        (n, bits) != (self.words.len(), self.bits)
    }
}

/// `s_and_b32` -> (`and`, dwords); `_saveexec` / `_wrexec` stay on.
fn mask_op(name: &str) -> Option<(&str, u8)> {
    let op = name.strip_prefix("s_")?;
    let (op, dwords) = op.strip_suffix("_b32").map(|o| (o, 1)).or_else(|| op.strip_suffix("_b64").map(|o| (o, 2)))?;
    let f = op.trim_end_matches("_saveexec").trim_end_matches("_wrexec");
    ["mov", "cmov", "not", "wqm", "cselect", "and", "or", "xor", "andn1", "andn2", "orn1", "orn2", "nand", "nor", "xnor"]
        .contains(&f)
        .then_some((op, dwords))
}

fn code_of(op: &Operand) -> Option<u8> {
    match *op {
        Operand::Scalar { code, .. } if code != NULL => Some(code),
        _ => None,
    }
}

/// Dword `half` of a constant operand of a `dwords`-wide scalar instruction.
fn constant(op: &Operand, half: u8) -> Option<u32> {
    match *op {
        Operand::Literal(x) => Some(if half == 0 { x } else { 0 }),
        Operand::Const(c) => {
            let v = const_value(c) as u32;
            Some(match (half, c) {
                (0, _) => v,
                (_, 193..=208) => u32::MAX,
                _ => 0,
            })
        }
        _ => None,
    }
}

/// The lane of one VGPR a `v_readlane_b32` / `v_writelane_b32` names.
fn lane_slot(inst: &Inst) -> Option<(u8, Option<u32>)> {
    let Fields::Valu(v) = &inst.fields else { return None };
    let reg = match inst.name() {
        "v_readlane_b32" => v.src[0],
        "v_writelane_b32" => v.dst?,
        _ => return None,
    };
    let Operand::Vector { reg, .. } = reg else { return None };
    Some((reg, wave::constant_lane(v.src[1])))
}

/// The `v_writelane_b32` that can have written what each constant-lane `v_readlane_b32` reads.
fn reaching(p: &Program) -> HashMap<Site, Vec<Site>> {
    let named = |b: usize, i: usize, name: &str| {
        let inst = &p.blocks[b].insts[i];
        if inst.name() == name { lane_slot(inst).and_then(|(r, l)| Some((r, l?))) } else { None }
    };
    // The last write of each slot in each block.
    let mut last: Vec<HashMap<(u8, u32), usize>> = vec![HashMap::new(); p.blocks.len()];
    for (b, block) in p.blocks.iter().enumerate() {
        for i in 0..block.insts.len() {
            if let Some(slot) = named(b, i, "v_writelane_b32") {
                last[b].insert(slot, i);
            }
        }
    }
    let mut out = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for i in 0..block.insts.len() {
            let Some(slot) = named(b, i, "v_readlane_b32") else { continue };
            if let Some(w) = (0..i).rev().find(|&w| named(b, w, "v_writelane_b32") == Some(slot)) {
                out.insert((b, i), vec![(b, w)]);
                continue;
            }
            let (mut from, mut seen, mut work) = (Vec::new(), HashSet::new(), block.preds.clone());
            while let Some(q) = work.pop() {
                if seen.insert(q) {
                    match last[q].get(&slot) {
                        Some(&w) => from.push((q, w)),
                        None => work.extend(&p.blocks[q].preds),
                    }
                }
            }
            out.insert((b, i), from);
        }
    }
    out
}

/// One word-made mask of a program.
pub(super) struct Found {
    pub offset: usize,
    pub producer: String,
    /// `kind@offset` of what consumes it.
    pub uses: Vec<String>,
}

/// The masks a consumer reads, by low dword's register, and how it uses them.
fn consumed(inst: &Inst) -> Option<(&'static str, Vec<(u8, bool)>)> {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            let kind = if name.starts_with("v_cndmask") {
                "select"
            } else if name.contains("_co_ci_") {
                "carry"
            } else if name.starts_with("v_div_fmas") {
                "fmas"
            } else {
                return None;
            };
            let code = v.src.get(2).and_then(code_of).filter(|_| kind != "fmas").unwrap_or(VCC);
            Some((kind, vec![(code, false)]))
        }
        Fields::Sopp { .. } if name.starts_with("s_cbranch_vcc") => Some(("vccbranch", vec![(VCC, false)])),
        Fields::Sop { .. } if inst.write(Reg::S(EXEC)).is_some() || inst.write(Reg::S(EXEC + 1)).is_some() => {
            Some(("exec", vec![(EXEC, true)]))
        }
        _ => None,
    }
}

fn set(of: &mut HashMap<Value, From>, v: Value, f: &From) -> bool {
    of.entry(v).or_default().join(f)
}

/// What each scalar dword can be made of, and the VGPRs whose lanes hold lane bits but are no spill slots.
type Origins = (HashMap<Value, From>, HashSet<u8>);

/// `pure`: the unlimited answer, to stop at a join with a lane bit on some edge. The word on another edge is there
/// often only what the register happened to hold, where the program never looks at the mask.
fn follow(p: &Program, pure: Option<&HashMap<Value, From>>) -> Origins {
    let slots = spill_lanes::collect_with(p, 32, true);
    let mut of: HashMap<Value, From> = HashMap::new();
    for &(_, v) in &p.inputs {
        of.insert(v, From { words: BTreeSet::new(), bits: true });
    }
    let stores = reaching(p);
    let mut impure: HashSet<u8> = HashSet::new();
    let mut stored: HashMap<Site, From> = HashMap::new();
    loop {
        let mut changed = false;
        for (bi, block) in p.blocks.iter().enumerate() {
            for phi in block.phis.iter().filter(|f| matches!(f.reg, Reg::S(_))) {
                if pure.is_some_and(|all| phi.args.iter().any(|a| all.get(a).is_some_and(|f| f.bits))) {
                    continue;
                }
                let mut f = From::default();
                phi.args.iter().filter_map(|a| of.get(a)).for_each(|a| _ = f.join(a));
                changed |= set(&mut of, phi.value, &f);
            }
            for (ii, inst) in block.insts.iter().enumerate() {
                let own = From { words: [(bi, ii)].into(), bits: false };
                let name = inst.name();
                if let Some((op, dwords)) = mask_op(name)
                    && let Fields::Sop { dst, src, .. } = &inst.fields
                {
                    for half in 0..dwords {
                        let mut f = From::default();
                        for s in src {
                            if let Some(w) = constant(s, half) {
                                // -1 beside 0 is a word too: lanes 0..32.
                                let whole = dwords == 1 || constant(s, 1 - half) == Some(w);
                                if !(whole && matches!(w, 0 | u32::MAX)) {
                                    f.join(&own);
                                }
                            } else if let Some(a) = code_of(s).and_then(|c| inst.read(Reg::S(c + half))).and_then(|v| of.get(&v)) {
                                f.join(a);
                            }
                        }
                        let old = inst.read(Reg::S(EXEC + half)).and_then(|v| of.get(&v)).cloned();
                        let d = dst.as_ref().and_then(code_of);
                        let implicit = op.contains("exec");
                        if op == "cmov" && let Some(a) = d.and_then(|c| inst.read(Reg::S(c + half))).and_then(|v| of.get(&v)) {
                            f.join(a);
                        }
                        if implicit && let Some(old) = &old {
                            f.join(old);
                        }
                        if implicit && let Some(v) = inst.write(Reg::S(EXEC + half)) {
                            changed |= set(&mut of, v, &f);
                        }
                        if let Some(v) = d.and_then(|c| inst.write(Reg::S(c + half))) {
                            let saved = op.contains("saveexec");
                            changed |= set(&mut of, v, if saved { old.as_ref().unwrap_or(&f) } else { &f });
                        }
                    }
                    continue;
                }
                if let Some((reg, lane)) = lane_slot(inst) {
                    let slot = lane.filter(|&l| slots.contains(&(reg, l))).map(|l| (reg, l));
                    if name == "v_writelane_b32" {
                        let Fields::Valu(v) = &inst.fields else { continue };
                        let f = match (constant(&v.src[0], 0), code_of(&v.src[0]).and_then(|c| inst.read(Reg::S(c)))) {
                            (Some(0 | u32::MAX), _) => From::default(),
                            (Some(_), _) => own,
                            (_, Some(v)) => of.get(&v).cloned().unwrap_or_default(),
                            _ => continue,
                        };
                        if f.bits && slot.is_none() {
                            impure.insert(reg);
                        }
                        let old = stored.entry((bi, ii)).or_default();
                        changed |= old.join(&f);
                    } else {
                        let mut f = if slot.is_some() { From::default() } else { own };
                        for from in stores.get(&(bi, ii)).into_iter().flatten().filter(|_| slot.is_some()) {
                            stored.get(from).into_iter().for_each(|s| _ = f.join(s));
                        }
                        for w in &inst.writes {
                            changed |= set(&mut of, w.1, &f);
                        }
                    }
                    continue;
                }
                let made = match &inst.fields {
                    Fields::Valu(_) if name != "v_readfirstlane_b32" => From { words: BTreeSet::new(), bits: true },
                    _ => own,
                };
                for w in inst.writes.iter().filter(|w| matches!(w.0, Reg::S(_))) {
                    changed |= set(&mut of, w.1, &made);
                }
            }
        }
        if !changed {
            return (of, impure);
        }
    }
}

pub(super) fn find(p: &Program) -> Vec<Found> {
    let (of, impure) = follow(p, None);
    let (direct, _) = follow(p, Some(&of));
    let mut straight: HashSet<Site> = HashSet::new();
    // Values something reads as a number.
    let mut data: HashSet<Value> = HashSet::new();
    let mut uses: BTreeMap<Site, BTreeSet<(usize, &'static str)>> = BTreeMap::new();
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        let Some((kind, masks)) = consumed(inst) else {
            if mask_op(inst.name()).is_none() {
                data.extend(inst.reads.iter().map(|r| r.1));
            }
            continue;
        };
        for (code, written) in masks {
            for half in 0..1 + u8::from(p.wave64) {
                let reg = Reg::S(code + half);
                let v = if written { inst.write(reg) } else { inst.read(reg) };
                straight.extend(v.and_then(|v| direct.get(&v)).into_iter().flat_map(|f| &f.words));
                for &site in v.and_then(|v| of.get(&v)).into_iter().flat_map(|f| &f.words) {
                    uses.entry(site).or_default().insert((inst.machine.offset, kind));
                }
            }
        }
    }
    uses.into_iter()
        .map(|((b, i), uses)| {
            let inst = &p.blocks[b].insts[i];
            let ops = match &inst.fields {
                Fields::Sop { src, imm, .. } => format!("{src:?} {}", imm.map_or(String::new(), |i| format!("{i:#x}"))),
                Fields::Valu(v) => format!("{:?}", v.src),
                _ => String::new(),
            };
            let tag = lane_slot(inst).map_or("", |(reg, _)| if impure.contains(&reg) { " impure" } else { " word" });
            let (mut seen, mut list) = (HashSet::new(), Vec::new());
            for (at, kind) in uses {
                if seen.insert(kind) || list.len() < 6 {
                    list.push(format!("{kind}@{at:#x}"));
                }
            }
            let ops = ops.replace("Scalar { code: ", "s(").replace(", dwords: ", ":").replace(" }", ")");
            Found { offset: inst.machine.offset, producer: format!(
                "{}{tag} [{ops}]{}{}",
                inst.name(),
                if straight.contains(&(b, i)) { " STRAIGHT" } else { "" },
                if inst.writes.iter().any(|w| data.contains(&w.1)) { " also-data" } else { "" }
            ), uses: list }
        })
        .collect()
}

struct Row {
    bound: bool,
    hash: String,
    name: String,
    stage: String,
    found: Vec<Found>,
}

fn rows(data: &[u8], hot: &HashSet<String>) -> (usize, usize, Vec<Row>) {
    let records: Vec<_> = sgd5::records(data).filter(|r| r.name.is_some()).collect();
    let all: Vec<Row> = records
        .par_iter()
        .flat_map_iter(|r| {
            let Some(bytes) = r.unpack() else { return Vec::new() };
            let Ok(container) = Container::parse(&bytes) else { return Vec::new() };
            let Some(dxil) = container.part(FourCC::DXIL) else { return Vec::new() };
            let hash = archive::hash16(&bytes);
            let row = |p: NativeProgram| {
                let ir = victory_shader::spill::build(&p).ok()?;
                Some(Row {
                    bound: hot.contains(&hash),
                    hash: hash.clone(),
                    name: r.name.unwrap_or("?").to_owned(),
                    stage: format!("{:?} w{}", p.stage, if p.wave64 { 64 } else { 32 }),
                    found: find(&ir),
                })
            };
            native_programs(dxil.data).unwrap_or_default().into_iter().filter_map(row).collect()
        })
        .collect();
    let mut all = all;
    all.sort_by(|a, b| (!a.bound, &a.hash, &a.stage).cmp(&(!b.bound, &b.hash, &b.stage)));
    all.dedup_by(|a, b| a.hash == b.hash && a.stage == b.stage);
    let (n, bound) = (all.len(), all.iter().filter(|r| r.bound).count());
    all.retain(|r| !r.found.is_empty());
    (n, bound, all)
}

#[test]
#[ignore = "reads the whole of shaders.rpf"]
fn word_mask_census() {
    let Some(data) = archive::open() else { return };
    let path = std::env::var("HOT_SHADERS").unwrap_or_else(|_| "/home/desu/proj/Bloody/target/loop/w317-work/hot-all.txt".to_owned());
    let hot: HashSet<String> = std::fs::read_to_string(path).unwrap_or_default().split_whitespace().map(str::to_owned).collect();
    let (n, bound, rows) = rows(&data, &hot);
    println!("{n} programs, {bound} bound; with a word used as a mask: {}, bound {}", rows.len(), rows.iter().filter(|r| r.bound).count());
    let mut lines = Vec::new();
    // (producer's name, kinds of use) -> programs, bound programs, sites.
    let mut tally: BTreeMap<(String, String), [usize; 3]> = BTreeMap::new();
    for r in &rows {
        let mut mine: BTreeMap<(String, String), usize> = BTreeMap::new();
        for f in &r.found {
            let kinds: BTreeSet<&str> = f.uses.iter().filter_map(|u| u.split('@').next()).collect();
            let mut name = f.producer.split(" [").next().unwrap_or("").to_owned();
            for tag in [" STRAIGHT", " also-data"] {
                if f.producer.contains(tag) {
                    name += tag;
                }
            }
            *mine.entry((name, kinds.into_iter().collect::<Vec<_>>().join("+"))).or_default() += 1;
            lines.push(format!(
                "{}\t{}\t{}\t{}\t{:#x} {}\t{}",
                if r.bound { "BOUND" } else { "-" }, r.hash, r.stage, r.name, f.offset, f.producer, f.uses.join(" ")
            ));
        }
        for (k, sites) in mine {
            let t = tally.entry(k).or_default();
            t[0] += 1;
            t[1] += usize::from(r.bound);
            t[2] += sites;
        }
    }
    println!("producer | uses: programs, bound, sites");
    for ((name, kinds), [p, b, s]) in &tally {
        println!("{name} | {kinds}: {p}, {b}, {s}");
    }
    match std::env::var("WORD_MASK_OUT") {
        Ok(path) => std::fs::write(path, lines.join("\n") + "\n").expect("writes the list"),
        Err(_) => lines.iter().take(200).for_each(|l| println!("{l}")),
    }
}
