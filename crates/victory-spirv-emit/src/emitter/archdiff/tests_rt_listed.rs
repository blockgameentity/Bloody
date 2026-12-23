//! The walks of `rt_tables`' programs, cut (`rt_sites::cut::listed`), against
//! the console. The console interpreter runs the program from its start to the
//! walk's E on a small structure in the shadow walks' node format; the ray
//! registers are then set to the scene's ray, and both sides go on from that
//! state: the console through its walk, the translated module of the cut code
//! with its ray query (`sim/rayq.rs`). Every listed output register and every
//! field load after X is compared.
//!
//! `cargo nextest run -p victory-spirv-emit rt_listed --run-ignored all --no-capture`

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use victory_isa_ref::Wave;
use victory_shader::gfx10::{self, Instruction};
use victory_shader::ir::{self, Reg};
use victory_shader::native::NativeProgram;
use victory_shader::rt_sites::cut::{self, Cut, Op, STRUCTURE_MARK};
use victory_shader::rt_tables::{self, Tmin};
use victory_shader::{io, rt_sites};


use super::{Scene, T_MAX, T_MIN, TLAS};
use crate::emitter::TEST_CUT;
use crate::emitter::archdiff::fake::{Mem, Side};
use crate::emitter::archdiff::native::{CODE_BASE, Flow, Native};
use crate::emitter::archdiff::run::{GUARD_HEADER, Setup, setup, texel};
use crate::emitter::sim::mem::Hooks;
use crate::emitter::sim::rayq::RayTriangle;
use crate::emitter::sim::{self, Val};

#[path = "tests_rt_listed_console.rs"]
mod console_side;
#[path = "tests_rt_listed_whole.rs"]
mod whole;
use console_side::*;

const CELL: u64 = 0x33_0000_0000;
const OUT: u64 = 0x34_0000_0000;
const UNREACHED: &str = "no seed reaches E";
/// b999ee05 shades only pixels of one class of its G-buffer word (0x250).
const OPENED: &[(&str, usize)] = &[("b999ee05", 0x250)];
const ZERO: u32 = 1 << 31;
/// A tag's reciprocal: walks take `1 / direction` before E.
const RECIPROCAL: u32 = 1 << 30;
const ARRIVED: u32 = 0x1234_5678;
const ELSEWHERE: &str = "the translated lane did not come to E";
const S_ENDPGM: u32 = 0xbf81_0000;
const EXEC_ONE: u32 = 0xbefe_0381;

struct Program {
    name: String,
    native: NativeProgram,
    ir: ir::Program,
    io: io::Io,
    list: Vec<Instruction>,
    cut: Cut,
    walks: Vec<rt_tables::Walk>,
}

/// Registers, masks and memories as the console leaves them at E of one walk.
struct AtEntry {
    setup: Setup,
    wave: Wave,
    /// The root table's address the view was read through.
    table: u64,
    /// [`follow`]'s tag of each VGPR at E.
    tags: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
struct Compared {
    reg: u8,
    /// `None`: a loaded field.
    meaning: Option<rt_sites::Meaning>,
    word: Option<cut::Word>,
}

struct Module {
    module: Vec<u8>,
    registers: Vec<(Reg, u32)>,
}

/// The cut program up to `end`, then the compared registers stored. The ray
/// registers are set by moves over the walk's first (dead) words, so both
/// sides walk the scene's ray from the state the prefix leaves.
fn translate(p: &Program, k: usize, ray: &[(u8, u32)], end: usize, compared: &[Compared]) -> Result<Module, String> {
    let w = &p.walks[k];
    let entry = w.entry as usize;
    let mut code = p.cut.code[..end].to_vec();
    let cut_list = gfx10::decode(&p.cut.code).map_err(|e| e.to_string())?;
    for i in cut_list.iter().filter(|i| i.offset < end) {
        if !i.name().is_some_and(|n| n.starts_with("s_cbranch") || n == "s_branch") {
            continue;
        }
        let target = i.offset as i64 + 4 + 4 * i64::from(i.words[0] as u16 as i16);
        if target > end as i64 {
            let to = ((end - i.offset - 4) / 4) as u32;
            code[i.offset..i.offset + 4].copy_from_slice(&(i.words[0] & 0xffff_0000 | to).to_le_bytes());
        }
    }
    let mut word = |w: u32| code.extend(w.to_le_bytes());
    word(EXEC_ONE);
    let address = u32::from(p.native.vgprs);
    for (n, c) in compared.iter().enumerate() {
        word(0xdc70_8000 | (4 * n as u32));
        word(0x007d_0000 | u32::from(c.reg) << 8 | address);
    }
    word(0xdc70_8000 | (4 * compared.len() as u32));
    word(0x007d_0000 | u32::from(p.native.vgprs + 2) << 8 | address);
    word(S_ENDPGM);
    // The ray is set on the way into E: a branch out to the moves, which end
    // with E's own first word (the head's save of EXEC) and a branch back. A last
    // move says the lane came to E.
    let out = code.len();
    let branch = |from: usize, to: usize| 0xbf82_0000 | ((to as i64 - from as i64 - 4) / 4) as u32 & 0xffff;
    let first = u32::from_le_bytes(code[entry..entry + 4].try_into().expect("a word"));
    code[entry..entry + 4].copy_from_slice(&branch(entry, out).to_le_bytes());
    for &(reg, value) in ray.iter().chain(&[(p.native.vgprs as u8 + 2, ARRIVED)]) {
        code.extend((0x7E00_0000 | u32::from(reg) << 17 | 0x01 << 9 | 255).to_le_bytes());
        code.extend(value.to_le_bytes());
    }
    code.extend(first.to_le_bytes());
    let back = code.len();
    code.extend(branch(back, entry + 4).to_le_bytes());
    let small = NativeProgram { vgprs: p.native.vgprs + 3, code, ..p.native.clone() };
    let shifted = Cut {
        code: small.code.clone(),
        ops: p.cut.ops.range(..end).map(|(&at, op)| (at, op.clone())).collect(),
        bodies: p.cut.bodies.iter().filter(|b| b.1 <= end).copied().collect(),
        ..Cut::default()
    };
    TEST_CUT.with(|c| *c.borrow_mut() = Some(Arc::new(shifted)));
    let translated = std::panic::catch_unwind(|| crate::driver::translate_with_registers(&small));
    TEST_CUT.with(|c| *c.borrow_mut() = None);
    let (module, registers) = translated.map_err(|_| "translate: panic")?.map_err(|e| format!("translate: {e}"))?;
    Ok(Module { module, registers })
}

struct Simulated {
    mem: Mem,
    block: Vec<u64>,
    presets: BTreeMap<u32, u32>,
    triangles: Vec<RayTriangle>,
}

impl Hooks for Simulated {
    fn storage(&mut self, _set: u32, _binding: u32) -> Option<Vec<u64>> {
        Some(self.block.clone())
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        self.mem.read(address, bytes)
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.mem.write(address, bytes, value);
    }
    fn lane(&self) -> u32 {
        0
    }
    fn texel(&mut self, _op: u32, channel: u32) -> Option<f32> {
        Some(texel()[channel as usize % 4])
    }
    fn step_limit(&self) -> u64 {
        60_000_000
    }
    fn preset(&self, variable: u32) -> Option<Val> {
        self.presets.get(&variable).map(|&v| Val::Int(v))
    }
    fn ray_scene(&mut self, address: u64) -> Option<Vec<RayTriangle>> {
        (address == TLAS).then(|| self.triangles.clone())
    }
}

fn translated(p: &Program, k: usize, m: &Module, entry: &AtEntry, scene: &Scene, seed: u64, count: usize) -> Result<Vec<u32>, String> {
    let w = &p.walks[k];
    let start = &entry.setup.wave;
    let presets = m
        .registers
        .iter()
        .filter_map(|&(reg, id)| {
            let value = match reg {
                Reg::S(r) if r < 106 => start.sgpr[usize::from(r)],
                Reg::V(r) if u16::from(r) == p.native.vgprs => OUT as u32,
                Reg::V(r) if u16::from(r) == p.native.vgprs + 1 => (OUT >> 32) as u32,
                Reg::V(r) => start.vgpr[usize::from(r)][0],
                _ => return None,
            };
            Some((id, value))
        })
        .collect();
    let mut block = entry.setup.block.clone();
    block[62] = GUARD_HEADER;
    let mut mem = memory(p, &entry.setup, scene, seed, Side::Stamped);
    for w in &p.walks {
        let slot = entry.table + u64::from(w.view_offset);
        for (i, word) in [TLAS as u32, (TLAS >> 32) as u32].into_iter().enumerate() {
            mem.poke(slot + 4 * i as u64, 4, u64::from(word));
        }
        for (i, word) in [STRUCTURE_MARK, CELL as u32, (CELL >> 32) as u32, 0].into_iter().enumerate() {
            mem.poke(slot + 12 + 4 * i as u64, 4, u64::from(word));
        }
    }
    mem.poke(CELL, 8, TLAS);
    mem.install_guard(GUARD_HEADER);
    for n in 0..=count as u64 {
        mem.poke(OUT + 4 * n, 4, 0xdead_beef);
    }
    let triangles = scene
        .triangles
        .iter()
        .map(|t| RayTriangle {
            vertices: t.vertices,
            opaque: t.opaque,
            geometry: t.geometry,
            primitive: t.primitive,
            instance: 0,
            custom: scene.custom,
            contribution: scene.contribution,
            mask: 0xff,
        })
        .collect();
    let mut hooks = Simulated { mem, block, presets, triangles };
    let vec3 = |a: [u32; 3]| Val::Comp(a.iter().map(|x| Val::Int(*x)).collect());
    let builtins =
        [(41, Val::Int(0)), (29, Val::Int(0)), (26, vec3(entry.setup.group)), (27, vec3(entry.setup.local))];
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        sim::run_hooked(&m.module, &builtins, &mut hooks);
    }))
    .map_err(|e| {
        let text = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
        format!("sim: {}", text.unwrap_or_default())
    })?;
    if hooks.mem.read(OUT + 4 * count as u64, 4) as u32 != ARRIVED {
        return Err(ELSEWHERE.into());
    }
    Ok((0..count as u64).map(|n| hooks.mem.read(OUT + 4 * n, 4) as u32).collect())
}

/// Where walk `k`'s registers are compared: X, then past each field load after it.
fn points(p: &Program, k: usize) -> Result<Vec<(usize, Vec<Compared>)>, String> {
    let w = &p.walks[k];
    let (entry, exit) = (w.entry as usize, w.exit as usize);
    let cut_ir = ir::build(&p.cut.code, false, p.native.vgprs).map_err(|e| e.to_string())?;
    let writes: HashMap<usize, Reg> = cut_ir
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|i| Some((i.machine.offset, i.writes.first()?.0)))
        .collect();
    let written = |at: usize| match writes.get(&at) {
        Some(&Reg::V(v)) => Ok(v),
        other => Err(format!("{other:?} written at {at:#x}")),
    };
    let mut outputs = Vec::new();
    for (&at, op) in p.cut.ops.range(entry..exit) {
        let Op::Output(m) = *op else { continue };
        outputs.push(Compared { reg: written(at)?, meaning: Some(m), word: None });
    }
    let mut points = vec![(exit, outputs)];
    for &(at, _) in w.site.loads {
        let Some(&Op::Committed(word)) = p.cut.ops.get(&at) else { return Err(format!("no load op at {at:#x}")) };
        if word == cut::Word::Zero {
            continue;
        }
        let size = 4 * p.list.iter().find(|i| i.offset == at).ok_or("no load")?.words.len();
        points.push((at + size, vec![Compared { reg: written(at)?, meaning: None, word: Some(word) }]));
    }
    Ok(points)
}

fn differs(c: &Compared, a: u32, b: u32, one: bool) -> bool {
    use rt_sites::Meaning as M;
    // The console shifts the flags byte below the geometry index away; the mask
    // and instance flags above the two 24-bit fields have no getter.
    let (a, b) = match c.word {
        Some(cut::Word::Geometry) => (a >> 8, b >> 8),
        Some(cut::Word::CustomIndex | cut::Word::Contribution) => (a & 0xff_ffff, b & 0xff_ffff),
        _ => (a, b),
    };
    match c.meaning {
        Some(M::Hit | M::Instance) => (a != 0) != (b != 0),
        Some(M::CommittedTOrEntry | M::BaryI | M::BaryJ) => {
            let (x, y) = (f32::from_bits(a), f32::from_bits(b));
            one && a != b && (x - y).abs() > 1e-4 * x.abs().max(1.0)
        }
        // An iteration count on the console: the query has none.
        Some(M::Zero) => b != 0,
        _ => one && a != b,
    }
}

#[derive(Default, Debug)]
struct Tally {
    runs: u32,
    hits: u32,
    loads: u32,
    skipped_loads: u32,
    /// Seeds the translated module left the console's path before E.
    elsewhere: u32,
    /// Seeds at which the console's walk ran into its iteration cap.
    capped: u32,
    /// The walks compared, and those hit at least once.
    compared: u32,
    hit_walks: u32,
    differences: Vec<String>,
}

fn programs() -> Vec<Program> {
    let data = crate::emitter::archdiff::archive::open().expect("shaders.rpf (ARCHDIFF_ARCHIVE)");
    let only = std::env::var("RT_LISTED").ok();
    let mut out: Vec<Program> = Vec::new();
    for e in crate::emitter::archdiff::archive::compute(&data, "", usize::MAX) {
        let ours = u64::from_str_radix(&e.hash, 16).expect("hex");
        let wanted = only.as_ref().is_none_or(|o| o.split(',').any(|h| e.hash.starts_with(h)));
        if !wanted || out.iter().any(|p| p.name == e.hash) || rt_tables::table().iter().all(|t| t.ours != ours) {
            continue;
        }
        let cut = match cut::listed::of_listed(&e.program, ours) {
            Ok(c) => c,
            Err(why) => {
                eprintln!("{}: refused: {why}", e.hash);
                continue;
            }
        };
        let ir = ir::build(&e.program.code, false, e.program.vgprs).expect("ir");
        let walks = rt_tables::walks(ours, &ir).expect("proven");
        let io = io::raise(&ir, &e.program).expect("io");
        let list = gfx10::decode(&e.program.code).expect("decode");
        out.push(Program { name: e.hash, native: e.program, ir, io, list, cut, walks });
    }
    out
}

/// What the walks before the compared one do.
#[derive(Clone, Copy, Debug)]
enum Earlier {
    Skipped,
    Run,
    Hit,
}

/// `p` with every walk before `k` branched over, on both sides alike: the
/// translated module runs the program from its start, and must come to E by
/// the console's path whatever the earlier walks' structures would answer.
fn alone(p: &Program, k: usize, hit: bool) -> Program {
    let (mut native, mut cut) = (p.native.clone(), p.cut.clone());
    for w in &p.walks[..k] {
        let (from, to) = (w.entry as usize, w.exit as usize);
        let mut words = Vec::new();
        let register = w.site.outputs.iter().find(|o| o.1 == rt_tables::Meaning::Hit);
        if let Some(&(r, _)) = register.filter(|_| hit) {
            words.push(0x7E00_0000 | u32::from(r) << 17 | 0x01 << 9 | 129);
        }
        words.push(0xbf82_0000 | ((to - from - 4 * words.len() - 4) / 4) as u32);
        // Whole instructions are overwritten: the rest of the last one is padding.
        let end = p.list.iter().map(|i| i.offset).find(|&o| o >= from + 4 * words.len()).expect("code goes on");
        words.resize((end - from) / 4, 0xbf80_0000);
        for code in [&mut native.code, &mut cut.code] {
            for (n, word) in words.iter().enumerate() {
                code[from + 4 * n..from + 4 * n + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        cut.ops.retain(|&at, _| !(from..to).contains(&at));
        cut.bodies.retain(|b| !(from..to).contains(&b.1));
    }
    // A guard random memory seldom passes is held open (`s_and_saveexec` to
    // `s_mov sD, exec_lo`), on both sides alike.
    // 3e239f11 comes to its walk 7 only where the ray leaves a sphere short of
    // its t max (`v_cmpx_lt_f32` at 0x50bc), which random constants seldom give.
    if k == 7 && p.name.starts_with("3e239") {
        for code in [&mut native.code, &mut cut.code] {
            code[0x50bc..0x50c0].copy_from_slice(&0xbf80_0000u32.to_le_bytes());
        }
    }
    for &(_, at) in OPENED.iter().filter(|o| p.name.starts_with(o.0)) {
        for code in [&mut native.code, &mut cut.code] {
            let word = u32::from_le_bytes(code[at..at + 4].try_into().expect("a word"));
            code[at..at + 4].copy_from_slice(&(0xbe80_037e | (word & 0x007f_0000)).to_le_bytes());
        }
    }
    let list = gfx10::decode(&native.code).expect("decode");
    Program {
        name: p.name.clone(),
        native,
        ir: p.ir.clone(),
        io: p.io.clone(),
        list,
        cut,
        walks: p.walks.clone(),
    }
}

fn run_walk(p: &Program, k: usize, earlier: Earlier, seeds: u64, t: &mut Tally) -> Result<(), String> {
    let points = points(p, k)?;
    let p = &match earlier {
        Earlier::Skipped => alone(p, k, false),
        Earlier::Run => alone(p, 0, false),
        Earlier::Hit => alone(p, k, true),
    };
    // The table's address does not depend on the seed: any seed that reaches the view load.
    let probe = Scene::random(1);
    let table = (1..=40)
        .find_map(|seed| {
            let s = setup(&p.native, &p.ir, &p.io, seed, 0).ok()?;
            s.windows.iter().find_map(|w| run_to_entry(p, k, &probe, seed, w.0).ok().filter(|e| e.table == w.0).map(|e| e.table))
        })
        .ok_or(UNREACHED)?;
    let (mut ran, mut hit_any) = (0u64, false);
    let mut hits = 0;
    let loads = t.loads;
    // Not every memory sends a lane to this walk: draw until `seeds` of them did.
    for seed in 1..=seeds * 10 {
        if ran >= seeds {
            break;
        }
        if std::env::var("RT_SEED").is_ok_and(|v| v != seed.to_string()) {
            continue;
        }
        let mut scene = if seed % 9 == 8 { Scene::flat(-1.0) } else { Scene::random(seed) };
        // Back faces too: some walks cull or refuse the front ones.
        for (n, t) in scene.triangles.iter_mut().enumerate() {
            if seed >> (n % 3) & 1 == 1 {
                t.vertices.swap(1, 2);
            }
        }
        let Ok(entry) = run_to_entry(p, k, &scene, seed, table) else { continue };
        // A direction component that is a literal zero in the shader stays one.
        for a in 0..3 {
            if entry.tags[usize::from(p.walks[k].direction[a])] == ZERO {
                scene.direction[a] = 0.0;
            }
        }
        let one = scene.crossed().len() <= 1;
        let mut hit = false;
        let mut elsewhere = false;
        for (end, compared) in &points {
            let ray = ray_values(&p.walks[k], &entry.tags, &scene, extent(&scene, seed));
            let module = translate(p, k, &ray, *end, compared)?;
            let a = console(p, k, &entry, &scene, seed, *end, compared);
            let b = translated(p, k, &module, &entry, &scene, seed, compared.len());
            // The path to a load after X is the shader's own: not every lane takes it.
            if compared[0].word.is_some() && a.as_ref().is_err_and(|e| e.starts_with(SKIPPED)) {
                if std::env::var_os("RT_SKIP").is_some() {
                    eprintln!("seed {seed}: {}", a.as_ref().err().map_or("", String::as_str));
                }
                t.skipped_loads += 1;
                continue;
            }
            // The prefix past earlier walks reads what their removed queries
            // would have given: such a lane says nothing of this walk.
            if b.as_ref().is_err_and(|e| e == ELSEWHERE) {
                elsewhere = true;
                break;
            }
            let (a, b) = match (a, b) {
                (Ok(a), Ok(b)) => (a, b),
                (a, b) => return Err(format!("seed {seed}: console {:?}, translated {:?}", a.err(), b.err())),
            };
            // A walk that ran into the console's cap says so in a register the
            // query leaves 0: it gave up, the query does not.
            if compared.iter().zip(&a).any(|(c, &v)| c.meaning == Some(rt_sites::Meaning::Zero) && v == u32::MAX) {
                t.capped += 1;
                break;
            }
            let words = compared[0].word.is_some();
            if !words {
                hit = compared.iter().zip(&a).any(|(c, &v)| c.meaning == Some(rt_sites::Meaning::Hit) && v != 0);
            }
            // A loaded field means something on a hit only.
            if words && !(hit && one) {
                continue;
            }
            t.loads += u32::from(words);
            for (c, (&x, &y)) in compared.iter().zip(a.iter().zip(&b)) {
                if differs(c, x, y, one) {
                    let exact: Vec<_> = scene.crossed().iter().map(|&n| (scene.crossing(n).unwrap().0.to_bits(), scene.triangles[n].opaque)).collect();
                    let all: Vec<_> = compared.iter().zip(a.iter().zip(&b)).map(|(c, (x, y))| format!("v{} {:?}{:?} {x:#x}/{y:#x}", c.reg, c.meaning, c.word)).collect();
                    return Err(format!("seed {seed}: v{}: exact (t, opaque) {exact:x?}, ray {:?} {:?}; {all:?}", c.reg, scene.origin, scene.direction));
                }
            }
        }
        if elsewhere {
            t.elsewhere += 1;
            continue;
        }
        ran += 1;
        t.runs += 1;
        t.hits += u32::from(hit);
        hits += u32::from(hit);
        hit_any |= hit;
    }
    if ran == 0 {
        return Err(UNREACHED.into());
    }
    t.compared += 1;
    eprintln!("walk {}:{k}: {ran} runs, {hits} hit, {} loads, earlier walks {earlier:?}", p.name, t.loads - loads);
    t.hit_walks += u32::from(hit_any);
    Ok(())
}

#[test]
#[ignore = "reads the title's shaders.rpf"]
fn rt_listed_walks_match_the_console() {
    crate::emitter::archdiff::run::silence_panics();
    let seeds: u64 = std::env::var("RT_SIM_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let mut t = Tally::default();
    for p in &programs() {
        for k in p.cut.wired.clone() {
            if std::env::var("RT_WALK").is_ok_and(|v| v != k.to_string()) {
                continue;
            }
            // A walk behind an earlier walk's answer is reached with that one
            // running, or answering with a hit.
            let mut why = Err(UNREACHED.to_string());
            for earlier in [Earlier::Skipped, Earlier::Run, Earlier::Hit] {
                if why.as_ref().is_err_and(|w| w == UNREACHED) {
                    why = run_walk(p, k, earlier, seeds, &mut t);
                }
            }
            if let Err(why) = why {
                eprintln!("{}:{k}: {why}", p.name);
                // A walk no memory sends a lane to is unproven, not different.
                if why != UNREACHED {
                    t.differences.push(format!("{}:{k}: {why}", p.name));
                }
            }
        }
    }
    let differences = std::mem::take(&mut t.differences);
    eprintln!("{t:?}");
    assert!(differences.is_empty(), "{differences:#?}");
}
