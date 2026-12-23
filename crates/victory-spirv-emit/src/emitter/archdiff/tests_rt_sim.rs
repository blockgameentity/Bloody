//! Every wired walk of the shadow tables, translated: the walk and the reads of
//! hit data after it are cut out as a small program, run by the console
//! interpreter on the console's structure and, as the SPIR-V the translator
//! emits for the cut, on the CPU simulator with its ray query over the same
//! triangles (`sim/rayq.rs`). Registers at E are given to both sides: the ray
//! where the walk reads it, the structure's address as the prologue leaves it,
//! every other SGPR 1 (the lane masks) and every other VGPR 0.
//!
//! What this does not cover: the driver (its traversal order, its precision),
//! the code before E, and loads placed far after X.
//!
//! `cargo nextest run -p victory-spirv-emit rt_sim --run-ignored all --no-capture`

#[path = "tests_rt_sim_cut.rs"]
mod cut_out;

use std::collections::{BTreeMap, HashMap};

use victory_isa_ref::Wave;
use victory_shader::ir::Reg;
use victory_shader::rt_sites::cut::input::Bound;
use victory_shader::rt_sites::cut::{self, Flags, STRUCTURE_MARK, Word};
use victory_shader::rt_sites::{Meaning, SHADOW32};

use self::cut_out::{Slice, Walk, walk};
use super::{Scene, T_MAX, T_MIN, TLAS, Triangle};
use crate::emitter::archdiff::fake::{Mem, Side};
use crate::emitter::archdiff::native::{Flow, Native};
use crate::emitter::archdiff::run::texel;
use crate::emitter::sim::mem::Hooks;
use crate::emitter::sim::rayq::RayTriangle;
use crate::emitter::sim::{self, Val};

const CELL: u64 = 0x33_0000_0000;
/// Tables are 32-bit pointers, their high word 0 once the prologue has run.
const LOW_BUFFERS: u64 = 0x5000_0000;
const LOW_TABLE: u64 = 0x5100_0000;
const LOW_HEAP: u64 = 0x5200_0000;
const OUT: u64 = 0x34_0000_0000;

/// What one run is given besides the scene.
#[derive(Clone, Copy, Debug)]
struct Entry {
    tmin: f32,
    flags: u32,
    /// The value of the lane-mask SGPRs.
    lane: u32,
    /// What the slot says: its mark, and what the cell holds.
    mark: u32,
    cell: u64,
}

impl Default for Entry {
    fn default() -> Self {
        Entry { tmin: T_MIN, flags: 0x204, lane: 1, mark: STRUCTURE_MARK, cell: TLAS }
    }
}

/// The first register of each buffer descriptor the slice reads and never loads.
fn unloaded_buffers(list: &[victory_shader::gfx10::Instruction]) -> Vec<usize> {
    use victory_shader::gfx10::{Fields, Operand};
    let loaded = |at: u8| {
        list.iter().any(|i| match i.fields(false) {
            Fields::Smem { data: Some(Operand::Scalar { code, dwords }), .. } => (code..code + dwords).contains(&at),
            _ => false,
        })
    };
    list.iter()
        .filter_map(|i| match i.fields(false) {
            Fields::Buffer { rsrc: Operand::Scalar { code, .. }, .. } if !loaded(code) => Some(usize::from(code)),
            _ => None,
        })
        .collect()
}

impl Walk {
    /// `(SGPRs, VGPRs)` at E.
    fn state(&self, scene: &Scene, e: Entry) -> ([u32; 108], [u32; 256]) {
        let mut s = [e.lane; 108];
        let mut v = [0u32; 256];
        for &(reg, high) in &self.tlas {
            s[usize::from(reg)] = if high { (TLAS >> 32) as u32 } else { TLAS as u32 };
        }
        s[usize::from(self.tlas_shifted)] = (TLAS >> 8) as u32;
        for &(low, high) in &self.shifted {
            s[usize::from(low)] = (TLAS >> 8) as u32;
            s[usize::from(high)] = (TLAS >> 40) as u32;
        }
        s[usize::from(self.root)] = 1 << 3 | 6;
        // A buffer descriptor loaded before the slice would hold the lane value,
        // which the console reads as a bounded view and the translation as a
        // stamped one: null on both.
        for reg in unloaded_buffers(&self.slices[0].console) {
            s[reg..reg + 4].fill(0);
        }
        // The tables' 32-bit pointers, as user data.
        for (reg, value) in [(4, LOW_BUFFERS), (5, LOW_TABLE), (6, LOW_HEAP)] {
            s[reg] = value as u32;
        }
        // The node test's address: node, t max, origin, direction, 1 / direction.
        let (o, d) = (scene.origin, scene.direction);
        let ray = [T_MAX, o[0], o[1], o[2], d[0], d[1], d[2], 1.0 / d[0], 1.0 / d[1], 1.0 / d[2]];
        for (&reg, value) in self.node[1..].iter().zip(ray) {
            v[usize::from(reg)] = value.to_bits();
        }
        if let Bound::Reg(r) = self.ray.tmin {
            v[usize::from(r)] = e.tmin.to_bits();
        }
        if let Flags::Reg(r) = self.ray.flags {
            v[usize::from(r)] = e.flags;
        }
        for &(r, bits) in &self.copies {
            v[usize::from(r)] = e.flags | bits;
        }
        (s, v)
    }

    /// Whether the console's walk hits one of `scenes` from `e`.
    fn hits(&self, scenes: &[Scene], e: Entry) -> bool {
        let part = &self.slices[0];
        scenes.iter().any(|scene| {
            let values = self.console(part, scene, 1, e);
            values.is_ok_and(|c| part.compared.iter().zip(&c).any(|(m, &v)| m.1 == Some(Meaning::Hit) && v != 0))
        })
    }

    fn memory(&self, scene: &Scene, seed: u64, side: Side, e: Entry) -> Mem {
        let mut mem = Mem::new(seed, side, vec![(LOW_BUFFERS, 0x1000, 0), (LOW_HEAP, 0x10000, 1)]);
        scene.write(&mut mem);
        let slot = LOW_TABLE + self.table;
        for (k, word) in [e.mark, CELL as u32, (CELL >> 32) as u32, 0].into_iter().enumerate() {
            mem.poke(slot + 4 * k as u64, 4, u64::from(word));
        }
        mem.poke(CELL, 8, e.cell);
        mem
    }

    fn console(&self, part: &Slice, scene: &Scene, seed: u64, e: Entry) -> Result<Vec<u32>, String> {
        let (s, v) = self.state(scene, e);
        let mut wave = Wave::new();
        for (r, value) in s.into_iter().enumerate().take(106) {
            wave.sgpr[r] = value;
        }
        for (r, value) in v.into_iter().enumerate() {
            wave.vgpr[r][0] = value;
        }
        wave.exec = 1;
        let mut mem = self.memory(scene, seed, Side::Native, e);
        let at: HashMap<usize, usize> = part.console.iter().enumerate().map(|(i, x)| (x.offset, i)).collect();
        let mut n = Native::new(wave, false, 0, &mut mem, Default::default());
        n.full = true;
        let mut pc = 0;
        let mut steps = 0;
        while pc < part.console.len() {
            steps += 1;
            if steps > 100_000 {
                return Err(format!("no end, at {:#x}", part.console[pc].offset));
            }
            let offset = part.console[pc].offset;
            pc = match n.step(&part.console, &at, pc) {
                Ok(Flow::Next(p) | Flow::Barrier(p)) => p,
                Ok(Flow::End) => part.console.len(),
                Err(why) => return Err(format!("{why} at {offset:#x}")),
            };
        }
        Ok(part.compared.iter().map(|&(r, _)| n.wave.vgpr[usize::from(r)][0]).collect())
    }

    /// The translated module's values, and whether its run reached its stores.
    fn translated(&self, part: &Slice, scene: &Scene, seed: u64, e: Entry) -> Result<Vec<u32>, String> {
        let (s, v) = self.state(scene, e);
        let presets = part
            .registers
            .iter()
            .filter_map(|&(reg, id)| {
                let value = match reg {
                    Reg::S(r) if r < 106 => s[usize::from(r)],
                    Reg::V(r) if u16::from(r) == self.vgprs => OUT as u32,
                    Reg::V(r) if u16::from(r) == self.vgprs + 1 => (OUT >> 32) as u32,
                    Reg::V(r) => v[usize::from(r)],
                    _ => return None,
                };
                Some((id, value))
            })
            .collect();
        let mut block = vec![0u64; 128];
        // The heap has a slot of its own; its root parameter shares slot 0.
        for &(user, slot) in &self.user {
            block[slot as usize] = if user == 4 { LOW_BUFFERS } else { LOW_TABLE };
        }
        block[victory_shader::emit::RESOURCE_HEAP_SLOT as usize] = LOW_HEAP;
        block[62] = crate::emitter::archdiff::run::GUARD_HEADER;
        let mut mem = self.memory(scene, seed, Side::Stamped, e);
        mem.install_guard(crate::emitter::archdiff::run::GUARD_HEADER);
        for n in 0..part.compared.len() as u64 {
            mem.poke(OUT + 4 * n, 4, 0xdead_beef);
        }
        let mut hooks = Simulated { mem, block, presets, triangles: scene.ray_triangles() };
        let builtins = [(41, Val::Int(0)), (29, Val::Int(0))];
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            sim::run_hooked(&part.module, &builtins, &mut hooks);
        }));
        if let Err(p) = ran {
            let text = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            return Err(format!("sim: {}", text.unwrap_or_default()));
        }
        Ok((0..part.compared.len() as u64).map(|n| hooks.mem.read(OUT + 4 * n, 4) as u32).collect())
    }

    /// The first difference between the two, on a scene whose answer does not
    /// depend on the order candidates come in, or the part of it that does not.
    fn difference(&self, part: &Slice, console: &[u32], translated: &[u32], one: bool) -> Option<String> {
        for (&(reg, meaning), (&a, &b)) in part.compared.iter().zip(console.iter().zip(translated)) {
            // The console shifts the flags byte below the geometry index away.
            let drop = if part.word == Some(Word::Geometry) { 8 } else { 0 };
            let (a, b) = (a >> drop, b >> drop);
            let same = match meaning {
                // A node pointer against 1.
                Some(Meaning::Hit | Meaning::Instance) => (a != 0) == (b != 0),
                Some(Meaning::Count) => (a > 0xfffe) == (b > 0xfffe),
                Some(Meaning::Scratch) => a == b,
                Some(Meaning::CommittedTOrEntry | Meaning::BaryI | Meaning::BaryJ) => {
                    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
                    !one || a == b || (x - y).abs() <= 1e-4 * x.abs().max(1.0)
                }
                Some(Meaning::HitKind) | None => !one || a == b,
                Some(Meaning::Zero | Meaning::T) => unreachable!("refused by the cut's input"),
            };
            if !same {
                return Some(format!("v{reg} {meaning:?} {:?}: console {a:#x} of {console:x?}, translated {b:#x} of {translated:x?}", part.word));
            }
        }
        None
    }
}

impl Scene {
    /// One opaque triangle in the plane `z = 2`, met at exactly t = `2 - z0` by
    /// a ray along z from `z0`.
    pub(super) fn flat(z0: f32) -> Scene {
        let vertices = [[-1.0, -1.0, 2.0], [0.0, 1.0, 2.0], [1.0, -1.0, 2.0]];
        Scene {
            triangles: vec![Triangle { vertices, opaque: true, geometry: 1, primitive: 0, instance: 0 }],
            contribution: 3,
            custom: 5,
            origin: [0.125, -0.25, z0],
            direction: [0.0, 0.0, 1.0],
            instances: Vec::new(),
        }
    }

    fn empty(&self) -> Scene {
        Scene { triangles: Vec::new(), ..self.clone() }
    }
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

/// Every wired walk of every program in the tables.
fn walks() -> Vec<Result<Walk, String>> {
    let data = crate::emitter::archdiff::archive::open().expect("shaders.rpf (ARCHDIFF_ARCHIVE)");
    let programs = crate::emitter::archdiff::archive::compute(&data, "RTShadowTrace32", usize::MAX);
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for e in programs {
        let Some(table) = cut::table(&e.program) else { continue };
        if !seen.insert(table) {
            continue;
        }
        let cut = cut::of_table(&e.program, table).expect("cut");
        let only = std::env::var("RT_SIM_WALKS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(usize::MAX);
        for &k in cut.wired.iter() {
            if out.len() >= only {
                return out;
            }
            let made = walk(&e.program, &cut, table, k, false).or_else(|_| walk(&e.program, &cut, table, k, true));
            out.push(made.map_err(|w| format!("{}:{k}: {w}", SHADOW32[table].name)));
        }
    }
    out
}

#[derive(Default)]
struct Tally {
    runs: u32,
    hits: u32,
    one_triangle: u32,
    /// Loads of hit data compared on a single-crossing hit.
    loads: u32,
    /// Walks whose candidate body rejected 70,000 candidates up to the cap.
    capped: u32,
    cases: BTreeMap<&'static str, u32>,
    differences: Vec<String>,
}

impl Tally {
    fn run(&mut self, w: &Walk, case: &'static str, scene: &Scene, console_scene: &Scene, seed: u64, e: Entry) {
        let one = console_scene.crossed().len() <= 1;
        let mut what = None;
        let mut hit = false;
        for part in &w.slices {
            let found = match (w.console(part, console_scene, seed, e), w.translated(part, scene, seed, e)) {
                (Ok(a), Ok(b)) => {
                    if part.word.is_none() {
                        hit = part.compared.iter().zip(&a).any(|(c, &v)| c.1 == Some(Meaning::Hit) && v != 0);
                        self.hits += u32::from(hit);
                    } else {
                        self.loads += u32::from(hit && one);
                    }
                    w.difference(part, &a, &b, one)
                }
                (a, b) => Some(format!("console {:?}, translated {:?}", a.err(), b.err())),
            };
            what = what.or(found);
        }
        self.runs += 1;
        self.one_triangle += u32::from(one);
        *self.cases.entry(case).or_default() += 1;
        if let Some(what) = what {
            self.differences.push(format!("{} {case} scene {seed}: {what}", w.name));
        }
    }
}

impl Tally {
    /// A hit at exactly t min, one just short of it, and the one the lowering
    /// cannot keep: at t = 0 with t min 0.
    fn edges(&mut self, w: &Walk) {
        let e = Entry::default();
        let scene = Scene::flat(-1.0);
        if !w.hits(std::slice::from_ref(&scene), Entry { tmin: 3.0, ..e }) {
            self.differences.push(format!("{}: the console misses a hit at t min", w.name));
        }
        // One opaque triangle: the random scenes of a walk may hold only
        // candidates its body rejects.
        self.run(w, "opaque", &scene, &scene, 1, e);
        self.run(w, "t at t min", &scene, &scene, 1, Entry { tmin: 3.0, ..e });
        self.run(w, "t min past the hit", &scene, &scene, 1, Entry { tmin: 3.0f32.next_up(), ..e });
        let on = Scene::flat(2.0);
        let zero = Entry { tmin: 0.0, ..e };
        let hit = |values: Result<Vec<u32>, String>| {
            let part = &w.slices[0];
            values.map(|v| part.compared.iter().zip(v).any(|(c, v)| c.1 == Some(Meaning::Hit) && v != 0))
        };
        let both = (hit(w.console(&w.slices[0], &on, 1, zero)), hit(w.translated(&w.slices[0], &on, 1, zero)));
        if both != (Ok(true), Ok(false)) {
            self.differences.push(format!("{}: hit at t = 0, console and translated {both:?}", w.name));
        }
    }

    /// A scene whose one candidate the body rejects, given to the query 70,000
    /// times: the loop gives up and the walk reports it. `false` if no seed has
    /// such a candidate.
    fn cap(&mut self, w: &Walk, seeds: std::ops::RangeInclusive<u64>) -> bool {
        let part = &w.slices[0];
        let at = |m: Meaning| part.compared.iter().position(|c| c.1 == Some(m));
        let (Some(count), Some(hit)) = (at(Meaning::Count), at(Meaning::Hit)) else { return false };
        let e = Entry::default();
        for seed in seeds {
            let scene = Scene::random(seed);
            for k in scene.crossed() {
                let one = Scene { triangles: vec![scene.triangles[k].clone()], ..scene.clone() };
                if one.triangles[0].opaque || w.hits(std::slice::from_ref(&one), e) {
                    continue;
                }
                let many = Scene { triangles: vec![one.triangles[0].clone(); 70_000], ..one };
                match w.translated(part, &many, 1, e) {
                    Ok(v) if v[count] > 0xfffe && v[hit] == 0 => self.capped += 1,
                    other => self.differences.push(format!("{} candidate cap scene {seed}: {other:x?}", w.name)),
                }
                return true;
            }
        }
        false
    }
}

#[test]
#[ignore
 = "reads the title's shaders.rpf"]
fn rt_sim_walks_match_the_console() {
    let seeds: u64 = std::env::var("RT_SIM_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
    let walks = walks();
    let mut t = Tally::default();
    for (n, w) in walks.iter().enumerate() {
        let w = match w {
            Ok(w) => w,
            Err(why) => {
                t.differences.push(why.clone());
                continue;
            }
        };
        for seed in 1..=seeds {
            let seed = seed + 100 * n as u64;
            let scene = Scene::random(seed);
            let e = Entry::default();
            t.run(w, "plain", &scene, &scene, seed, e);
            if matches!(w.ray.flags, Flags::Reg(_)) {
                let cull = if seed % 2 == 0 { 0x10 } else { 0x20 };
                t.run(w, "culled", &scene, &scene, seed, Entry { flags: 0x204 | cull, ..e });
            }
        }
        t.edges(w);
        // 65,535 candidates through a body is slow: the first walks that have one.
        if t.capped < 2 {
            t.cap(w, 100 * n as u64 + 1..=100 * n as u64 + 100);
        }
        let seed = 100 * n as u64 + 1;
        let scene = Scene::random(seed);
        let empty = scene.empty();
        let e = Entry::default();
        t.run(w, "no mark", &scene, &empty, seed, Entry { mark: 0, ..e });
        t.run(w, "null structure", &scene, &empty, seed, Entry { cell: 0, ..e });
        t.run(w, "lane skips", &scene, &scene, seed, Entry { lane: 0, ..e });
        t.run(w, "t min past t max", &scene, &scene, seed, Entry { tmin: 5000.0, ..e });
        for (case, ray) in [("NaN ray", f32::NAN), ("infinite ray", f32::INFINITY)] {
            let broken = Scene { origin: [ray, scene.origin[1], scene.origin[2]], ..Scene::random(seed) };
            t.run(w, case, &broken, &broken, seed, e);
        }
    }
    eprintln!("walks {}, runs {}, hits {}, one crossing {}, loads on a hit {}, capped {}", walks.len(), t.runs, t.hits, t.one_triangle, t.loads, t.capped);
    assert!(t.capped > 0, "no walk reached the candidate cap");
    eprintln!("cases {:?}", t.cases);
    let differences = t.differences.len();
    assert!(differences == 0, "{differences} differences: {:#?}", &t.differences[..differences.min(400)]);
}
