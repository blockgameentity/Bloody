//! A cut walk (`victory_shader::rt_sites::cut`) against the console's own
//! walk, both on the reference interpreter, on small random structures in the
//! console's node format: walk 0 of `928ff18128a724a2`
//! (`CS_RTShadowTrace32HQFarOnly`), one lane, from E to X.
//!
//! Side A runs the title's code over the structure in memory. Side B runs the
//! cut code, its carriers answered by a software ray query over the same
//! triangles ([`Query`], the semantics of `rt_steps`). Compared: hit or miss
//! (which does not depend on candidate order, the walk taking the first), and
//! where the ray crosses one triangle also t, the barycentrics and whether
//! the candidate body accepted it. The body itself is the title's on both
//! sides, over the same (seeded) alpha data.
//!
//! What this does not cover: the SPIR-V lowering of the carriers, the node
//! loads after X, other walks' registers.
//!
//! `cargo nextest run -p victory-spirv-emit rt_cut --run-ignored all --no-capture`

use std::collections::HashMap;

use victory_isa_ref::Wave;
use victory_shader::bvh::{self, Ray};
use victory_shader::gfx10::{self, Instruction};
use victory_shader::ir::{self, Reg};
use victory_shader::native::NativeProgram;
use victory_shader::rt_sites::cut::{self, Cut, Op, STRUCTURE_MARK, Word};
use victory_shader::rt_sites::{Meaning, SHADOW32};

use super::fake::{Mem, Side};
use super::native::{Flow, Native};

const PROGRAM: u64 = 0x928f_f181_28a7_24a2;
const START: usize = 0x1d00;
const EXIT: usize = 0x2c20;

const TLAS: u64 = 0x20_0000_0000;
const BLAS: u64 = 0x21_0000_0000;
const BUFFERS: u64 = 0x30_0000_0000;
const TEXTURES: u64 = 0x31_0000_0000;
const ROOT_TABLE: u64 = 0x32_0000_0000;
/// The structure view's dword in the root table.
const VIEW: u64 = 8;
const T_MAX: f32 = 4096.0;
const T_MIN: f32 = 0.01;

struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }

    fn within(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * ((self.next() >> 8) as f32 / (1u32 << 24) as f32)
    }
}

#[derive(Clone)]
struct Triangle {
    vertices: [[f32; 3]; 3],
    opaque: bool,
    geometry: u32,
    primitive: u32,
    /// Its instance in [`Scene::instances`].
    instance: usize,
}

#[derive(Clone)]
struct Scene {
    triangles: Vec<Triangle>,
    contribution: u32,
    custom: u32,
    origin: [f32; 3],
    direction: [f32; 3],
    /// Placed instances; none: one instance of every triangle, unmoved, with
    /// `contribution` and `custom`.
    instances: Vec<world::Instance>,
}

impl Scene {
    fn random(seed: u64) -> Scene {
        let mut r = Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let count = 1 + r.next() % 4;
        let triangles = (0..count)
            .map(|k| {
                let z = r.within(1.0, 4.0);
                let (x, y) = (r.within(-1.0, 1.0), r.within(-1.0, 1.0));
                let size = r.within(0.5, 2.5);
                Triangle {
                    vertices: [[x - size, y - size, z], [x, y + size, z + r.within(-0.3, 0.3)], [x + size, y - size, z]],
                    opaque: r.next() % 2 == 0,
                    geometry: r.next() % 3,
                    primitive: k * 2,
                    instance: 0,
                }
            })
            .collect();
        Scene {
            triangles,
            contribution: r.next() % 48,
            custom: r.next() % 48,
            origin: [r.within(-0.5, 0.5), r.within(-0.5, 0.5), -1.0],
            direction: [r.within(-0.2, 0.2), r.within(-0.2, 0.2), 1.0],
            instances: Vec::new(),
        }
    }

    /// `(t, i, j)` where the ray crosses the triangle's front or back.
    fn crossing(&self, k: usize) -> Option<(f32, f32, f32)> {
        let placed = self.instances.get(self.triangles[k].instance);
        let (origin, direction) = placed.map_or((self.origin, self.direction), |i| i.ray(self.origin, self.direction));
        let ray = Ray::new(origin, direction, T_MAX);
        let [n, d, i, j] = bvh::triangle(&self.triangles[k].vertices, &ray);
        let t = n / d;
        (t.is_finite() && (T_MIN..T_MAX).contains(&t)).then_some((t, i / d, j / d))
    }

    fn crossed(&self) -> Vec<usize> {
        (0..self.triangles.len()).filter(|&k| self.crossing(k).is_some()).collect()
    }

    /// Lays the two levels out: top header and instance, bottom box node and
    /// one single-triangle node per triangle.
    fn write(&self, mem: &mut Mem) {
        if !self.instances.is_empty() {
            return self.write_instances(mem);
        }
        let mut word = |at: u64, v: u32| mem.poke(at, 4, u64::from(v));
        for at in (0..0x400).step_by(4) {
            word(TLAS + at, 0);
            word(BLAS + at, 0);
        }
        word(TLAS + 48, 1 << 3 | 6);
        let instance = TLAS + 64;
        word(instance + 48, 0xff00_0000 | self.custom);
        word(instance + 52, self.contribution);
        // The bottom root, a box node; bit 31: the transform is the translation at +64 only.
        word(instance + 56, (1 << 3 | 5) | 0x8000_0000);
        word(instance + 60, (BLAS >> 8) as u32);
        let node = BLAS + 64;
        for k in 0..4 {
            let child = self.triangles.get(k).map_or(bvh::NONE, |_| (4 + k as u32) << 3);
            word(node + 4 * k as u64, child);
            let Some(t) = self.triangles.get(k) else { continue };
            for a in 0..3 {
                let low = t.vertices.iter().map(|v| v[a]).fold(f32::INFINITY, f32::min) - 0.01;
                let high = t.vertices.iter().map(|v| v[a]).fold(f32::NEG_INFINITY, f32::max) + 0.01;
                word(node + 16 + 24 * k as u64 + 4 * a as u64, low.to_bits());
                word(node + 28 + 24 * k as u64 + 4 * a as u64, high.to_bits());
            }
        }
        for (k, t) in self.triangles.iter().enumerate() {
            let at = BLAS + 64 * (4 + k as u64);
            for (n, v) in t.vertices.iter().flatten().enumerate() {
                word(at + 4 * n as u64, v.to_bits());
            }
            word(at + 48, t.geometry << 8 | u32::from(t.opaque));
            word(at + 52, t.primitive);
            word(at + 56, t.primitive);
            // I weighs vertex 1, J vertex 2.
            word(at + 60, 1 | 2 << 2);
        }
        word(ROOT_TABLE + 4 * VIEW + 12, STRUCTURE_MARK);
        word(ROOT_TABLE + 4 * VIEW + 16, TLAS as u32);
        word(ROOT_TABLE + 4 * VIEW + 20, (TLAS >> 32) as u32);
    }
}

/// A software ray query over a scene, as `rt_steps` uses the hardware one.
#[derive(Default)]
struct Query {
    next: usize,
    candidate: usize,
    committed: Option<(usize, f32, f32, f32)>,
    count: u32,
    done: bool,
    /// Candidates the body was asked about, and those it accepted.
    asked: u32,
    accepted: u32,
}

impl Query {
    /// Opaque triangles commit on their own; the next other one is pending.
    fn proceed(&mut self, scene: &Scene) -> bool {
        while !self.done && self.next < scene.triangles.len() {
            let k = self.next;
            self.next += 1;
            let Some((t, i, j)) = scene.crossing(k) else { continue };
            if scene.triangles[k].opaque {
                self.committed = Some((k, t, i, j));
                self.done = true;
            } else {
                self.candidate = k;
                self.count += 1;
                self.asked += 1;
                return true;
            }
        }
        self.done = true;
        false
    }

    fn confirm(&mut self, scene: &Scene, decision: bool) {
        if decision {
            let k = self.candidate;
            let (t, i, j) = scene.crossing(k).expect("a candidate crosses");
            self.committed = Some((k, t, i, j));
            self.accepted += 1;
            self.done = true;
        }
    }

    fn output(&self, m: Meaning, entry: u32) -> u32 {
        match (m, self.committed) {
            (Meaning::Count, _) => self.count,
            (Meaning::Scratch, _) => entry,
            (Meaning::Hit | Meaning::Instance, c) => u32::from(c.is_some()),
            (Meaning::CommittedTOrEntry, c) => c.map_or(T_MAX, |c| c.1).to_bits(),
            (Meaning::BaryI, c) => c.map_or(entry, |c| c.2.to_bits()),
            (Meaning::BaryJ, c) => c.map_or(entry, |c| c.3.to_bits()),
            (Meaning::HitKind, c) => c.map_or(entry, |_| 0xfe),
            (Meaning::Zero | Meaning::T, _) => unreachable!("refused by the cut's input"),
        }
    }

    fn word(&self, scene: &Scene, word: Word) -> u32 {
        match word {
            Word::CustomIndex => 0xff00_0000 | scene.custom,
            Word::Contribution => scene.contribution,
            Word::Geometry => scene.triangles[self.candidate].geometry << 8,
            Word::Primitive => scene.triangles[self.candidate].primitive,
            Word::InstanceIndex => 0,
            Word::Zero | Word::VertexPos(_) | Word::WorldToObjectCol(_) => 0,
        }
    }
}

/// The registers of walk 0 at E.
fn entry_state(scene: &Scene, table_sgpr: usize) -> Wave {
    let mut w = Wave::new();
    let mut s = |r: usize, v: u32| w.sgpr[r] = v;
    // What the prologue leaves: the structure's address (s20:s21), and that
    // shifted right by 8 (s2:s3, s22:s23).
    s(2, (TLAS >> 8) as u32);
    s(20, TLAS as u32);
    s(21, (TLAS >> 32) as u32);
    s(22, (TLAS >> 8) as u32);
    s(4, BUFFERS as u32);
    s(5, (BUFFERS >> 32) as u32);
    s(6, TEXTURES as u32);
    s(7, (TEXTURES >> 32) as u32);
    s(13, 1);
    s(57, 1);
    s(62, 1 << 3 | 6);
    s(74, 1);
    s(table_sgpr, ROOT_TABLE as u32);
    s(table_sgpr + 1, (ROOT_TABLE >> 32) as u32);
    let mut v = |r: usize, value: u32| w.vgpr[r][0] = value;
    let (o, d) = (scene.origin, scene.direction);
    for (r, value) in [(33, o[0]), (34, o[1]), (35, o[2]), (21, d[0]), (23, d[1]), (24, d[2])] {
        v(r, value.to_bits());
    }
    for (r, value) in [(39, 1.0 / d[0]), (38, 1.0 / d[1]), (37, 1.0 / d[2]), (36, T_MIN), (26, T_MAX)] {
        v(r, value.to_bits());
    }
    // The far form's ray flags: accept-first and skip-procedural.
    v(31, 0x204);
    w.exec = 1;
    w
}

/// What the program reads after X: walk 0's outputs.
#[derive(Debug)]
struct Out {
    hit: bool,
    instance: bool,
    t: f32,
    bary: [f32; 2],
    stopped: bool,
    query: Option<(u32, u32)>,
}

struct Run<'a> {
    list: Vec<Instruction>,
    cut: Option<&'a Cut>,
    writes: HashMap<usize, Reg>,
    /// An output left unwritten, to see the comparison notice.
    omit: Option<Meaning>,
}

impl<'a> Run<'a> {
    fn new(program: &NativeProgram, cut: Option<&'a Cut>) -> Run<'a> {
        let code = cut.map_or(&program.code, |c| &c.code);
        let list = gfx10::decode(code).expect("decode");
        let p = ir::build(code, program.wave64, program.vgprs).expect("IR");
        let writes = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter_map(|i| Some((i.machine.offset, i.writes.first()?.0)))
            .collect();
        Run { list, cut, writes, omit: None }
    }

    fn run(&self, scene: &Scene, seed: u64, table_sgpr: usize) -> Result<Out, String> {
        let windows = vec![(BUFFERS, 0x1000, 0), (TEXTURES, 0x10000, 1)];
        let mut mem = Mem::new(seed, Side::Native, windows);
        scene.write(&mut mem);
        let at: HashMap<usize, usize> = self.list.iter().enumerate().map(|(i, x)| (x.offset, i)).collect();
        let mut n = Native::new(entry_state(scene, table_sgpr), false, 0, &mut mem, Default::default());
        // Cross-lane operations on the shared stacks are the wave's, with one lane on.
        n.full = true;
        let mut query = Query::default();
        let mut pc = at[&START];
        let mut steps = 0;
        while self.list[pc].offset != EXIT {
            steps += 1;
            if steps > 100_000 {
                return Err(format!("no exit, at {:#x}", self.list[pc].offset));
            }
            let offset = self.list[pc].offset;
            if let Some(op) = self.cut.and_then(|c| c.ops.get(&offset)) {
                if n.wave.exec & 1 != 0 {
                    self.carrier(op, offset, scene, &mut query, &mut n.wave)?;
                }
                pc += 1;
                continue;
            }
            pc = match n.step(&self.list, &at, pc).map_err(|e| format!("{e} at {offset:#x}"))? {
                Flow::Next(p) | Flow::Barrier(p) => p,
                Flow::End => return Err("ended inside the walk".into()),
            };
        }
        let v = |r: usize| n.wave.vgpr[r][0];
        Ok(Out {
            hit: v(27) != 0,
            instance: v(28) != 0,
            t: f32::from_bits(v(26)),
            bary: [f32::from_bits(v(19)), f32::from_bits(v(18))],
            stopped: v(32) > 0xfffe,
            query: self.cut.map(|_| (query.asked, query.accepted)),
        })
    }

    fn carrier(&self, op: &Op, offset: usize, scene: &Scene, query: &mut Query, wave: &mut Wave) -> Result<(), String> {
        let dst = self.writes.get(&offset).copied().ok_or_else(|| format!("no destination at {offset:#x}"))?;
        let read = |wave: &Wave, r: Reg| match r {
            Reg::S(s) => wave.sgpr[s as usize],
            Reg::V(v) => wave.vgpr[v as usize][0],
            other => panic!("{other:?}"),
        };
        let value = match *op {
            Op::Begin(ref ray) => {
                let mark = read(wave, Reg::S(ray.slot));
                if mark != STRUCTURE_MARK || read(wave, Reg::S(ray.slot + 1)) != TLAS as u32 {
                    return Err(format!("the view slot is not loaded: {mark:#x}"));
                }
                let given = ray.origin.map(|r| f32::from_bits(read(wave, Reg::V(r))));
                if given != scene.origin {
                    return Err(format!("the ray origin is {given:?}"));
                }
                *query = Query::default();
                0
            }
            Op::CandidateHitKind | Op::CandidateBary(_) => unreachable!("no shadow walk has one"),
            Op::Proceed { .. } => u32::from(query.proceed(scene)),
            Op::CandidateT => scene.crossing(query.candidate).expect("candidate").0.to_bits(),
            Op::Confirm { decision, .. } => {
                query.confirm(scene, read(wave, Reg::V(decision)) == u32::MAX);
                0
            }
            Op::Candidate(word) => query.word(scene, word),
            Op::OwnLane { source } => read(wave, Reg::V(source)),
            Op::Output(meaning) => {
                if self.omit == Some(meaning) {
                    return Ok(());
                }
                query.output(meaning, read(wave, dst))
            }
            Op::Commit => 0,
            Op::Committed(_) => return Err("a load after X inside the walk".into()),
        };
        match dst {
            Reg::S(s) => wave.sgpr[s as usize] = value,
            Reg::V(v) => wave.vgpr[v as usize][0] = value,
            other => return Err(format!("destination {other:?}")),
        }
        Ok(())
    }
}

/// The first difference between the console's walk and the query's.
fn difference(scene: &Scene, a: &Out, b: &Out) -> Option<String> {
    let close = |x: f32, y: f32| (x - y).abs() <= 1e-4 * x.abs().max(1.0);
    if a.hit != b.hit || a.instance != b.instance || a.stopped != b.stopped {
        return Some("hit, instance or the stop".into());
    }
    if scene.crossed().len() > 1 {
        return None;
    }
    if !close(a.t, b.t) {
        return Some("t".into());
    }
    if a.hit && !(close(a.bary[0], b.bary[0]) && close(a.bary[1], b.bary[1])) {
        return Some("barycentrics".into());
    }
    None
}

fn program() -> NativeProgram {
    let data = super::archive::open().expect("shaders.rpf (ARCHDIFF_ARCHIVE)");
    let index = SHADOW32.iter().position(|p| p.ours == PROGRAM).expect("tabled");
    super::archive::compute(&data, "RTShadowTrace32HQFarOnly", usize::MAX)
        .into_iter()
        .map(|e| e.program)
        .find(|p| cut::table(p) == Some(index))
        .expect("the program is in the archive")
}

#[derive(Default, Debug)]
struct Tally {
    hits: u32,
    misses: u32,
    one_triangle: u32,
    rejected: u32,
    accepted: u32,
    differences: Vec<String>,
}

fn compare(omit: Option<Meaning>, scenes: u64) -> Tally {
    let program = program();
    let cut = cut::of_table(&program, cut::table(&program).expect("tabled")).expect("cut");
    assert!(cut.wired.contains(&0));
    let console = Run::new(&program, None);
    let mut query = Run::new(&program, Some(&cut));
    query.omit = omit;
    // The pair the cut's view load is based on.
    let table_sgpr = cut::view_table_sgpr(&cut).expect("a view load");
    let mut tally = Tally::default();
    for seed in 1..=scenes {
        let scene = Scene::random(seed);
        let a = console.run(&scene, seed, table_sgpr).unwrap_or_else(|e| panic!("console, scene {seed}: {e}"));
        let b = query.run(&scene, seed, table_sgpr).unwrap_or_else(|e| panic!("query, scene {seed}: {e}"));
        tally.hits += u32::from(a.hit);
        tally.misses += u32::from(!a.hit);
        tally.one_triangle += u32::from(scene.crossed().len() == 1);
        if let Some((asked, accepted)) = b.query {
            tally.accepted += accepted;
            tally.rejected += asked - accepted;
        }
        if let Some(what) = difference(&scene, &a, &b) {
            tally.differences.push(format!("scene {seed}: {what}: console {a:?}, query {b:?}"));
        }
    }
    tally
}

#[test]
#[ignore = "reads the title's shaders.rpf"]
fn rt_cut_matches_the_console_walk() {
    let t = compare(None, 2000);
    eprintln!(
        "hits {}, misses {}, one triangle {}, candidates accepted {}, rejected {}, differences {}",
        t.hits,
        t.misses,
        t.one_triangle,
        t.accepted,
        t.rejected,
        t.differences.len()
    );
    assert!(t.hits > 100 && t.misses > 100 && t.accepted > 20 && t.rejected > 20, "the scenes are too one-sided: {t:?}");
    assert!(t.differences.is_empty(), "{:#?}", &t.differences[..t.differences.len().min(8)]);
}

#[test]
#[ignore = "reads the title's shaders.rpf"]
fn rt_cut_notices_an_output_left_out() {
    for omit in [Meaning::Hit, Meaning::Instance, Meaning::CommittedTOrEntry, Meaning::BaryI, Meaning::BaryJ] {
        let t = compare(Some(omit), 200);
        eprintln!("without {omit:?}: {} of 200 scenes differ", t.differences.len());
        assert!(!t.differences.is_empty(), "leaving out {omit:?} went unnoticed");
    }
}

#[path = "tests_rt_world.rs"]
mod world;
#[path = "tests_rt_sim.rs"]
mod sim_run;
#[path = "tests_rt_listed.rs"]
mod listed_run;
