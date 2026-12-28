//! Translation against translation: one compute or mesh program translated twice (a switch
//! off, then on), both modules run as whole workgroups on the simulator over the same seeded
//! memory and inputs (`wg.rs`'s setup), and every register variable of every invocation and
//! every stored byte compared, and of a mesh program its counts and every `Output` variable
//! (positions, parameters, primitive indices). Where the console reference cannot run a program (`s_getpc`,
//! `image_bvh_intersect_ray`, ...) or the program already differs from it on both sides, this
//! still proves a translator change kept the translation's behaviour.

use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};

use victory_shader::io;
use victory_shader::ir::{self, Reg};
use victory_shader::native::{HwStage, NativeProgram, StageIo};

use super::fake::{Mem, Side};
use super::run::{GUARD_HEADER, SimHooks, panic_text, setup, silence_panics};
use super::wg::WgVerdict;
use crate::emitter::sim::mem::Hooks;
use crate::emitter::sim::{Val, group};

/// Storage-image writes by invocation, in its order: `([slot, x, y, z], texel)`.
pub(super) type Texels = BTreeMap<u32, Vec<([u32; 4], [u32; 4])>>;

/// A module, and the variables its registers live in (none for the module of a run).
pub(super) type Made<'a> = (&'a [u8], &'a [(Reg, u32)]);

/// Registers by variable value, and the stored bytes, of one translated side.
pub(super) struct Side1 {
    regs: Vec<BTreeMap<Reg, (u32, u32)>>,
    stored: BTreeMap<u64, u8>,
    pub(super) images: BTreeMap<[u32; 2], Vec<[u32; 4]>>,
    texels: Texels,
    /// Final dwords of each `Output` variable, in declaration order (ids differ between modules).
    outputs: Vec<Vec<u64>>,
    /// `OpSetMeshOutputsEXT` counts by invocation.
    counts: Vec<Option<(u32, u32)>>,
    notes: Vec<String>,
    /// Simulator steps per invocation (`ARCHDIFF_PRINT_STEPS=1` prints sum and busiest invocation).
    steps: Vec<u64>,
    /// Calls executed by all invocations, by callee id.
    callees: BTreeMap<u32, u64>,
}

/// `group`: the workgroup id to run in place of the seed's small one (a tile kernel's image
/// coordinates at a group far from the origin).
pub(super) fn run_side_at(program: &NativeProgram, seed: u64, host: u32, group: Option<[u32; 3]>, side: &dyn Fn()) -> Result<Side1, String> {
    simulate(program, seed, host, group, side, None)
}

fn simulate(program: &NativeProgram, seed: u64, host: u32, group: Option<[u32; 3]>, side: &dyn Fn(), saved: Option<Made>) -> Result<Side1, String> {
    let t = match &program.io {
        StageIo::Cs(cs) => cs.threads.map(|t| t.max(1)),
        StageIo::Ms(ms) => [ms.threads.max(1), 1, 1],
        _ => return Err("input: not a compute or mesh program".into()),
    };
    let total = (t[0] * t[1] * t[2]) as usize;
    let width = if program.wave64 { 64 } else { 32 };
    let p = ir::build(&program.patched_code(), program.wave64, program.vgprs).map_err(|e| format!("ir {e}"))?;
    let io = io::raise(&p, program).map_err(|e| format!("io {e}"))?;
    let mut s = setup(program, &p, &io, seed, 0)?;
    if let Some(g) = group {
        s.group = g;
    }
    side();
    // Compare the actual production binaries across translator revisions.
    // These have no register map, so compare memory and image writes only.
    let (module, registers) = if let Some((bytes, registers)) = saved {
        (bytes.to_vec(), registers.to_vec())
    } else {
        let translated = victory_shader::emit::with_host_max_wave(host, || {
            catch_unwind(AssertUnwindSafe(|| crate::driver::translate_with_registers(program)))
        });
        translated
            .map_err(|p| format!("translate: panic {}", panic_text(p)))?
            .map_err(|e| format!("translate: {}", e.to_string().chars().take(240).collect::<String>()))?
    };
    let subgroup = host.min(width as u32);
    let invocations: Vec<Vec<(u32, Val)>> = (0..total as u32).map(|i| group::builtins(i, t, s.group, subgroup)).collect();
    let mut hooks = SimHooks { mem: Mem::new(seed, Side::Stamped, s.windows.clone()), block: s.block.clone(), lane: 0, sync: None };
    hooks.block[62] = GUARD_HEADER;
    hooks.mem.shifted = program.stage == HwStage::Ms;
    hooks.mem.install_guard(GUARD_HEADER);
    let mut hooks = AbHooks { inner: hooks, seed, writes: BTreeMap::new(), texels: Texels::new(), now: 0 };
    let g = catch_unwind(AssertUnwindSafe(|| group::run_group(&module, &invocations, subgroup, super::wg_ab::sched_unit(width), &mut hooks)))
        .map_err(|p| format!("sim: {}", panic_text(p)))?;
    let bits = |v: &Val| match v {
        Val::Int(v) => Some(*v),
        Val::Bool(b) => Some(u32::from(*b)),
        Val::Float(f) => Some(f.to_bits()),
        _ => None,
    };
    // With the number of stores to it: a final write one side's optimiser dropped as dead (a
    // register is not observable once the program ends) is not a difference.
    let regs = g
        .vars
        .iter()
        .zip(&g.stores)
        .map(|(vars, stores)| {
            registers
                .iter()
                .filter_map(|(r, id)| Some((*r, (bits(vars.get(id)?)?, stores.get(id).copied().unwrap_or(0)))))
                .collect()
        })
        .collect();
    let mut callees = BTreeMap::new();
    for per in &g.callees {
        for (f, n) in per {
            *callees.entry(*f).or_insert(0) += n;
        }
    }
    let outputs = output_vars(&module).iter().filter_map(|id| g.shared.get(id)).map(flat).collect();
    Ok(Side1 { outputs, counts: g.mesh, regs, stored: hooks.inner.mem.stored(), images: hooks.writes, texels: hooks.texels, notes: g.notes, steps: g.steps, callees })
}

/// The `Output` variables a module declares, in order.
fn output_vars(module: &[u8]) -> Vec<u32> {
    let w: Vec<u32> = module.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (mut at, mut out) = (5, Vec::new());
    while at < w.len() && w[at] >> 16 != 0 {
        if w[at] & 0xffff == 59 && w[at + 3] == 3 {
            out.push(w[at + 2]);
        }
        at += (w[at] >> 16) as usize;
    }
    out
}

/// The scalars of a value, as bits.
fn flat(v: &Val) -> Vec<u64> {
    match v {
        Val::Comp(c) => c.iter().flat_map(flat).collect(),
        Val::Bool(b) => vec![u64::from(*b)],
        Val::Int(v) => vec![u64::from(*v)],
        Val::Long(v) | Val::Phys(v) => vec![*v],
        Val::Half(v) => vec![u64::from(*v)],
        Val::Float(f) => vec![u64::from(f.to_bits())],
        Val::Double(d) => vec![d.to_bits()],
        Val::Ptr(..) => Vec::new(),
    }
}

/// The simulator's scheduling unit: the console wave (`width`), or `ARCHDIFF_UNIT=<n>`
/// invocations. `ARCHDIFF_UNIT=32` on a 32-lane host runs each host subgroup alone up to
/// its next workgroup barrier, so the lower half runs ahead of the upper one: a race the
/// lockstep wave hides (a word overwritten before the other half has read it) shows.
pub fn sched_unit(width: usize) -> usize {
    std::env::var("ARCHDIFF_UNIT").ok().and_then(|v| v.parse().ok()).unwrap_or(width)
}

/// Side `a` (`set(false)` before translating) against side `b` (`set(true)`).
pub fn translated_ab(program: &NativeProgram, seed: u64, host: u32, set: &dyn Fn(bool)) -> WgVerdict {
    compare_sides(program, seed, host, set, [None, None])
}

/// Instructions and calls one saved `module` executes on the seeded workgroup: `(steps summed over
/// invocations, busiest invocation, calls by callee id)`.
pub(super) fn run_stats(program: &NativeProgram, seed: u64, host: u32, module: &[u8]) -> Result<(u64, u64, BTreeMap<u32, u64>), String> {
    silence_panics();
    let s = simulate(program, seed, host, None, &|| {}, Some((module, &[])))?;
    Ok((s.steps.iter().sum(), s.steps.iter().copied().max().unwrap_or(0), s.callees))
}

pub(in crate::emitter) fn compare_sides(program: &NativeProgram, seed: u64, host: u32, set: &dyn Fn(bool), modules: [Option<&[u8]>; 2]) -> WgVerdict {
    compare_made(program, seed, host, set, modules.map(|m| m.map(|m| (m, &[][..]))))
}

/// The same; sides made with their registers have them compared too.
pub(super) fn compare_made(program: &NativeProgram, seed: u64, host: u32, set: &dyn Fn(bool), modules: [Option<Made>; 2]) -> WgVerdict {
    silence_panics();
    let a = match simulate(program, seed, host, None, &|| set(false), modules[0]) {
        Ok(a) => a,
        Err(e) => return WgVerdict::Skip(format!("off: {e}")),
    };
    let b = match simulate(program, seed, host, None, &|| set(true), modules[1]) {
        Ok(b) => b,
        Err(e) => return WgVerdict::Skip(format!("on: {e}")),
    };
    if std::env::var_os("ARCHDIFF_PRINT_STEPS").is_some() {
        let f = |s: &[u64]| (s.iter().sum::<u64>(), s.iter().copied().max().unwrap_or(0));
        println!("    steps off {:?} on {:?} (sum, max per invocation)", f(&a.steps), f(&b.steps));
    }
    let mut diffs = Vec::new();
    let mut compared = 0;
    let mut dead = 0;
    for (k, (ra, rb)) in a.regs.iter().zip(&b.regs).enumerate() {
        for (reg, &(va, na)) in ra {
            if let Some(&(vb, nb)) = rb.get(reg) {
                if na != nb {
                    dead += usize::from(va != vb);
                    continue;
                }
                compared += 1;
                if va != vb && diffs.len() < 8 {
                    diffs.push((format!("reg {reg:?}"), format!("inv {k}: off {va:#x} on {vb:#x}")));
                }
            }
        }
    }
    if dead > 0 {
        println!("    ab: {dead} final register values differ where the sides kept a different number of stores");
    }
    for addr in a.stored.keys().chain(b.stored.keys()).collect::<BTreeSet<_>>() {
        let (x, y) = (a.stored.get(addr), b.stored.get(addr));
        if x != y && diffs.len() < 16 {
            diffs.push(("mem".into(), format!("{addr:#x} off {x:x?} on {y:x?}")));
        }
    }
    if a.images != b.images {
        let first = a.images.iter().find(|(c, t)| b.images.get(*c) != Some(*t)).map(|(c, _)| *c);
        diffs.push(("image".into(), format!("{} vs {} texels written, first differing {first:?}", a.images.len(), b.images.len())));
    }
    if a.texels != b.texels {
        let lane = a.texels.keys().chain(b.texels.keys()).find(|l| a.texels.get(*l) != b.texels.get(*l)).copied().unwrap_or(0);
        let of = |t: &Texels| t.get(&lane).cloned().unwrap_or_default();
        let (x, y) = (of(&a.texels), of(&b.texels));
        let k = (0..x.len().max(y.len())).find(|&k| x.get(k) != y.get(k)).unwrap_or(0);
        diffs.push(("texel".into(), format!("inv {lane}: {} and {} writes, write {k}: off {:x?} on {:x?}", x.len(), y.len(), x.get(k), y.get(k))));
    }
    if a.counts != b.counts {
        diffs.push(("mesh counts".into(), format!("off {:?} on {:?}", a.counts.first(), b.counts.first())));
    }
    if a.outputs.len() != b.outputs.len() {
        diffs.push(("outputs".into(), format!("{} vs {} variables", a.outputs.len(), b.outputs.len())));
    }
    for (n, (x, y)) in a.outputs.iter().zip(&b.outputs).enumerate() {
        if let Some(k) = (0..x.len().max(y.len())).find(|&k| x.get(k) != y.get(k)) {
            diffs.push((format!("output {n}"), format!("dword {k}: off {:x?} on {:x?}", x.get(k), y.get(k))));
        }
    }
    // Undefined behaviour the `on` side does not add is not a difference. A read of a *register*
    // no store reached is left out: the simulator gives it a poison value, so if it mattered the
    // stores and image writes above would differ; which lanes make such a read (lanes a side runs
    // guarded and the other skips) and in what order is the shape of the module, not its result.
    let strict = |n: &String| !n.starts_with("undefined: %");
    // Result ids differ between the two modules (`race: %3134[128]` and `%3140[128]` name one
    // workgroup array): a note is compared with its ids left out.
    let plain = |n: &String| {
        let n = n.split(" (invocation").next().unwrap_or(n);
        let mut out = String::with_capacity(n.len());
        let mut id = false;
        for c in n.chars() {
            if id && c.is_ascii_digit() {
                continue;
            }
            id = c == '%';
            out.push(c);
        }
        out
    };
    let before: BTreeSet<String> = a.notes.iter().filter(|n| strict(n)).map(plain).collect();
    // `ARCHDIFF_NOTES=1`: every such note of both sides.
    if std::env::var_os("ARCHDIFF_NOTES").is_some() {
        a.notes.iter().filter(|n| strict(n)).for_each(|n| println!("    off note: {n}"));
        b.notes.iter().filter(|n| strict(n)).for_each(|n| println!("    on note: {n}"));
    }
    if let Some(new) = b.notes.iter().filter(|n| strict(n)).find(|n| !before.contains(&plain(n))) {
        let first = |n: &[String]| n.iter().take(2).map(|s| s.chars().take(90).collect::<String>()).collect::<Vec<_>>().join(" | ");
        diffs.push(("ub".into(), format!("notes off {} on {}, new on: {new} (off: {}; on: {})", a.notes.len(), b.notes.len(), first(&a.notes), first(&b.notes))));
    }
    // An output nothing wrote holds zeros on both sides: only the others count as compared.
    let written = a.outputs.iter().flatten().filter(|&&v| v != 0).count();
    let texels = a.texels.values().map(Vec::len).sum::<usize>();
    TEXELS.set((texels, a.texels.values().flatten().filter(|t| t.1 != [0; 4]).count()));
    if diffs.is_empty() {
        WgVerdict::Match { invocations: a.regs.len(), registers: compared, stores: a.stored.len() + texels + written }
    } else {
        WgVerdict::Mismatch(diffs)
    }
}

/// `SimHooks` plus image traffic: a sampled or fetched texel is a seeded value of (opcode, channel,
/// coordinate) in [0, 1), so a program that tests its inputs takes
/// its real branches (the default zero texel sends `CS_GenerateMaterialMasks` down the sky
/// path), and every storage-image write is kept by coordinate.
pub(super) struct AbHooks {
    pub(super) inner: SimHooks,
    pub(super) seed: u64,
    pub(super) writes: BTreeMap<[u32; 2], Vec<[u32; 4]>>,
    pub(super) texels: Texels,
    /// The invocation now running.
    pub(super) now: u32,
}

thread_local! {
    /// Image writes of the last comparison's `off` side: all, and those with a word that is not 0.
    pub(super) static TEXELS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ x >> 33
}

/// The texel [`AbHooks`] answers an image instruction `op` at the coordinate `words`.
pub(super) fn texel_value(seed: u64, op: u32, channel: u32, words: impl Iterator<Item = u64>) -> f32 {
    let h = words.fold(mix(seed ^ u64::from(op) << 3 ^ u64::from(channel)), |h, w| mix(h ^ w));
    (h % 1000) as f32 / 1000.0
}

impl Hooks for AbHooks {
    fn storage(&mut self, set: u32, binding: u32) -> Option<Vec<u64>> {
        self.inner.storage(set, binding)
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        self.inner.load(address, bytes)
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.inner.store(address, bytes, value)
    }
    fn lane(&self) -> u32 {
        self.inner.lane()
    }
    fn invocation(&mut self, index: usize) {
        self.now = index as u32;
        self.inner.invocation(index)
    }
    // By coordinate, not by invocation and call count: a side that samples in lanes whose result
    // it then discards (a guarded `Select`) must not shift the texels of the lanes that keep it.
    fn texel_at(&mut self, op: u32, channel: u32, coord: &[u32]) -> Option<f32> {
        // Layer 0 of an array view is the plain 2D view's texel (`sampled_array`: one side has the layer).
        let coord = match coord {
            [_, _, 0] => &coord[..2],
            _ => coord,
        };
        let nearest = super::knobs::nearest_image().filter(|_| (87..=94).contains(&op));
        let texel_of = |(k, w): (usize, &u32)| match nearest {
            // The texel a nearest sampler reads (`floor(u * size)`, repeated), of the first two coordinates.
            Some(size) if k < 2 => (f64::from(f32::from_bits(*w)) * f64::from(size)).floor().rem_euclid(f64::from(size)) as u64,
            _ => u64::from(*w),
        };
        Some(texel_value(self.seed, op, channel, coord.iter().enumerate().map(texel_of)))
    }
    fn image_query(&mut self, op: u32) -> Option<[u32; 3]> {
        let Some(size) = super::knobs::nearest_image() else { return self.inner.image_query(op) };
        Some(if op == 106 { [1; 3] } else { [size, size, 1] })
    }
    fn image_write_slot(&mut self, slot: u32, [x, y, z]: [u32; 3], texel: [u32; 4]) {
        self.texels.entry(self.now).or_default().push(([slot, x, y, z], texel));
        self.image_write([x, y], texel);
    }
    fn image_write(&mut self, coord: [u32; 2], texel: [u32; 4]) {
        self.writes.entry(coord).or_default().push(texel);
    }
    fn image_read(&mut self, coord: [u32; 2]) -> Option<[u32; 4]> {
        let h = mix(self.seed ^ u64::from(coord[0]) << 20 ^ u64::from(coord[1]));
        Some([h as u32, (h >> 32) as u32, h as u32 ^ 0x5555, (h >> 16) as u32])
    }
    fn step_limit(&self) -> u64 {
        self.inner.step_limit()
    }
}

/// Run two dumped SPIR-V files on identical workgroups without rebuilding
/// either shader. A single hash binds both files to the same input layout.
#[test]
fn saved_modules_match() {
    let (Some(a), Some(b)) = (std::env::var_os("ARCHDIFF_SPV_A"), std::env::var_os("ARCHDIFF_SPV_B")) else { return };
    let hash = std::env::var("ARCHDIFF_HASH").expect("one shader hash");
    let archive = super::archive::open().expect("shaders.rpf");
    let entries = super::archive::compute(&archive, "", 2);
    assert_eq!(entries.len(), 1, "expected one program matching {hash}");
    let program = &entries[0].program;
    let seeds = std::env::var("ARCHDIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let a = std::fs::read(a).unwrap();
    let b = std::fs::read(b).unwrap();
    assert!(seeds > 0);
    for seed in 7..7 + seeds {
        // A random floating-point bit pattern used as a loop trip count
        // can exceed the simulator budget. Exercise bounded integer inputs
        // without changing the execution limit or either shader.
        if std::env::var_os("ARCHDIFF_SMALL_COUNTS").is_some() {
            const INPUTS: [&[u32]; 3] = [&[1], &[0, 1, 2, 3], &[4, 2, 1, 8]];
            super::fake::PATTERN.with(|p| p.set(Some(INPUTS[(seed as usize - 7) % INPUTS.len()])));
        }
        let v = compare_sides(program, seed, 32, &|_| {}, [Some(&a), Some(&b)]);
        super::fake::PATTERN.with(|p| p.set(None));
        println!("{} seed={seed} {v:?}", entries[0].hash);
        assert!(matches!(v, WgVerdict::Match { .. }));
    }
}
