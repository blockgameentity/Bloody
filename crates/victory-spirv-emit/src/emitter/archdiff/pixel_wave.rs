//! One console wave of a pixel program against the module a run gets, as quads on 32-lane host subgroups: what each covered
//! pixel exports (colours, depth), whether it is discarded, what it stores. `pixel_ref.rs` is the reference's side of it.
//!
//! A wave is 16 (or 8) quads; by seed all pixels are covered, or some of each quad are helpers, or the wave is not full. EXEC
//! starts as the covered pixels, as the hardware loads it, and the host runs the helpers without letting them store.
//!
//! Floats differ in their last bits by design (fused operations, the sampler's own arithmetic), and a pixel program carries
//! that far. A difference counts only where it is over [`REL`] and over 64 times what the reference's own answer moves when
//! its interpolants move by 4e-7: the others are counted as `soft`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use victory_isa_ref::Wave;
use victory_isa_ref::half::to_f16_bits;
use victory_shader::gfx10::Instruction;
use victory_shader::io::{self, Input};
use victory_shader::ir::Reg;
use victory_shader::native::{NativeProgram, StageIo};
use victory_shader::psv::{Psv, PsvComponent};

use super::fake::{Mem, Side, TSHARP_SLOTS, mix};
use super::native::{CODE_BASE, Flow, Key, Native};
use super::native_typed::half_to_f32;
use super::pixel_ref::{self, BIAS, Export, GRAD, LOD, NUDGE, PLAN, Plan, attribute, level_term};
use super::run::{GUARD_HEADER, Setup, SimHooks, panic_text, same, setup, silence_panics};
use super::wg::Tally;
use crate::emitter::UINT_IMAGE_BIT;
use crate::emitter::reg_opt_meta::keeping_registers;
use crate::emitter::sim::mem::{Hooks, ImageArgs};
use crate::emitter::sim::prep::{INPUT, OUTPUT, Prep, prepare};
use crate::emitter::sim::{Ty, Val, group};

/// A relative difference of a float that counts.
const REL: f32 = 2e-3;
const HOST: u32 = 32;
const LOCATION: u32 = 0x1_0000;

/// What a comparison looked at. `differs` empty and `pixels` 0 proves nothing.
#[derive(Default, Debug)]
pub(super) struct Outcome {
    pub(super) differs: Vec<(String, String)>,
    /// Covered pixels that reached the final export, and those discarded.
    pub(super) pixels: usize,
    pub(super) discarded: usize,
    /// Exported channels (or, for a cut, registers) compared.
    pub(super) channels: usize,
    /// Channels not compared: they hold what the reference does not know.
    pub(super) unknown: usize,
    /// Differences no larger than the reference's own sensitivity.
    pub(super) soft: usize,
    /// Distinct words among the channels compared: 1 is a flat answer, which says little.
    pub(super) distinct: usize,
    pub(super) stores: usize,
    /// Reads of one vertex's own attribute, which the translation answers with the pixel's.
    pub(super) vertex_reads: usize,
}

/// `program` for `seed`; with `live`, the register build and those registers at the end instead of the exports.
pub(super) fn compare(program: &NativeProgram, psv: Option<&Arc<Psv>>, seed: u64, live: Option<&BTreeSet<Reg>>) -> Result<Outcome, String> {
    silence_panics();
    victory_isa_ref::host_math::set(std::env::var_os("ARCHDIFF_SAME_MATH").is_some());
    let out = super::float_env::scoped(program, || inner(program, psv, seed, live));
    PLAN.set(None);
    NUDGE.set(0.0);
    out
}

/// The lanes that are covered pixels and how many lanes run.
fn coverage(seed: u64, width: usize) -> (u64, usize) {
    let all = |n: usize| if n >= 64 { u64::MAX } else { (1 << n) - 1 };
    match seed % 3 {
        0 => (all(width), width),
        1 => {
            let quad = |q: usize| match mix(seed ^ 0xc0 << 32 ^ q as u64) & 15 {
                0 => 15,
                m => m,
            };
            ((0..width / 4).fold(0, |m, q| m | quad(q) << (4 * q)), width)
        }
        _ => (all(width - 20), width - 20),
    }
}

/// x, y, depth and clip w of the pixel at `lane`.
fn position(seed: u64, lane: usize) -> [f32; 4] {
    let u = |k: u64| (mix(seed ^ (k << 33) ^ (lane as u64 / 4)) >> 44) as f32 / (1u64 << 20) as f32;
    let (x, y) = (lane & 1, lane >> 1 & 1);
    let quad = lane / 4;
    let slope = 0.001 * (x + 2 * y) as f32;
    [(100 + 2 * (quad % 4) + x) as f32 + 0.5, (200 + 2 * (quad / 4) + y) as f32 + 0.5, 0.1 + 0.8 * u(1) + slope, 2.0 + 60.0 * u(2) + slope]
}

fn front(seed: u64, lane: usize) -> bool {
    mix(seed ^ (0xf0 << 40) ^ (lane as u64 / 16)) & 3 != 0
}

/// `Location`s that hold integers, by the container's signature.
fn integer_rows(psv: Option<&Arc<Psv>>) -> HashSet<u32> {
    let int = |c| matches!(c, PsvComponent::U32 | PsvComponent::I32 | PsvComponent::U16 | PsvComponent::I16);
    let rows = |e: &victory_shader::psv::PsvElement| u32::from(e.start_row)..u32::from(e.start_row) + u32::from(e.rows.max(1));
    psv.iter().flat_map(|p| &p.inputs).filter(|e| int(e.component)).flat_map(rows).map(|r| 8 + r).collect()
}

/// The reference's finished wave.
struct Ref {
    wave: Wave,
    writer: BTreeMap<Key, &'static str>,
    taint: BTreeSet<Key>,
    masks: BTreeSet<Key>,
    written: BTreeMap<Key, u64>,
    exports: Vec<Export>,
    vertex_reads: usize,
    mem: Mem,
}

fn reference(list: &[Instruction], code: &[u8], program: &NativeProgram, s: &Setup, plan: Plan, nudge: f32) -> Result<Ref, String> {
    let seed = plan.seed;
    let mut mem = Mem::new(seed, Side::Native, s.windows.clone());
    for (k, &byte) in code.iter().enumerate() {
        mem.poke(CODE_BASE + k as u64, 1, u64::from(byte));
    }
    PLAN.set(Some(plan));
    NUDGE.set(nudge);
    let at: HashMap<usize, usize> = list.iter().enumerate().map(|(i, x)| (x.offset, i)).collect();
    let mut n = Native::new(s.wave.clone(), program.wave64, 0, &mut mem, s.pointers.clone());
    n.full = true;
    let limit = std::env::var("ARCHDIFF_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(60_000usize);
    let (mut pc, mut steps) = (0, 0);
    loop {
        steps += 1;
        if steps > limit {
            return Err("bound: the native program does not stop".into());
        }
        match n.step(list, &at, pc)? {
            Flow::Next(p) | Flow::Barrier(p) => pc = p,
            Flow::End => break,
        }
    }
    let Native { wave, writer, taint, mask_keys, written_exec, .. } = n;
    let plan = PLAN.take().ok_or("ref: no plan")?;
    NUDGE.set(0.0);
    Ok(Ref { wave, writer, taint, masks: mask_keys, written: written_exec, exports: plan.exports, vertex_reads: plan.vertex_reads, mem })
}

/// The host's side of memory and images.
struct PixelHooks {
    inner: SimHooks,
    covered: u64,
    now: usize,
}

impl PixelHooks {
    fn stores(&self) -> bool {
        self.covered >> self.now & 1 != 0
    }
}

impl Hooks for PixelHooks {
    fn storage(&mut self, set: u32, binding: u32) -> Option<Vec<u64>> {
        self.inner.storage(set, binding)
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        self.inner.load(address, bytes)
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        if self.stores() {
            self.inner.store(address, bytes, value);
        }
    }
    fn lane(&self) -> u32 {
        0
    }
    fn invocation(&mut self, index: usize) {
        self.now = index;
    }
    fn step_limit(&self) -> u64 {
        self.inner.step_limit()
    }
    fn image_query(&mut self, op: u32) -> Option<[u32; 3]> {
        self.inner.image_query(op)
    }
    fn image_write_at(&mut self, coord: [u32; 3], texel: [u32; 4]) {
        if self.stores() {
            self.inner.image_write_at(coord, texel);
        }
    }
    fn texel_slot(&mut self, slot: u32, op: u32, channel: u32, coord: &[u32], args: &ImageArgs) -> Option<f32> {
        let word = |k: usize| coord.get(k).copied().unwrap_or(0);
        if op == 95 {
            let uint = TSHARP_SLOTS.with(|s| s.borrow().iter().any(|(.., t)| t[6] & 0xffff == slot && t[6] & UINT_IMAGE_BIT != 0));
            return Some(f32::from_bits(pixel_ref::fetched(slot, channel, [0, 1, 2].map(|k| word(k) as i32), uint)));
        }
        let (mut more, mut words) = (0.0, args.words.iter());
        for (bit, which, count) in [(1, BIAS, 1), (2, LOD, 1), (4, GRAD, 2)] {
            for way in (0..count).filter(|_| args.mask & bit != 0) {
                for (k, w) in words.next().into_iter().flatten().take(2).enumerate() {
                    more += level_term(which + 2 * way + k as u32, f32::from_bits(*w));
                }
            }
        }
        Some(pixel_ref::sampled(slot, channel, [0, 1, 2].map(|k| f32::from_bits(word(k))), more))
    }
}

/// The input variables of every invocation.
fn invocation(p: &Prep, inputs: &[victory_shader::native::PsInput], ints: &HashSet<u32>, seed: u64, covered: u64, lane: usize) -> Vec<(u32, Val)> {
    let mut b = group::builtins(lane as u32, [64, 1, 1], [0; 3], HOST);
    let [x, y, z, w] = position(seed, lane);
    b.push((15, Val::Comp([x, y, z, 1.0 / w].map(Val::Float).to_vec())));
    b.push((17, Val::Bool(front(seed, lane))));
    b.push((23, Val::Bool(covered >> lane & 1 == 0)));
    b.push((18, Val::Int(0)));
    for (var, n) in p.builtins.iter().filter(|(v, n)| *n >= LOCATION && p.class.get(v) == Some(&INPUT)) {
        let location = n - LOCATION;
        let row = |i: &&victory_shader::native::PsInput| {
            8 + u32::from(i.row) == location || i.pack2 && victory_shader::pack2::high_location(i.row) == location
        };
        let flat = inputs.iter().find(row).is_some_and(|i| i.flat);
        let value = |ch: usize, ty: &Ty| {
            let word = attribute(seed, location, ch as u8, lane, flat, ints.contains(&location));
            match ty {
                Ty::Int(_) => Val::Int(word),
                Ty::Half => Val::Half(to_f16_bits(f32::from_bits(word), true)),
                _ => Val::Float(f32::from_bits(word)),
            }
        };
        let v = match &p.types[&p.var_types[var]] {
            Ty::Vector(e, n) => Val::Comp((0..*n as usize).map(|c| value(c, &p.types[e])).collect()),
            ty => value(0, ty),
        };
        b.push((*n, v));
    }
    b
}

fn seed_wave(s: &mut Setup, p: &victory_shader::ir::Program, io: &io::Io, seed: u64, covered: u64, lanes: usize) -> Result<(), String> {
    for (reg, value) in &p.inputs {
        let Some((_, input)) = io.inputs.iter().find(|(v, _)| v == value) else { continue };
        let Reg::V(v) = reg else { continue };
        #[allow(clippy::needless_range_loop)] for lane in 0..lanes {
            let at = position(seed, lane);
            s.wave.vgpr[*v as usize][lane] = match input {
                Input::Position(c) => at[*c as usize % 4].to_bits(),
                Input::FrontFace => u32::from(front(seed, lane)),
                Input::FixedPosition => at[0] as u32 | (at[1] as u32) << 16,
                Input::SampleCoverage => 1,
                Input::Ancillary | Input::LineStipple | Input::Barycentric { .. } => 0,
                other => return Err(format!("input: {other:?}")),
            };
        }
    }
    s.wave.exec = covered;
    Ok(())
}

/// The image slot in word 0 of every laid T#, for the reference.
fn name_slots() {
    TSHARP_SLOTS.with(|s| s.borrow_mut().iter_mut().for_each(|(_, native, stamped)| native[0] = pixel_ref::laid_word(stamped[6])));
}

/// Whether `got` answers `want`: `Some(false)` where only the reference's sensitivity (its `moved` answers) covers it.
fn agrees(want: f32, got: f32, moved: &[Option<f32>]) -> Option<bool> {
    if same(want.to_bits(), got.to_bits()) || want == got {
        return Some(true);
    }
    let diff = (want - got).abs();
    if diff <= 1e-4_f32.min(REL * want.abs().max(1e-3)) + REL * want.abs().min(got.abs()) {
        return Some(true);
    }
    let own = moved.iter().map(|m| m.map_or(f32::INFINITY, |m| if same(m.to_bits(), want.to_bits()) { 0.0 } else { (m - want).abs() }));
    let own = own.fold(0.0, |a: f32, b| if b.is_nan() { f32::INFINITY } else { a.max(b) });
    (diff <= 64.0 * own || own == f32::INFINITY).then_some(false)
}

fn inner(program: &NativeProgram, psv: Option<&Arc<Psv>>, seed: u64, live: Option<&BTreeSet<Reg>>) -> Result<Outcome, String> {
    let StageIo::Ps { inputs, .. } = &program.io else { return Err("input: not a pixel program".into()) };
    let code = program.patched_code();
    let list = victory_shader::gfx10::decode(&code).map_err(|e| format!("ref: decode {e}"))?;
    let p = victory_shader::spill::build(program).map_err(|e| format!("translate: ir {e}"))?;
    let io = io::raise(&p, program).map_err(|e| format!("translate: io {e}"))?;
    let mut s = setup(program, &p, &io, seed, 0)?;
    super::strides::declare(program, &s.windows);
    super::auto_views::lay(program, seed);
    name_slots();
    let width = if program.wave64 { 64 } else { 32 };
    let (covered, lanes) = coverage(seed, width);
    seed_wave(&mut s, &p, &io, seed, covered, lanes)?;
    let ints = integer_rows(psv);
    let plan = || Plan { seed, inputs: inputs.clone(), ints: ints.clone(), exports: Vec::new(), vertex_reads: 0 };

    let translated = victory_shader::emit::with_host_max_wave(HOST, || {
        catch_unwind(AssertUnwindSafe(|| match live {
            None => crate::driver::translate_full(program, false, psv.cloned()).map(|t| (t.spirv, Vec::new())),
            Some(_) => keeping_registers(|| crate::driver::translate_with_registers(program)),
        }))
    });
    let (module, registers) = translated
        .map_err(|p| format!("translate: panic {}", panic_text(p)))?
        .map_err(|e| format!("translate: {}", e.to_string().chars().take(160).collect::<String>()))?;
    if let Ok(dir) = std::env::var("ARCHDIFF_DUMP") {
        let _ = std::fs::write(format!("{dir}/ps-{}-{}.spv", program.code.len(), module.len()), &module);
    }

    // The nudged runs first: the last run's image stores and descriptors are those compared.
    let moved = [4e-7f32, -7e-7].map(|n| reference(&list, &code, program, &s, plan(), n).ok());
    super::wg_images::start();
    let r = reference(&list, &code, program, &s, plan(), 0.0)?;

    let mut inner = SimHooks { mem: Mem::new(seed, Side::Stamped, s.windows.clone()), block: s.block.clone(), lane: 0, sync: None };
    inner.block[62] = GUARD_HEADER;
    inner.mem.install_guard(GUARD_HEADER);
    let mut hooks = PixelHooks { inner, covered, now: 0 };
    let (g, outputs) = catch_unwind(AssertUnwindSafe(|| {
        let prep = prepare(&module, &mut hooks);
        let each: Vec<_> = (0..lanes).map(|l| invocation(&prep, inputs, &ints, seed, covered, l)).collect();
        let g = group::run_prepared(&prep, &each, HOST, width, &mut hooks);
        let outputs: Vec<(u32, u32)> = prep.builtins.iter().filter(|(v, _)| prep.class.get(v) == Some(&OUTPUT)).map(|(v, n)| (*n, *v)).collect();
        (g, outputs)
    }))
    .map_err(|p| format!("sim: {}", panic_text(p)))?;

    let mut out = Outcome { vertex_reads: r.vertex_reads, stores: r.mem.log.len(), ..Outcome::default() };
    let mut tally = Tally::default();
    let on: Vec<usize> = (0..lanes).filter(|l| covered >> l & 1 != 0).collect();
    match live {
        Some(live) => registers_differ(&r, &moved, &g, &registers, live, &on, &mut out, &mut tally),
        None => {
            exports_differ(&r, &moved, &g, &outputs, &on, &mut out, &mut tally);
            out.stores += super::wg_images::compare(&mut tally);
            memory_differs(&r.mem, &hooks.inner.mem, &mut tally);
        }
    }
    out.differs = tally.finish();
    Ok(out)
}

/// The channels of `r`'s last export to `target` at `lane`.
fn last(r: &Ref, lane: usize, target: u8) -> Option<&Export> {
    r.exports.iter().rev().find(|e| e.lane == lane && e.target == target)
}

/// Channel `c` of an export as a float.
fn channel(e: &Export, c: usize) -> Option<f32> {
    let w = e.words[c]?;
    Some(if e.compr { half_to_f32((w >> (16 * (c & 1))) as u16) } else { f32::from_bits(w) })
}

fn exports_differ(r: &Ref, moved: &[Option<Ref>; 2], g: &group::Group, outputs: &[(u32, u32)], on: &[usize], out: &mut Outcome, tally: &mut Tally) {
    let alive = |r: &Ref, l: usize| r.exports.iter().any(|e| e.lane == l && e.done);
    let mut seen = HashSet::new();
    for &l in on {
        let sg = l / HOST as usize;
        let steady = moved.iter().all(|m| m.as_ref().is_some_and(|m| alive(m, l) == alive(r, l)));
        if alive(r, l) == g.killed[l] {
            if steady {
                tally.add(format!("discard: {}", if g.killed[l] { "a pixel the console keeps" } else { "a pixel the console discards is kept" }), format!("lane {l}"), sg);
            } else {
                out.soft += 1;
            }
            continue;
        }
        if g.killed[l] {
            out.discarded += 1;
            continue;
        }
        out.pixels += 1;
        for target in 0..=8u8 {
            let Some(e) = last(r, l, target) else { continue };
            let name = if target == 8 { "mrtz".to_owned() } else { format!("mrt{target}") };
            let number = if target == 8 { 22 } else { LOCATION + u32::from(target) };
            let Some(var) = outputs.iter().find(|o| o.0 == number).map(|o| o.1) else {
                tally.add(format!("{name}: no such output"), format!("lane {l}"), sg);
                continue;
            };
            let got = &g.vars[l][&var];
            for c in (0..if target == 8 { 1 } else { 4 }).filter(|c| e.words[*c].is_some()) {
                if e.unknown[c] {
                    out.unknown += 1;
                    continue;
                }
                let got = match got {
                    Val::Comp(parts) => match parts.get(c) {
                        Some(x) => x,
                        None => continue,
                    },
                    one if c == 0 => one,
                    _ => continue,
                };
                out.channels += 1;
                let moved: Vec<Option<&Export>> = moved.iter().map(|m| m.as_ref().and_then(|m| last(m, l, target))).collect();
                let word = e.words[c].unwrap_or(0);
                seen.insert(channel(e, c).map(f32::to_bits));
                let (verdict, detail, large) = match got {
                    Val::Int(v) => {
                        let part = |w: u32| if e.compr { w >> (16 * (c & 1)) & 0xffff } else { w };
                        let ok = part(word) == if e.compr { v & 0xffff } else { *v };
                        let still = moved.iter().all(|m| m.is_some_and(|m| m.words[c].map(part) == Some(part(word))));
                        (if ok { Some(true) } else { (!still).then_some(false) }, format!("console {:#x} ours {v:#x}", part(word)), true)
                    }
                    other => {
                        let v = f32::from_bits(other.bits().unwrap_or(0));
                        let want = channel(e, c).unwrap_or(0.0);
                        let near = moved.iter().map(|m| m.and_then(|m| channel(m, c))).collect::<Vec<_>>();
                        let large = !matches!((want - v).abs().partial_cmp(&(0.02 * (1.0 + want.abs()))), Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal));
                        (agrees(want, v, &near), format!("console {want} ours {v}"), large)
                    }
                };
                match verdict {
                    Some(true) => {}
                    Some(false) => out.soft += 1,
                    None => tally.add(format!("{name}.{}{}", ["x", "y", "z", "w"][c], if large { "" } else { " small" }), format!("lane {l}: {detail}"), sg),
                }
            }
        }
    }
    out.distinct = seen.len();
}

fn memory_differs(native: &Mem, ours: &Mem, tally: &mut Tally) {
    let (a, b) = (native.stored(), ours.stored());
    let words: BTreeSet<u64> = a.keys().chain(b.keys()).map(|k| k & !3).collect();
    let word = |m: &BTreeMap<u64, u8>, at: u64| (0..4).filter_map(|k| m.get(&(at + k)).map(|b| u32::from(*b) << (8 * k))).reduce(|a, b| a | b);
    for at in words {
        let tag = || native.log.iter().rev().find(|l| (l.0..l.0 + u64::from(l.1)).contains(&at)).map_or("", |l| l.3);
        let (x, y) = (word(&a, at), word(&b, at));
        let kind = match (x, y) {
            (Some(x), Some(y)) if x == y || agrees(f32::from_bits(x), f32::from_bits(y), &[]) == Some(true) => continue,
            (Some(_), Some(_)) => "value",
            (Some(_), None) => "missing",
            _ => "extra",
        };
        tally.add(format!("mem:{kind}:{}", tag()), format!("{at:#x} console {x:x?} ours {y:x?}"), 0);
    }
}

#[allow(clippy::too_many_arguments)]
fn registers_differ(r: &Ref, moved: &[Option<Ref>; 2], g: &group::Group, registers: &[(Reg, u32)], live: &BTreeSet<Reg>, on: &[usize], out: &mut Outcome, tally: &mut Tally) {
    let value = |r: &Ref, key: &Key, l: usize| match key {
        Key::S(n) => r.wave.sgpr[*n as usize],
        Key::V(n) => r.wave.vgpr[*n as usize][l],
        _ => u32::from(r.wave.scc),
    };
    for &l in on {
        // A pixel that has left (or been discarded) holds nothing any more.
        if r.wave.exec >> l & 1 == 0 {
            continue;
        }
        let marked = |k: &Key| [&r.taint, &r.masks].iter().any(|m| m.contains(k) || matches!(k, Key::V(n) if m.contains(&Key::Lane(*n, l as u8))));
        for (key, writer) in r.writer.iter().filter(|(k, _)| !marked(k)) {
            let reg = match key {
                Key::S(n) => Reg::S(*n),
                Key::V(n) => Reg::V(*n),
                Key::Scc => Reg::Scc,
                Key::Lane(..) => continue,
            };
            if !live.contains(&reg) || r.written.get(key).is_some_and(|e| e >> l & 1 == 0) {
                continue;
            }
            let Some((_, id)) = registers.iter().find(|x| x.0 == reg).filter(|x| g.stores[l].contains_key(&x.1)) else { continue };
            let Some(got) = g.vars[l].get(id).and_then(|v| match v {
                Val::Int(v) => Some(*v),
                Val::Bool(b) => Some(u32::from(*b)),
                Val::Float(f) => Some(f.to_bits()),
                _ => None,
            }) else { continue };
            out.channels += 1;
            let want = value(r, key, l);
            let own = moved.iter().map(|m| m.as_ref().map(|m| f32::from_bits(value(m, key, l)))).collect::<Vec<_>>();
            let halves = [0, 16].iter().all(|k| agrees(half_to_f32((want >> k) as u16), half_to_f32((got >> k) as u16), &[]) == Some(true));
            if want != got && !halves && !super::knobs::bool_mask(want, got) && agrees(f32::from_bits(want), f32::from_bits(got), &own).is_none() {
                let (a, b) = (f32::from_bits(want), f32::from_bits(got));
                tally.add(format!("reg:{writer} {reg:?}"), format!("lane {l}: console {want:#x} ({a}) ours {got:#x} ({b})"), l / HOST as usize);
            }
        }
    }
}
