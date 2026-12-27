//! Whole-workgroup differential: every invocation of one workgroup, on both
//! sides. The reference runs each console wave with its whole EXEC
//! (`Native::full`: cross-lane reads, DPP, swizzles, `s_barrier` across the
//! waves, LDS shared); the translated module runs on `sim::group` with host
//! subgroups of the host's wave width and real `OpGroupNonUniform*`
//! semantics. What is compared: every live register of every invocation
//! (the console lane's VGPR, its wave's SGPR), every store to memory, and a
//! mesh program's allocation counts, vertex positions and primitives.
//!
//! The one-invocation diff (`run.rs`) runs a lane with `exec = 1 << lane`, so
//! a value a console wave shares between its two host halves was never wrong
//! there. Here it is: a `v_readfirstlane` of the upper half, a ballot count, a
//! readlane past lane 31 answer per host subgroup.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::panic::{AssertUnwindSafe, catch_unwind};

use victory_isa_ref::{WAVE_LANES, Wave};
use victory_shader::gfx10::Instruction;
use victory_shader::io::{self, Input};
use victory_shader::ir::{self, Reg};
use victory_shader::native::{HwStage, NativeProgram, StageIo};

use super::fake::{Mem, Side};
use super::native::{Flow, Key, Native};
use super::run::{GUARD_HEADER, SimHooks, near, panic_text, same, setup, silence_panics};
use crate::emitter::reg_opt_meta::keeping_registers;
use crate::emitter::sim::{Val, group};

/// The outcome of one (program, seed) workgroup.
#[derive(Debug)]
pub enum WgVerdict {
    Match { invocations: usize, registers: usize, stores: usize },
    /// `(class, detail)`: class `kind:what`, detail names the host subgroups.
    Mismatch(Vec<(String, String)>),
    Skip(String),
}

/// One console wave of the reference, between barriers.
pub(super) struct WaveRun {
    wave: Wave,
    pc: usize,
    writer: BTreeMap<Key, &'static str>,
    taint: BTreeSet<Key>,
    masks: BTreeSet<Key>,
    written: BTreeMap<Key, u64>,
    pub(super) exports: Vec<(usize, u8, [Option<u32>; 4])>,
    sent: Option<u32>,
    state: u8,
}

const READY: u8 = 0;
const BARRIER: u8 = 1;
const DONE: u8 = 2;

/// Runs every wave of the workgroup to its end, waves taking turns between `s_barrier`s.
/// `edges` counts the back edges each wave takes, by `(wave, loop head offset)`: a loop's trips.
pub(super) fn native_group(
    list: &[Instruction],
    wave64: bool,
    waves: Vec<Wave>,
    mem: &mut Mem,
    pointers: &BTreeSet<Key>,
    edges: &mut BTreeMap<(usize, usize), u64>,
) -> Result<Vec<WaveRun>, String> {
    let at: HashMap<usize, usize> = list.iter().enumerate().map(|(i, x)| (x.offset, i)).collect();
    let mut runs: Vec<WaveRun> = waves
        .into_iter()
        .map(|wave| WaveRun { wave, pc: 0, writer: BTreeMap::new(), taint: pointers.clone(), masks: BTreeSet::new(), written: BTreeMap::new(), exports: Vec::new(), sent: None, state: READY })
        .collect();
    let mut n = Native::new(Wave::new(), wave64, 0, mem, BTreeSet::new());
    n.full = true;
    let limit = std::env::var("ARCHDIFF_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(60_000usize);
    // `ARCHDIFF_PCS=1`: every instruction each wave runs, with its exec mask.
    let pcs = std::env::var_os("ARCHDIFF_PCS").is_some();
    loop {
        for (w, r) in runs.iter_mut().enumerate().filter(|(_, r)| r.state == READY) {
            std::mem::swap(&mut n.wave, &mut r.wave);
            std::mem::swap(&mut n.writer, &mut r.writer);
            std::mem::swap(&mut n.taint, &mut r.taint);
            std::mem::swap(&mut n.mask_keys, &mut r.masks);
            std::mem::swap(&mut n.written_exec, &mut r.written);
            std::mem::swap(&mut n.exports, &mut r.exports);
            n.sent = r.sent;
            let mut steps = 0;
            let out = loop {
                steps += 1;
                if steps > limit {
                    break Err("bound: the native program does not stop".to_owned());
                }
                if list[r.pc].name().is_some_and(|n| n.starts_with("ds_")) {
                    REACHED.with_borrow_mut(|m| *m.entry(list[r.pc].offset).or_default() |= n.wave.exec);
                }
                if pcs {
                    // `ARCHDIFF_PCS_SGPR=<n>`: also the SGPR pair n, n+1 and SCC before the instruction.
                    let s = std::env::var("ARCHDIFF_PCS_SGPR").ok().and_then(|v| v.parse::<usize>().ok());
                    let pair = s.map(|s| format!(" s[{s}:{}] {:#x}:{:#x} scc {}", s + 1, n.wave.sgpr[s], n.wave.sgpr[s + 1], n.wave.scc));
                    // `ARCHDIFF_PCS_V=<n,n,..>`: those VGPRs of the first and last active lane.
                    let vs = std::env::var("ARCHDIFF_PCS_V").ok().map(|l| {
                        let (lo, hi) = (n.wave.exec.trailing_zeros() as usize, 63usize.saturating_sub(n.wave.exec.leading_zeros() as usize));
                        l.split(',').filter_map(|v| v.trim().parse::<usize>().ok()).map(|v| format!(" v{v}={:#x}/{:#x}", n.wave.vgpr[v][lo.min(63)], n.wave.vgpr[v][hi])).collect::<String>()
                    });
                    println!("    pc w{w} {:#06x} {} exec {:#x}{}{}", list[r.pc].offset, list[r.pc].name().unwrap_or("?"), n.wave.exec, pair.unwrap_or_default(), vs.unwrap_or_default());
                }
                match n.step(list, &at, r.pc) {
                    Ok(Flow::Next(p)) => {
                        if p <= r.pc {
                            *edges.entry((w, list[p].offset)).or_default() += 1;
                        }
                        r.pc = p
                    }
                    Ok(Flow::Barrier(p)) => {
                        r.pc = p;
                        r.state = BARRIER;
                        break Ok(());
                    }
                    Ok(Flow::End) => {
                        r.state = DONE;
                        break Ok(());
                    }
                    Err(e) => break Err(e),
                }
            };
            std::mem::swap(&mut n.wave, &mut r.wave);
            std::mem::swap(&mut n.writer, &mut r.writer);
            std::mem::swap(&mut n.taint, &mut r.taint);
            std::mem::swap(&mut n.mask_keys, &mut r.masks);
            std::mem::swap(&mut n.written_exec, &mut r.written);
            std::mem::swap(&mut n.exports, &mut r.exports);
            r.sent = n.sent;
            out?;
        }
        if runs.iter().all(|r| r.state == DONE) {
            return Ok(runs);
        }
        // An ended wave does not hold a barrier on the console.
        runs.iter_mut().filter(|r| r.state == BARRIER).for_each(|r| r.state = READY);
    }
}

/// The workgroup's threads `[x, y, z]`.
fn threads(program: &NativeProgram) -> Option<[u32; 3]> {
    match &program.io {
        StageIo::Cs(cs) => Some(cs.threads.map(|t| t.max(1))),
        StageIo::Ms(ms) => Some([ms.threads.max(1), 1, 1]),
        _ => None,
    }
}

thread_local! {
    // Exercise two guest wave32s in one physical subgroup.
    /// As `ARCHDIFF_PROD=1`: the module a run gets, compared by its stores alone (no register map).
    pub(super) static PROD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The reference's LDS instructions so far, by code offset, and the lanes that ran them.
    pub(super) static REACHED: std::cell::RefCell<BTreeMap<usize, u64>> = const { std::cell::RefCell::new(BTreeMap::new()) };
    pub(super) static WIDE_HOST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `program`'s workgroup for `seed` on a host of `host`-lane subgroups (32 or 64).
pub fn compare(program: &NativeProgram, seed: u64, host: u32, live: Option<&BTreeSet<Reg>>) -> WgVerdict {
    silence_panics();
    // `ARCHDIFF_SAME_MATH=1`: last bits of sine, cosine, `exp2` and `log2` are not a difference (`victory_isa_ref::host_math`).
    victory_isa_ref::host_math::set(std::env::var_os("ARCHDIFF_SAME_MATH").is_some());
    match super::float_env::scoped(program, || inner(program, seed, host, live)) {
        Ok(v) => v,
        Err(e) => WgVerdict::Skip(e),
    }
}

fn inner(program: &NativeProgram, seed: u64, host: u32, live: Option<&BTreeSet<Reg>>) -> Result<WgVerdict, String> {
    if !matches!(program.stage, HwStage::Cs | HwStage::Ms) {
        return Err("input: not a compute or mesh program".into());
    }
    let cap = std::env::var("ARCHDIFF_MAX_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(16000usize);
    if program.code.len() > cap {
        return Err(format!("bound: program over {cap} bytes"));
    }
    let t = threads(program).ok_or("input: no thread counts")?;
    let total = (t[0] * t[1] * t[2]) as usize;
    let max = std::env::var("ARCHDIFF_WG_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(256usize);
    if total > max {
        return Err(format!("bound: workgroup of {total} over {max}"));
    }
    let width = if program.wave64 { 64 } else { 32 };
    let list = victory_shader::gfx10::decode(&program.code).map_err(|e| format!("ref: decode {e}"))?;
    let p = ir::build(&program.patched_code(), program.wave64, program.vgprs).map_err(|e| format!("translate: ir {e}"))?;
    let io = io::raise(&p, program).map_err(|e| format!("translate: io {e}"))?;
    let s = setup(program, &p, &io, seed, 0)?;
    super::strides::declare(program, &s.windows);
    let mesh = program.stage == HwStage::Ms;
    let waves = console_waves(program, &p, &io, &s, t, total, width)?;
    let mut native_mem = Mem::new(seed, Side::Native, s.windows.clone());
    native_mem.shifted = mesh;
    // The code itself, for `s_getpc_b64`-relative constant tables (the translation reads
    // them from its own copy, `code_table.rs`).
    for (k, &byte) in program.code.iter().enumerate() {
        native_mem.poke(super::native::CODE_BASE + k as u64, 1, u64::from(byte));
    }
    super::wg_images::start();
    let runs = native_group(&list, program.wave64, waves, &mut native_mem, &s.pointers, &mut BTreeMap::new())?;
    compare_translated(program, &p, &s, seed, host, live, t, total, width, &runs, &native_mem)
}

/// The reference's waves: one console wave per `width` threads, inputs from `setup`.
pub(super) fn console_waves(
    program: &NativeProgram,
    p: &ir::Program,
    io: &io::Io,
    s: &super::run::Setup,
    t: [u32; 3],
    total: usize,
    width: usize,
) -> Result<Vec<Wave>, String> {
    let mesh = program.stage == HwStage::Ms;
    let mut waves = Vec::new();
    for w in 0..total.div_ceil(width) {
        let mut wave = s.wave.clone();
        let lanes = (total - w * width).min(width);
        for (reg, value) in &p.inputs {
            let Some((_, input)) = io.inputs.iter().find(|(v, _)| v == value) else { continue };
            for l in 0..lanes {
                let id = (w * width + l) as u32;
                let local = [id % t[0], id / t[0] % t[1], id / (t[0] * t[1])];
                let word = match input {
                    Input::ThreadIdInGroup(c) => local[*c as usize % 3],
                    Input::GroupId(c) => s.group[*c as usize % 3],
                    Input::MeshGroup if mesh => s.group[0].wrapping_mul(t[0]),
                    Input::MergedWaveInfo if mesh => t[0].clamp(1, 255) | (w as u32 & 0xf) << 24,
                    other => return Err(format!("input: {other:?}")),
                };
                match reg {
                    Reg::S(r) => wave.sgpr[*r as usize] = word,
                    Reg::V(r) => wave.vgpr[*r as usize][l] = word,
                    Reg::Scc => {}
                }
            }
        }
        wave.exec = if lanes >= 64 { u64::MAX } else { (1u64 << lanes) - 1 };
        waves.push(wave);
    }
    Ok(waves)
}

type Translated = (Vec<u8>, Vec<(Reg, u32)>);

thread_local! {
    /// The last translation, keyed by code and host wave: `capture_ref` compares many workgroups of one program.
    static MEMO: std::cell::RefCell<Option<(Vec<u8>, u32, Translated)>> = const { std::cell::RefCell::new(None) };
    /// Off by default: tests that flip a translator switch between two runs of one program want two translations.
    pub(super) static MEMO_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// With [`MEMO_ON`]: the bytes the last translated workgroup stored (`capture_ref` feeds a chain with them).
    pub(super) static LAST_STORES: std::cell::RefCell<BTreeMap<u64, u8>> = const { std::cell::RefCell::new(BTreeMap::new()) };
}

/// `program` translated at host wave `host` (the last one is kept).
fn translate_memo(program: &NativeProgram, host: u32) -> Result<Translated, String> {
    let on = MEMO_ON.with(std::cell::Cell::get);
    if let Some(t) = MEMO.with(|m| m.borrow().as_ref().filter(|m| on && m.0 == program.code && m.1 == host).map(|m| m.2.clone())) {
        return Ok(t);
    }
    let translated = victory_shader::emit::with_host_max_wave(host, || {
        catch_unwind(AssertUnwindSafe(|| {
            // The register probe forces structured execution. In particular it
            // cannot observe races in the barrier state machine used at runtime.
            if PROD.get() || std::env::var_os("ARCHDIFF_PROD").is_some() {
                crate::driver::translate_program(program).map(|t| (t.spirv, Vec::new()))
            } else {
                keeping_registers(|| crate::driver::translate_with_registers(program))
            }
        }))
    });
    let t = translated
        .map_err(|p| format!("translate: panic {}", panic_text(p)))?
        .map_err(|e| format!("translate: {}", e.to_string().chars().take(240).collect::<String>()))?;
    MEMO.with(|m| *m.borrow_mut() = Some((program.code.clone(), host, t.clone())));
    Ok(t)
}

/// [`compare_once`], and what the simulator says of reads before any store settled by a second run: a register no
/// lane wrote yet is read for a value nothing uses (the high half of a root pointer, the old texel a masked lane keeps),
/// on the console too. Random bits there must not reach memory or an image, or the notes stand.
#[allow(clippy::too_many_arguments)]
pub(super) fn compare_translated(
    program: &NativeProgram,
    p: &ir::Program,
    s: &super::run::Setup,
    seed: u64,
    host: u32,
    live: Option<&BTreeSet<Reg>>,
    t: [u32; 3],
    total: usize,
    width: usize,
    runs: &[WaveRun],
    native_mem: &Mem,
) -> Result<WgVerdict, String> {
    let once = |live| compare_once(program, p, s, seed, host, live, t, total, width, runs, native_mem);
    // So is a shuffle or a broadcast from a lane that is not active.
    let unset = |c: &str| c.starts_with("ub:undefined: %") || c.starts_with("ub:shuffle");
    match once(live)? {
        WgVerdict::Mismatch(classes) if classes.iter().all(|c| unset(&c.0)) => {
            let none = BTreeSet::new();
            let stores = |v| matches!(v, WgVerdict::Mismatch(c) if c.iter().any(|c| !unset(&c.0)));
            for poison in [0x5eed, 0xdead_beef] {
                if stores(crate::emitter::sim::with_poison(poison, || once(Some(&none)))?) {
                    return Ok(WgVerdict::Mismatch(classes));
                }
            }
            Ok(WgVerdict::Match { invocations: total, registers: 0, stores: native_mem.log.len() })
        }
        WgVerdict::Mismatch(mut classes) => {
            // Beside a real difference they say nothing yet.
            classes.sort_by_key(|c| unset(&c.0));
            Ok(WgVerdict::Mismatch(classes))
        }
        v => Ok(v),
    }
}

/// The translation of `program`, as one workgroup of host subgroups, against the reference's
/// `runs` and `native_mem`.
#[allow(clippy::too_many_arguments)]
fn compare_once(
    program: &NativeProgram,
    p: &ir::Program,
    s: &super::run::Setup,
    seed: u64,
    host: u32,
    live: Option<&BTreeSet<Reg>>,
    t: [u32; 3],
    total: usize,
    width: usize,
    runs: &[WaveRun],
    native_mem: &Mem,
) -> Result<WgVerdict, String> {
    let mesh = program.stage == HwStage::Ms;
    // The translation, as one workgroup of host subgroups.
    let (module, registers) = translate_memo(program, host)?;
    if let Ok(dir) = std::env::var("ARCHDIFF_DUMP") {
        // The module size is in the name: the divergence search cuts the program, and a cut
        // must not overwrite the whole program's module.
        let _ = std::fs::write(format!("{dir}/wg-{host}-{}-{}.spv", program.code.len(), module.len()), &module);
    }
    let subgroup = if WIDE_HOST.get() { host } else { host.min(width as u32) };
    let invocations: Vec<Vec<(u32, Val)>> = (0..total as u32).map(|i| group::builtins(i, t, s.group, subgroup)).collect();
    let mut hooks = SimHooks { mem: Mem::new(seed, Side::Stamped, s.windows.clone()), block: s.block.clone(), lane: 0, sync: None };
    hooks.block[62] = GUARD_HEADER;
    hooks.mem.shifted = mesh;
    hooks.mem.install_guard(GUARD_HEADER);
    // `ARCHDIFF_POISON=<seed>`: variables read before any store hold random bits per host subgroup.
    let poison: Option<u64> = std::env::var("ARCHDIFF_POISON").ok().and_then(|v| v.parse().ok());
    let g = catch_unwind(AssertUnwindSafe(|| match poison {
        Some(s) => crate::emitter::sim::with_poison(s, || group::run_group(&module, &invocations, subgroup, super::wg_ab::sched_unit(width.max(subgroup as usize)), &mut hooks)),
        None => group::run_group(&module, &invocations, subgroup, super::wg_ab::sched_unit(width.max(subgroup as usize)), &mut hooks),
    }))
        .map_err(|p| format!("sim: {}", panic_text(p)))?;

    let mut out = Tally::default();
    // `ARCHDIFF_NO_UB=1`: registers only (a pixel program run as compute reads its system values unset).
    for note in g.notes.iter().filter(|_| std::env::var_os("ARCHDIFF_NO_UB").is_none()) {
        out.add(format!("ub:{}", note.split(" (").next().unwrap_or(note)), note.clone(), 0);
    }
    // Registers, per invocation.
    let by_reg: BTreeMap<Reg, u32> = registers.iter().map(|(r, id)| (*r, *id)).collect();
    let mut compared = 0;
    // `ARCHDIFF_SHOW=1`: invocation 0's live registers, native and translated, and why one is skipped.
    if std::env::var_os("ARCHDIFF_SHOW").is_some()
        && let (Some(live), Some(vars)) = (live, g.vars.first())
    {
        let r = &runs[0];
        for reg in live {
            let key = match reg {
                Reg::S(n) => Key::S(*n),
                Reg::V(n) => Key::V(*n),
                Reg::Scc => Key::Scc,
            };
            let want = match reg {
                Reg::S(n) => r.wave.sgpr[*n as usize],
                Reg::V(n) => r.wave.vgpr[*n as usize][0],
                Reg::Scc => u32::from(r.wave.scc),
            };
            let id = by_reg.get(reg);
            let got = id.and_then(|id| vars.get(id)).map(|v| match v {
                Val::Int(v) => *v,
                Val::Bool(b) => u32::from(*b),
                Val::Float(f) => f.to_bits(),
                _ => 0,
            });
            println!(
                "    show {reg:?}: native {want:#010x} (writer {:?}, tainted {}, mask {}, exec at write {:x?}) translated {got:x?} (stores {:?})",
                r.writer.get(&key),
                r.taint.contains(&key),
                r.masks.contains(&key),
                r.written.get(&key),
                id.and_then(|id| g.stores[0].get(id))
            );
        }
    }
    let static_stores: BTreeMap<u32, usize> = victory_spirv::parse::parse(&module)
        .map(|code| {
            let mut m = BTreeMap::new();
            for i in code {
                if i.op == 62
                    && let Some(&ptr) = i.operands().first()
                {
                    *m.entry(ptr).or_insert(0) += 1;
                }
            }
            m
        })
        .unwrap_or_default();
    for (k, vars) in g.vars.iter().enumerate() {
        let (r, lane) = (&runs[k / width], k % width);
        let sg = k / subgroup as usize;
        let marked = |k: &Key| [&r.taint, &r.masks].iter().any(|m| m.contains(k) || matches!(k, Key::V(n) if m.contains(&Key::Lane(*n, lane as u8))));
        for (key, writer) in r.writer.iter().filter(|(k, _)| !marked(k)) {
            let (reg, want) = match key {
                Key::S(n) => (Reg::S(*n), r.wave.sgpr[*n as usize]),
                Key::V(n) => (Reg::V(*n), r.wave.vgpr[*n as usize][lane]),
                Key::Scc => (Reg::Scc, u32::from(r.wave.scc)),
                Key::Lane(..) => continue,
            };
            if live.is_some_and(|l| !l.contains(&reg)) {
                continue;
            }
            if !matches!(key, Key::V(_)) && r.written.get(key).is_some_and(|e| e >> lane & 1 == 0) {
                continue;
            }
            let seeded = p.inputs.iter().any(|(r, _)| *r == reg);
            let threshold = if seeded {
                let single_fused = by_reg.get(&reg).is_some_and(|id| static_stores.get(id).copied().unwrap_or(0) == 1)
                    && r.written.get(key).is_some_and(|e| e >> lane & 1 != 0);
                if single_fused { 1 } else { 2 }
            } else {
                1
            };
            let Some(id) = by_reg.get(&reg).filter(|id| g.stores[k].get(id).copied().unwrap_or(0) >= threshold) else { continue };
            let got = match vars.get(id) {
                Some(Val::Int(v)) => *v,
                Some(Val::Bool(b)) => u32::from(*b),
                Some(Val::Float(f)) => f.to_bits(),
                _ => continue,
            };
            compared += 1;
            // `ARCHDIFF_IGNORE=S80,V12`: registers whose difference is already explained.
            let ignored = std::env::var("ARCHDIFF_IGNORE").is_ok_and(|v| v.split(',').any(|x| x == format!("{reg:?}").replace(['(', ')'], "")));
            // `ARCHDIFF_NEAR=1`: floats equal up to `near` (the reference flushes denormals).
            let near_ok = std::env::var_os("ARCHDIFF_NEAR").is_some() && near(want, got)
                || matches!(reg, Reg::S(_)) && super::knobs::bool_mask(want, got);
            if !same(want, got) && !ignored && !near_ok {
                out.add(format!("reg:{writer} {reg:?}"), format!("inv {k} (lane {lane}) native {want:#x} translated {got:#x}"), sg);
            }
        }
    }
    let texels = super::wg_images::compare(&mut out);
    // Memory.
    let (a, b) = (native_mem.stored(), hooks.mem.stored());
    if MEMO_ON.with(std::cell::Cell::get) {
        LAST_STORES.with(|l| l.borrow_mut().clone_from(&b));
    }
    for addr in a.keys().chain(b.keys()).collect::<BTreeSet<_>>() {
        let (x, y) = (a.get(addr), b.get(addr));
        if x != y {
            let tag = native_mem.log.iter().rev().find(|l| (l.0..l.0 + u64::from(l.1)).contains(addr)).map_or("", |l| l.3);
            let kind = match (x, y) {
                (Some(_), None) => "missing",
                (None, Some(_)) => "extra",
                _ => "value",
            };
            // `ARCHDIFF_ALL_MEM=1`: every differing byte, not one example per class.
            if std::env::var_os("ARCHDIFF_ALL_MEM").is_some() {
                println!("    mem {kind} {tag} {addr:#x} native {x:x?} translated {y:x?}");
            }
            out.add(format!("mem:{kind}:{tag}"), format!("{addr:#x} native {x:x?} translated {y:x?}"), 0);
        }
    }
    if mesh {
        mesh_outputs(&runs, &g, width, subgroup as usize, &mut out);
    }
    Ok(if out.classes.is_empty() {
        WgVerdict::Match { invocations: total, registers: compared, stores: native_mem.log.len() + texels }
    } else {
        WgVerdict::Mismatch(out.finish())
    })
}

/// Mismatches grouped by class: how many in each host subgroup, and one example.
#[derive(Default)]
pub(super) struct Tally {
    classes: BTreeMap<String, (BTreeMap<usize, usize>, String)>,
}

impl Tally {
    pub(super) fn add(&mut self, class: String, detail: String, sg: usize) {
        let e = self.classes.entry(class).or_insert_with(|| (BTreeMap::new(), detail));
        *e.0.entry(sg).or_default() += 1;
    }

    fn finish(self) -> Vec<(String, String)> {
        self.classes
            .into_iter()
            .map(|(c, (by, ex))| {
                let sgs: Vec<String> = by.iter().map(|(s, n)| format!("sg{s}:{n}")).collect();
                (c, format!("[{}] e.g. {ex}", sgs.join(" ")))
            })
            .collect()
    }
}

/// Allocation counts, positions and primitives of a mesh workgroup.
fn mesh_outputs(runs: &[WaveRun], g: &group::Group, width: usize, subgroup: usize, out: &mut Tally) {
    let sent: Vec<u32> = runs.iter().filter_map(|r| r.sent).collect();
    let Some(&m0) = sent.first() else { return };
    let (nv, np) = ((m0 & 0xfff) as usize, (m0 >> 12 & 0xfff) as usize);
    for (k, c) in g.mesh.iter().enumerate() {
        if *c != Some((nv as u32, np as u32)) {
            out.add("mesh:counts".into(), format!("inv {k}: native ({nv}, {np}) translated {c:?}"), k / subgroup);
        }
    }
    // Native exports by thread: the last of each target.
    let mut pos: HashMap<usize, [Option<u32>; 4]> = HashMap::new();
    let mut prim: HashMap<usize, u32> = HashMap::new();
    for (w, r) in runs.iter().enumerate() {
        for (lane, target, ch) in &r.exports {
            match target {
                12 => {
                    pos.insert(w * width + lane, *ch);
                }
                20 => {
                    prim.insert(w * width + lane, ch[0].unwrap_or(0));
                }
                _ => {}
            }
        }
    }
    if std::env::var_os("ARCHDIFF_WG_VERBOSE").is_some() {
        eprintln!("mesh outputs: native counts ({nv}, {np}), {} native position exports, {} primitive exports, {} waves sent", pos.len(), prim.len(), sent.len());
    }
    let prim_var = g.builtins.iter().find(|b| b.1 == 5296).and_then(|b| g.shared.get(&b.0));
    let vert_var = g.shared.values().find(|v| matches!(v, Val::Comp(items) if items.first().is_some_and(is_vertex_block)));
    if let Some(Val::Comp(verts)) = vert_var {
        for t in 0..nv.min(verts.len()) {
            let Some(want) = pos.get(&t) else { continue };
            let got = match &verts[t] {
                Val::Comp(m) => vec4_bits(&m[0]),
                _ => None,
            };
            let ok = got.is_some_and(|g| want.iter().zip(g).all(|(w, g)| w.is_none_or(|w| near(w, g))));
            if !ok {
                out.add("mesh:position".into(), format!("vertex {t}: native {want:x?} translated {got:x?}"), t / subgroup);
            }
        }
    }
    if let Some(Val::Comp(tris)) = prim_var {
        let written_limit = nv.min(g.mesh.len()).min(128) as u32;
        for t in 0..np.min(tris.len()) {
            let Some(&raw) = prim.get(&t) else { continue };
            let indices = [0, 10, 20].map(|shift| (raw >> shift) & 0x1ffu32);
            let want = if raw >> 31 != 0 || indices.iter().any(|&i| i >= written_limit) { [0; 3] } else { indices };
            let got: Vec<u32> = match &tris[t] {
                Val::Comp(c) => c.iter().map(|x| if let Val::Int(i) = x { *i } else { u32::MAX }).collect(),
                _ => vec![],
            };
            if got != want {
                out.add("mesh:primitive".into(), format!("prim {t}: native {want:?} (raw {raw:#x}) translated {got:?}"), t / subgroup);
            }
        }
    }
}

fn is_vertex_block(v: &Val) -> bool {
    matches!(v, Val::Comp(m) if m.first().is_some_and(|p| vec4_bits(p).is_some()))
}

fn vec4_bits(v: &Val) -> Option<[u32; 4]> {
    let Val::Comp(c) = v else { return None };
    let f = |x: &Val| match x {
        Val::Float(f) => Some(f.to_bits()),
        _ => None,
    };
    match c.as_slice() {
        [a, b, c, d] => Some([f(a)?, f(b)?, f(c)?, f(d)?]),
        _ => None,
    }
}

const _: usize = WAVE_LANES;

/// Classes a 32-lane host shows that a 64-lane host of the same program and seed
/// does not: what splitting the console wave in two costs, apart from every
/// difference the translation has anyway (denormals, unmodelled ops).
pub fn split_only(program: &NativeProgram, seed: u64, live: Option<&BTreeSet<Reg>>) -> WgVerdict {
    let narrow = compare(program, seed, 32, live);
    let WgVerdict::Mismatch(m) = narrow else { return narrow };
    let wide: BTreeSet<String> = match compare(program, seed, 64, live) {
        WgVerdict::Mismatch(w) => w.into_iter().map(|c| c.0).collect(),
        WgVerdict::Skip(why) => return WgVerdict::Skip(format!("wide: {why}")),
        WgVerdict::Match { .. } => BTreeSet::new(),
    };
    let only: Vec<(String, String)> = m.into_iter().filter(|c| !wide.contains(&c.0)).collect();
    if only.is_empty() { WgVerdict::Match { invocations: 0, registers: 0, stores: 0 } } else { WgVerdict::Mismatch(only) }
}
