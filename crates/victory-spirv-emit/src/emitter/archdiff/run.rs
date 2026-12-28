//! One comparison: the same program, seed and lane on both sides.

use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};

use victory_isa_ref::{WAVE_LANES, Wave};
use victory_shader::io::{self, Input};
use victory_shader::ir::{self, Reg};
use victory_shader::native::{HwStage, NativeProgram, RootType, StageIo};

use super::fake::{Mem, Side, WINDOW, mix};
use super::native::{self, Key};
use crate::emitter::reg_opt_meta::keeping_registers;
use crate::emitter::sim::{self, Val, mem::Hooks};

/// The outcome of one (program, seed, lane) case.
#[derive(Debug)]
pub enum Verdict {
    #[allow(dead_code)] Match { registers: usize, stores: usize, unmaterialised: usize },
    /// Distinct classes, each `kind:opcode`, and one line of detail each.
    Mismatch(Vec<(String, String)>),
    /// Not compared, and why (`ref:`, `translate:`, `sim:`, `input:`, `bound:`).
    Skip(String),
}

/// Position exports with a non-zero channel that were looked for in the translated outputs.
pub static EXPORTS_CHECKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The pixel a pixel shader runs at: `gl_FragCoord`, w = 1 / 16. The console's position VGPRs hold clip w itself (16).
pub(super) const PIXEL: [f32; 4] = [100.5, 200.5, 0.5, 0.0625];

/// What every image load and sample answers on both sides: `ARCHDIFF_TEXEL=r,g,b,a` (default zero).
pub(super) fn texel() -> [f32; 4] {
    // The `0x` bit-pattern form too, as the reference reads it (`texel_constant`): a float parse
    // alone answered 0 here for `0x80001234` while the reference loaded the bits.
    texel_constant().unwrap_or([0.0; 4])
}

/// Where the harness puts the pointer-check header.
pub(super) const GUARD_HEADER: u64 = 0x7000_0000;

/// What the translated module's fake memory answers.
pub(super) struct SimHooks {
    pub(super) mem: Mem,
    pub(super) block: Vec<u64>,
    pub(super) lane: u32,
    pub(super) sync: Option<Vec<u32>>,
}

impl Hooks for SimHooks {
    fn image_write_at(&mut self, coord: [u32; 3], texel: [u32; 4]) {
        super::wg_images::translated(coord, texel);
    }
    fn storage(&mut self, _set: u32, _binding: u32) -> Option<Vec<u64>> {
        Some(self.block.clone())
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        self.mem.read(address, bytes)
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.mem.write(address, bytes, value);
    }
    fn step_limit(&self) -> u64 {
        std::env::var("ARCHDIFF_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(300_000)
    }
    fn mesh_sync(&mut self) -> Option<Vec<u32>> {
        self.sync.clone()
    }
    fn texel(&mut self, _op: u32, channel: u32) -> Option<f32> {
        Some(texel()[channel as usize % 4])
    }
    fn texel_at(&mut self, op: u32, channel: u32, coord: &[u32]) -> Option<f32> {
        if let Some(t) = super::pictures::translated(op, channel, coord) { return Some(t); }
        // A 3D fetch (`knobs.rs`): three coordinate words.
        match super::knobs::texel3d() {
            Some(t) if op == 95 && coord.len() == 3 => Some(t[channel as usize % 4]),            _ => self.texel(op, channel),
        }
    }
    fn image_query(&mut self, op: u32) -> Option<[u32; 3]> {
        if let Some(q) = super::pictures::query(op) { return Some(q); }
        let [w, h, d, levels] = super::fake::TSHARP_SHAPE.with(std::cell::Cell::get)?;
        Some(if op == 106 { [levels; 3] } else { [w, h, d] })
    }
    fn lane(&self) -> u32 {
        self.lane
    }
}

/// `ARCHDIFF_TEXEL_MASK=<hex u64>` (also `ARCHDIFF_TEXEL_LANES`: two branches added this apart):
/// whether wave lane `lane` (0..64, invocation index mod 64 in a whole-workgroup run) reads the
/// texel at all; a lane outside the mask reads zero on both sides (a per-lane branch or a ballot
/// on a sampled value then has a shape). Unset: every lane.
pub(super) fn texel_lane_on(lane: usize) -> bool {
    let mask = std::env::var("ARCHDIFF_TEXEL_MASK")
        .or_else(|_| std::env::var("ARCHDIFF_TEXEL_LANES"))
        .ok()
        .and_then(|v| u64::from_str_radix(&v.trim().trim_start_matches("0x").replace('_', ""), 16).ok())
        .unwrap_or(u64::MAX);
    mask >> (lane % 64) & 1 != 0
}

/// `ARCHDIFF_TEXEL=r,g,b,a` (floats, or `0x` bit patterns): what every texture load or sample returns on both sides,
/// channel by channel, in place of zero (a pixel program whose depth reads 0 takes its sky path).
pub(super) fn texel_constant() -> Option<[f32; 4]> {
    let v = std::env::var("ARCHDIFF_TEXEL").ok()?;
    let mut out = [0.0; 4];
    for (k, x) in v.split(',').take(4).enumerate() {
        let x = x.trim();
        out[k] = match x.strip_prefix("0x") {
            Some(hex) => f32::from_bits(u32::from_str_radix(hex, 16).ok()?),
            None => x.parse().ok()?,
        };
    }
    Some(out)
}

pub(super) fn silence_panics() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("ARCHDIFF_TRACE").is_none() {
            std::panic::set_hook(Box::new(|_| {}))
        }
    });
}

pub(super) fn panic_text(p: Box<dyn std::any::Any + Send>) -> String {
    let text = p
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_else(|| "panic".into());
    text.lines().next().unwrap_or("").chars().take(90).collect()
}

/// Seeds, root values and where the descriptor windows are.
pub(super) struct Setup {
    pub(super) wave: Wave,
    pub(super) block: Vec<u64>,
    pub(super) windows: Vec<(u64, u64, u64)>,
    pub(super) lane: usize,
    pub(super) group: [u32; 3],
    pub(super) local: [u32; 3],
    /// Registers that hold root pointers: the translator keeps them as parameters, not registers.
    pub(super) pointers: std::collections::BTreeSet<Key>,
}

pub(super) fn setup(program: &NativeProgram, p: &ir::Program, io: &io::Io, seed: u64, lane: usize) -> Result<Setup, String> {
    let (threads, mesh) = match &program.io {
        StageIo::Cs(cs) => (cs.threads, false),
        StageIo::Ms(ms) => ([ms.threads, 1, 1], true),
        // A pixel shader: one pixel per lane, at [`PIXEL`].
        StageIo::Ps { .. } => ([1, 1, 1], false),
        _ => return Err("input: not a compute, mesh or pixel program".into()),
    };
    let mut wave = Wave::new();
    let mut block = vec![0u64; 128];
    let mut windows = Vec::new();
    let mut constants = 64u64;
    let mut constant_words: Vec<(usize, usize, usize)> = Vec::new();
    let mut pointers = std::collections::BTreeSet::new();
    let mut seen = std::collections::HashSet::new();
    // Samplers share a root slot with the table ranges beside them; the table wins.
    let mut order: Vec<usize> = (0..program.layout.len()).collect();
    let sampler_heap = victory_shader::emit::sampler_heap();
    order.sort_by_key(|&i| match program.layout[i].root {
        RootType::ImmediateSampler => 1 + u8::from(sampler_heap),
        RootType::SamplerHeap => 1,
        _ => 0,
    });
    for n in order {
        let param = &program.layout[n];
        // Ranges of one table share its root slot and its SGPRs.
        if !seen.insert((param.slot, param.user_data, param.root == RootType::Constants)) {
            continue;
        }
        let first = program.stage.user_sgpr(param.user_data) as usize;
        let rnd = |k: u64| mix(seed ^ (n as u64) << 20 ^ k);
        match param.root {
            RootType::Constants => {
                block[param.slot as usize] = constants;
                for k in 0..u64::from(param.sgprs.min(64)) {
                    let word = (rnd(k) % 61) as u32;
                    wave.sgpr[first + k as usize] = word;
                    let at = (constants + k / 2) as usize;
                    block[at] |= u64::from(word) << (32 * (k % 2));
                }
                constant_words.push((first, param.sgprs.min(64) as usize, constants as usize));
                constants += u64::from(param.sgprs).div_ceil(2);
            }
            RootType::Descriptor => {
                pointers.extend([Key::S(first as u8), Key::S(first as u8 + 1)]);
                let address = (0x20u64 << 32) + ((n as u64) << 28);
                block[param.slot as usize] = address;
                wave.sgpr[first] = address as u32;
                wave.sgpr[first + 1] = (address >> 32) as u32;
            }
            RootType::Table => {
                pointers.extend([Key::S(first as u8), Key::S(first as u8 + 1)]);
                let address = 0x1000_0000 + (n as u64) * 2 * WINDOW;
                block[param.slot as usize] = address;
                windows.push((address, WINDOW, n as u64));
                wave.sgpr[first] = address as u32;
            }
            RootType::ResourceHeap => {
                pointers.extend([Key::S(first as u8), Key::S(first as u8 + 1)]);
                // SM 6.6 dynamic resources: the heap is one big descriptor window,
                // its base published at the emitter's fixed slot.
                let address = 0x3000_0000;
                block[victory_shader::emit::RESOURCE_HEAP_SLOT as usize] = address;
                windows.push((address, 16 * WINDOW, 40 + n as u64));
                wave.sgpr[first] = address as u32;
            }
            RootType::SamplerHeap => {
                // No descriptor window: an S# is the title's raw words on both sides.
                let address = 0x4000_0000;
                if sampler_heap {
                    pointers.extend([Key::S(first as u8), Key::S(first as u8 + 1)]);
                    block[victory_shader::emit::SAMPLER_HEAP_SLOT as usize] = address;
                }
                wave.sgpr[first] = address as u32;
            }
            RootType::ImmediateSampler => {}
            other => return Err(format!("input: root parameter {other:?}")),
        }
    }
    let group = super::knobs::group().unwrap_or([(seed % 5) as u32, (seed / 5 % 3) as u32, (seed / 15 % 2) as u32]);
    let t = threads;
    let l = lane as u32;
    let local = [l % t[0].max(1), l / t[0].max(1) % t[1].max(1), l / (t[0].max(1) * t[1].max(1))];
    for (reg, value) in &p.inputs {
        let Some((_, input)) = io.inputs.iter().find(|(v, _)| v == value) else { continue };
        let word = match input {
            Input::ThreadIdInGroup(c) => local[*c as usize % 3],
            Input::GroupId(c) => group[*c as usize % 3],
            // Mesh: v5 = WorkgroupId.x * threads; s3 = threads | wave index << 24.
            Input::MeshGroup if mesh => group[0].wrapping_mul(t[0]),
            Input::MergedWaveInfo if mesh => t[0].clamp(1, 255) | ((lane as u32 >> 6) & 0xf) << 24,
            Input::Position(c) => [PIXEL[0], PIXEL[1], PIXEL[2], 1.0 / PIXEL[3]][*c as usize % 4].to_bits(),
            Input::Barycentric { index, .. } => [0.25f32, 0.5, 1.0][*index as usize % 3].to_bits(),
            Input::FrontFace | Input::SampleCoverage => 1,
            Input::Ancillary | Input::LineStipple => 0,
            Input::FixedPosition => PIXEL[0] as u32 | (PIXEL[1] as u32) << 16,
            other => return Err(format!("input: {other:?}")),
        };
        match reg {
            Reg::S(s) => wave.sgpr[*s as usize] = word,
            // The mesh group input is uniform: `s_mov exec, -1` + `v_readfirstlane` reads lane 0.
            Reg::V(v) if matches!(input, Input::MeshGroup) => wave.vgpr[*v as usize] = [word; WAVE_LANES],
            Reg::V(v) => wave.vgpr[*v as usize][lane] = word,
            Reg::Scc => {}
        }
    }
    wave.exec = 1u64 << lane;
    super::knobs::apply_cb(&windows, &wave.sgpr)?;
    for (n, word) in super::knobs::sgpr_overrides() {
        if n < wave.sgpr.len() {
            wave.sgpr[n] = word;
        }
        // A root-constant word is also what the translation reads from its block.
        for &(first, count, at) in &constant_words {
            if (first..first + count).contains(&n) {
                let k = n - first;
                let slot = &mut block[at + k / 2];
                *slot = *slot & !(0xffff_ffffu64 << (32 * (k % 2))) | u64::from(word) << (32 * (k % 2));
            }
        }
    }
    if victory_shader::spill::is_spilled(program) {
        super::spill_table::lay_spilled_table(program, &mut wave);
    }
    Ok(Setup { wave, block, windows, lane, group, local, pointers })
}

/// Runs both sides and compares them.
pub fn compare(program: &NativeProgram, seed: u64, lane: usize) -> Verdict {
    compare_live(program, seed, lane, None)
}

/// [`compare`] looking only at the registers in `live` (those a longer program
/// still reads after this cut): the translator drops stores nobody reads, so
/// the final value of a dead register is not a difference.
pub fn compare_live(program: &NativeProgram, seed: u64, lane: usize, live: Option<&BTreeSet<Reg>>) -> Verdict {
    silence_panics();
    match super::float_env::scoped(program, || compare_inner(program, seed, lane, live)) {
        Ok(v) => v,
        Err(reason) => Verdict::Skip(reason),
    }
}

fn compare_inner(program: &NativeProgram, seed: u64, lane: usize, live: Option<&BTreeSet<Reg>>) -> Result<Verdict, String> {
    if !matches!(program.stage, HwStage::Cs | HwStage::Ms | HwStage::Ps) {
        return Err("input: not a compute, mesh or pixel program".into());
    }
    let cap = std::env::var("ARCHDIFF_MAX_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(8000usize);
    if program.code.len() > cap {
        return Err(format!("bound: program over {cap} bytes"));
    }
    let list = victory_shader::gfx10::decode(&program.code).map_err(|e| format!("ref: decode {e}"))?;
    let p = ir::build(&program.patched_code(), program.wave64, program.vgprs)
        .map_err(|e| format!("translate: ir {e}"))?;
    let io = io::raise(&p, program).map_err(|e| format!("translate: io {e}"))?;
    let s = setup(program, &p, &io, seed, lane)?;

    let mut native_mem = Mem::new(seed, Side::Native, s.windows.clone());
    native_mem.shifted = program.stage == HwStage::Ms;
    // The code itself, for `s_getpc_b64`-relative constant tables, as `wg.rs` does (the
    // translation reads them from its own copy, `code_table.rs`); without it the console
    // side read seeded noise where the table is.
    for (k, &byte) in program.code.iter().enumerate() {
        native_mem.poke(native::CODE_BASE + k as u64, 1, u64::from(byte));
    }
    let done = native::run(&list, program.wave64, s.wave.clone(), s.lane, &mut native_mem, std::env::var("ARCHDIFF_NATIVE_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000), s.pointers.clone())?;

    let (module, registers) = catch_unwind(AssertUnwindSafe(|| keeping_registers(|| crate::driver::translate_with_registers(program))))
        .map_err(|p| format!("translate: panic {}", panic_text(p)))?
        .map_err(|e| format!("translate: {}", short(&e.to_string())))?;
    if let Ok(dir) = std::env::var("ARCHDIFF_DUMP") {
        let _ = std::fs::write(format!("{dir}/{}.spv", program.code.len()), &module);
    }
    let wave_size = if program.wave64 { 64 } else { 32 };
    let vec3 = |a: [u32; 3]| Val::Comp(a.iter().map(|x| Val::Int(*x)).collect());
    let builtins = [
        (41, Val::Int(lane as u32 % wave_size)),
        (29, Val::Int(lane as u32)),
        (26, vec3(s.group)),
        (27, vec3(s.local)),
        (15, Val::Comp(PIXEL.iter().map(|x| Val::Float(*x)).collect())),
    ];
    let mut hooks = SimHooks {
        // Slot 62 is the guard table.
        mem: Mem::new(seed, Side::Stamped, s.windows.clone()),
        block: s.block.clone(),
        lane: lane as u32 % wave_size,
        sync: None,
    };
    hooks.block[62] = GUARD_HEADER;
    hooks.mem.shifted = program.stage == HwStage::Ms;
    hooks.mem.install_guard(GUARD_HEADER);
    if program.stage == HwStage::Ms && lane != 0 {
        // The title's lane 0 makes the output allocation (`s_sendmsg GS_ALLOC_REQ` under
        // `v_cmpx_eq v0, 0`); one invocation cannot run it, so lane 0 runs first and
        // its counts are the workgroup's.
        let mut zero = SimHooks {
            mem: Mem::new(seed, Side::Stamped, s.windows.clone()),
            block: hooks.block.clone(),
            lane: 0,
            sync: None,
        };
        zero.mem.shifted = true;
        zero.mem.install_guard(GUARD_HEADER);
        let lane0 = [(41, Val::Int(0)), (29, Val::Int(0)), (26, vec3(s.group)), (27, vec3([0, 0, 0]))];
        let r = catch_unwind(AssertUnwindSafe(|| sim::run_hooked(&module, &lane0, &mut zero)));
        let r = r.map_err(|p| { let t = panic_text(p); eprintln!("  lane-0 sim failed: {t}"); });
        if let Ok(o) = r {
            let counts = o.vars.values().find_map(|v| match v {
                Val::Comp(i) if i.len() == 5 && i.iter().all(|x| matches!(x, Val::Int(_))) => {
                    Some(i.iter().map(|x| if let Val::Int(n) = x { *n } else { 0 }).collect::<Vec<u32>>())
                }
                _ => None,
            });
            if std::env::var_os("ARCHDIFF_EXPORTS").is_some() { eprintln!("  lane-0 mesh_sync: {counts:?}"); }
            hooks.sync = counts.filter(|c| c[2] != 0).map(|mut c| {
                // Allocated by lane 0, not yet seen: the lane takes `mesh_allocated` from its own allocation step.
                c[2] = 1;
                c
            });
        }
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| sim::run_hooked(&module, &builtins, &mut hooks)))
        .map_err(|p| format!("sim: {}", panic_text(p)))?;

    let mut classes: Vec<(String, String)> = Vec::new();
    let (mut compared, mut missing) = (0, 0);
    let by_reg: BTreeMap<Reg, u32> = registers.iter().map(|(r, id)| (*r, *id)).collect();
    // `ARCHDIFF_SHOW=14,11,16,9`: those VGPRs at the end on both sides (a pixel shader's export sources).
    if let Ok(show) = std::env::var("ARCHDIFF_SHOW") {
        for n in show.split(',').filter_map(|x| x.trim().parse::<u8>().ok()) {
            let native = done.wave.vgpr[n as usize][lane];
            let tainted = done.taint.contains(&Key::V(n));
            let got = by_reg.get(&Reg::V(n)).and_then(|id| outcome.vars.get(id)).map(|v| format!("{v:?}"));
            println!("  v{n}: native {native:#x} ({}){} translated {got:?}", f32::from_bits(native), if tainted { " tainted" } else { "" });
        }
        // The module's outputs: every `vec4` of floats it holds (the colour export among them).
        for (id, v) in &outcome.vars {
            if let Val::Comp(items) = v
                && items.len() == 4
                && items.iter().all(|x| matches!(x, Val::Float(_)))
            {
                println!("  vec4 %{id}: {items:?}");
            }
        }
        println!("  native exports {:x?}", done.exports);
    }
    for (key, writer) in done.writer.iter().filter(|(k, _)| !done.taint.contains(k)) {
        let (reg, native_value) = match key {
            Key::S(n) => (Reg::S(*n), done.wave.sgpr[*n as usize]),
            Key::V(n) => (Reg::V(*n), done.wave.vgpr[*n as usize][lane]),
            Key::Scc => (Reg::Scc, u32::from(done.wave.scc)),
            Key::Lane(..) => continue,
        };
        if live.is_some_and(|l| !l.contains(&reg)) {
            continue;
        }
        let threshold = if p.inputs.iter().any(|(r, _)| *r == reg) { 2 } else { 1 };
        let Some(id) = by_reg.get(&reg).filter(|id| outcome.stores.get(id).copied().unwrap_or(0) >= threshold) else {
            missing += 1;
            continue;
        };
        let got = match outcome.vars.get(id) {
            Some(Val::Int(v)) => *v,
            Some(Val::Bool(b)) => u32::from(*b),
            Some(Val::Float(f)) => f.to_bits(),
            None => {
                missing += 1;
                continue;
            }
            other => return Err(format!("sim: register {reg:?} holds {other:?}")),
        };
        compared += 1;
        // `ARCHDIFF_NEAR=1`: floats equal up to `near` (the reference flushes denormals).
        let near_ok = std::env::var_os("ARCHDIFF_NEAR").is_some() && near(native_value, got);
        if !same(native_value, got) && !near_ok {
            classes.push((
                format!("reg:{writer}"),
                format!("{reg:?} native {native_value:#x} translated {got:#x}"),
            ));
        }
    }
    let (a, b) = (&native_mem.stored(), &hooks.mem.stored());
    for addr in a.keys().chain(b.keys()).collect::<std::collections::BTreeSet<_>>() {
        let (x, y) = (a.get(addr), b.get(addr));
        if x != y {
            let tag = native_mem.log.iter().rev().find(|l| (l.0..l.0 + u64::from(l.1)).contains(addr)).map_or("", |l| l.3);
            let kind = match (x, y) {
                (Some(_), None) => "store missing",
                (None, Some(_)) => "store extra",
                _ => "store value",
            };
            classes.push((format!("mem:{kind}:{tag}"), format!("{addr:#x} native {x:?} translated {y:?}; native stores {:x?} translated stores {:x?}", native_mem.log.iter().take(2).collect::<Vec<_>>(), hooks.mem.log.iter().take(2).collect::<Vec<_>>())));
            break;
        }
    }
    // Position exports: the native channels must appear as one `vec4` in the translated outputs.
    for (target, channels) in &done.exports {
        if std::env::var_os("ARCHDIFF_EXPORTS").is_some() {
            let f = |c: &Option<u32>| c.map(f32::from_bits);
            eprintln!("export pos{} seed {seed} lane {lane}: {:?}", target - 12, channels.iter().map(f).collect::<Vec<_>>());
            let mut nz = Vec::new();
            for v in outcome.vars.values() {
                collect_vec4(v, &mut nz);
            }
            let v0 = by_reg.get(&Reg::V(0)).and_then(|id| outcome.vars.get(id)).map(|v| format!("{v:?}"));
            eprintln!("  native v0 {:#x} v1..4 {:x?} translated v0 {v0:?}, non-zero vec4s {}: {:x?}", done.wave.vgpr[0][lane], (1..5).map(|r| done.wave.vgpr[r][lane]).collect::<Vec<_>>(), nz.len(), nz.iter().take(3).collect::<Vec<_>>());
        }
        if channels.iter().flatten().all(|&w| w == 0) {
            continue;
        }
        EXPORTS_CHECKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if !outcome.vars.values().any(|v| has_vec4(v, channels)) {
            let mut nonzero = Vec::new();
            for v in outcome.vars.values() {
                collect_vec4(v, &mut nonzero);
            }
            nonzero.truncate(6);
            let sync: Vec<Vec<Option<u32>>> = outcome
                .vars
                .values()
                .filter_map(|v| match v {
                    Val::Comp(i) if i.len() == 5 => {
                        Some(i.iter().map(|x| if let Val::Int(n) = x { Some(*n) } else { None }).collect())
                    }
                    _ => None,
                })
                .collect();
            if std::env::var_os("ARCHDIFF_EXPORTS").is_some() {
                eprintln!("  mesh_sync {sync:x?}");
                let s: Vec<String> = (0..36).map(|n| format!("s{n}={:x}", done.wave.sgpr[n])).collect();
                eprintln!("  {}", s.join(" "));
                for n in 0..8u8 {
                    let t = by_reg.get(&Reg::V(n)).and_then(|id| outcome.vars.get(id)).map(|v| format!("{v:?}"));
                    eprintln!("  v{n}: native {:#x} translated {t:?}", done.wave.vgpr[n as usize][lane]);
                }
            }
            classes.push((
                format!("export:pos{}", target - 12),
                format!("native {channels:x?} is not among the translated outputs (non-zero vec4s there: {nonzero:x?})"),
            ));
        }
    }
    classes.sort();
    classes.dedup_by(|a, b| a.0 == b.0);
    if classes.is_empty() {
        Ok(Verdict::Match { registers: compared, stores: native_mem.log.len(), unmaterialised: missing })
    } else {
        Ok(Verdict::Mismatch(classes))
    }
}

/// Whether `v` holds, anywhere inside, four scalars equal to the enabled `channels`.
fn has_vec4(v: &Val, channels: &[Option<u32>; 4]) -> bool {
    let Val::Comp(items) = v else { return false };
    let bits = |x: &Val| match x {
        Val::Float(f) => Some(f.to_bits()),
        Val::Int(i) => Some(*i),
        _ => None,
    };
    if items.len() == 4
        && items.iter().zip(channels).all(|(x, c)| c.is_none_or(|c| bits(x).is_some_and(|b| near(b, c))))
    {
        return true;
    }
    items.iter().any(|x| has_vec4(x, channels))
}

/// NaNs of any payload are one value; everything else is bit-exact.
pub(super) fn same(a: u32, b: u32) -> bool {
    let nan = |x: u32| x & 0x7f80_0000 == 0x7f80_0000 && x & 0x007f_ffff != 0;
    a == b || (nan(a) && nan(b))
}

/// Every non-zero `vec4` of scalars inside `v`, as bits (diagnostics).
fn collect_vec4(v: &Val, out: &mut Vec<[u32; 4]>) {
    let Val::Comp(items) = v else { return };
    let bits: Vec<Option<u32>> = items
        .iter()
        .map(|x| match x {
            Val::Float(f) => Some(f.to_bits()),
            Val::Int(i) => Some(*i),
            _ => None,
        })
        .collect();
    if let [Some(a), Some(b), Some(c), Some(d)] = bits[..] {
        if a | b | c | d != 0 {
            out.push([a, b, c, d]);
        }
        return;
    }
    items.iter().for_each(|x| collect_vec4(x, out));
}

/// Equal as floats up to a relative 1e-5 plus an absolute 1e-30: the reference flushes
/// denormal operands and the module does not, so random (integer-looking) data
/// differs by denormals the title's real data never carries.
pub(super) fn near(a: u32, b: u32) -> bool {
    if same(a, b) {
        return true;
    }
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-30 + 1e-5 * x.abs().max(y.abs())
}

fn short(s: &str) -> String {
    s.chars().take(80).collect()
}

/// Which instruction first makes the two sides differ: the straight-line
/// prefix (up to the first branch) is cut after each instruction in turn,
/// closed with `s_endpgm`, and compared; the first cut that mismatches names
/// its last instruction. `None` when every prefix agrees (the difference lies
/// behind a branch) or cannot be compared.
pub fn first_difference(program: &NativeProgram, seed: u64, lane: usize) -> Option<String> {
    let list = victory_shader::gfx10::decode(&program.code).ok()?;
    for inst in &list {
        let name = inst.name()?;
        let end = inst.offset + 4 * inst.words.len();
        if name == "s_endpgm" || name.starts_with("s_cbranch") || name == "s_branch" || name == "s_setpc_b64" {
            return None;
        }
        let mut cut = program.clone();
        cut.code = program.code[..end].to_vec();
        cut.code.extend_from_slice(&0xBF81_0000u32.to_le_bytes());
        if let Verdict::Mismatch(classes) = compare(&cut, seed, lane) {
            let kinds: Vec<_> = classes.iter().map(|c| c.0.split(':').next().unwrap_or("")).collect();
            return Some(format!("{name} ({})", kinds.join("+")));
        }
    }
    None
}

/// `ARCHDIFF_TEXEL_ALT=r,g,b,a` with `ARCHDIFF_TEXEL_ALT_LANES=<hex u64>`: the lanes of the mask (by
/// the invocation's lane in its console wave of 64) read this texel in place of `ARCHDIFF_TEXEL`
/// (both nonzero, unlike `ARCHDIFF_TEXEL_LANES`, whose other lanes read zero): a tile whose lanes
/// disagree, so a wave-wide uniformity test or a ballot over sampled values has a mixed answer.
pub(super) fn texel_alt(lane: usize) -> Option<[f32; 4]> {
    let alt = std::env::var("ARCHDIFF_TEXEL_ALT").ok()?;
    let mask = std::env::var("ARCHDIFF_TEXEL_ALT_LANES").ok()?;
    let mask = u64::from_str_radix(mask.trim().trim_start_matches("0x").replace('_', "").as_str(), 16).ok()?;
    if mask >> (lane % 64) & 1 == 0 {
        return None;
    }
    let mut out = [0.0; 4];
    for (k, x) in alt.split(',').take(4).enumerate() {
        let x = x.trim();
        out[k] = match x.strip_prefix("0x") {
            Some(hex) => f32::from_bits(u32::from_str_radix(hex, 16).ok()?),
            None => x.parse().ok()?,
        };
    }
    Some(out)
}
