//! The heat-haze in-scattering hang (b7/b8/b10): `scattering_transmittance_system:
//! CS_IndirectApplyDiffusionInScattering_HeatHaze` (994d219facaf0ec0) is the one command in
//! flight of three frozen submissions. It has no loop; its group count is record 3 of the
//! depth-of-field tile-classification argument buffer (`args@0x1b0fd70`, the records are 32 B
//! apart from `0x1b0fd10`), reset to `(0, 1, 1)` by `DepthOfField:CS_ResetIndirectArgsBuffer`
//! (cc155dd9f54e09fe) and grown by `DepthOfField:CS_TileClassificationNeighborhood3x3`
//! (3ae8718a13806677): per wave, the first active lane adds the wave's sum of `4 * cb[0x80]`
//! over the lanes whose tile has heat haze (`buffer_atomic_add v6, 24, u9 glc` at 0x2c4).
//!
//! This test runs the producer as one whole workgroup, the console reference against the
//! translation at host wave 32, with every tile taking the heat-haze branch
//! (`ARCHDIFF_TEXEL`), and compares, per atomic target, what each side added and which
//! invocations did it. `HEAT_HAZE=<hash,...>` (default the producer), `ARCHDIFF_SEEDS`.
//! `cargo nextest run -p victory-spirv-emit heat_haze --run-ignored all --no-capture`.

use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};

use victory_shader::io;
use victory_shader::ir;
use victory_shader::native::StageIo;

use super::archive;
use super::fake::{Mem, Side};
use super::run::{GUARD_HEADER, SimHooks, panic_text, setup, silence_panics};
use super::wg::{console_waves, native_group};
use crate::emitter::sim::mem::Hooks;
use crate::emitter::sim::{Val, group};

/// `SimHooks` that remember which invocation wrote each word.
struct Writers {
    inner: SimHooks,
    now: usize,
    /// Word address -> (invocation, value) of every store, in order.
    stores: BTreeMap<u64, Vec<(usize, u64)>>,
}

impl Hooks for Writers {
    fn storage(&mut self, set: u32, binding: u32) -> Option<Vec<u64>> {
        self.inner.storage(set, binding)
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        self.inner.load(address, bytes)
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.stores.entry(address).or_default().push((self.now, value));
        self.inner.store(address, bytes, value)
    }
    fn lane(&self) -> u32 {
        self.inner.lane()
    }
    fn invocation(&mut self, index: usize) {
        self.now = index;
        self.inner.invocation(index)
    }
    fn texel(&mut self, op: u32, channel: u32) -> Option<f32> {
        self.inner.texel(op, channel)
    }
}

/// One atomic target: what the reference added (each event's new value) and what the
/// translation stored there, by invocation.
pub(super) struct Target {
    pub address: u64,
    pub native: Vec<u64>,
    pub translated: Vec<(usize, u64)>,
}

/// The reference's atomic targets of `hash` (seed `seed`) and the translation's stores to them.
pub(super) fn targets(hash: &str, seed: u64) -> Result<(String, Vec<Target>), String> {
    let data = archive::open().ok_or("no archive")?;
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_HASH", hash) };
    let e = archive::compute(&data, "", 1).into_iter().next().ok_or("no such program")?;
    let program = &e.program;
    let StageIo::Cs(cs) = &program.io else { return Err("not compute".into()) };
    let t = cs.threads.map(|t| t.max(1));
    let total = (t[0] * t[1] * t[2]) as usize;
    let width = if program.wave64 { 64 } else { 32 };
    let list = victory_shader::gfx10::decode(&program.code).map_err(|e| format!("decode {e}"))?;
    let p = ir::build(&program.patched_code(), program.wave64, program.vgprs).map_err(|e| format!("ir {e}"))?;
    let io = io::raise(&p, program).map_err(|e| format!("io {e}"))?;
    let s = setup(program, &p, &io, seed, 0)?;
    let waves = console_waves(program, &p, &io, &s, t, total, width)?;
    let mut native_mem = Mem::new(seed, Side::Native, s.windows.clone());
    native_group(&list, program.wave64, waves, &mut native_mem, &s.pointers, &mut BTreeMap::new())?;
    let mut atomics: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for (addr, _, value, tag) in &native_mem.log {
        if tag.contains("atomic") {
            atomics.entry(*addr).or_default().push(*value);
        }
    }
    let translated = victory_shader::emit::with_host_max_wave(32, || {
        catch_unwind(AssertUnwindSafe(|| crate::driver::translate_with_registers(program)))
    });
    let (module, _) = translated
        .map_err(|p| format!("translate: panic {}", panic_text(p)))?
        .map_err(|e| format!("translate: {}", e.to_string().chars().take(240).collect::<String>()))?;
    let subgroup = 32u32.min(width as u32);
    let invocations: Vec<Vec<(u32, Val)>> = (0..total as u32).map(|i| group::builtins(i, t, s.group, subgroup)).collect();
    let mut inner = SimHooks { mem: Mem::new(seed, Side::Stamped, s.windows.clone()), block: s.block.clone(), lane: 0, sync: None };
    inner.block[62] = GUARD_HEADER;
    inner.mem.install_guard(GUARD_HEADER);
    let mut hooks = Writers { inner, now: 0, stores: BTreeMap::new() };
    catch_unwind(AssertUnwindSafe(|| group::run_group(&module, &invocations, subgroup, width, &mut hooks)))
        .map_err(|p| format!("sim: {}", panic_text(p)))?;
    let wanted: BTreeSet<u64> = atomics.keys().copied().collect();
    let out = wanted
        .iter()
        .map(|&a| Target {
            address: a,
            native: atomics[&a].clone(),
            translated: hooks.stores.get(&a).cloned().unwrap_or_default(),
        })
        .collect();
    Ok((e.name.clone(), out))
}

/// The producer's atomic targets, every tile on the heat-haze branch.
#[test]
#[ignore = "needs the archive"]
fn heat_haze_producer_atomics() {
    silence_panics();
    if archive::open().is_none() {
        return;
    }
    // SAFETY: single-threaded test process.
    unsafe {
        if std::env::var_os("ARCHDIFF_TEXEL").is_none() {
            std::env::set_var("ARCHDIFF_TEXEL", "0.5,0.5,0.5,0.5");
        }
    }
    let hashes = std::env::var("HEAT_HAZE").unwrap_or_else(|_| "3ae8718a13806677".to_owned());
    let seeds = std::env::var("ARCHDIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2u64);
    let mut bad = Vec::new();
    for hash in hashes.split(',') {
        for seed in 7..7 + seeds {
            let (name, targets) = match targets(hash, seed) {
                Ok(x) => x,
                Err(e) => {
                    println!("== {hash} seed {seed}: {e}");
                    continue;
                }
            };
            println!("== {hash} {name} seed {seed}: {} atomic targets", targets.len());
            for t in &targets {
                let by: Vec<usize> = t.translated.iter().map(|x| x.0).collect();
                let last_n = t.native.last().copied().unwrap_or(0);
                let last_t = t.translated.last().map_or(0, |x| x.1);
                let same = last_n == last_t;
                println!(
                    "  {:#x}: reference {} atomic(s) ending {last_n:#x}; translation {} store(s) by invocations {by:?} ending {last_t:#x}{}",
                    t.address,
                    t.native.len(),
                    t.translated.len(),
                    if same { "" } else { "  <-- DIFFERS" }
                );
                if !same {
                    bad.push(format!("{hash} seed {seed} {:#x}", t.address));
                }
            }
        }
    }
    assert!(bad.is_empty(), "atomic targets that differ: {bad:#?}");
}
