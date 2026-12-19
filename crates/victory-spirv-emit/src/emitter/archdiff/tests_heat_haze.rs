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
pub(super) struct Writers {
    pub(super) inner: SimHooks,
    now: usize,
    /// Word address -> (invocation, value) of every store, in order.
    pub(super) stores: BTreeMap<u64, Vec<(usize, u64)>>,
    /// Every store in program order: `(invocation, address, bytes)`.
    order: Vec<(usize, u64, u32)>,
    /// The simulator's undefined-behaviour notes (`sim::group::Group::notes`).
    pub(super) notes: Vec<String>,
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
        self.order.push((self.now, address, bytes));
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
        // `ARCHDIFF_TEXEL_MASK`: by the invocation's lane in its console wave of 64.
        if !super::run::texel_lane_on(self.now % 64) {
            return Some(0.0);
        }
        if let Some(t) = super::run::texel_alt(self.now % 64) {
            return Some(t[channel as usize % 4]);
        }
        self.inner.texel(op, channel)
    }
}

impl Writers {
    /// Every store to word `address`, `(invocation, value)` in order.
    pub(super) fn stores_at(&self, address: u64) -> Vec<(usize, u64)> {
        self.stores.get(&address).cloned().unwrap_or_default()
    }

    /// `(address, value)` of the last store to every word outside `skip`.
    pub(super) fn plain_stores(&self, skip: &BTreeSet<u64>) -> BTreeSet<(u64, u64)> {
        self.stores
            .iter()
            .filter(|(a, _)| !skip.contains(a))
            .filter_map(|(a, v)| v.last().map(|x| (*a, x.1)))
            .collect()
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
    let (name, native_mem, hooks) = both(hash, seed)?;
    let mut atomics: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for (addr, _, value, tag) in &native_mem.log {
        if tag.contains("atomic") {
            atomics.entry(*addr).or_default().push(*value);
        }
    }
    let out = atomics
        .into_iter()
        .map(|(a, native)| Target { address: a, native, translated: hooks.stores.get(&a).cloned().unwrap_or_default() })
        .collect();
    Ok((name, out))
}

/// The whole workgroup of `hash` (seed `seed`) on both sides: the reference's memory and the
/// translation's (host wave 32) stores, by invocation.
pub(super) fn both(hash: &str, seed: u64) -> Result<(String, Mem, Writers), String> {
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
    let translated = victory_shader::emit::with_host_max_wave(32, || {
        catch_unwind(AssertUnwindSafe(|| crate::driver::translate_with_registers(program)))
    });
    let (module, _) = translated
        .map_err(|p| format!("translate: panic {}", panic_text(p)))?
        .map_err(|e| format!("translate: {}", e.to_string().chars().take(240).collect::<String>()))?;
    // `ARCHDIFF_DUMP=<path>` (or `HEAT_HAZE_SPV`): the translated module (host wave 32), for `spirv-dis`.
    if let Some(path) = std::env::var_os("ARCHDIFF_DUMP").or_else(|| std::env::var_os("HEAT_HAZE_SPV")) {
        let _ = std::fs::write(path, &module);
    }
    let subgroup = 32u32.min(width as u32);
    let invocations: Vec<Vec<(u32, Val)>> = (0..total as u32).map(|i| group::builtins(i, t, s.group, subgroup)).collect();
    let mut inner = SimHooks { mem: Mem::new(seed, Side::Stamped, s.windows.clone()), block: s.block.clone(), lane: 0, sync: None };
    inner.block[62] = GUARD_HEADER;
    inner.mem.install_guard(GUARD_HEADER);
    let mut hooks = Writers { inner, now: 0, stores: BTreeMap::new(), order: Vec::new(), notes: Vec::new() };
    // `HEAT_HAZE_POISON=<seed>`: a variable read before any store holds random bits per host
    // subgroup (a GPU register left over from other work), not 0, so a result that depends on
    // one differs from the reference instead of passing by luck.
    let poison = std::env::var("HEAT_HAZE_POISON").ok().and_then(|v| v.parse::<u64>().ok());
    let mut sim = || group::run_group(&module, &invocations, subgroup, width, &mut hooks);
    let ran = catch_unwind(AssertUnwindSafe(|| match poison {
        Some(p) => crate::emitter::sim::with_poison(p ^ seed, &mut sim),
        None => sim(),
    }))
    .map_err(|p| format!("sim: {}", panic_text(p)))?;
    hooks.notes = ran.notes;
    Ok((e.name.clone(), native_mem, hooks))
}

/// The producer's tile-list stores per lane: the reference runs a store instruction lane by
/// lane, so its `n`-th non-atomic store is lane `n % 64` of store instruction `n / 64` (every
/// lane takes the heat-haze branch); each translated invocation's stores are listed in order.
/// A lane whose addresses differ is printed with both lists. `HEAT_HAZE_SEED` (default 7).
#[test]
#[ignore = "needs the archive"]
fn heat_haze_tile_stores() {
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
    let seed = std::env::var("HEAT_HAZE_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(7u64);
    let (name, native, hooks) = both("3ae8718a13806677", seed).expect("both sides run");
    let plain = |tag: &str| tag.starts_with("buffer_store");
    let stores: Vec<u64> = native.log.iter().filter(|l| plain(l.3)).map(|l| l.0).collect();
    let mut want: Vec<Vec<u64>> = vec![Vec::new(); 64];
    stores.iter().enumerate().for_each(|(n, &a)| want[n % 64].push(a));
    let mut got: Vec<Vec<u64>> = vec![Vec::new(); 64];
    let atomics: BTreeSet<u64> = native.log.iter().filter(|l| !plain(l.3)).map(|l| l.0).collect();
    for &(inv, a, _) in hooks.order.iter().filter(|o| !atomics.contains(&o.1) && o.0 < 64) {
        got[inv].push(a);
    }
    let base = stores.iter().copied().min().unwrap_or(0);
    let rel = |v: &[u64]| v.iter().map(|a| a.wrapping_sub(base) / 4).collect::<Vec<_>>();
    println!("== {name} seed {seed}: {} reference stores, base {base:#x} (word index below)", stores.len());
    let mut bad = 0;
    for lane in 0..64 {
        if want[lane] != got[lane] {
            bad += 1;
            println!("  lane {lane:2}: reference {:?}\n           translation {:?}", rel(&want[lane]), rel(&got[lane]));
        }
    }
    assert_eq!(bad, 0, "{bad} lanes store elsewhere");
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
