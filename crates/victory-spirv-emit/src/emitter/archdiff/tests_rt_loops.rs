//! Loop trip counts of the title's ray-tracing chain, the console reference against our
//! translation, as whole workgroups: does any loop run to the emitter's bound
//! (`VICTORY_LOOP_LIMIT`, 65,535 trips) on one side and not the other, on a garbage structure or
//! on one that was never built (`XboxBvhBuilder`'s programs are off by default, so the title's
//! BVH memory is zero or stale)?
//!
//! The reference counts the back edges each console wave takes (`wg::native_group`), the
//! node test reading its node from the fake memory (`native_bvh.rs`); the translation counts
//! how often each invocation enters each loop header (`sim::mem::Hooks::label`). The translation
//! takes the node test as the process's env says (`victory_shader::bvh_miss`: the miss by default,
//! the real test with `VICTORY_BVH_MISS=0`); each program's header line says which. One test per
//! memory shape, each its own process:
//!
//! * `rt_loops_seeded`: every word the seeded fake memory's (constant buffers, ray and bin
//!   buffers, BVH nodes: a garbage structure);
//! * `rt_loops_miss`: the same, but every node test misses on both sides (reference
//!   `ARCHDIFF_BVH=miss`, translation `VICTORY_BVH_MISS=1`);
//! * `rt_loops_zero`: all data zero (`fake::PATTERN`), descriptors kept;
//! * `rt_loops_cycle`: seeded data, but every node is one cyclic box node
//!   (`native_bvh::cycle_node`: all four children name it, every box holds every ray), the
//!   reference reading it wherever it looks (`ARCHDIFF_BVH=cycle`) and the translation's loads
//!   answering it inside each node burst it starts (a dword load 64-byte aligned above 2^36),
//!   the nodes the reference read and `CYCLE_NODE`;
//! * `rt_loops_word`: every data word `RT_LOOPS_WORD` (an attempt at an instance-node chain;
//!   the words tried never reach a traversal).
//!
//! Found with it (2026-12-12, `0f82c70098f4c4df`, `ARCHDIFF_TEXEL` below):
//!
//! * The reference read `global_load_* v[a:a+1], null` (saddr NULL = off) as a zero SGPR base
//!   plus the low VGPR, so its root pointer came from the wrong address (fixed in
//!   `native_mem.rs`). The "655,359 trips on seed 13" of this test's first version was that: with
//!   the right root, seed 13's root is a triangle and both sides end at once. `fake::
//!   ALIAS_GRANULES` (on here, `RT_LOOPS_ALIAS=0` off) keys data without the descriptor index:
//!   the program takes the structure's base from raw descriptor words, which name `D(g + 1)`
//!   natively and `D(g)` in the stamp.
//! * With one root on both sides, the translation's real node test never entered a box: its
//!   "minimum x is a number" was `FOrdNotEqual(x, x)`, false for every `x` (fixed in
//!   `bvh_node.rs`). So on the GPU the real test answered every box node as a miss already.
//! * Seed 6, cyclic structure: the reference walks `0x3810` to its step limit; the real test
//!   (`VICTORY_BVH_MISS=0`) walks with it, to `VICTORY_LOOP_LIMIT` (4,097 entries with
//!   `VICTORY_LOOP_LIMIT=4096`); the default miss leaves after 2. Seeds 1-12 of `seeded`, `zero`
//!   and `cycle` with the miss: no translated loop entered more than 3 times.
//! * What the miss does not end: kind-6 (instance) pointers. The program follows an instance
//!   node by the pointer's low bits (`v_cmpx_eq_u32 6, v58 & 6`) and reads the BLAS root and
//!   base from the node's dwords 12-15 (`0x537c`, `0x54d0` in `0x50c0`'s loop) whatever the node
//!   test answered, so such a chain is bounded only by `s67 = cb[0x1ac]`. `tests_rt_header` lays
//!   one over the garbage (both sides walk it to their step limits) and shows that a zeroed
//!   top-level header (`VICTORY_AS_ZERO`, `victory-gpu/src/dxr_zero.rs`) ends the walk at once.
//!
//! The traversal only starts on lanes whose visibility-buffer texel says so: drive it with
//! `ARCHDIFF_TEXEL=0x80001234,0x3f000000,0x3f000000,0x3f800000` (bit 31 set, bit 29 clear).
//! `RT_LOOPS=<hash,...>` (default the b7 trio), `ARCHDIFF_SEEDS` (default 1), `RT_LOOPS_SEED`
//! (the first, default 7), `RT_LOOPS_STEPS` (the simulator's per-invocation limit, default 20M;
//! the reference's is `ARCHDIFF_STEPS`, default here 5M per wave), `RT_LOOPS_TRACE=<n>`
//! (invocation n's blocks), `RT_LOOPS_CONDITIONS=1` (SSA inputs to the latch), `RT_LOOPS_DUMP=<dir>` (the module), `RT_LOOPS_LOADS=<hex>`
//! (invocation 0's loads at or above it), `ARCHDIFF_PCS=1` (the reference's instructions),
//! `ARCHDIFF_BVH_LOG=1` (each reference node test):
//! `cargo nextest run -p victory-spirv-emit rt_loops --run-ignored all --no-capture`.

use std::collections::{BTreeMap, HashMap};
use std::panic::{AssertUnwindSafe, catch_unwind};

use victory_shader::io;
use victory_shader::ir;
use victory_shader::native::{NativeProgram, StageIo};

use super::archive;
use super::fake::{ALIAS_GRANULES, Mem, PATTERN, Side};
use super::native_bvh::{CYCLE_NODE, CYCLE_READS, Nodes, cycle_node};
use super::run::{GUARD_HEADER, SimHooks, panic_text, setup, silence_panics};
use super::wg::{console_waves, native_group};
use crate::emitter::sim::mem::Hooks;
use crate::emitter::sim::{Val, group};

/// The emitter's bound on every loop (`VICTORY_LOOP_LIMIT`'s default).
pub(super) const LOOP_LIMIT: u64 = 65_535;

/// `sr_tracing:CS_RayMiss`, `CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar`,
/// `CS_DeferredFallbacksAlpha_SkyProbe`: new in the b6/b7 stuck submissions, never made in pl1.
const DEFAULT: &str = "a2bc115d5a91cf8e,0f82c70098f4c4df,d3d87b4f166d29dd";

fn shape(program: &NativeProgram) -> Result<([u32; 3], usize, usize), String> {
    let StageIo::Cs(cs) = &program.io else { return Err("not a compute program".into()) };
    let t = cs.threads.map(|t| t.max(1));
    Ok((t, (t[0] * t[1] * t[2]) as usize, if program.wave64 { 64 } else { 32 }))
}

/// Most back edges any console wave took, by loop head offset; `Err` with what is known when
/// the reference stops (an instruction it has no rule for, or its step limit).
pub(super) fn native_trips(program: &NativeProgram, seed: u64) -> (BTreeMap<usize, u64>, Option<String>) {
    let mut edges = BTreeMap::new();
    let run = (|| {
        let (t, total, width) = shape(program)?;
        let list = victory_shader::gfx10::decode(&program.code).map_err(|e| format!("decode {e}"))?;
        let p = ir::build(&program.patched_code(), program.wave64, program.vgprs).map_err(|e| format!("ir {e}"))?;
        let io = io::raise(&p, program).map_err(|e| format!("io {e}"))?;
        let s = setup(program, &p, &io, seed, 0)?;
        let waves = console_waves(program, &p, &io, &s, t, total, width)?;
        let mut mem = Mem::new(seed, Side::Native, s.windows.clone());
        for (k, &byte) in program.code.iter().enumerate() {
            mem.poke(super::native::CODE_BASE + k as u64, 1, u64::from(byte));
        }
        native_group(&list, program.wave64, waves, &mut mem, &s.pointers, &mut edges).map(|_| ())
    })();
    let mut most = BTreeMap::new();
    for ((_, head), n) in edges {
        let m = most.entry(head).or_insert(0);
        *m = (*m).max(n);
    }
    (most, run.err())
}

/// `SimHooks` that count, per invocation, the blocks entered.
struct Counting {
    inner: SimHooks,
    now: usize,
    entered: HashMap<(usize, u32), u64>,
    /// One invocation's first blocks, in order (`RT_LOOPS_TRACE=<invocation>`).
    trace: Vec<u32>,
    limit: u64,
    /// Loads that hit a cyclic node.
    node_loads: u64,
    /// Node addresses the translation was seen to start reading (`rt_loops_cycle`).
    nodes: std::collections::BTreeSet<u64>,
    /// Loads inside a node the reference read answer `cycle_node` (`rt_loops_cycle`).
    cycle: bool,
}

impl Hooks for Counting {
    fn storage(&mut self, set: u32, binding: u32) -> Option<Vec<u64>> {
        self.inner.storage(set, binding)
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        // `RT_LOOPS_LOADS=<hex>`: every load of invocation 0 at or above that address.
        if self.now == std::env::var("RT_LOOPS_INV").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize)
            && let Some(from) = std::env::var("RT_LOOPS_LOADS").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
            && address >= from
        {
            println!("    load inv 0 {address:#x} ({bytes} B)");
        }
        if self.cycle {
            // The node test's burst starts with a dword load at the node's 64-byte-aligned
            // address. The root's address comes from descriptor words, which the fake memories
            // lay out differently for the two sides (`fake::Mem::base_word`), so it is not the
            // address the reference read: a burst start above 2^36 (where data bases sit;
            // descriptors and the guard's tables are below) is taken as a node.
            if bytes == 4 && address % 64 == 0 && address >= 1 << 36 && !self.nodes.contains(&address) {
                let inside = self.nodes.range(..address).next_back().is_some_and(|n| address < n + 112);
                if !inside {
                    self.nodes.insert(address);
                }
            }
            let nodes = &self.nodes;
            let node = |a: u64| {
                let known = |set: &std::collections::BTreeSet<u64>| set.range(..=a).next_back().copied().filter(|n| a < n + 112);
                known(nodes)
                    .or_else(|| CYCLE_READS.with(|r| known(&r.borrow())))
                    .or_else(|| (CYCLE_NODE..CYCLE_NODE + 112).contains(&a).then_some(CYCLE_NODE))
            };
            if let Some(n) = node(address) {
                self.node_loads += 1;
                let words = cycle_node();
                let word = |a: u64| u64::from(words.get(((a - n) / 4) as usize).copied().unwrap_or(0));
                return if bytes == 8 { word(address) | word(address + 4) << 32 } else { word(address) };
            }
        }
        self.inner.load(address, bytes)
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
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
    // A storage-image `image_load` (`OpImageRead`) answers the reference's texel too
    // (`ARCHDIFF_TEXEL`, `native_typed::image_zero`): the visibility buffer that decides which
    // lanes trace.
    fn image_read(&mut self, _coord: [u32; 2]) -> Option<[u32; 4]> {
        super::run::texel_constant().map(|t| t.map(f32::to_bits))
    }
    fn label(&mut self, label: u32) {
        *self.entered.entry((self.now, label)).or_default() += 1;
        if Some(self.now) == std::env::var("RT_LOOPS_TRACE").ok().and_then(|v| v.parse().ok()) && self.trace.len() < 2000 {
            self.trace.push(label);
        }
    }
    fn step_limit(&self) -> u64 {
        self.limit
    }
}

/// Loop headers of `module` (a block with `OpLoopMerge`), with the name of the function they
/// are in (`entry` for the entry point).
fn loop_headers(module: &[u8]) -> HashMap<u32, String> {
    let words: Vec<u32> = module.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (mut names, mut entry, mut function, mut label) = (HashMap::new(), 0u32, 0u32, 0u32);
    let mut heads = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let (count, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        let w = &words[at..(at + count.max(1)).min(words.len())];
        match op {
            5 if w.len() > 2 => {
                let bytes: Vec<u8> = w[2..].iter().flat_map(|x| x.to_le_bytes()).take_while(|b| *b != 0).collect();
                names.insert(w[1], String::from_utf8_lossy(&bytes).into_owned());
            }
            15 if w.len() > 2 => entry = w[2],
            54 if w.len() > 2 => function = w[2],
            248 if w.len() > 1 => label = w[1],
            246 => heads.push((label, function)),
            _ => {}
        }
        at += count.max(1);
    }
    heads
        .into_iter()
        .map(|(l, f)| (l, if f == entry { "entry".to_owned() } else { names.get(&f).cloned().unwrap_or_else(|| format!("%{f}")) }))
        .collect()
}

/// Per loop header of the translation, the most times one invocation entered it, and how the
/// run ended.
#[allow(clippy::type_complexity)]
pub(super) fn translated_trips(program: &NativeProgram, seed: u64) -> Result<(Vec<(u32, String, u64, usize)>, String), String> {
    let (t, total, width) = shape(program)?;
    let p = ir::build(&program.patched_code(), program.wave64, program.vgprs).map_err(|e| format!("ir {e}"))?;
    let io = io::raise(&p, program).map_err(|e| format!("io {e}"))?;
    let s = setup(program, &p, &io, seed, 0)?;
    let translated = victory_shader::emit::with_host_max_wave(32, || {
        catch_unwind(AssertUnwindSafe(|| crate::driver::translate_with_registers(program)))
    });
    let (module, _) = translated
        .map_err(|p| format!("translate: panic {}", panic_text(p)))?
        .map_err(|e| format!("translate: {}", e.to_string().chars().take(240).collect::<String>()))?;
    let heads = loop_headers(&module);
    // `RT_LOOPS_DUMP=<dir>`: the module, for `spirv-dis`.
    if let Ok(dir) = std::env::var("RT_LOOPS_DUMP") {
        let _ = std::fs::write(format!("{dir}/{seed}.spv"), &module);
    }
    let subgroup = 32u32.min(width as u32);
    let invocations: Vec<Vec<(u32, Val)>> = (0..total as u32).map(|i| group::builtins(i, t, s.group, subgroup)).collect();
    let mut inner = SimHooks { mem: Mem::new(seed, Side::Stamped, s.windows.clone()), block: s.block.clone(), lane: 0, sync: None };
    inner.block[62] = GUARD_HEADER;
    inner.mem.install_guard(GUARD_HEADER);
    let limit = std::env::var("RT_LOOPS_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000_000);
    let mut hooks = Counting { inner, now: 0, entered: HashMap::new(), trace: Vec::new(), limit, node_loads: 0, nodes: Default::default(), cycle: super::native_bvh::nodes() == Nodes::Cycle };
    let ended = match catch_unwind(AssertUnwindSafe(|| group::run_group(&module, &invocations, subgroup, width, &mut hooks))) {
        Ok(g) => format!(
            "ended ({} module bytes, {} loop headers, most blocks one invocation entered {}, {} notes{})",
            module.len(),
            heads.len(),
            (0..total).map(|k| hooks.entered.keys().filter(|(i, _)| *i == k).count()).max().unwrap_or(0),
            g.notes.len(),
            { let mut k: Vec<String> = g.notes.iter().map(|n| n.split(" (invocation").next().unwrap_or(n).chars().take(70).collect()).collect(); k.sort(); k.dedup(); if k.is_empty() { String::new() } else { format!(": {}", k.join(" | ")) } }
        ),
        Err(p) => format!("STOPPED: {} (limit {limit} steps per invocation)", panic_text(p)),
    };
    if hooks.cycle {
        let reads = CYCLE_READS.with(|r| r.borrow().iter().map(|a| format!("{a:#x}")).collect::<Vec<_>>());
        println!("    cyclic node: the reference read {reads:?}, the translation {} dwords of {} nodes", hooks.node_loads, hooks.nodes.len());
    }
    if std::env::var_os("RT_LOOPS_TRACE").is_some() {
        println!("    traced blocks: {:?}", hooks.trace);
    }
    let mut most: HashMap<u32, (u64, usize)> = HashMap::new();
    for ((inv, label), n) in &hooks.entered {
        if heads.contains_key(label) {
            let m = most.entry(*label).or_insert((0, *inv));
            if *n > m.0 {
                *m = (*n, *inv);
            }
        }
    }
    let mut out: Vec<(u32, String, u64, usize)> = most.into_iter().map(|(l, (n, inv))| (l, heads[&l].clone(), n, inv)).collect();
    out.sort_by_key(|x| std::cmp::Reverse(x.2));
    Ok((out, ended))
}

/// One program and seed of a [`run`]: the reference's most back edges of one loop and how it
/// stopped, the translation's most entries of one entry-point loop header and how it ended.
pub(super) struct Outcome {
    pub hash: String,
    pub seed: u64,
    pub reference: u64,
    pub reference_stop: Option<String>,
    pub translation: u64,
    pub ended: String,
}

/// Trace SSA dependencies at back edges without printing the program. Keep
/// phi edges visible so carried counters can be distinguished from invariants.
fn loop_conditions(program: &NativeProgram) {
    use victory_shader::ir::{Program, Reg, Value};
    fn explain(p: &Program, v: Value, depth: usize, seen: &mut std::collections::BTreeSet<Value>) {
        if depth > 7 || !seen.insert(v) {
            return;
        }
        let pad = "  ".repeat(depth);
        for b in &p.blocks {
            if let Some(phi) = b.phis.iter().find(|f| f.value == v) {
                println!("{pad}v{} {:?} phi @{:#x} {:?}", v.0, phi.reg, b.offset, phi.args);
                for &arg in &phi.args {
                    explain(p, arg, depth + 1, seen);
                }
                return;
            }
            if let Some(i) = b.insts.iter().find(|i| i.writes.iter().any(|w| w.1 == v)) {
                println!("{pad}v{} {} @{:#x} {:?}", v.0, i.name(), i.machine.offset, i.reads);
                for &(reg, arg) in &i.reads {
                    if !matches!(reg, Reg::S(126 | 127)) {
                        explain(p, arg, depth + 1, seen);
                    }
                }
                return;
            }
        }
    }
    let p = ir::build(&program.patched_code(), program.wave64, program.vgprs).unwrap();
    for b in &p.blocks {
        for edge in b.exit.successors() {
            if p.blocks[edge].offset <= b.offset && let Some(last) = b.insts.last() {
                println!("back edge {:#x} -> {:#x}, {} {:?}", last.machine.offset, p.blocks[edge].offset, last.name(), last.reads);
                let mut seen = Default::default();
                for &(_, v) in &last.reads {
                    explain(&p, v, 1, &mut seen);
                }
            }
        }
    }
}

pub(super) fn run(mode: &str) -> Vec<Outcome> {
    let Some(data) = archive::open() else { return Vec::new() };
    silence_panics();
    let hashes = std::env::var("RT_LOOPS").unwrap_or_else(|_| DEFAULT.to_owned());
    let seeds = std::env::var("ARCHDIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(1u64);
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe {
        std::env::set_var("ARCHDIFF_HASH", &hashes);
        if std::env::var_os("ARCHDIFF_STEPS").is_none() {
            std::env::set_var("ARCHDIFF_STEPS", "5000000");
        }
        if mode == "miss" {
            std::env::set_var("ARCHDIFF_BVH", "miss");
            std::env::set_var("VICTORY_BVH_NODE_TEST", "0");
            std::env::set_var("VICTORY_BVH_MISS", "1");
        }
        if mode == "cycle" {
            std::env::set_var("ARCHDIFF_BVH", "cycle");
        }
    }
    if mode == "zero" {
        PATTERN.with(|p| p.set(Some(&[0])));
    }
    // The BVH programs read a descriptor's raw words as the structure's base (`fake::ALIAS_GRANULES`):
    // without this the translation's root pointer and kind are not the reference's.
    let alias = std::env::var("RT_LOOPS_ALIAS").map_or(true, |v| v != "0");
    ALIAS_GRANULES.with(|a| a.set(alias));
    let node_test = if crate::emitter::bvh::miss_on() { "miss" } else { "real" };
    let (mut flagged, mut out) = (Vec::new(), Vec::new());
    for e in archive::compute(&data, "", 16) {
        println!(
            "== {} {} ({} B, wave64 {}) memory {mode}, translated node test {node_test}, granules aliased {alias}",
            e.hash,
            e.name,
            e.program.code.len(),
            e.program.wave64
        );
        let first = std::env::var("RT_LOOPS_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(7u64);
        for seed in first..first + seeds {
            if std::env::var_os("RT_LOOPS_CONDITIONS").is_some() && seed == first {
                loop_conditions(&e.program);
            }
            let clock = std::time::Instant::now();
            CYCLE_READS.with(|r| r.borrow_mut().clear());
            let (native, stop) = native_trips(&e.program, seed);
            let worst = native.values().copied().max().unwrap_or(0);
            println!(
                "  seed {seed} reference {:.1}s: {} loops entered, most trips {worst}{}",
                clock.elapsed().as_secs_f32(),
                native.len(),
                stop.as_deref().map(|s| format!(" -- stopped: {s}")).unwrap_or_default()
            );
            let mut by: Vec<_> = native.iter().collect();
            by.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
            for (head, n) in by.iter().take(8) {
                println!("    reference loop at {head:#06x}: {n} trips");
            }
            let clock = std::time::Instant::now();
            match translated_trips(&e.program, seed) {
                Ok((loops, ended)) => {
                    println!("  seed {seed} translation {:.1}s: {ended}", clock.elapsed().as_secs_f32());
                    for (label, function, n, inv) in loops.iter().take(10) {
                        println!("    translated loop %{label} in {function}: entered {n} times (invocation {inv})");
                    }
                    let top = loops.iter().filter(|l| l.1 == "entry").map(|l| l.2).max().unwrap_or(0);
                    out.push(Outcome { hash: e.hash.clone(), seed, reference: worst, reference_stop: stop.clone(), translation: top, ended: ended.clone() });
                    if top >= LOOP_LIMIT || worst >= LOOP_LIMIT || ended.starts_with("STOPPED") || stop.is_some() {
                        flagged.push(format!("{} {} seed {seed}: reference {worst}, translation {top} ({ended})", e.hash, e.name));
                    }
                }
                Err(err) => println!("  seed {seed} translation: {err}"),
            }
        }
    }
    println!("memory {mode}: flagged {}: {flagged:#?}", flagged.len());
    out
}


#[test]
#[ignore = "needs the archive"]
fn rt_loops_cycle() {
    run("cycle");
}

#[test]
#[ignore = "needs the archive"]
fn rt_loops_seeded() {
    run("seeded");
}

/// Seed 7 used to run inactive lanes to the safety limit in the first
/// retry loop. Compare counts independently of generated block IDs.
#[test]
#[ignore = "needs the archive and wave32 translation"]
fn masked_luminance_retry_matches_reference_trips() {
    let data = archive::open().expect("shader archive");
    let entry = archive::compute(&data, "ColorDownsampleCS", 32)
        .into_iter()
        .find(|e| e.hash == "1745448986b97189")
        .expect("luminance program");
    ALIAS_GRANULES.with(|a| a.set(true));
    let (native, stop) = native_trips(&entry.program, 7);
    assert_eq!(stop, None);
    assert_eq!(native.get(&0x858), Some(&2));
    assert_eq!(native.get(&0xa60), Some(&7));
    let (loops, ended) = translated_trips(&entry.program, 7).unwrap();
    assert!(ended.starts_with("ended"), "{ended}");
    let mut entries: Vec<_> = loops.iter().filter(|l| l.1 == "entry" && l.2 > 1).map(|l| l.2).collect();
    entries.sort_unstable();
    assert_eq!(entries, [3, 8]);
}

#[test]
#[ignore = "needs the archive"]
fn rt_loops_miss() {
    run("miss");
}

#[test]
#[ignore = "needs the archive"]
fn rt_loops_zero() {
    run("zero");
}

/// Every data word one value (`RT_LOOPS_WORD`, default `0x0600_0006`): a node pointer of kind 6
/// (instance) whose instance words name another kind-6 root, mask bits set, and an iteration cap
/// (`s67 = cb[0x1ac]`) of the same huge value. The program follows instance nodes by the
/// pointer's kind, not by the node test's answer, so the miss alone does not end this chain.
#[test]
#[ignore = "needs the archive"]
fn rt_loops_word() {
    let word = std::env::var("RT_LOOPS_WORD")
        .ok()
        .and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok())
        .unwrap_or(0x0600_0006);
    PATTERN.with(|p| p.set(Some(Box::leak(Box::new([word])))));
    run("word");
}
