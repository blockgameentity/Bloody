//! `VICTORY_WG_FOLD`'s proof on the CPU: K unfolded workgroups against one folded workgroup
//! (`victory_vulkan::wg_fold`), both on the simulator over the same seeded memory, every stored
//! byte and image texel compared. The grid's X is not a multiple of K (the tail guard), and the
//! grids are 2D and 3D (Y and Z pass through).
//!
//! `ARCHDIFF_FOLD_HASH=<hex>[,<hex>...]` names the archive programs (default: the b13 hot ones
//! below); `ARCHDIFF_FOLD_THREADS` the fold width (default 64); `ARCHDIFF_SEED`.
//! `ARCHDIFF_FOLD_MODE=direct|indirect|subgroup|subgroup-indirect` picks the fold: `indirect` launches the whole
//! grid with push 0 (the guard reads `NumWorkgroups.x`, the surplus groups exit), `subgroup` folds modules with
//! subgroup ops (host subgroup 32; group `[32,1,1]`).
//! `cargo nextest run -p victory-spirv-emit wg_fold --run-ignored all --no-capture`.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

use victory_shader::io;
use victory_shader::ir;
use victory_shader::native::{NativeProgram, StageIo};

use super::archive;
use super::fake::{Mem, Side};
use super::run::{GUARD_HEADER, SimHooks, panic_text, setup, silence_panics};
use super::wg_ab::AbHooks;
use crate::emitter::sim::mem::Hooks;
use crate::emitter::sim::prep::prepare;
use crate::emitter::sim::{Val, group};

/// Programs the b13 run spent GPU time in that the fold accepts: `smh_sim_1:CS_SolvePerSplineConstraint`
/// (8x1x1), `scattering_transmittance_system:CS_Gather_Classified_{2,0}` (8x4x1),
/// `indirect_diffuse_lighting:CS_FinalGather_0_1_1_0` (8x4x1), `smh_gen_385:CS_InterpolateStrands` (32x1x1).
const DEFAULT: &str = "3476ab1802095759,30c0886eacc6b1a1,627e7923c23cd16f,5f4a8014ca7c61c7,76222acdb93f0d2f";

/// What a side leaves behind.
#[derive(Debug, PartialEq, Eq)]
struct Out {
    stored: BTreeMap<u64, u8>,
    images: BTreeMap<[u32; 2], Vec<[u32; 4]>>,
}

fn hooks(program: &NativeProgram, seed: u64) -> Result<AbHooks, String> {
    let p = ir::build(&program.patched_code(), program.wave64, program.vgprs).map_err(|e| format!("ir {e}"))?;
    let io = io::raise(&p, program).map_err(|e| format!("io {e}"))?;
    let s = setup(program, &p, &io, seed, 0)?;
    let mut h = SimHooks { mem: Mem::new(seed, Side::Stamped, s.windows.clone()), block: s.block.clone(), lane: 0, sync: None };
    h.block[62] = GUARD_HEADER;
    h.mem.install_guard(GUARD_HEADER);
    Ok(AbHooks { inner: h, seed, writes: BTreeMap::new(), texels: Default::default(), now: 0 })
}

/// `module` run as every workgroup of `groups` (each `local` threads), one after another over one memory.
fn run(
    program: &NativeProgram,
    module: &[u8],
    local: [u32; 3],
    groups: &[[u32; 3]],
    push_x: Option<u32>,
    num: Option<[u32; 3]>,
    seed: u64,
) -> Result<(Out, Vec<String>), String> {
    let mut hooks = hooks(program, seed)?;
    let mut p = prepare(module, &mut hooks);
    if let Some(x) = push_x {
        let pcs: Vec<u32> = p.class.iter().filter(|(_, c)| **c == 9).map(|(v, _)| *v).collect();
        if pcs.len() != 1 {
            return Err(format!("{} push constant variables", pcs.len()));
        }
        p.vars.insert(pcs[0], Val::Comp(vec![Val::Int(x)]));
        p.defined.insert(pcs[0]);
    }
    let subgroup = 32;
    let unit = if program.wave64 { 64 } else { 32 };
    let total = local[0] * local[1] * local[2];
    let mut notes = Vec::new();
    for g in groups {
        let invocations: Vec<_> = (0..total)
            .map(|i| {
                let mut b = group::builtins(i, local, *g, subgroup);
                if let Some(n) = num {
                    b.push((24, Val::Comp(n.iter().map(|x| Val::Int(*x)).collect())));
                }
                b
            })
            .collect();
        let r = catch_unwind(AssertUnwindSafe(|| group::run_prepared(&p, &invocations, subgroup, unit, &mut hooks)))
            .map_err(|e| format!("sim: {}", panic_text(e)))?;
        notes.extend(r.notes.into_iter().filter(|n| !n.starts_with("undefined: %")));
    }
    // Writes to one texel from different workgroups arrive in the order the groups ran: a set.
    let mut images = hooks.writes;
    images.values_mut().for_each(|v| v.sort_unstable());
    Ok((Out { stored: hooks.inner.mem.stored(), images }, notes))
}

/// Folded against unfolded for one program over a grid; `Ok(None)` when the module does not fold.
/// Which fold the proof runs (`ARCHDIFF_FOLD_MODE=direct|indirect|subgroup|subgroup-indirect`).
#[derive(Clone, Copy)]
struct Mode {
    indirect: bool,
    subgroup: u32,
}

fn mode() -> Mode {
    match std::env::var("ARCHDIFF_FOLD_MODE").as_deref() {
        Ok("indirect") => Mode { indirect: true, subgroup: 0 },
        Ok("subgroup") => Mode { indirect: false, subgroup: 32 },
        Ok("subgroup-indirect") => Mode { indirect: true, subgroup: 32 },
        _ => Mode { indirect: false, subgroup: 0 },
    }
}

fn compare(program: &NativeProgram, grid: [u32; 3], threads: u32, mode: Mode, seed: u64) -> Result<Option<(u32, usize)>, String> {
    let StageIo::Cs(cs) = &program.io else { return Err("not a compute program".into()) };
    let (module, _) = victory_shader::emit::with_host_max_wave(32, || {
        catch_unwind(AssertUnwindSafe(|| crate::driver::translate_with_registers(program)))
    })
    .map_err(|p| format!("translate: panic {}", panic_text(p)))?
    .map_err(|e| format!("translate: {e}"))?;
    let folded = match victory_vulkan::wg_fold::fold_subgroup(&module, threads, mode.indirect, mode.subgroup) {
        Ok(f) => f,
        Err(_) => return Ok(None),
    };
    let local = cs.threads.map(|t| t.max(1));
    assert_eq!(folded.local, local);
    // The rewrite must stay a valid Vulkan module (`spirv-val`).
    if let Some(why) = crate::validate::validate(&folded.spirv).reason() {
        return Err(format!("the folded module does not validate: {why}"));
    }
    let mut flat = Vec::new();
    for z in 0..grid[2] {
        for y in 0..grid[1] {
            for x in 0..grid[0] {
                flat.push([x, y, z]);
            }
        }
    }
    let k = folded.k;
    let mut wide = Vec::new();
    for z in 0..grid[2] {
        for y in 0..grid[1] {
            // Indirect keeps the whole grid (surplus groups exit); direct launches ceil(X / K).
            let groups_x = if mode.indirect { grid[0] } else { grid[0].div_ceil(k) };
            for x in 0..groups_x {
                wide.push([x, y, z]);
            }
        }
    }
    let (a, notes_a) = run(program, &module, local, &flat, None, None, seed)?;
    let (push, num) = if mode.indirect { (Some(0), Some(grid)) } else { (Some(grid[0]), None) };
    let (b, notes_b) = run(program, &folded.spirv, [local[0] * k, local[1], local[2]], &wide, push, num, seed)?;
    if a != b {
        let first = a.stored.keys().chain(b.stored.keys()).find(|k| a.stored.get(k) != b.stored.get(k));
        return Err(format!(
            "folded and unfolded differ (k={k}, grid {grid:?}): {} vs {} stored bytes, {} vs {} texels, first byte {first:x?} ({:x?} vs {:x?}); notes {} vs {}",
            a.stored.len(),
            b.stored.len(),
            a.images.len(),
            b.images.len(),
            first.and_then(|k| a.stored.get(k)),
            first.and_then(|k| b.stored.get(k)),
            notes_a.len(),
            notes_b.len(),
        ));
    }
    if notes_b.len() > notes_a.len() {
        return Err(format!("the folded side has new undefined behaviour: {:?}", notes_b.iter().take(2).collect::<Vec<_>>()));
    }
    Ok(Some((k, a.stored.len() + a.images.len())))
}

/// 1D with a tail, 2D and 3D grids.
const GRIDS: [[u32; 3]; 4] = [[5, 1, 1], [11, 1, 1], [7, 3, 1], [5, 2, 2]];

#[test]
#[ignore = "needs the title's shaders.rpf"]
fn wg_fold_matches_unfolded() {
    let Some(data) = archive::open() else { return };
    // `ARCHDIFF_FOLD_FILTER=<record name substring>` (with `ARCHDIFF_FOLD_LIMIT`, default 16) takes the whole family
    // instead of the hash list: the way to find programs whose random memory reaches a store.
    let filter = std::env::var("ARCHDIFF_FOLD_FILTER").unwrap_or_default();
    let limit: usize = std::env::var("ARCHDIFF_FOLD_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    if filter.is_empty() {
        let hashes = std::env::var("ARCHDIFF_FOLD_HASH").unwrap_or_else(|_| DEFAULT.to_owned());
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("ARCHDIFF_HASH", &hashes) };
    }
    let seed = std::env::var("ARCHDIFF_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(7u64);
    let threads = std::env::var("ARCHDIFF_FOLD_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(64u32);
    silence_panics();
    let (mut folded, mut bad) = (0, Vec::new());
    for e in archive::compute(&data, &filter, limit) {
        for grid in GRIDS {
            match compare(&e.program, grid, threads, mode(), seed) {
                Ok(Some((k, stores))) => {
                    folded += 1;
                    println!("{} {}: folded k={k}, grid {grid:?}: identical, {stores} stores", e.hash, e.name);
                }
                Ok(None) => println!("{} {}: not foldable", e.hash, e.name),
                Err(why) => {
                    println!("{} {}: grid {grid:?}: {why}", e.hash, e.name);
                    bad.push(why);
                }
            }
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
    assert!(folded > 0, "no program folded");
}
