//! G22: where the tail's ~10-15 us per bind above the kernels' isolated time goes, by replaying the live command
//! stream's shape around real translated kernels, one factor at a time.
//!
//! G21 timed five tail kernels alone (1-8 us each, mirroring tables saved 0-4 %), G16 a barrier (0.56 us). The live
//! tail costs 17-22 us a bind. So the rest is in what surrounds a dispatch in the live stream
//! (`docs/status/g22-dispatch-shape-2026-12-20.md`): the pipeline switch, the parameter-slice set, the folded
//! sibling's second bind and X push (`wg_fold`, default on), the profiler's own `ALL_COMMANDS` timestamp mark (a
//! drain before every bind), the barrier, and data that is megabytes in host memory, not kilobytes.
//!
//! The same `n` dispatches (same entries, same kernel work, `groups` groups each) are recorded in different shapes
//! (`g22_plan`) and timed in one command buffer between two timestamps; the result is microseconds per dispatch, median
//! of `VICTORY_G22_RUNS`, the two outer timestamps subtracted:
//!
//! | shape | what it adds to the one before |
//! |---|---|
//! | `grouped` | the floor: `AAAA BBBB CCCC`, a pipeline bind and a parameter set per run |
//! | `grouped+rebind` | a bind of the pipeline already bound and a no-op parameter set before every dispatch |
//! | `grouped+altparam` | a parameter-slice change (two identical slices) every dispatch, no pipeline change |
//! | `inter` | `ABC ABC`: the live tail's shape, a pipeline switch and a slice change every dispatch |
//! | `inter+barrier` | a `COMPUTE -> COMPUTE` barrier after every dispatch |
//! | `inter+mark all/top/bottom` | the profiler's timestamp mark before every bind |
//! | `fold both` / `fold lazy` | foldable kernels only: base bind + sibling bind + push X (today) / sibling bind + push X |
//! | `full` | `inter` with barrier, both fold binds and an `ALL_COMMANDS` mark: everything a profiled live dispatch records |
//!
//! Then the data: `inter` again with the views `VICTORY_G22_SWEEP_KIB` KiB each (default 256, 4096, 16384) in host
//! memory vs VRAM, tables in host memory both times (G21's `live` and `chain-only`).
//!
//! `scripts/gpu env VICTORY_GATES=G22 VICTORY_G14_SPV_CACHE=<spirv-...-w32-...-il dir> cargo nextest run -p victory-vulkan g22_dispatch_shape --no-capture`
//!
//! Switches: `VICTORY_G22_N` dispatches per run (default 1024, at most 4000), `_RUNS` (31), `_GROUPS` (16), `_VIEW_KIB` (data view,
//! 1024), `_HASH` (named modules, default G21's five), `_AUTO` (further compute modules from the cache spread over their
//! sizes, default 16; `0` = only the named ones), `_MAX_KIB` (largest auto module, 96), `_SCAN` (cache files read, 3000),
//! `_SWEEP_KIB`, `_SWEEP_PIPES` (default 8; `_SWEEP_KIB=` empty skips the sweep).

use ash::vk;

use super::g14_host_vram::{Buf, TABLE_BUF_BYTES, bind_compute};
use super::g21_fixture::root_uses;
use super::g21_table_chain::{Bufs, CASES, Fixture, build, quantiles};
use super::g22_modules::pick;
use super::g22_plan::{Fold, Mark, Op, Order, Shape, plan};
use super::{opted_in, say};
use crate::command::CommandBuffer;
use crate::descriptor::bound::CommandBindState;
use crate::device::Device;
use crate::pipeline::{Bound, Layout, Pipeline, write_compute_parameters};
use crate::sanitize_publish::HEAP_BYTES;

const DEFAULT_HASHES: &str = "11be6dc9afc5454b,93f414528560bb2d,682e3ecc7c05a276,05a5cd9cf95884a8,814e62c4f60efed3";
const WARM_RUNS: u32 = 5;

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// One kernel of the rig: its pipeline, its folded sibling and its two identical parameter slices.
#[derive(Clone)]
struct Entry {
    base: vk::Pipeline,
    fold: Option<(vk::Pipeline, u32)>,
    param: u32,
    param_alt: u32,
    groups: u32,
}

struct Rig<'a> {
    dev: &'a Device,
    layout: &'a Layout,
    bound: &'a Bound,
    period: f64,
}

fn set_param(r: &Rig<'_>, cb: &CommandBuffer<'_>, state: &mut CommandBindState, off: u32) {
    if r.bound.uses_descriptor_buffer() {
        assert!(state.try_record_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, r.layout.handle(), &[], &[off]));
    } else {
        bind_compute(cb, r.bound, r.layout, off);
    }
}

/// Records `ops` the way the stream does: a persistent descriptor state, `bind_compute_pipeline` for the title's bind.
fn emit(r: &Rig<'_>, cb: &CommandBuffer<'_>, qp: vk::QueryPool, entries: &[Entry], ops: &[Op], mark: Mark, fold: Fold) {
    let d = r.dev.device();
    let mut state = CommandBindState::default();
    let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
    let stage = match mark {
        Mark::Top => vk::PipelineStageFlags2::TOP_OF_PIPE,
        Mark::Bottom => vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
        _ => vk::PipelineStageFlags2::ALL_COMMANDS,
    };
    for op in ops {
        match *op {
            Op::Mark(q) => unsafe { d.cmd_write_timestamp2(cb.raw(), stage, qp, 2 + q) },
            Op::BindBase(e) => cb.bind_compute_pipeline(entries[e].base, r.layout.handle()),
            Op::BindFold(e) => unsafe { d.cmd_bind_pipeline(cb.raw(), vk::PipelineBindPoint::COMPUTE, entries[e].fold.expect("a folded entry").0) },
            Op::PushX(e) => unsafe {
                d.cmd_push_constants(cb.raw(), r.layout.handle(), crate::wg_fold::X_PUSH_STAGES, crate::wg_fold::X_PUSH_OFFSET, &entries[e].groups.to_le_bytes());
            },
            Op::Param(e, alt) => set_param(r, cb, &mut state, if alt { entries[e].param_alt } else { entries[e].param }),
            Op::Dispatch(e) => {
                let en = &entries[e];
                let groups = match (fold, en.fold) {
                    (Fold::Off, _) | (_, None) => en.groups,
                    (_, Some((_, k))) => en.groups.div_ceil(k),
                };
                unsafe { d.cmd_dispatch(cb.raw(), groups, 1, 1) };
            }
            Op::Barrier => unsafe {
                d.cmd_pipeline_barrier(cb.raw(), vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
            },
        }
    }
}

/// Total microseconds between the two outer timestamps of `runs` command buffers recording `n` dispatches in `shape`.
fn time_total(r: &Rig<'_>, entries: &[Entry], shape: Shape, n: u32, runs: u32) -> Result<Vec<f64>, String> {
    let ops = plan(entries.len().max(1), n, shape);
    let queries = 2 + super::g22_plan::marks(&ops);
    let dev = r.dev;
    let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(queries);
    let qp = unsafe { dev.device().create_query_pool(&info, None) }.map_err(|e| e.to_string())?;
    let (pool, fence) = (dev.pool()?, unsafe { dev.device().create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| e.to_string())?);
    let mut times = Vec::with_capacity(runs as usize);
    for run in 0..runs + WARM_RUNS {
        let mut cb = pool.buffer()?;
        cb.begin()?;
        unsafe {
            dev.device().cmd_reset_query_pool(cb.raw(), qp, 0, queries);
            dev.device().cmd_write_timestamp(cb.raw(), vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
        }
        emit(r, &cb, qp, entries, &ops, shape.mark, shape.fold);
        unsafe { dev.device().cmd_write_timestamp(cb.raw(), vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1) };
        cb.end()?;
        dev.submit(&cb, &[], &[], fence)?;
        unsafe {
            dev.device().wait_for_fences(&[fence], true, 20_000_000_000).map_err(|e| e.to_string())?;
            dev.device().reset_fences(&[fence]).map_err(|e| e.to_string())?;
        }
        if run >= WARM_RUNS {
            let mut t = [0u64; 2];
            unsafe { dev.device().get_query_pool_results(qp, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.map_err(|e| e.to_string())?;
            times.push(t[1].saturating_sub(t[0]) as f64 * r.period * 1e-3);
        }
    }
    unsafe {
        dev.device().destroy_fence(fence, None);
        dev.device().destroy_query_pool(qp, None);
    }
    times.sort_by(f64::total_cmp);
    Ok(times)
}

/// Microseconds per dispatch `(p10, p50, p90)`, the empty command buffer's time taken off.
fn per_dispatch(r: &Rig<'_>, entries: &[Entry], shape: Shape, n: u32, runs: u32, empty_us: f64) -> Result<(f64, f64, f64), String> {
    let t = time_total(r, entries, shape, n, runs)?;
    let (lo, mid, hi) = quantiles(&t);
    let f = |x: f64| (x - empty_us) / f64::from(n);
    Ok((f(lo), f(mid), f(hi)))
}

/// One built kernel: keeps its module, pipelines and buffers alive.
struct Kernel {
    hash: String,
    spv: Vec<u8>,
    _module: crate::device::ShaderModule,
    pipe: Pipeline,
    fold: Option<(Pipeline, crate::device::ShaderModule, u32)>,
}

fn kernels(dev: &Device, layout: &Layout, mods: Vec<(String, Vec<u8>)>) -> Vec<Kernel> {
    let mut out = Vec::new();
    for (hash, spv) in mods {
        let Ok(module) = dev.shader_module(&spv) else { eprintln!("G22 {hash}: module refused, left out"); continue };
        let pipe = match Pipeline::compute(dev, layout, &module, vk::PipelineCache::null()) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("G22 {hash}: the driver refused the module ({e}), left out");
                continue;
            }
        };
        let fold = if layout.supports_wg_fold_push() {
            crate::wg_fold::folded(&spv).and_then(|f| {
                let m = dev.shader_module(&f.spirv).ok()?;
                let p = Pipeline::compute(dev, layout, &m, vk::PipelineCache::null()).ok()?;
                Some((p, m, f.k))
            })
        } else {
            None
        };
        out.push(Kernel { hash, spv, _module: module, pipe, fold });
    }
    out
}

/// Fixtures for `ks` at one data size and placement: the entries and the buffers that must live while they run.
fn fixtures(dev: &Device, stage: &Buf, align: u64, ks: &[&Kernel], view_len: u32, case: usize, groups: u32) -> Result<(Vec<Entry>, Vec<Bufs>), String> {
    let (mut entries, mut keep) = (Vec::new(), Vec::new());
    for k in ks {
        let uses = root_uses(&k.spv);
        let b = build(&Fixture { dev, stage, align, uses: &uses, view_len }, CASES[case])?;
        let alt = write_compute_parameters(&b.words);
        entries.push(Entry { base: k.pipe.handle(), fold: k.fold.as_ref().map(|(p, _, f)| (p.handle(), *f)), param: b.param_off, param_alt: alt, groups });
        keep.push(b);
    }
    Ok((entries, keep))
}

/// The ladder: `(name, shape, on the foldable subset)`.
fn ladder() -> Vec<(&'static str, Shape, bool)> {
    let g = Shape::GROUPED;
    let i = Shape::INTER;
    vec![
        ("grouped", g, false),
        ("grouped+rebind", Shape { rebind: true, ..g }, false),
        ("grouped+altparam", Shape { alt_param: true, ..g }, false),
        ("grouped+rebind+altparam", Shape { rebind: true, alt_param: true, ..g }, false),
        ("inter", i, false),
        ("inter+barrier", Shape { barrier: true, ..i }, false),
        ("inter+mark all", Shape { mark: Mark::All, ..i }, false),
        ("inter+mark top", Shape { mark: Mark::Top, ..i }, false),
        ("inter+mark bottom", Shape { mark: Mark::Bottom, ..i }, false),
        ("fold: inter (unfolded)", i, true),
        ("fold: grouped both", Shape { fold: Fold::Both, ..g }, true),
        ("fold: inter both (today)", Shape { fold: Fold::Both, ..i }, true),
        ("fold: inter lazy", Shape { fold: Fold::Lazy, ..i }, true),
        ("fold: full both+barrier+mark all", Shape { fold: Fold::Both, barrier: true, mark: Mark::All, ..i }, true),
        ("fold: full lazy+barrier+mark all", Shape { fold: Fold::Lazy, barrier: true, mark: Mark::All, ..i }, true),
        ("full unfolded: barrier+mark all", Shape { barrier: true, mark: Mark::All, ..i }, false),
    ]
}

fn sizes_from(var: Option<String>) -> Vec<u32> {
    let raw = var.unwrap_or_else(|| "256,4096,16384".to_owned());
    raw.split(',').filter_map(|s| s.trim().parse().ok()).collect()
}

#[test]
fn g22_dispatch_shape() {
    if !opted_in("G22") {
        return say("G22", "SKIP", "opt-in: VICTORY_GATES=G22");
    }
    let dev = match crate::device::create(c"g22_dispatch_shape", &[]) {
        Ok(Some(d)) => d,
        Ok(None) => return say("G22", "SKIP", "no Vulkan device"),
        Err(e) => panic!("device: {e}"),
    };
    let (layout, mut host_p, mut p2) = (Layout::new(&dev).expect("layout"), vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default(), vk::PhysicalDeviceProperties2::default());
    p2.p_next = std::ptr::from_mut(&mut host_p).cast();
    unsafe { dev.instance().get_physical_device_properties2(dev.physical(), &mut p2) };
    let bound = Bound::new(&dev, &layout).expect("bound");
    let rig = Rig { dev: &dev, layout: &layout, bound: &bound, period: f64::from(p2.properties.limits.timestamp_period) };
    let n = env_u32("VICTORY_G22_N", 1024).clamp(8, 4000);
    let (runs, groups, view_kib) = (env_u32("VICTORY_G22_RUNS", 31), env_u32("VICTORY_G22_GROUPS", 16), env_u32("VICTORY_G22_VIEW_KIB", 1024));
    let sweep = sizes_from(std::env::var("VICTORY_G22_SWEEP_KIB").ok());
    let biggest = sweep.iter().copied().chain([view_kib]).max().unwrap_or(view_kib) * 1024;
    let align = host_p.min_imported_host_pointer_alignment.max(4096);
    let stage = Buf::alloc(&dev, u64::from(biggest).max(HEAP_BYTES as u64).max(TABLE_BUF_BYTES).next_multiple_of(4096), 4096, false, true).expect("staging");
    let hashes = std::env::var("VICTORY_G22_HASH").unwrap_or_else(|_| DEFAULT_HASHES.to_owned());
    let named: Vec<&str> = hashes.split(',').map(str::trim).filter(|h| !h.is_empty()).collect();
    let mods = pick(&named, env_u32("VICTORY_G22_AUTO", 16) as usize, env_u32("VICTORY_G22_MAX_KIB", 96) as usize * 1024, env_u32("VICTORY_G22_SCAN", 3000) as usize);
    let ks = kernels(&dev, &layout, mods);
    if ks.len() < 2 {
        return say("G22", "FAIL", &format!("only {} usable modules (VICTORY_G14_SPV_CACHE?)", ks.len()));
    }
    let foldable: Vec<&Kernel> = ks.iter().filter(|k| k.fold.is_some()).collect();
    let all: Vec<&Kernel> = ks.iter().collect();
    eprintln!(
        "G22 {} kernels ({} foldable) n={n} runs={runs} groups={groups} view={view_kib}KiB descriptors={}",
        ks.len(),
        foldable.len(),
        if bound.uses_descriptor_buffer() { "descriptor buffer (SetParam)" } else if bound.uses_push_descriptor() { "push descriptor + sets" } else { "sets" },
    );
    eprintln!("G22 kernels: {}", ks.iter().map(|k| format!("{}{}", &k.hash[..8.min(k.hash.len())], if k.fold.is_some() { "*" } else { "" })).collect::<Vec<_>>().join(" "));
    let (entries_all, _keep_a) = fixtures(&dev, &stage, align, &all, view_kib * 1024, 0, groups).expect("fixtures");
    let (entries_fold, _keep_f) = fixtures(&dev, &stage, align, &foldable, view_kib * 1024, 0, groups).expect("fixtures (foldable)");
    let empty = quantiles(&time_total(&rig, &[], Shape::GROUPED, 0, runs).expect("empty")).1;
    eprintln!("  {:<36} {:>8} {:>8} {:>8}   (outer timestamps {empty:.2} us taken off)", "shape", "p10 us", "p50 us", "p90 us");
    let mut res: Vec<(&str, f64)> = Vec::new();
    let mut bad: Vec<String> = Vec::new();
    for (name, shape, fold_set) in ladder() {
        let entries = if fold_set { &entries_fold } else { &entries_all };
        if entries.len() < 2 {
            eprintln!("  {name:<36} skipped: {} entries", entries.len());
            continue;
        }
        match per_dispatch(&rig, entries, shape, n, runs, empty) {
            Ok((lo, mid, hi)) => {
                eprintln!("  {name:<36} {lo:>8.3} {mid:>8.3} {hi:>8.3}");
                res.push((name, mid));
            }
            Err(e) => bad.push(format!("{name}: {e}")),
        }
    }
    let get = |n: &str| res.iter().find(|(k, _)| *k == n).map_or(f64::NAN, |(_, v)| *v);
    let d = |a: &str, b: &str| get(a) - get(b);
    let mut summary = vec![
        format!("grouped {:.2} us", get("grouped")),
        format!("rebind +{:.2}", d("grouped+rebind", "grouped")),
        format!("param change +{:.2}", d("grouped+altparam", "grouped")),
        format!("pipeline switch (inter - rebind+altparam) +{:.2}", d("inter", "grouped+rebind+altparam")),
        format!("inter {:.2} us", get("inter")),
        format!("barrier +{:.2}", d("inter+barrier", "inter")),
        format!("mark all +{:.2} top +{:.2} bottom +{:.2}", d("inter+mark all", "inter"), d("inter+mark top", "inter"), d("inter+mark bottom", "inter")),
        format!("fold: today {:.2} lazy {:.2} (second bind {:.2}; vs unfolded inter {:+.2})", get("fold: inter both (today)"), get("fold: inter lazy"), d("fold: inter both (today)", "fold: inter lazy"), d("fold: inter both (today)", "fold: inter (unfolded)")),
        format!("full {:.2} us", get("full unfolded: barrier+mark all")),
    ];
    // data placement
    let take = (env_u32("VICTORY_G22_SWEEP_PIPES", 8) as usize).min(all.len());
    for kib in sweep {
        let subset: Vec<&Kernel> = all.iter().take(take).copied().collect();
        let mut row = Vec::new();
        for case in [0usize, 2] {
            match fixtures(&dev, &stage, align, &subset, kib * 1024, case, groups).and_then(|(e, keep)| per_dispatch(&rig, &e, Shape::INTER, n, runs, empty).map(|t| (t, keep))) {
                Ok(((lo, mid, hi), _keep)) => {
                    eprintln!("  sweep {kib:>6} KiB data {:<10} {lo:>8.3} {mid:>8.3} {hi:>8.3}", if CASES[case].data_host { "host" } else { "vram" });
                    row.push(mid);
                }
                Err(e) => bad.push(format!("sweep {kib} KiB case {case}: {e}")),
            }
        }
        if let [host, vram] = row[..] {
            summary.push(format!("data {kib} KiB host {host:.2} vram {vram:.2} (+{:.2})", host - vram));
        }
    }
    let line = format!("[{}]", summary.join(" | "));
    if bad.is_empty() { say("G22", "PASS", &line) } else { say("G22", "FAIL", &format!("{line} {}", bad.join("; "))) }
    assert!(bad.is_empty(), "{bad:?}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ladder_pairs_every_comparison_the_summary_makes() {
        let names: Vec<&str> = ladder().iter().map(|l| l.0).collect();
        for needed in ["grouped", "grouped+rebind", "grouped+altparam", "grouped+rebind+altparam", "inter", "inter+barrier", "inter+mark all", "inter+mark top", "inter+mark bottom", "fold: inter (unfolded)", "fold: inter both (today)", "fold: inter lazy", "full unfolded: barrier+mark all"] {
            assert!(names.contains(&needed), "{needed}");
        }
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "names are unique");
    }

    #[test]
    fn fold_shapes_run_on_the_foldable_subset_only() {
        for (name, shape, on_fold) in ladder() {
            assert!(on_fold || shape.fold == Fold::Off, "{name}: a folded shape needs siblings");
        }
        assert!(ladder().iter().any(|(_, s, f)| *f && s.fold == Fold::Off), "the unfolded baseline on the same subset");
        assert!(ladder().iter().all(|(_, s, _)| s.order == Order::Grouped || s.order == Order::Inter));
    }

    #[test]
    fn sweep_sizes_parse_and_an_empty_list_skips() {
        assert_eq!(sizes_from(None), [256, 4096, 16384]);
        assert_eq!(sizes_from(Some("8, 64".into())), [8, 64]);
        assert!(sizes_from(Some(String::new())).is_empty());
    }
}
