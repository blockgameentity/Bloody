//! G21: what the root-table level of the translated kernels' dependent load chain costs, on real tail kernels.
//!
//! A kernel reads `block[slot]` (the parameter slice: ReBAR VRAM), the view record at `table + off` (the title's
//! root table: in the live run a host-memory import read over PCIe) and then the data. `docs/status/table-chain-2026-12-20.md`
//! has the chain, the static census and the hypothesis this gate decides: that the tail's flat 12-18 us per bind
//! is the serial PCIe round trips of those table reads. The placements of the same translated module, same
//! dispatch, same guard (always VRAM, as live):
//!
//! | case | tables / view records | data views |
//! |---|---|---|
//! | `live` | host import | host import |
//! | `mirror` | VRAM (what `VICTORY_TABLE_MIRROR` builds) | host import |
//! | `chain-only` | host import | VRAM |
//! | `all-vram` | VRAM | VRAM |
//! | `guard-hit` | VRAM, one allocation | the same; the guard's table lists it as one hot range |
//! | `guard-miss` | VRAM, one allocation | the same; every lookup searches a live-sized table |
//!
//! `live - mirror` is what the mirror buys; `chain-only - all-vram` is the chain with its data in VRAM; `all-vram`
//! is the translation and the launch alone. Every case dispatches `VICTORY_G21_REPS` (default 8) times between two
//! timestamps with a compute barrier between them (a real frame's back-to-back dependent dispatches) and
//! reports the median of `VICTORY_G21_RUNS` (default 101) in microseconds per dispatch; `reps=1` is also printed
//! (the launch and both timestamps are then most of the number).
//!
//! `scripts/gpu env VICTORY_GATES=G21 VICTORY_G14_SPV_CACHE=<spirv-...-w32-...-il dir> cargo nextest run -p victory-vulkan g21_table_chain --no-capture`
//!
//! Switches: `VICTORY_G21_HASH=<hash,hash,...>` (default: the five tail kernels of the census),
//! `VICTORY_G21_GROUPS` (default 1), `VICTORY_G21_VIEW_KIB` (data view size, default 256), `VICTORY_G21_RUNS`, `VICTORY_G21_REPS`.
//! The fixture is built from the module itself (`g21_fixture`: every root slot and table offset its helper calls
//! name get a view record or a base); the data is xorshift noise, so a kernel whose first loads steer it out early
//! shows its prologue only, which is the part this gate is about.

use ash::vk;

use super::g14_host_vram::{Buf, IMPORT_RANGES, TABLE_BUF_BYTES, bind_compute};
use super::g14_real::{noise, put, record};
use super::g14_spv::load_real;
use super::g21_fixture::{RootUse, records, root_uses};
use super::{opted_in, say};
use crate::device::Device;
use crate::pipeline::{Bound, Layout, POINTER_CHECK_SLOT, Pipeline, write_compute_parameters};
use crate::sanitize::{ImportTable, MAX_ENTRIES, TABLE_BYTES};
use crate::sanitize_publish::{COUNTER_AT, FLAG_AT, HEADER_BYTES, HEAP_BYTES, SLOTS_AT};

const DEFAULT_HASHES: &str = "11be6dc9afc5454b,93f414528560bb2d,682e3ecc7c05a276,05a5cd9cf95884a8,814e62c4f60efed3";

/// Where each unit of one case lives: `true` = host import.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Case {
    pub name: &'static str,
    pub tables_host: bool,
    pub data_host: bool,
    pub guard: Guard,
}

/// How the pointer guard finds the case's buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Guard {
    /// A range per buffer, padded to `IMPORT_RANGES`: the two widest buffers hit the hot pair.
    Buffers,
    /// All buffers in one allocation listed as one range: every lookup hits the hot pair.
    Hit,
    /// The same allocation listed as one range per buffer (gaps between them), behind two wider decoys and
    /// `VICTORY_G21_RANGES` (600, a live run's count) entries: every lookup runs the search.
    Miss,
}

pub(super) const CASES: [Case; 6] = [
    Case { name: "live", tables_host: true, data_host: true, guard: Guard::Buffers },
    Case { name: "mirror", tables_host: false, data_host: true, guard: Guard::Buffers },
    Case { name: "chain-only", tables_host: true, data_host: false, guard: Guard::Buffers },
    Case { name: "all-vram", tables_host: false, data_host: false, guard: Guard::Buffers },
    Case { name: "guard-hit", tables_host: false, data_host: false, guard: Guard::Hit },
    Case { name: "guard-miss", tables_host: false, data_host: false, guard: Guard::Miss },
];

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

pub(super) struct Fixture<'a> {
    pub dev: &'a Device,
    pub stage: &'a Buf,
    pub align: u64,
    pub uses: &'a std::collections::BTreeMap<u32, RootUse>,
    pub view_len: u32,
}

/// Everything one case binds, kept alive while it runs.
pub(super) struct Bufs {
    _data: Vec<Buf>,
    _tables: Vec<Buf>,
    pub guard: Buf,
    pub param_off: u32,
    /// The slice's `(root slot, address)` words: G22 writes a second, identical slice from them.
    pub words: Vec<(u32, u64)>,
}

pub(super) fn build(f: &Fixture<'_>, case: Case) -> Result<Bufs, String> {
    if case.guard != Guard::Buffers {
        return build_in_one(f, case);
    }
    let (dev, stage) = (f.dev, f.stage);
    // Four data buffers the views take in turn: the kernel's loads and stores land in memory of the case's kind.
    let data: Vec<Buf> = (0..4).map(|_| Buf::alloc(dev, u64::from(f.view_len), f.align, case.data_host, false)).collect::<Result<_, _>>()?;
    for (i, d) in data.iter().enumerate() {
        put(dev, stage, d, case.data_host, 0, &noise(0x9E37_79B9 ^ (i as u32 + 1).wrapping_mul(0x85EB_CA6B), f.view_len as usize))?;
    }
    let mut words: Vec<(u32, u64)> = Vec::new();
    let mut tables = Vec::new();
    let mut ranges: Vec<(u64, u64)> = data.iter().map(|b| (b.addr, b.size)).collect();
    let recs = records(f.uses);
    for (&slot, u) in f.uses {
        if u.table {
            let mut w = vec![0u32; TABLE_BUF_BYTES as usize / 4];
            for (n, &(_, idx)) in recs.iter().filter(|(s, _)| *s == slot).enumerate() {
                let at = idx as usize * 8;
                if at + 8 > w.len() {
                    continue;
                }
                w[at..at + 8].copy_from_slice(&record(idx, f.view_len, data[n % data.len()].addr, 4));
            }
            let t = Buf::alloc(dev, TABLE_BUF_BYTES, f.align, case.tables_host, false)?;
            put(dev, stage, &t, case.tables_host, 0, bytemuck::cast_slice(&w))?;
            ranges.push((t.addr, t.size));
            words.push((slot, t.addr));
            tables.push(t);
        } else {
            words.push((slot, data[0].addr));
        }
    }
    // The guard's own range table, padded to a live run's ~238 ranges so the search costs what it does there.
    for i in 0..(IMPORT_RANGES + 16) {
        if ImportTable::of(ranges.iter().copied()).len() >= IMPORT_RANGES {
            break;
        }
        let dummy = 0x7000_0000_0000_0000u64 + (i as u64) * 0x0200_0000;
        if !ranges.iter().any(|&(a, s)| dummy < a + s && dummy + 4096 > a) {
            ranges.push((dummy, 4096));
        }
    }
    let guard = guard_table(f, ranges)?;
    words.push((POINTER_CHECK_SLOT, guard.addr));
    let param_off = write_compute_parameters(&words);
    Ok(Bufs { _data: data, _tables: tables, guard, param_off, words })
}

/// Bytes from one buffer of [`build_in_one`]'s allocation to the next. The rest is backed and in no range of
/// `Guard::Miss`: two ranges in a bucket of the guard's directory, as most of a live load's have.
const STRIDE: u64 = 4 << 20;

/// What a live load's imports are aligned to.
const PAGE: u64 = 1 << 16;

/// [`build`] with every buffer in one device-local allocation, so `Guard::Hit` and `Guard::Miss` differ in the
/// guard's table alone.
fn build_in_one(f: &Fixture<'_>, case: Case) -> Result<Bufs, String> {
    let tables = f.uses.values().filter(|u| u.table).count() as u64;
    let arena = Buf::alloc(f.dev, (4 + tables + 1) * STRIDE, f.align, false, false)?;
    let (mut at, mut ranges, mut parts) = (arena.addr.next_multiple_of(PAGE) - arena.addr, Vec::new(), Vec::new());
    let mut place = |bytes: &[u8]| {
        let (addr, span) = (arena.addr + at, (bytes.len() as u64).next_multiple_of(PAGE));
        assert!(span < STRIDE);
        parts.push((at, bytes.to_vec()));
        ranges.push((addr, span));
        at += STRIDE;
        addr
    };
    let data: Vec<u64> = (1..=4u32).map(|i| place(&noise(0x9E37_79B9 ^ i.wrapping_mul(0x85EB_CA6B), f.view_len as usize))).collect();
    let (recs, mut words) = (records(f.uses), Vec::new());
    for (&slot, u) in f.uses {
        if !u.table {
            words.push((slot, data[0]));
            continue;
        }
        let mut w = vec![0u32; TABLE_BUF_BYTES as usize / 4];
        for (n, &(_, idx)) in recs.iter().filter(|(s, _)| *s == slot).enumerate() {
            if let Some(r) = w.get_mut(idx as usize * 8..idx as usize * 8 + 8) {
                r.copy_from_slice(&record(idx, f.view_len, data[n % data.len()], 4));
            }
        }
        words.push((slot, place(bytemuck::cast_slice(&w))));
    }
    for (at, bytes) in &parts {
        put(f.dev, f.stage, &arena, false, *at as usize, bytes)?;
    }
    let ranges = if case.guard == Guard::Hit {
        vec![(arena.addr, arena.size)]
    } else {
        // Two decoys wider than any buffer take the hot pair, then narrow ones up to the live count.
        let decoy = |i: u64| 0x7000_0000_0000_0000 + i * 0x1000_0000;
        ranges.extend((0..2).map(|i| (decoy(i), 0x800_0000)));
        let more = u64::from(env_u32("VICTORY_G21_RANGES", 600)).saturating_sub(ranges.len() as u64);
        ranges.extend((2..2 + more).map(|i| (decoy(i), 4096)));
        ranges
    };
    let guard = guard_table(f, ranges)?;
    words.push((POINTER_CHECK_SLOT, guard.addr));
    let param_off = write_compute_parameters(&words);
    Ok(Bufs { _data: vec![arena], _tables: Vec::new(), guard, param_off, words })
}

/// The guard's header and a table of `ranges`, in ReBAR VRAM as in a live run (`Class::Upload`): device-local here.
fn guard_table(f: &Fixture<'_>, ranges: Vec<(u64, u64)>) -> Result<Buf, String> {
    let table = ImportTable::of(ranges);
    assert!(table.len() <= MAX_ENTRIES && table.dropped() == 0);
    let guard = Buf::alloc(f.dev, HEAP_BYTES as u64, f.align, false, false)?;
    let mut g = vec![0u8; HEAP_BYTES];
    crate::sanitize_publish::put_flat(&mut g, &table.pairs());
    g[0..8].copy_from_slice(&(guard.addr + SLOTS_AT as u64).to_le_bytes());
    g[SLOTS_AT..SLOTS_AT + TABLE_BYTES].copy_from_slice(bytemuck::cast_slice(&table.words()));
    put(f.dev, f.stage, &guard, false, 0, &g)?;
    Ok(guard)
}

/// Microseconds per dispatch of `runs` timed command buffers, each `reps` dispatches with a barrier between them.
#[allow(clippy::too_many_arguments)]
fn time_us(dev: &Device, layout: &Layout, bound: &Bound, pipe: &Pipeline, off: u32, groups: u32, reps: u32, runs: u32, period_ns: f64) -> Result<Vec<f64>, String> {
    let qp = unsafe { dev.device().create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None) }.map_err(|e| e.to_string())?;
    let (pool, fence) = (dev.pool()?, unsafe { dev.device().create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| e.to_string())?);
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
    let mut times = Vec::with_capacity(runs as usize);
    for run in 0..runs + 5 {
        let mut cb = pool.buffer()?;
        cb.begin()?;
        unsafe { dev.device().cmd_reset_query_pool(cb.raw(), qp, 0, 2) };
        cb.bind_compute_pipeline(pipe.handle(), layout.handle());
        bind_compute(&cb, bound, layout, off);
        unsafe {
            dev.device().cmd_write_timestamp(cb.raw(), vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
            for r in 0..reps {
                dev.device().cmd_dispatch(cb.raw(), groups, 1, 1);
                if r + 1 < reps {
                    dev.device().cmd_pipeline_barrier(cb.raw(), vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
                }
            }
            dev.device().cmd_write_timestamp(cb.raw(), vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
        }
        cb.end()?;
        dev.submit(&cb, &[], &[], fence)?;
        unsafe {
            dev.device().wait_for_fences(&[fence], true, 10_000_000_000).map_err(|e| e.to_string())?;
            dev.device().reset_fences(&[fence]).map_err(|e| e.to_string())?;
        }
        if run >= 5 {
            let mut t = [0u64; 2];
            unsafe { dev.device().get_query_pool_results(qp, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.map_err(|e| e.to_string())?;
            times.push(t[1].saturating_sub(t[0]) as f64 * period_ns * 1e-3 / f64::from(reps));
        }
    }
    unsafe { dev.device().destroy_fence(fence, None); dev.device().destroy_query_pool(qp, None); }
    times.sort_by(f64::total_cmp);
    Ok(times)
}

/// `(p10, p50, p90)` of a sorted sample.
pub(super) fn quantiles(sorted: &[f64]) -> (f64, f64, f64) {
    let at = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize];
    (at(0.1), at(0.5), at(0.9))
}

#[test]
fn g21_table_chain() {
    if !opted_in("G21") {
        return say("G21", "SKIP", "opt-in: VICTORY_GATES=G21");
    }
    let dev = match crate::device::create(c"g21_table_chain", &[]) {
        Ok(Some(d)) => d,
        Ok(None) => return say("G21", "SKIP", "no Vulkan device"),
        Err(e) => panic!("device: {e}"),
    };
    let (layout, mut host_p, mut p2) = (Layout::new(&dev).expect("layout"), vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default(), vk::PhysicalDeviceProperties2::default());
    p2.p_next = std::ptr::from_mut(&mut host_p).cast();
    unsafe { dev.instance().get_physical_device_properties2(dev.physical(), &mut p2) };
    let bound = Bound::new(&dev, &layout).expect("bound");
    let (groups, runs, reps, view_kib) = (env_u32("VICTORY_G21_GROUPS", 1), env_u32("VICTORY_G21_RUNS", 101), env_u32("VICTORY_G21_REPS", 8), env_u32("VICTORY_G21_VIEW_KIB", 256));
    let view_len = view_kib * 1024;
    let stage = Buf::alloc(&dev, u64::from(view_len).max(TABLE_BUF_BYTES).max(HEAP_BYTES as u64).next_multiple_of(4096), 4096, false, true).expect("staging");
    let align = host_p.min_imported_host_pointer_alignment.max(4096);
    let period = f64::from(p2.properties.limits.timestamp_period);
    let hashes = std::env::var("VICTORY_G21_HASH").unwrap_or_else(|_| DEFAULT_HASHES.to_owned());
    let (mut summaries, mut bad) = (Vec::new(), Vec::new());
    for hash in hashes.split(',').map(str::trim).filter(|h| !h.is_empty()) {
        let (spv, src) = match load_real(hash) {
            Ok(m) => m,
            Err(e) => { summaries.push(format!("{hash} no module ({e})")); continue; }
        };
        let uses = root_uses(&spv);
        let module = dev.shader_module(&spv).expect("the translated module");
        let pipe = match Pipeline::compute(&dev, &layout, &module, vk::PipelineCache::null()) {
            Ok(p) => p,
            Err(e) => { bad.push(format!("{hash}: the driver refused the module: {e}")); continue; }
        };
        let roots: Vec<String> = uses.iter().map(|(s, u)| format!("{s}:{}", if u.table { format!("{}v", u.offs.len()) } else { "base".to_owned() })).collect();
        eprintln!("G21 {hash} groups={groups} runs={runs} reps={reps} module={src} roots=[{}]\n  {:<12} {:>9} {:>9} {:>9} {:>8}  guard", roots.join(" "), "case", "p10 us", "p50 us", "p90 us", "vs all");
        let fx = Fixture { dev: &dev, stage: &stage, align, uses: &uses, view_len };
        let mut p50 = Vec::new();
        for case in CASES {
            let b = build(&fx, case).unwrap_or_else(|e| panic!("{hash} {}: {e}", case.name));
            let t = time_us(&dev, &layout, &bound, &pipe, b.param_off, groups, reps, runs, period).unwrap_or_else(|e| panic!("{hash} {}: {e}", case.name));
            let (lo, mid, hi) = quantiles(&t);
            let mut hdr = vec![0u8; HEADER_BYTES];
            let _ = super::g14_real::get(&dev, &stage, &b.guard, false, 0, HEADER_BYTES).map(|h| hdr = h);
            let word = |at: usize| u32::from_le_bytes(hdr[at..at + 4].try_into().unwrap());
            let all = p50.iter().find(|(n, _): &&(&str, f64)| *n == "all-vram").map_or(mid, |(_, m)| *m);
            eprintln!("  {:<12} {lo:>9.2} {mid:>9.2} {hi:>9.2} {:>7.2}x  refused={} flag={}", case.name, mid / all, word(COUNTER_AT), word(FLAG_AT));
            p50.push((case.name, mid));
        }
        let get = |n: &str| p50.iter().find(|(c, _)| *c == n).map_or(f64::NAN, |(_, m)| *m);
        let (live, mirror, chain, vram) = (get("live"), get("mirror"), get("chain-only"), get("all-vram"));
        let (hit, miss) = (get("guard-hit"), get("guard-miss"));
        summaries.push(format!("{hash} live={live:.1}us mirror={mirror:.1}us (saves {:.1}us = {:.0}%) chain-only={chain:.1}us all-vram={vram:.1}us guard-hit={hit:.1}us guard-miss={miss:.1}us (the search is {:.0}%)", live - mirror, 100.0 * (live - mirror) / live, 100.0 * (miss - hit) / miss));
    }
    let summary = format!("[{} groups={groups} reps={reps}]", summaries.join(" | "));
    if bad.is_empty() { say("G21", "PASS", &summary); } else { say("G21", "FAIL", &format!("{summary} {}", bad.join("; "))); }
    assert!(bad.is_empty(), "{bad:?}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_four_cases_isolate_the_tables_from_the_data() {
        let names: Vec<_> = CASES[..4].iter().map(|c| (c.name, c.tables_host, c.data_host)).collect();
        assert_eq!(names, [("live", true, true), ("mirror", false, true), ("chain-only", true, false), ("all-vram", false, false)]);
        // live - mirror moves only the tables; chain-only - all-vram moves only the tables
        assert_eq!((CASES[0].data_host == CASES[1].data_host, CASES[0].tables_host != CASES[1].tables_host), (true, true));
        assert_eq!((CASES[2].data_host == CASES[3].data_host, CASES[2].tables_host != CASES[3].tables_host), (true, true));
    }

    #[test]
    fn quantiles_pick_the_sorted_positions() {
        let v: Vec<f64> = (0..101).map(f64::from).collect();
        assert_eq!(quantiles(&v), (10.0, 50.0, 90.0));
        assert_eq!(quantiles(&[4.0]), (4.0, 4.0, 4.0));
    }
}
