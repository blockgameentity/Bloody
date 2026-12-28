//! G14, real-module mode: the **translated** SPIR-V of `fa264909` (`CS_ComputeDerivedLightClusters`) and
//! `eed314ce` (`CS_Primary_GatherCopy`), read from the SPIR-V cache, dispatched with the views of a real frame
//! dump (sizes, element format words, address skew) while each view's *placement* is varied separately: host RAM
//! (`VK_EXT_external_memory_host` import, read over PCIe) or device-local VRAM. The GLSL stand-ins of
//! `g14_host_vram` say what placement costs a trivial kernel; this says how much of the real kernel's time is
//! placement and how much is the translation itself (`all-vram` = translation only).
//!
//! `scripts/gpu env VICTORY_GATES=G14 VICTORY_G14_KIND=lightclusters cargo nextest run -p victory-vulkan g14_real --no-capture`
//! (`VICTORY_G14_KIND=gathercopy` for `eed314ce`). Switches: `VICTORY_G14_GROUPS`, `VICTORY_G14_FRAME_DUMP=<frame-dump.txt>`
//! (take the views from another run's `[VIEWS]` block), `VICTORY_G14_HOT=miss` (no view in the guard's two hot
//! ranges: every lookup is the binary search), `VICTORY_G14_SKEW=0` (host views page-aligned),
//! `VICTORY_G14_SPV_CACHE=<dir>` / `VICTORY_G14_REAL_SPV_<hash>=<file>` (another translation, e.g. an unguarded one).
//!
//! What is bound is what `victory-gpu` binds for a compute dispatch: the shared `Layout`/`Bound`, one parameter
//! slice from `write_compute_parameters` (root slot 0 and 1 = the two root tables, slot 62 = the guard header),
//! 32-byte view records (`VIEW` tag, byte length at +12, address at +16, stride/format word at +24) and the guard's
//! sorted range table (`ImportTable`, ~238 ranges, 1024-entry layout). What differs: contents are xorshift noise
//! (the dump holds no data), so data-dependent branches may not match the title's; the table, header and views are
//! separate allocations, not slices of one 256 MiB chunk; the dispatch is direct (eed314ce is indirect in the run).

use ash::vk;

use super::g14_host_vram::{Buf, IMPORT_RANGES, Kind, TABLE_BUF_BYTES, VIEW_TAG, copy_buf, copy_buf_to, time_dispatch};
use super::g14_spv::{DumpView, dump_views, load_real};
use super::{opted_in, say};
use crate::device::Device;
use crate::pipeline::{Bound, Layout, POINTER_CHECK_SLOT, Pipeline, write_compute_parameters};
use crate::sanitize::{ImportTable, MAX_ENTRIES, TABLE_BYTES};
use crate::sanitize_publish::{COUNTER_AT, FLAG_AT, HEADER_BYTES, HEAP_BYTES, SLOTS_AT};

const BIG: u32 = 1 << 20;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Role { Srv, Uav }

/// One view the module reads or writes: root table, slot (32 bytes per slot), size, word `+24`, the low 12 bits of
/// its host address in the run, and whether the run had it in VRAM (`tiled`/`pool`).
#[derive(Clone, Debug)]
pub(super) struct View { pub table: usize, pub slot: u32, pub len: u32, pub word24: u32, pub skew: u32, pub role: Role, pub run_vram: bool }

impl View {
    fn tag(&self) -> String { format!("t{}s{}-{}", self.table, self.slot, if self.role == Role::Uav { "uav" } else { "srv" }) }
    fn big(&self) -> bool { self.len >= BIG }
}

pub(super) struct Spec { pub name: &'static str, pub hash: &'static str, pub groups: u32, pub views: Vec<View> }

fn v(table: usize, slot: u32, len: u32, word24: u32, skew: u32, role: Role, run_vram: bool) -> View { View { table, slot, len, word24, skew, role, run_vram } }

/// The views the module resolves (its `resolve_table_*_root` calls), with the run `w47-diag`'s `[VIEWS]` values.
pub(super) fn spec(kind: Kind) -> Spec {
    let (name, hash, _, _) = kind.info();
    let views = match kind {
        Kind::LightClusters => vec![
            v(0, 7, 5_990_400, 4, 0xa10, Role::Srv, false), v(1, 0, 48, 4, 0x8b0, Role::Srv, false), v(1, 1, 5_990_400, 4, 0x210, Role::Uav, false),
        ],
        Kind::GatherCopy => vec![
            v(0, 20, 2044, 2044, 0xd80, Role::Srv, false), v(1, 0, 32_768, 8, 0, Role::Srv, true), v(1, 1, 8192, 0x4300_0002, 0, Role::Srv, true),
            v(1, 2, 16_384, 4, 0, Role::Srv, true), v(1, 3, 6_291_456, 0x0300_0001, 0, Role::Srv, true), v(1, 4, 16_384, 4, 0, Role::Srv, true),
            v(1, 7, 16_384, 4, 0, Role::Uav, true), v(1, 8, 6_291_456, 0x0300_0001, 0xf00, Role::Uav, false), v(1, 9, 8192, 0x4300_0002, 0, Role::Uav, true),
            v(1, 10, 16_384, 4, 0, Role::Uav, true),
        ],
    };
    Spec { name, hash, groups: kind.groups(), views }
}

/// Takes size, format word, skew and run placement from a dump's rows (zero-length rows are ignored).
pub(super) fn apply_dump(spec: &mut Spec, dump: &[DumpView]) -> usize {
    let mut hit = 0;
    for view in &mut spec.views {
        if let Some(d) = dump.iter().find(|d| d.table == view.table && d.slot == view.slot && d.len > 0) {
            (view.len, view.word24, view.skew, view.run_vram) = (d.len, d.word24, d.host_low12, d.vram);
            hit += 1;
        }
    }
    hit
}

/// Where each unit lives in one case: `true` = host RAM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Placement { pub label: String, pub tables: bool, pub guard: bool, pub views: Vec<bool> }

/// The cases, reference first. A case that repeats an earlier placement is folded into its label.
pub(super) fn placements(s: &Spec) -> Vec<Placement> {
    let mk = |label: &str, tables: bool, guard: bool, f: &dyn Fn(usize, &View) -> bool| Placement {
        label: label.to_owned(), tables, guard, views: s.views.iter().enumerate().map(|(i, v)| f(i, v)).collect(),
    };
    let mut all = vec![
        mk("all-vram", false, false, &|_, _| false),
        mk("all-host", true, true, &|_, _| true),
        mk("as-run", true, true, &|_, v| !v.run_vram),
        mk("tables+guard-host", true, true, &|_, _| false),
    ];
    for (i, view) in s.views.iter().enumerate().filter(|(_, v)| v.big()) { all.push(mk(&format!("host:{}", view.tag()), false, false, &|j, _| j == i)); }
    if s.views.iter().any(|v| !v.big()) { all.push(mk("host:small-views", false, false, &|_, v| !v.big())); }
    all.push(mk("host-all-but-big", true, true, &|_, v| !v.big()));
    let mut out: Vec<Placement> = Vec::new();
    for p in all {
        match out.iter_mut().find(|o| (o.tables, o.guard, &o.views) == (p.tables, p.guard, &p.views)) {
            Some(o) => { o.label.push('='); o.label.push_str(&p.label); }
            None => out.push(p),
        }
    }
    out
}

/// A view record as the stamping writes it and `resolve_table_*_root` reads it.
pub(super) fn record(slot: u32, len: u32, addr: u64, word24: u32) -> [u32; 8] { [VIEW_TAG, slot, 1, len, addr as u32, (addr >> 32) as u32, word24, 0] }

pub(super) fn noise(seed: u32, n: usize) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n.div_ceil(4)).flat_map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x.to_le_bytes() }).take(n).collect()
}

/// What a view holds in the fixture. The dump has no data, so most views are xorshift noise, but a few words steer the
/// kernel and noise there sends every lane out of range (`changed no output byte`). `eed314ce` reads (table 0 slot 20)
/// the atlas tile size `s62` at `+0x588` of its 2044-byte constant buffer (16: 4096 tiles of 16x16 records fill the
/// 6 MiB R8 views; 8 groups of 8x4 lanes per tile), and (table 1 slot 0) one `(dst tile, src tile)` pair per request,
/// both below 4096: the copy writes tile `dst` of the UAV from tile `src`, so each request writes 256 records.
pub(super) fn fill(spec: &Spec, view: &View, i: usize) -> Vec<u8> {
    let mut data = noise(0x9E37_79B9 ^ (i as u32 + 1).wrapping_mul(0x85EB_CA6B), view.len as usize);
    if spec.hash != "eed314cee7b7ecba" { return data; }
    match (view.table, view.slot) {
        (0, 20) => { data.fill(0); data[0x588..0x58c].copy_from_slice(&16u32.to_le_bytes()); }
        (1, 0) => for (r, pair) in data.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let r = r as u32;
            pair[..4].copy_from_slice(&((r * 37 + 11) % 4096).to_le_bytes());
            pair[4..].copy_from_slice(&((r * 53 + 5) % 4096).to_le_bytes());
        },
        _ => {}
    }
    data
}

pub(super) fn put(dev: &Device, stage: &Buf, dst: &Buf, host: bool, at: usize, bytes: &[u8]) -> Result<(), String> {
    if host { unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.host_ptr.add(at), bytes.len()) }; return Ok(()); }
    assert!(bytes.len() as u64 <= stage.size, "VRAM writes go whole through the staging buffer");
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), stage.host_ptr, bytes.len()) };
    copy_buf_to(dev, stage.buffer, dst.buffer, at as u64, bytes.len() as u64)
}

pub(super) fn get(dev: &Device, stage: &Buf, src: &Buf, host: bool, at: usize, len: usize) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; len];
    if host { unsafe { std::ptr::copy_nonoverlapping(src.host_ptr.add(at), out.as_mut_ptr(), len) }; return Ok(out); }
    copy_buf(dev, src.buffer, stage.buffer, len as u64)?;
    unsafe { std::ptr::copy_nonoverlapping(stage.host_ptr, out.as_mut_ptr(), len) };
    Ok(out)
}

struct Run { ms: f64, flag: u32, counter: u32, changed: Vec<(String, f64)> }

pub(super) struct Ctx<'a> { pub dev: &'a Device, pub layout: &'a Layout, pub bound: &'a Bound, pub pipe: &'a Pipeline, pub stage: &'a Buf, pub align: u64, pub period: f64, pub hot_miss: bool, pub skew_on: bool }

fn run_case(c: &Ctx<'_>, spec: &Spec, plc: &Placement) -> Result<Run, String> {
    let (dev, stage) = (c.dev, c.stage);
    let (mut bufs, mut skews, mut before) = (Vec::new(), Vec::new(), Vec::new());
    for (i, view) in spec.views.iter().enumerate() {
        let host = plc.views[i];
        let skew = if host && c.skew_on { u64::from(view.skew) } else { 0 };
        let buf = Buf::alloc(dev, skew + u64::from(view.len), c.align, host, false)?;
        let data = fill(spec, view, i);
        put(dev, stage, &buf, host, skew as usize, &data)?;
        before.push((view.role == Role::Uav).then_some(data));
        bufs.push(buf);
        skews.push(skew);
    }
    let mut words = vec![vec![0u32; TABLE_BUF_BYTES as usize / 4]; 2];
    for (i, view) in spec.views.iter().enumerate() {
        let at = view.slot as usize * 8;
        words[view.table][at..at + 8].copy_from_slice(&record(view.slot, view.len, bufs[i].addr + skews[i], view.word24));
    }
    let tables = (0..2).map(|_| Buf::alloc(dev, TABLE_BUF_BYTES, c.align, plc.tables, false)).collect::<Result<Vec<_>, _>>()?;
    for (t, w) in tables.iter().zip(&words) { put(dev, stage, t, plc.tables, 0, bytemuck::cast_slice(w))?; }
    let guard = Buf::alloc(dev, HEAP_BYTES as u64, c.align, plc.guard, false)?;
    let mut ranges: Vec<(u64, u64)> = bufs.iter().chain(&tables).map(|b| (b.addr, b.size)).collect();
    if c.hot_miss { ranges.extend([(0x6000_0000_0000_0000, 1 << 30), (0x6100_0000_0000_0000, 1 << 30)]); }
    for i in 0..(IMPORT_RANGES + 16) {
        if ImportTable::of(ranges.iter().copied()).len() >= IMPORT_RANGES { break; }
        let dummy = 0x7000_0000_0000_0000u64 + (i as u64) * 0x0200_0000;
        if !ranges.iter().any(|&(a, s)| dummy < a + s && dummy + 4096 > a) { ranges.push((dummy, 4096)); }
    }
    let table = ImportTable::of(ranges);
    assert!(table.len() <= MAX_ENTRIES && table.dropped() == 0);
    let mut g = vec![0u8; HEAP_BYTES];
    crate::sanitize_publish::put_flat(&mut g, &table.pairs());
    g[0..8].copy_from_slice(&(guard.addr + SLOTS_AT as u64).to_le_bytes());
    g[SLOTS_AT..SLOTS_AT + TABLE_BYTES].copy_from_slice(bytemuck::cast_slice(&table.words()));
    put(dev, stage, &guard, plc.guard, 0, &g)?;
    let param_off = write_compute_parameters(&[(0, tables[0].addr), (1, tables[1].addr), (POINTER_CHECK_SLOT, guard.addr)]);
    let ms = time_dispatch(dev, c.layout, c.bound, c.pipe, param_off, spec.groups, c.period)?;
    let hdr = get(dev, stage, &guard, plc.guard, 0, HEADER_BYTES)?;
    let word = |at: usize| u32::from_le_bytes(hdr[at..at + 4].try_into().unwrap());
    let mut changed = Vec::new();
    for (i, view) in spec.views.iter().enumerate() {
        let Some(old) = &before[i] else { continue };
        let now = get(dev, stage, &bufs[i], plc.views[i], skews[i] as usize, view.len as usize)?;
        changed.push((view.tag(), 100.0 * old.iter().zip(&now).filter(|(a, b)| a != b).count() as f64 / f64::from(view.len)));
    }
    Ok(Run { ms, flag: word(FLAG_AT), counter: word(COUNTER_AT), changed })
}

#[test]
fn g14_real_module_placement() {
    if !opted_in("G14") { return say("G14", "SKIP", "opt-in: VICTORY_GATES=G14"); }
    let dev = match crate::device::create(c"g14_real", &[]) { Ok(Some(d)) => d, Ok(None) => return say("G14", "SKIP", "no Vulkan device"), Err(e) => panic!("device: {e}") };
    let kind = Kind::from_env();
    let mut spec = spec(kind);
    spec.groups = kind.groups();
    let dumped = std::env::var("VICTORY_G14_FRAME_DUMP").ok().map(|p| {
        let hash = spec.hash;
        let n = apply_dump(&mut spec, &dump_views(&std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p}: {e}")), hash));
        format!("{n} views from {p}")
    });
    let (spv, src) = match load_real(spec.hash) { Ok(m) => m, Err(e) => return say("G14", "SKIP", &format!("no translated module for {}: {e}", spec.hash)) };
    let module = dev.shader_module(&spv).expect("the translated module");
    let (layout, mut host_p, mut p2) = (Layout::new(&dev).expect("layout"), vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default(), vk::PhysicalDeviceProperties2::default());
    p2.p_next = std::ptr::from_mut(&mut host_p).cast();
    unsafe { dev.instance().get_physical_device_properties2(dev.physical(), &mut p2) };
    let pipe = match Pipeline::compute(&dev, &layout, &module, vk::PipelineCache::null()) { Ok(p) => p, Err(e) => return say("G14", "FAIL", &format!("{}: the driver refused the translated module: {e}", spec.hash)) };
    let bound = Bound::new(&dev, &layout).expect("bound");
    let max_len = spec.views.iter().map(|v| v.len as u64).max().unwrap_or(0);
    let stage = Buf::alloc(&dev, max_len.max(HEAP_BYTES as u64).next_multiple_of(4096), 4096, false, true).expect("staging");
    let ctx = Ctx {
        dev: &dev, layout: &layout, bound: &bound, pipe: &pipe, stage: &stage, align: host_p.min_imported_host_pointer_alignment.max(4096),
        period: f64::from(p2.properties.limits.timestamp_period), hot_miss: std::env::var("VICTORY_G14_HOT").is_ok_and(|v| v == "miss"),
        skew_on: std::env::var("VICTORY_G14_SKEW").is_ok_and(|v| v != "0") || std::env::var_os("VICTORY_G14_SKEW").is_none(),
    };
    let big_bytes: u64 = spec.views.iter().filter(|v| v.big()).map(|v| u64::from(v.len)).sum();
    let mut rows: Vec<(Placement, Run)> = Vec::new();
    let mut bad = Vec::new();
    for plc in placements(&spec) {
        let run = run_case(&ctx, &spec, &plc).unwrap_or_else(|e| panic!("case {}: {e}", plc.label));
        if run.flag != 0 || run.counter != 0 { bad.push(format!("{}: guard refused (flag={} count={})", plc.label, run.flag, run.counter)); }
        if run.changed.iter().all(|(_, pct)| *pct == 0.0) { bad.push(format!("{}: the kernel changed no output byte", plc.label)); }
        rows.push((plc, run));
    }
    let base = rows.iter().find(|(p, _)| p.label.starts_with("all-vram")).map_or(f64::NAN, |(_, r)| r.ms);
    eprintln!("G14 real  kernel={} hash={} groups={} module={src} hot={} skew={} {}\n  {:<44} {:>9} {:>8} {:>7} {:>6}  {:<6} uav-changed%",
        spec.name, spec.hash, spec.groups, if ctx.hot_miss { "miss" } else { "hit" }, ctx.skew_on, dumped.as_deref().unwrap_or("views: w47-diag"),
        "case", "ms", "vs-vram", "GB/s", "T G", "views");
    for (p, r) in &rows {
        let hv: String = p.views.iter().map(|&h| if h { 'H' } else { 'V' }).collect();
        let ch: Vec<String> = r.changed.iter().map(|(t, c)| format!("{t}={c:.0}")).collect();
        eprintln!("  {:<44} {:>9.3} {:>7.2}x {:>7.1} {}{}  {hv:<6} {}", p.label, r.ms, r.ms / base, big_bytes as f64 / (r.ms * 1e6), if p.tables { 'H' } else { 'V' }, if p.guard { 'H' } else { 'V' }, ch.join(" "));
    }
    let ms = |l: &str| rows.iter().find(|(p, _)| p.label.split('=').any(|x| x == l)).map(|(_, r)| r.ms);
    let per_view: Vec<String> = rows.iter().filter_map(|(p, r)| p.label.strip_prefix("host:").map(|t| format!("{t} {:+.3}ms", r.ms - base))).collect();
    let summary = format!("[real {} groups={} translation-only(all-vram)={base:.3}ms all-host={:.3}ms as-run={:.3}ms tables+guard {:+.3}ms | one view in host: {}]",
        spec.name, spec.groups, ms("all-host").unwrap_or(f64::NAN), ms("as-run").unwrap_or(f64::NAN), ms("tables+guard-host").map_or(f64::NAN, |m| m - base), per_view.join(", "));
    if bad.is_empty() { say("G14", "PASS", &summary); } else { say("G14", "FAIL", &format!("{summary} {}", bad.join("; "))); }
    assert!(bad.is_empty(), "{bad:?}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::g14_spv::{int_constants, parse_view_line};
    use crate::pipeline::{TYPED_FORMAT_HIGH_SHIFT, TYPED_FORMAT_LOW_SHIFT, TYPED_STRIDE_MASK};

    #[test]
    fn the_cases_isolate_each_big_view_and_fold_repeats() {
        let l: Vec<String> = placements(&spec(Kind::LightClusters)).into_iter().map(|p| p.label).collect();
        assert_eq!(l, ["all-vram", "all-host=as-run", "tables+guard-host", "host:t0s7-srv", "host:t1s1-uav", "host:small-views", "host-all-but-big"]);
        let g = placements(&spec(Kind::GatherCopy));
        let names: Vec<&str> = g.iter().map(|p| p.label.as_str()).collect();
        assert_eq!(names[..3], ["all-vram", "all-host", "as-run"], "eed314ce ran with its SRV in VRAM: as-run is not all-host");
        assert!(names.contains(&"host:t1s3-srv") && names.contains(&"host:t1s8-uav") && names.contains(&"host:small-views"));
        let as_run = &g[2];
        assert_eq!(as_run.views.iter().filter(|&&h| h).count(), 2, "the run had two views in host RAM (table0 slot 20 and the big UAV)");
    }

    #[test]
    fn a_dump_replaces_what_it_names_and_leaves_the_rest() {
        let mut s = spec(Kind::LightClusters);
        let row = "      table1+0x20 slot 1: len=1000 stride=8 dev=0x1 full=1000 room=1 host=0x734e06d777 pool=true tiled=false";
        assert_eq!(apply_dump(&mut s, &[parse_view_line(row).unwrap()]), 1);
        assert_eq!((s.views[2].len, s.views[2].word24, s.views[2].skew, s.views[2].run_vram), (1000, 8, 0x777, true));
        assert_eq!(s.views[0].len, 5_990_400);
    }

    #[test]
    fn a_record_has_the_tag_length_address_and_format_word_where_the_shader_reads_them() {
        let r = record(7, 5_990_400, 0x0000_7345_dab6_a010, 0x5300_0004);
        assert_eq!((r[0], r[3], r[4], r[5], r[6]), (1_162_434_166, 5_990_400, 0xdab6_a010, 0x7345, 0x5300_0004));
        // code 53 = 0x35: low 4 bits at 28, high 3 at 24; stride in the low 24 (`pipeline::TYPED_*`)
        assert_eq!(((0x35 & 15) << TYPED_FORMAT_LOW_SHIFT) | ((0x35 >> 4) << TYPED_FORMAT_HIGH_SHIFT) | 4, 0x5300_0004);
        assert_eq!(0x5300_0004 & TYPED_STRIDE_MASK, 4);
    }

    #[test]
    fn noise_fills_exactly_and_is_deterministic() {
        assert_eq!(noise(5, 7).len(), 7);
        assert_eq!(noise(5, 64), noise(5, 64));
        assert_ne!(noise(5, 64), noise(6, 64));
    }

    /// The CPU model of `eed314ce`'s index math (`gc.dis`: `s62 = cb[0x588]`, request `g / (s62^2 / 32)` names `(dst, src)`,
    /// block `g % 8` of the tile, 8x4 lanes): with `fill`'s data every lane's 6-byte destination record lies inside the
    /// 6 MiB R8 view and no two lanes share one, so the kernel has a write path to measure (noise sent every lane out of
    /// range and the gate reported `changed no output byte`).
    #[test]
    fn the_gathercopy_fixture_gives_every_lane_an_in_range_distinct_record() {
        let s = spec(Kind::GatherCopy);
        let by = |t, sl| s.views.iter().position(|v| v.table == t && v.slot == sl).unwrap();
        let (cb, req) = (fill(&s, &s.views[by(0, 20)], by(0, 20)), fill(&s, &s.views[by(1, 0)], by(1, 0)));
        let s62 = u32::from_le_bytes(cb[0x588..0x58c].try_into().unwrap());
        let (tile, per_req) = (s62 * s62, s62 * s62 / 32);
        let uav = s.views[by(1, 8)].len;
        let mut seen = std::collections::HashSet::new();
        for g in 0..s.groups {
            let r = (g / per_req) as usize;
            let (dst, src) = (u32::from_le_bytes(req[r * 8..r * 8 + 4].try_into().unwrap()), u32::from_le_bytes(req[r * 8 + 4..r * 8 + 8].try_into().unwrap()));
            let blk = g % per_req;
            for l in 0..32 {
                let (x, y) = ((blk % (s62 / 8)) * 8 + l % 8, (blk / (s62 / 8)) * 4 + l / 8);
                for t in [dst, src] { assert!((t * tile + y * s62 + x + 1) * 6 <= uav, "tile {t} of request {r} leaves the view"); }
                assert!(seen.insert(dst * tile + y * s62 + x), "two lanes write one record");
            }
        }
        assert_eq!(seen.len() as u32, s.groups * 32);
    }

    /// With the translator's cache on this machine: the fixture's slots, byte offsets and word layout are the
    /// literals the translated module reads, and `spirv-val` (if installed) accepts the module.
    #[test]
    fn the_fixture_matches_what_the_translated_modules_read() {
        for kind in [Kind::LightClusters, Kind::GatherCopy] {
            let s = spec(kind);
            let Ok((m, from)) = load_real(s.hash) else { eprintln!("g14_real: {} not in the cache, skipped", s.hash); continue };
            let k = int_constants(&m);
            for want in s.views.iter().map(|v| v.slot * 32).chain([POINTER_CHECK_SLOT, 1, TYPED_FORMAT_LOW_SHIFT, TYPED_FORMAT_HIGH_SHIFT, TYPED_STRIDE_MASK]) {
                assert!(k.contains(&want), "{} ({from}) never names {want}: the fixture binds something the module does not read", s.name);
            }
            let path = std::env::temp_dir().join(format!("g14-{}-{}.spv", s.hash, std::process::id()));
            std::fs::write(&path, &m).unwrap();
            if let Ok(out) = std::process::Command::new("spirv-val").args(["--target-env", "vulkan1.3"]).arg(&path).output() {
                assert!(out.status.success(), "spirv-val {}: {}", s.hash, String::from_utf8_lossy(&out.stderr));
            }
            let _ = std::fs::remove_file(path);
        }
    }
}
