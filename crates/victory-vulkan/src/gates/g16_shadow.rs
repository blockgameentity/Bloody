//! G16: **VRAM shadow** of a GPU-written byte range that does not start or end on a page.
//!
//! `victory-gpu`'s `phys/vram_shadow` (`VICTORY_VRAM_SHADOW=1`) gives a UAV view whose first or last 64 KiB page is
//! shared with CPU-written neighbours its own device-local buffer, so the kernel stops writing over PCIe. The view's
//! bytes are copied in once, every device address inside `[start, end)` resolves to the buffer (here: the view
//! record's address), and the buffer is allocated `len + 256` with `lead = start & 255` so the first byte keeps the
//! alignment the title's own address had. The neighbours stay in host memory.
//!
//! This gate runs the **real translated module** of `fa264909` (`CS_ComputeDerivedLightClusters`, `t1s1` UAV at skew
//! 0x210) or `eed314ce` (`CS_Primary_GatherCopy`, `t1s8` UAV at skew 0xf00), the same fixture as `g14_real`, with the
//! big UAV in three placements:
//!   `host`   the view sits at its skew inside a host import, sentinel bytes before and after it;
//!   `shadow` the view is a device buffer at `lead`, the host import (with the same sentinels) is not bound;
//!   `vram`   the view is a plain device buffer (translation cost only).
//! Checks (FAIL otherwise): the guard flag never trips; the kernel changed the UAV; in `host` and `shadow` mode the
//! sentinel bytes next to the view and the whole host import stay as they were (the neighbour is unaffected); the
//! shadow's output equals the host's output byte for byte (when two host runs agree, i.e. the kernel is deterministic).
//! The numbers are `ms` per dispatch of each placement and what the shadow saves against `host`.
//!
//! `scripts/gpu env VICTORY_GATES=G16 VICTORY_G14_KIND=lightclusters cargo nextest run -p victory-vulkan g16_shadow --no-capture`
//! (`VICTORY_G14_KIND=gathercopy` for `eed314ce`). Same switches as G14 (`VICTORY_G14_FRAME_DUMP`, `VICTORY_G14_REAL_SPV_<hash>`),
//! plus `VICTORY_G16_SKEW=<bytes>` (offset of the view in its host page; default the run's own).

use ash::vk;

use super::g14_host_vram::{Buf, IMPORT_RANGES, Kind, TABLE_BUF_BYTES, copy_buf, time_dispatch};
use super::g14_real::{Ctx, Role, Spec, apply_dump, noise, put, record, spec};
use super::g14_spv::{dump_views, load_real};
use super::{opted_in, say};
use crate::pipeline::{Bound, Layout, POINTER_CHECK_SLOT, Pipeline, write_compute_parameters};
use crate::sanitize::{ImportTable, MAX_ENTRIES, TABLE_BYTES};
use crate::sanitize_publish::{COUNTER_AT, FLAG_AT, HEADER_BYTES, HEAP_BYTES, SLOTS_AT};

/// Alignment the shadow keeps: `lead = start & (KEEP - 1)` (the shadow's `device::KEEP_ALIGN`).
const KEEP: u64 = 256;
/// The fill of the host bytes around the view (and of its interior in `shadow` mode, where it must survive).
const SENTINEL: u8 = 0xA5;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode { Host, Shadow, Vram }

impl Mode {
    fn name(self) -> &'static str { match self { Mode::Host => "host", Mode::Shadow => "shadow", Mode::Vram => "vram" } }
}

struct Out { ms: f64, flag: u32, counter: u32, output: Vec<u8>, host_intact: bool, changed_pct: f64 }

/// `lead` of a view that starts at `skew` in its page.
pub(super) fn lead_of(skew: u64) -> u64 { skew & (KEEP - 1) }

fn run(c: &Ctx<'_>, spec: &Spec, target: usize, skew: u64, mode: Mode) -> Result<Out, String> {
    let (dev, stage) = (c.dev, c.stage);
    let tv = &spec.views[target];
    let len = u64::from(tv.len);
    let mut bufs: Vec<Buf> = Vec::new();
    let mut addrs: Vec<u64> = Vec::new();
    let mut input = Vec::new();
    // The host import around the view: `skew` bytes before it, the view, a page of tail after it.
    let host_len = (skew + len + 4096).next_multiple_of(c.align);
    let host = if mode == Mode::Vram { None } else { Some(Buf::alloc(dev, host_len, c.align, true, false)?) };
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    let mut shadow: Option<(Buf, u64)> = None;
    let mut vram_buf: Option<Buf> = None;
    for (i, view) in spec.views.iter().enumerate() {
        let data = noise(0x9E37_79B9 ^ (i as u32 + 1).wrapping_mul(0x85EB_CA6B), view.len as usize);
        if i != target {
            let b = Buf::alloc(dev, u64::from(view.len), c.align, false, false)?;
            put(dev, stage, &b, false, 0, &data)?;
            addrs.push(b.addr);
            ranges.push((b.addr, b.size));
            bufs.push(b);
            continue;
        }
        input = data.clone();
        match mode {
            Mode::Host => {
                let h = host.as_ref().unwrap();
                unsafe { std::ptr::write_bytes(h.host_ptr, SENTINEL, host_len as usize) };
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), h.host_ptr.add(skew as usize), data.len()) };
                addrs.push(h.addr + skew);
                ranges.push((h.addr, h.size));
            }
            Mode::Shadow => {
                let h = host.as_ref().unwrap();
                unsafe { std::ptr::write_bytes(h.host_ptr, SENTINEL, host_len as usize) };
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), h.host_ptr.add(skew as usize), data.len()) };
                let lead = lead_of(skew);
                let buf = Buf::alloc(dev, len + KEEP, c.align, false, false)?;
                if buf.addr % KEEP != 0 { return Err(format!("the device buffer address {:#x} is not {KEEP}-aligned: the lead rule needs it", buf.addr)); }
                assert!(lead + len <= stage.size, "staging buffer too small for the shadow upload");
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), stage.host_ptr.add(lead as usize), data.len()) };
                copy_buf(dev, stage.buffer, buf.buffer, lead + len)?;
                // The address a title VA of the view resolves to: the buffer's start plus lead plus the offset in the view.
                addrs.push(buf.addr + lead);
                ranges.push((buf.addr, buf.size));
                shadow = Some((buf, lead));
            }
            Mode::Vram => {
                let b = Buf::alloc(dev, len, c.align, false, false)?;
                put(dev, stage, &b, false, 0, &data)?;
                addrs.push(b.addr);
                ranges.push((b.addr, b.size));
                vram_buf = Some(b);
            }
        }
    }
    let mut words = vec![vec![0u32; TABLE_BUF_BYTES as usize / 4]; 2];
    for (i, view) in spec.views.iter().enumerate() {
        let at = view.slot as usize * 8;
        words[view.table][at..at + 8].copy_from_slice(&record(view.slot, view.len, addrs[i], view.word24));
    }
    let tables = (0..2).map(|_| Buf::alloc(dev, TABLE_BUF_BYTES, c.align, false, false)).collect::<Result<Vec<_>, _>>()?;
    for (t, w) in tables.iter().zip(&words) { put(dev, stage, t, false, 0, bytemuck::cast_slice(w))?; }
    let guard = Buf::alloc(dev, HEAP_BYTES as u64, c.align, false, false)?;
    ranges.extend(tables.iter().map(|b| (b.addr, b.size)));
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
    put(dev, stage, &guard, false, 0, &g)?;
    let param_off = write_compute_parameters(&[(0, tables[0].addr), (1, tables[1].addr), (POINTER_CHECK_SLOT, guard.addr)]);
    let ms = time_dispatch(dev, c.layout, c.bound, c.pipe, param_off, spec.groups, c.period)?;
    // The header, then the view's bytes.
    copy_buf(dev, guard.buffer, stage.buffer, HEADER_BYTES as u64)?;
    let hdr = unsafe { std::slice::from_raw_parts(stage.host_ptr, HEADER_BYTES) }.to_vec();
    let word = |at: usize| u32::from_le_bytes(hdr[at..at + 4].try_into().unwrap());
    let (flag, counter) = (word(FLAG_AT), word(COUNTER_AT));
    let (output, host_intact) = match mode {
        Mode::Host => {
            let h = host.as_ref().unwrap();
            let all = unsafe { std::slice::from_raw_parts(h.host_ptr, host_len as usize) };
            let out = all[skew as usize..(skew + len) as usize].to_vec();
            let around = all[..skew as usize].iter().chain(&all[(skew + len) as usize..]).all(|&b| b == SENTINEL);
            (out, around)
        }
        Mode::Shadow => {
            let (buf, lead) = shadow.as_ref().unwrap();
            copy_buf(dev, buf.buffer, stage.buffer, lead + len)?;
            let out = unsafe { std::slice::from_raw_parts(stage.host_ptr.add(*lead as usize), len as usize) }.to_vec();
            // The host import was never bound: every byte of it, the view's old bytes included, is as it was written.
            let h = host.as_ref().unwrap();
            let all = unsafe { std::slice::from_raw_parts(h.host_ptr, host_len as usize) };
            let intact = all[..skew as usize].iter().chain(&all[(skew + len) as usize..]).all(|&b| b == SENTINEL) && all[skew as usize..(skew + len) as usize] == input[..];
            (out, intact)
        }
        Mode::Vram => {
            let b = vram_buf.as_ref().unwrap();
            copy_buf(dev, b.buffer, stage.buffer, len)?;
            (unsafe { std::slice::from_raw_parts(stage.host_ptr, len as usize) }.to_vec(), true)
        }
    };
    let changed_pct = 100.0 * input.iter().zip(&output).filter(|(a, b)| a != b).count() as f64 / len as f64;
    Ok(Out { ms, flag, counter, output, host_intact, changed_pct })
}

#[test]
fn g16_shadow_real_module() {
    if !opted_in("G16") { return say("G16", "SKIP", "opt-in: VICTORY_GATES=G16"); }
    let dev = match crate::device::create(c"g16_shadow", &[]) { Ok(Some(d)) => d, Ok(None) => return say("G16", "SKIP", "no Vulkan device"), Err(e) => panic!("device: {e}") };
    let kind = Kind::from_env();
    let mut spec = spec(kind);
    spec.groups = kind.groups();
    if let Ok(p) = std::env::var("VICTORY_G14_FRAME_DUMP") {
        let hash = spec.hash;
        apply_dump(&mut spec, &dump_views(&std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p}: {e}")), hash));
    }
    let (spv, src) = match load_real(spec.hash) { Ok(m) => m, Err(e) => return say("G16", "SKIP", &format!("no translated module for {}: {e}", spec.hash)) };
    let module = dev.shader_module(&spv).expect("the translated module");
    let (layout, mut host_p, mut p2) = (Layout::new(&dev).expect("layout"), vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default(), vk::PhysicalDeviceProperties2::default());
    p2.p_next = std::ptr::from_mut(&mut host_p).cast();
    unsafe { dev.instance().get_physical_device_properties2(dev.physical(), &mut p2) };
    let pipe = match Pipeline::compute(&dev, &layout, &module, vk::PipelineCache::null()) { Ok(p) => p, Err(e) => return say("G16", "FAIL", &format!("{}: the driver refused the translated module: {e}", spec.hash)) };
    let bound = Bound::new(&dev, &layout).expect("bound");
    let target = spec.views.iter().enumerate().filter(|(_, v)| v.role == Role::Uav).max_by_key(|(_, v)| v.len).map(|(i, _)| i).expect("a UAV view");
    let skew = std::env::var("VICTORY_G16_SKEW").ok().and_then(|s| s.parse::<u64>().ok()).unwrap_or(u64::from(spec.views[target].skew));
    let max_len = spec.views.iter().map(|v| u64::from(v.len)).max().unwrap_or(0) + KEEP;
    let stage = Buf::alloc(&dev, max_len.max(HEAP_BYTES as u64).next_multiple_of(4096), 4096, false, true).expect("staging");
    let ctx = Ctx {
        dev: &dev, layout: &layout, bound: &bound, pipe: &pipe, stage: &stage, align: host_p.min_imported_host_pointer_alignment.max(4096),
        period: f64::from(p2.properties.limits.timestamp_period), hot_miss: false, skew_on: true,
    };
    let tag = format!("t{}s{}-uav len={} skew={skew:#x} lead={}", spec.views[target].table, spec.views[target].slot, spec.views[target].len, lead_of(skew));
    let mut bad = Vec::new();
    let host = run(&ctx, &spec, target, skew, Mode::Host).unwrap_or_else(|e| panic!("host: {e}"));
    let host2 = run(&ctx, &spec, target, skew, Mode::Host).unwrap_or_else(|e| panic!("host again: {e}"));
    let shadow = run(&ctx, &spec, target, skew, Mode::Shadow).unwrap_or_else(|e| panic!("shadow: {e}"));
    let vram = run(&ctx, &spec, target, skew, Mode::Vram).unwrap_or_else(|e| panic!("vram: {e}"));
    let deterministic = host.output == host2.output;
    eprintln!("G16 shadow  kernel={} hash={} groups={} module={src}  {tag}\n  {:<8} {:>9} {:>9} {:>9}  neighbours  uav-changed%", spec.name, spec.hash, spec.groups, "mode", "ms", "vs-host", "saved");
    for (m, r) in [(Mode::Host, &host), (Mode::Shadow, &shadow), (Mode::Vram, &vram)] {
        eprintln!("  {:<8} {:>9.3} {:>8.2}x {:>+9.3}  {:<11} {:.0}", m.name(), r.ms, r.ms / host.ms, host.ms - r.ms, if r.host_intact { "intact" } else { "TOUCHED" }, r.changed_pct);
        if r.flag != 0 || r.counter != 0 { bad.push(format!("{}: the guard refused (flag={} count={})", m.name(), r.flag, r.counter)); }
        if r.changed_pct == 0.0 { bad.push(format!("{}: the kernel changed no output byte", m.name())); }
        if !r.host_intact { bad.push(format!("{}: the host bytes around the view changed", m.name())); }
    }
    if deterministic && shadow.output != host.output {
        let n = shadow.output.iter().zip(&host.output).filter(|(a, b)| a != b).count();
        bad.push(format!("the shadow's output differs from the host's in {n} of {} bytes", host.output.len()));
    }
    let summary = format!("[{} {tag} host={:.3}ms shadow={:.3}ms (saves {:.3}ms, {:.1}x) all-vram={:.3}ms deterministic={deterministic}]", spec.name, host.ms, shadow.ms, host.ms - shadow.ms, host.ms / shadow.ms, vram.ms);
    if bad.is_empty() { say("G16", "PASS", &summary); } else { say("G16", "FAIL", &format!("{summary} {}", bad.join("; "))); }
    assert!(bad.is_empty(), "{bad:?}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lead_keeps_the_address_mod_256() {
        for skew in [0u64, 1, 0x210, 0xd80, 0xf00, 0xfff, 0x1_0000 + 0x35] {
            let lead = lead_of(skew);
            assert!(lead < KEEP);
            assert_eq!((0x4000_0000u64 + lead) % KEEP, (0x7000_0000u64 + skew) % KEEP, "skew {skew:#x}");
        }
    }

    #[test]
    fn the_gate_targets_the_big_uavs_of_both_kernels() {
        for (k, slot) in [(Kind::LightClusters, 1), (Kind::GatherCopy, 8)] {
            let s = spec(k);
            let t = s.views.iter().filter(|v| v.role == Role::Uav).max_by_key(|v| v.len).unwrap();
            assert_eq!((t.table, t.slot), (1, slot));
        }
    }
}
