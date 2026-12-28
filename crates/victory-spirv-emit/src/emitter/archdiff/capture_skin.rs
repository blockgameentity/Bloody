//! A captured skinned-mesh draw's bone palette: the table descriptor the program reads (`t9`, table
//! offset 0xa0 of block slot 0), the view it names (stamped length, stride), and the matrices there,
//! as floats, past the stamped length too, with the clip position each vertex of group 0 gets.
//!
//! `ARCHDIFF_CAPTURE=<frame.vcap> ARCHDIFF_MESH=<hash> [ARCHDIFF_DRAW=n] [ARCHDIFF_PALETTE_AT=0xa0]
//! [ARCHDIFF_PALETTE_N=12] [ARCHDIFF_VIEW_OFFSET=0x0] cargo nextest run -p victory-spirv-emit capture_skin --run-ignored all --no-capture`.

use super::capture::{Captured, open_draw};
use super::capture_wg::env;

fn words(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE=<frame.vcap> and ARCHDIFF_MESH=<hash>"]
fn capture_skin() {
    let (Ok(path), Ok(mesh)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_MESH")) else { return };
    let (mut cap, _module, _groups) = open_draw(&path, &mesh, env("ARCHDIFF_DRAW", 0) as usize);
    let at = std::env::var("ARCHDIFF_PALETTE_AT").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0xa0);
    let n = env("ARCHDIFF_PALETTE_N", 12) as usize;
    let offset = std::env::var("ARCHDIFF_VIEW_OFFSET").ok()
        .map(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).expect("hex view offset"))
        .unwrap_or(0);
    let table = cap.block[0];
    let Some(desc) = cap.bytes_at(table + at, 32) else { return println!("descriptor at {:#x} not in the capture", table + at) };
    let w = words(&desc);
    println!("table {table:#x} +{at:#x}: {w:08x?}");
    let (tag, len, addr, stride) = (w[0], w[3], u64::from(w[4]) | u64::from(w[5]) << 32, w[6]);
    println!("tag {tag:#x} (vVIE = 0x45495676) stamped len {len:#x} ({len} B) address {addr:#x} stride-word@24 {stride:#x}");
    if offset != 0 && let Some(start) = addr.checked_add(offset) {
        // A draw can see a different generation of the same view at submission
        // and at frame end. Show which snapshots cover the inspected interval.
        if let Some((base, title)) = cap.open.meta.memory.iter().find_map(|m| {
            let base = m.device_address?;
            (start >= base && start - base < m.len).then_some((base, m.base))
        }) {
            let lo = title.saturating_add(start - base);
            let hi = lo.saturating_add((n as u64).saturating_mul(48));
            for h in &cap.open.meta.host_data {
                let end = h.title.saturating_add(h.len);
                if h.title < hi && end > lo {
                    println!("view span submission {} title {:#x}..{end:#x} covers {:#x}..{:#x} of request",
                        h.submission, h.title, h.title.saturating_sub(lo), end.min(hi) - lo);
                }
            }
        }
    }
    for k in 0..n {
        let Some(start) = offset.checked_add(48 * k as u64).and_then(|o| addr.checked_add(o)) else { break };
        let Some(b) = cap.bytes_at(start, 48) else { println!("matrix {k}: not in the capture"); continue };
        let f: Vec<f32> = words(&b).into_iter().map(f32::from_bits).collect();
        let tag = if (start - addr).saturating_add(48) > u64::from(len) { " <- past the stamped length" } else { "" };
        if offset != 0 {
            println!("{start:#x}: {:08x?}{tag}", words(&b));
            continue;
        }
        println!("matrix {k}: {:.3?} | {:.3?} | {:.3?}{tag}", &f[0..4], &f[4..8], &f[8..12]);
    }
}

/// Clip positions of every vertex of the first `ARCHDIFF_GROUPS` workgroups of the draw, run on the
/// capture's memory behind the real guard table: how many are NaN / far outside the view (|x/w| or
/// |y/w| > `ARCHDIFF_FAR`, default 8) and the first few of those.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE=<frame.vcap> and ARCHDIFF_MESH=<hash>"]
fn capture_skin_positions() {
    use crate::emitter::sim::{Val, group};
    let (Ok(path), Ok(mesh)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_MESH")) else { return };
    let (mut cap, mut module, groups) = open_draw(&path, &mesh, env("ARCHDIFF_DRAW", 0) as usize);
    // `ARCHDIFF_RETRANSLATE=1`: this build's translation (this process's switches) of the program.
    if env("ARCHDIFF_RETRANSLATE", 0) != 0 {
        let wanted = std::iter::once(mesh.clone()).collect();
        module = super::capture_cs::retranslate_hashes(&wanted, victory_shader::native::HwStage::Ms)
            .remove(&mesh)
            .unwrap_or_else(|| panic!("{mesh}: no mesh program in shaders.rpf"));
        println!("retranslated {mesh}: {} bytes", module.len());
    }
    let header = 0x7000_0000;
    if cap.block.len() > 62 {
        cap.block[62] = header;
    }
    cap.install_real(header);
    cap.pd.job = mesh[..8].to_owned();
    let far = env("ARCHDIFF_FAR", 8) as f32;
    let threads = env("ARCHDIFF_THREADS", 128);
    let count = if groups[0] == 0 { env("ARCHDIFF_GROUPS", 4) } else { groups[0].min(env("ARCHDIFF_GROUPS", 4)) };
    for gx in 0..count {
        let invs: Vec<Vec<(u32, Val)>> = (0..threads).map(|i| group::builtins(i, [threads, 1, 1], [gx, 0, 0], 32)).collect();
        let m0 = cap.misses;
        if env("ARCHDIFF_TRACE", 0) != 0 { cap.trace = Some(Vec::new()); }
        let g = group::run_group(&module, &invs, 32, 64, &mut cap);
        trace_report(&mut cap);
        let counts = g.mesh.first().copied().flatten();
        let pos = super::capture_wg::positions(&g);
        let n = counts.map_or(0, |c| c.0 as usize);
        let (mut nan, mut wild, mut huge, mut first) = (0, 0, 0, Vec::new());
        for (t, p) in pos.iter().enumerate().take(n) {
            let Some(p) = p else { continue };
            let f = p.map(f32::from_bits);
            if f.iter().any(|x| !x.is_finite()) {
                nan += 1;
            } else if f.iter().any(|x| x.abs() > 1e7) {
                // Finite but absurd (a garbage matrix or a half-read vertex): x/w can still look tame when w is as
                // huge as x (draw 3 of target/loop/id2: w = -1e37), which the test below does not see.
                huge += 1;
                if first.len() < 4 {
                    first.push((t, f));
                }
            } else if f[3] != 0.0 && ((f[0] / f[3]).abs() > far || (f[1] / f[3]).abs() > far) {
                wild += 1;
                if first.len() < 4 {
                    first.push((t, f));
                }
            }
        }
        if gx == 0 { println!("miss pages {:x?}", cap.miss_pages); }
        if env("ARCHDIFF_PRINT", 0) != 0 { for (t, p) in pos.iter().enumerate().take(n) { println!("  v{t}: {:.3?}", p.map(|p| p.map(f32::from_bits))); } }
        println!("group {gx}: SetMeshOutputs {counts:?}, {} position slots, misses {}, NaN {nan}, huge (> 1e7) {huge}, wild {wild}; e.g. {first:.3?}", pos.len(), cap.misses - m0);
    }
}

/// `ARCHDIFF_TRACE=1`: every data load of the group, attributed to the stamped view (`vVIE`
/// descriptor of a root table) holding it, and whether it lies past that view's stamped length.
fn trace_report(cap: &mut Captured) {
    let Some(trace) = cap.trace.take() else { return };
    if let Ok(p) = std::env::var("ARCHDIFF_TRACE_OUT") {
        // `ARCHDIFF_TRACE_VALUES=1`: the first dword each load read, hex and as f32.
        let values = std::env::var_os("ARCHDIFF_TRACE_VALUES").is_some();
        let line = |cap: &mut Captured, t: &(usize, u64, u32)| {
            let v = if values { cap.bytes_at(t.1, 4).map(|b| u32::from_le_bytes(b[..4].try_into().unwrap())) } else { None };
            match v {
                Some(v) => format!("{:x} {} {v:#010x} {:?}\n", t.1, t.2, f32::from_bits(v)),
                None => format!("{:x} {}\n", t.1, t.2),
            }
        };
        // Inspect the exact vertex reported by the clipped triangle census.
        let lane = env("ARCHDIFF_TRACE_LANE", 0) as usize;
        std::fs::write(p, trace.iter().filter(|t| t.0 == lane).map(|t| line(cap, t)).collect::<String>()).expect("trace out");
    }
    let mut views: Vec<(String, u64, u64, u32)> = Vec::new();
    for (slot, &ptr) in cap.block.clone().iter().enumerate().take(62) {
        if ptr < 0x1_0000 || ptr >> 40 != 0 {
            continue;
        }
        let Some(b) = cap.bytes_at(ptr, 0x1000).or_else(|| cap.bytes_at(ptr, 0x400)).or_else(|| cap.bytes_at(ptr, 0x100)) else { continue };
        for (k, d) in words(&b).as_chunks::<8>().0.iter().enumerate() {
            if d[0] == 0x4549_5676 {
                views.push((format!("slot{slot}+{:#x}", k * 32), u64::from(d[4]) | u64::from(d[5]) << 32, u64::from(d[3]), d[6]));
            }
        }
    }
    let mut tally: std::collections::BTreeMap<String, (u64, u64, u64)> = Default::default();
    for &(_, addr, bytes) in &trace {
        let v = views.iter().filter(|v| v.2 > 0 && (v.0.starts_with("slot0") || v.0.starts_with("slot1")) && addr >= v.1 && addr < v.1 + v.2 + (64 << 20)).min_by_key(|v| addr - v.1);
        let key = match v {
            Some(v) => format!("{} len {:#x} stride {:#x}{}", v.0, v.2, v.3, if addr + u64::from(bytes) > v.1 + v.2 { "  PAST LENGTH" } else { "" }),
            None => "no stamped view".into(),
        };
        let e = tally.entry(key).or_default();
        e.0 += 1;
        e.1 = e.1.max(addr);
        e.2 += u64::from(bytes);
    }
    if let Ok(v) = std::env::var("ARCHDIFF_NEAR") { let a = u64::from_str_radix(v.trim_start_matches("0x"), 16).unwrap_or(0); for w in views.iter().filter(|w| w.1 <= a && a < w.1 + w.2 + (1 << 28)) { println!("  near: {} addr {:#x} len {:#x} stride {:#x}", w.0, w.1, w.2, w.3); } }
    if std::env::var_os("ARCHDIFF_VIEWS").is_some() { for w in &views { if w.0.starts_with("slot0") || w.0.starts_with("slot1") { println!("  view {} addr {:#x} len {:#x} stride {:#x}", w.0, w.1, w.2, w.3); } } }
    println!("{} views stamped in the block's tables; loads by view:", views.len());
    for (k, (n, hi, bytes)) in tally {
        println!("  {k}: {n} loads, {bytes} B, highest {hi:#x}");
    }
}
