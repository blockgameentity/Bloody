//! A captured mesh draw's *live* module (the SPIR-V the run emitted, with the
//! run's switches) run as whole workgroups on captured memory, once with host
//! subgroups of 32 and once of 64: whatever differs between the two, or
//! between subgroups of one run, is the split wave's doing.
//!
//! `ARCHDIFF_CAPTURE=<frame.vcap> ARCHDIFF_MESH=<hash> [ARCHDIFF_DRAW=n]
//! [ARCHDIFF_THREADS=128] [ARCHDIFF_GROUPS=4] [ARCHDIFF_GUARD=1] cargo nextest run
//! -p victory-spirv-emit capture_wg --run-ignored all --no-capture`.

use std::collections::BTreeMap;

use super::capture::open_draw;
use crate::emitter::sim::{Val, group};

pub(super) fn env(name: &str, default: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Every vec4 of floats under the mesh vertex output, by vertex.
pub(super) fn positions(g: &group::Group) -> Vec<Option<[u32; 4]>> {
    for v in g.shared.values() {
        let Val::Comp(items) = v else { continue };
        let pos = |x: &Val| match x {
            Val::Comp(m) => match m.first() {
                Some(Val::Comp(c)) if c.len() == 4 => {
                    let b: Vec<u32> = c.iter().filter_map(|f| if let Val::Float(f) = f { Some(f.to_bits()) } else { None }).collect();
                    (b.len() == 4).then(|| [b[0], b[1], b[2], b[3]])
                }
                _ => None,
            },
            _ => None,
        };
        if items.first().and_then(pos).is_some() || items.iter().any(|x| pos(x).is_some()) {
            return items.iter().map(pos).collect();
        }
    }
    Vec::new()
}

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE=<frame.vcap> and ARCHDIFF_MESH=<hash>"]
fn capture_wg() {
    let (Ok(path), Ok(mesh)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_MESH")) else { return };
    let (mut cap, mut module, groups) = open_draw(&path, &mesh, env("ARCHDIFF_DRAW", 0) as usize);
    // `ARCHDIFF_RETRANSLATE=1`: this build's translation (this process's switches) of the mesh program.
    if env("ARCHDIFF_RETRANSLATE", 0) != 0 {
        let wanted = std::iter::once(mesh.clone()).collect();
        match super::capture_cs::retranslate_hashes(&wanted, victory_shader::native::HwStage::Ms).remove(&mesh) {
            Some(m) => module = m,
            None => panic!("{mesh}: no mesh program in shaders.rpf to retranslate"),
        }
        println!("retranslated {mesh}: {} bytes", module.len());
    }
    let real = std::env::var("ARCHDIFF_GUARD").is_ok_and(|v| v == "real");
    if real {
        let header = 0x7000_0000;
        if cap.block.len() > 62 {
            cap.block[62] = header;
        }
        cap.install_real(header);
        cap.pd.job = mesh[..8].to_owned();
    } else if env("ARCHDIFF_GUARD", 0) != 0 {
        let header = 0x7000_0000;
        if cap.block.len() > 62 {
            cap.block[62] = header;
        }
        cap.install_guard(header);
    }
    if let Ok(dir) = std::env::var("ARCHDIFF_DUMP") {
        std::fs::write(format!("{dir}/capture-{mesh}.spv"), &module).expect("dump");
    }
    let threads = env("ARCHDIFF_THREADS", 128);
    println!("ranges {:x?} .. {:x?}; block[56..64] {:x?}", &cap.ranges[..3], &cap.ranges[cap.ranges.len() - 3..], cap.block.get(56..64));
    let (mut differ, mut outputs) = (0, 0u64);
    // An indirect draw kept no counts (the GPU wrote them): try the first ARCHDIFF_GROUPS ids.
    let count = if groups[0] == 0 { env("ARCHDIFF_GROUPS", 4) } else { groups[0].min(env("ARCHDIFF_GROUPS", 4)) };
    for gx in 0..count {
        let mut runs = Vec::new();
        for sub in [32u32, 64] {
            let invs: Vec<Vec<(u32, Val)>> = (0..threads).map(|i| group::builtins(i, [threads, 1, 1], [gx, 0, 0], sub)).collect();
            let (m0, r0) = (cap.misses, cap.reads);
            let g = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| group::run_group(&module, &invs, sub, 64, &mut cap)));
            let Ok(g) = g else {
                println!("group {gx} subgroup {sub}: sim panicked");
                continue;
            };
            let mut counts: BTreeMap<Option<(u32, u32)>, Vec<usize>> = BTreeMap::new();
            for (k, c) in g.mesh.iter().enumerate() {
                counts.entry(*c).or_default().push(k / sub as usize);
            }
            let by: Vec<String> = counts
                .iter()
                .map(|(c, sgs)| {
                    let mut s = sgs.clone();
                    s.dedup();
                    format!("{c:?} in subgroups {s:?}")
                })
                .collect();
            println!("group {gx} subgroup {sub}: reads {} misses {} (first {:#x?}); SetMeshOutputs {}", cap.reads - r0, cap.misses - m0, cap.first_miss, by.join("; "));
            for n in &g.notes {
                println!("    {n}");
            }
            outputs = outputs.wrapping_mul(31).wrapping_add({
                use std::hash::{Hash, Hasher};
                let mut h = std::hash::DefaultHasher::new();
                (gx, sub, &g.mesh, positions(&g)).hash(&mut h);
                h.finish()
            });
            runs.push((g.mesh.clone(), positions(&g)));
        }
        if let [(m32, p32), (m64, p64)] = &runs[..] {
            let pos_diff: Vec<usize> = (0..p32.len().max(p64.len())).filter(|&t| p32.get(t) != p64.get(t)).collect();
            if m32 != m64 || !pos_diff.is_empty() {
                differ += 1;
                println!("  group {gx}: 32 vs 64 differ: counts {} positions at vertices {:?}", m32 != m64, &pos_diff[..pos_diff.len().min(24)]);
                if let Some(&t) = pos_diff.first() {
                    println!("    vertex {t}: 32 {:x?} 64 {:x?}", p32.get(t), p64.get(t));
                }
            }
        }
    }
    println!("groups where 32-lane and 64-lane subgroups differ: {differ}");
    if real {
        println!("digest outputs {mesh}: {outputs:016x}");
        cap.pd.report(&mesh);
        cap.pd.report_views(&mesh);
    }
}

/// Merges byte accesses into at most 256 ranges, widening the allowed gap until they fit.
fn merge(spans: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    merge_from(spans, 0)
}

fn merge_from(mut spans: Vec<(u64, u64)>, mut gap: u64) -> Vec<(u64, u64)> {
    spans.sort_unstable();
    loop {
        let mut out: Vec<(u64, u64)> = Vec::new();
        for &(a, n) in &spans {
            match out.last_mut() {
                Some(last) if a <= last.0 + last.1 + gap => last.1 = last.1.max(a + n - last.0),
                _ => out.push((a, n)),
            }
        }
        if out.len() <= 256 {
            return out;
        }
        gap = (gap * 2).max(16);
    }
}

/// The pointer-guard hypothesis for the upper-subgroup divergence: run a workgroup
/// with an admit-all table while tracing every data load, then again with a table
/// admitting only the bytes host subgroup 0 read (`ARCHDIFF_ADMIT=sg0`, default) or
/// the lowest `ARCHDIFF_ADMIT=<bytes>` of each traced region. What changes in
/// which subgroup: allocation counts, positions, refusals.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE=<frame.vcap> and ARCHDIFF_MESH=<hash>"]
fn capture_guard() {
    let (Ok(path), Ok(mesh)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_MESH")) else { return };
    let (mut cap, module, groups) = open_draw(&path, &mesh, env("ARCHDIFF_DRAW", 0) as usize);
    let threads = env("ARCHDIFF_THREADS", 128);
    let header = 0x7000_0000u64;
    if cap.block.len() > 62 {
        cap.block[62] = header;
    }
    let count = if groups[0] == 0 { env("ARCHDIFF_GROUPS", 2) } else { groups[0].min(env("ARCHDIFF_GROUPS", 2)) };
    for gx in 0..count {
        let invs: Vec<Vec<(u32, Val)>> = (0..threads).map(|i| group::builtins(i, [threads, 1, 1], [gx, 0, 0], 32)).collect();
        cap.install_table(header, &[(0x1_0000, u64::MAX / 2)]);
        cap.trace = Some(Vec::new());
        let all = group::run_group(&module, &invs, 32, 64, &mut cap);
        let trace = cap.trace.take().unwrap_or_default();
        let mut by_sg: BTreeMap<usize, Vec<(u64, u64)>> = BTreeMap::new();
        for (k, a, n) in &trace {
            by_sg.entry(k / 32).or_default().push((*a, u64::from(*n)));
        }
        for (sg, spans) in &by_sg {
            let m = merge(spans.clone());
            let bytes: u64 = m.iter().map(|r| r.1).sum();
            println!("group {gx} sg{sg}: {} loads in {} ranges, {bytes} B, {:x?}", spans.len(), m.len(), &m[..m.len().min(4)]);
        }
        if std::env::var_os("ARCHDIFF_RANGES").is_some() {
            let union = merge_from(trace.iter().map(|t| (t.1, u64::from(t.2))).collect(), 256);
            let sg0 = merge(by_sg.get(&0).cloned().unwrap_or_default());
            for (a, n) in &union {
                let own: u64 = sg0.iter().filter(|r| r.0 < a + n && r.0 + r.1 > *a).map(|r| r.1).sum();
                let max_sg = trace.iter().filter(|t| t.1 >= *a && t.1 < a + n).map(|t| t.0 / 32).max().unwrap_or(0);
                println!("  range {a:#x}+{n:#x} ({n} B): sg0 reads {own} B, highest subgroup reading it sg{max_sg}");
            }
        }
        let admit = match std::env::var("ARCHDIFF_ADMIT").ok().and_then(|v| v.parse::<u64>().ok()) {
            Some(n) => merge(trace.iter().map(|t| (t.1, u64::from(t.2))).collect()).into_iter().map(|(a, s)| (a, s.min(n))).collect(),
            None => merge(by_sg.get(&0).cloned().unwrap_or_default()),
        };
        cap.install_table(header, &admit);
        cap.trace = Some(Vec::new());
        let some = group::run_group(&module, &invs, 32, 64, &mut cap);
        let mut loads: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        for (k, _, _) in &trace {
            loads.entry(k / 32).or_default().0 += 1;
        }
        for (k, _, _) in cap.trace.take().unwrap_or_default() {
            loads.entry(k / 32).or_default().1 += 1;
        }
        let refused: BTreeMap<usize, usize> = loads.iter().map(|(s, (a, b))| (*s, a.saturating_sub(*b))).collect();
        let counts = |g: &group::Group| {
            let mut m: BTreeMap<usize, std::collections::BTreeSet<Option<(u32, u32)>>> = BTreeMap::new();
            for (k, c) in g.mesh.iter().enumerate() {
                m.entry(k / 32).or_default().insert(*c);
            }
            m
        };
        let (pa, ps) = (positions(&all), positions(&some));
        let mut moved: BTreeMap<usize, usize> = BTreeMap::new();
        for t in 0..pa.len().max(ps.len()) {
            if pa.get(t) != ps.get(t) {
                *moved.entry(t / 32).or_default() += 1;
            }
        }
        println!("group {gx}: admit-all counts {:?}", counts(&all));
        println!("group {gx}: admit {} ranges: counts {:?} loads refused by sg {refused:?} positions moved by vertex/32 {moved:?}", admit.len(), counts(&some));
    }
}
