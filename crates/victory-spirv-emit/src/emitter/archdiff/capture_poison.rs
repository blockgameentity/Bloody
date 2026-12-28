//! Undefined registers as GPU leftovers: a captured mesh draw's live module run
//! as whole workgroups with every variable read-before-store poisoned (random
//! bits per host subgroup, `sim::with_poison`) against the capture's real
//! pointer-guard table (`Meta::pointer_check_ranges`).
//!
//! `ARCHDIFF_CAPTURE=<frame.vcap> ARCHDIFF_MESH=<hash> [ARCHDIFF_DRAW=n]
//! [ARCHDIFF_GROUPS=2] [ARCHDIFF_POISON=<seed>] cargo nextest run -p
//! victory-spirv-emit capture_poison --run-ignored all --no-capture`.

use std::collections::{BTreeMap, BTreeSet};

use super::capture::open_draw;
use super::capture_wg::{env, positions};
use crate::emitter::sim::{Val, group, with_poison};

const HEADER: u64 = 0x7000_0000;

fn inside(ranges: &[(u64, u64)], a: u64, n: u64) -> bool {
    ranges.iter().any(|&(b, s)| a >= b && a + n <= b.saturating_add(s))
}

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE=<frame.vcap> and ARCHDIFF_MESH=<hash>"]
fn capture_poison() {
    let (Ok(path), Ok(mesh)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_MESH")) else { return };
    let (mut cap, module, groups) = open_draw(&path, &mesh, env("ARCHDIFF_DRAW", 0) as usize);
    let real = cap.open.meta.pointer_check_ranges.clone();
    println!("guard table: {} ranges", real.len());
    if cap.block.len() > 62 {
        cap.block[62] = HEADER;
    }
    let threads = env("ARCHDIFF_THREADS", 128);
    let count = if groups[0] == 0 { env("ARCHDIFF_GROUPS", 2) } else { groups[0].min(env("ARCHDIFF_GROUPS", 2)) };
    let seed = u64::from(env("ARCHDIFF_POISON", 1));
    for gx in 0..count {
        let invs: Vec<Vec<(u32, Val)>> = (0..threads).map(|i| group::builtins(i, [threads, 1, 1], [gx, 0, 0], 32)).collect();
        let mut lines = Vec::new();
        for poison in [None, Some(seed)] {
            // What each subgroup would load (admit-all table), and which of it the real table refuses.
            cap.install_table(HEADER, &[(0x1_0000, u64::MAX / 2)]);
            cap.trace = Some(Vec::new());
            let run = |cap: &mut super::capture::Captured| match poison {
                Some(s) => with_poison(s, || group::run_group(&module, &invs, 32, 64, cap)),
                None => group::run_group(&module, &invs, 32, 64, cap),
            };
            let _ = run(&mut cap);
            let mut refused: BTreeMap<usize, (usize, BTreeSet<u64>)> = BTreeMap::new();
            for (k, a, n) in cap.trace.take().unwrap_or_default() {
                if (HEADER..HEADER + 0x2_0000).contains(&a) {
                    continue;
                }
                if !inside(&real, a, u64::from(n)) {
                    let e = refused.entry(k / 32).or_default();
                    e.0 += 1;
                    if e.1.len() < 4 {
                        e.1.insert(a);
                    }
                }
            }
            cap.install_table(HEADER, &real);
            let g = run(&mut cap);
            let mut counts: BTreeMap<usize, BTreeSet<Option<(u32, u32)>>> = BTreeMap::new();
            for (k, c) in g.mesh.iter().enumerate() {
                counts.entry(k / 32).or_default().insert(*c);
            }
            let tag = if poison.is_some() { "poisoned" } else { "zeroed" };
            lines.push(format!("group {gx} {tag}: counts {counts:?}"));
            for (sg, (n, some)) in &refused {
                lines.push(format!("    sg{sg}: {n} loads outside the real table, e.g. {:x?}", some));
            }
            for n in g.notes.iter().filter(|n| n.starts_with("undefined")).take(4) {
                lines.push(format!("    {n}"));
            }
            lines.push(format!("    positions: {:?}", positions(&g).iter().step_by(32).map(|p| p.map(|v| v.map(f32::from_bits))).collect::<Vec<_>>()));
        }
        lines.iter().for_each(|l| println!("{l}"));
    }
}
