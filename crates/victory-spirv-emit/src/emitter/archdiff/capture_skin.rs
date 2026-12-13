//! A captured skinned-mesh draw's bone palette: the table descriptor the program reads (`t9`, table
//! offset 0xa0 of block slot 0), the view it names (stamped length, stride), and the matrices there,
//! as floats, past the stamped length too, with the clip position each vertex of group 0 gets.
//!
//! `ARCHDIFF_CAPTURE=<frame.vcap> ARCHDIFF_MESH=<hash> [ARCHDIFF_DRAW=n] [ARCHDIFF_PALETTE_AT=0xa0]
//! [ARCHDIFF_PALETTE_N=12] cargo nextest run -p victory-spirv-emit capture_skin --run-ignored all --no-capture`.

use super::capture::open_draw;
use super::capture_wg::env;

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE=<frame.vcap> and ARCHDIFF_MESH=<hash>"]
fn capture_skin() {
    let (Ok(path), Ok(mesh)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_MESH")) else { return };
    let (mut cap, _module, _groups) = open_draw(&path, &mesh, env("ARCHDIFF_DRAW", 0) as usize);
    let at = std::env::var("ARCHDIFF_PALETTE_AT").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0xa0);
    let n = env("ARCHDIFF_PALETTE_N", 12) as usize;
    let table = cap.block[0];
    let Some(desc) = cap.bytes_at(table + at, 32) else { return println!("descriptor at {:#x} not in the capture", table + at) };
    let w = words(&desc);
    println!("table {table:#x} +{at:#x}: {w:08x?}");
    let (tag, len, addr, stride) = (w[0], w[3], u64::from(w[4]) | u64::from(w[5]) << 32, w[6]);
    println!("tag {tag:#x} (vVIE = 0x45495676) stamped len {len:#x} ({len} B) address {addr:#x} stride-word@24 {stride:#x}");
    for k in 0..n {
        let Some(b) = cap.bytes_at(addr + 48 * k as u64, 48) else { println!("matrix {k}: not in the capture"); continue };
        let f: Vec<f32> = words(&b).into_iter().map(f32::from_bits).collect();
        let tag = if (48 * (k as u32 + 1)) > len { " <- past the stamped length" } else { "" };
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
    let (mut cap, module, groups) = open_draw(&path, &mesh, env("ARCHDIFF_DRAW", 0) as usize);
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
        let g = group::run_group(&module, &invs, 32, 64, &mut cap);
        let counts = g.mesh.first().copied().flatten();
        let pos = super::capture_wg::positions(&g);
        let n = counts.map_or(0, |c| c.0 as usize);
        let (mut nan, mut wild, mut first) = (0, 0, Vec::new());
        for (t, p) in pos.iter().enumerate().take(n) {
            let Some(p) = p else { continue };
            let f = p.map(f32::from_bits);
            if f.iter().any(|x| !x.is_finite()) {
                nan += 1;
            } else if f[3] != 0.0 && ((f[0] / f[3]).abs() > far || (f[1] / f[3]).abs() > far) {
                wild += 1;
                if first.len() < 4 {
                    first.push((t, f));
                }
            }
        }
        if gx == 0 { println!("miss pages {:x?}", cap.miss_pages); }
        println!("group {gx}: SetMeshOutputs {counts:?}, {} position slots, misses {}, NaN {nan}, wild {wild}; e.g. {first:.3?}", pos.len(), cap.misses - m0);
    }
}
