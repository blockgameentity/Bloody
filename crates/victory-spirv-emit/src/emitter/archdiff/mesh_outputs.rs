//! What a mesh workgroup hands to the rasteriser, against the console's exports: allocation counts, positions, clip and cull
//! distances (`pos1..3`), every parameter channel and the primitives.

use std::collections::HashMap;

use victory_shader::ir;
use victory_shader::native::{NativeProgram, StageIo};

use super::native_typed::half_to_f32;
use super::run::near;
use super::wg::{Tally, WaveRun};
use crate::emitter::sim::{Val, group};

/// Everything above; returns how many vertex channels and primitives were compared (0 proves nothing).
pub(super) fn compare(program: &NativeProgram, p: &ir::Program, runs: &[WaveRun], g: &group::Group, width: usize, subgroup: usize, out: &mut Tally) -> usize {
    let sent: Vec<u32> = runs.iter().filter_map(|r| r.sent).collect();
    let Some(&m0) = sent.first() else { return 0 };
    let (nv, np) = ((m0 & 0xfff) as usize, (m0 >> 12 & 0xfff) as usize);
    for (k, c) in g.mesh.iter().enumerate() {
        if *c != Some((nv as u32, np as u32)) {
            out.add("mesh:counts".into(), format!("inv {k}: native ({nv}, {np}) translated {c:?}"), k / subgroup);
        }
    }
    // Native exports by thread: the last of each target.
    let mut pos: HashMap<usize, [Option<u32>; 4]> = HashMap::new();
    let mut prim: HashMap<usize, u32> = HashMap::new();
    let mut rest: HashMap<(usize, u8), [Option<u32>; 4]> = HashMap::new();
    let mut compared = 0;
    for (w, r) in runs.iter().enumerate() {
        for (lane, target, ch) in &r.exports {
            match target {
                12 => {
                    pos.insert(w * width + lane, *ch);
                }
                20 => {
                    prim.insert(w * width + lane, ch[0].unwrap_or(0));
                }
                _ => _ = rest.insert((w * width + lane, *target), *ch),
            }
        }
    }
    if std::env::var_os("ARCHDIFF_WG_VERBOSE").is_some() {
        eprintln!("mesh outputs: native counts ({nv}, {np}), {} native position exports, {} primitive exports, {} waves sent", pos.len(), prim.len(), sent.len());
    }
    let prim_var = g.builtins.iter().find(|b| b.1 == 5296).and_then(|b| g.shared.get(&b.0));
    let vert_var = g.shared.values().find(|v| matches!(v, Val::Comp(items) if items.first().is_some_and(is_vertex_block)));
    if let Some(Val::Comp(verts)) = vert_var {
        #[allow(clippy::needless_range_loop)] for t in 0..nv.min(verts.len()) {
            let Some(want) = pos.get(&t) else { continue };
            compared += want.iter().flatten().count();
            let got = match &verts[t] {
                Val::Comp(m) => vec4_bits(&m[0]),
                _ => None,
            };
            let ok = got.is_some_and(|g| want.iter().zip(g).all(|(w, g)| w.is_none_or(|w| near(w, g))));
            if !ok {
                out.add("mesh:position".into(), format!("vertex {t}: native {want:x?} translated {got:x?}"), t / subgroup);
            }
        }
    }
    if let Some(Val::Comp(tris)) = prim_var {
        let written_limit = nv.min(g.mesh.len()).min(128) as u32;
        #[allow(clippy::needless_range_loop)] for t in 0..np.min(tris.len()) {
            let Some(&raw) = prim.get(&t) else { continue };
            compared += 1;
            let indices = [0, 10, 20].map(|shift| (raw >> shift) & 0x1ffu32);
            let want = if raw >> 31 != 0 || indices.iter().any(|&i| i >= written_limit) { [0; 3] } else { indices };
            let got: Vec<u32> = match &tris[t] {
                Val::Comp(c) => c.iter().map(|x| if let Val::Int(i) = x { *i } else { u32::MAX }).collect(),
                _ => vec![],
            };
            if got != want {
                out.add("mesh:primitive".into(), format!("prim {t}: native {want:?} (raw {raw:#x}) translated {got:?}"), t / subgroup);
            }
        }
    }
    if let Some(Val::Comp(verts)) = vert_var {
        compared += distances(program, p, &rest, verts, nv, subgroup, out);
    }
    compared + params(program, &rest, g, nv, subgroup, out)
}

/// `exp pos1..3`: clip and cull distances, where `distances.rs` puts them.
fn distances(program: &NativeProgram, p: &ir::Program, rest: &HashMap<(usize, u8), [Option<u32>; 4]>, verts: &[Val], nv: usize, subgroup: usize, out: &mut Tally) -> usize {
    let Ok(io) = victory_shader::io::raise(p, program) else { return 0 };
    let place = crate::distances::Distances::of(&program.io, &io);
    let mut compared = 0;
    for ((t, target), ch) in rest.iter().filter(|((t, target), _)| *t < nv.min(verts.len()) && (13..=15).contains(target)) {
        for (k, want) in ch.iter().enumerate().filter_map(|(k, c)| Some((k, (*c)?))) {
            for slot in place.slots(target - 12, k as u32) {
                let Val::Comp(block) = &verts[*t] else { continue };
                let got = match block.get(place.member(slot.builtin) as usize) {
                    Some(Val::Comp(a)) => a.get(slot.index as usize).and_then(Val::bits),
                    _ => None,
                };
                compared += 1;
                if !got.is_some_and(|g| near(want, g)) {
                    out.add(format!("mesh:pos{}.{k}", target - 12), format!("vertex {t}: native {want:#x} translated {got:x?}"), t / subgroup);
                }
            }
        }
    }
    compared
}

/// `exp param<n>` against the `Location`s of its signature row. A 16-bit row: the low halves are the row's, the high ones
/// (`pack2`) have a `Location` of their own.
fn params(program: &NativeProgram, rest: &HashMap<(usize, u8), [Option<u32>; 4]>, g: &group::Group, nv: usize, subgroup: usize, out: &mut Tally) -> usize {
    let StageIo::Ms(ms) = &program.io else { return 0 };
    let location = |n: u32| g.builtins.iter().find(|b| b.1 == 0x1_0000 + n).and_then(|b| g.shared.get(&b.0));
    let mut compared = 0;
    for o in &ms.outputs {
        let halves: &[(u32, u32)] = if o.pack2 {
            &[(8 + u32::from(o.row), 0), (victory_shader::pack2::high_location(o.row), 16)]
        } else {
            &[(8 + u32::from(o.row), 0)]
        };
        for &(at, shift) in halves {
            let Some(Val::Comp(verts)) = location(at) else {
                if rest.keys().any(|(t, target)| *t < nv && *target == 32 + o.param) {
                    out.add(format!("mesh:param{} has no output at location {at}", o.param), String::new(), 0);
                }
                continue;
            };
            for (t, vertex) in verts.iter().enumerate().take(nv) {
                let (Some(ch), Val::Comp(got)) = (rest.get(&(t, 32 + o.param)), vertex) else { continue };
                for (k, want) in ch.iter().enumerate().filter_map(|(k, c)| Some((k, (*c)?))) {
                    let want = if o.fp16 || o.pack2 { half_to_f32((want >> shift) as u16).to_bits() } else { want };
                    let got = got.get(k).and_then(Val::bits);
                    compared += 1;
                    if !got.is_some_and(|g| near(want, g)) {
                        let f = |x: u32| f32::from_bits(x);
                        out.add(format!("mesh:param{} (row {}).{k}", o.param, o.row), format!("vertex {t}: native {want:#x} ({}) translated {got:x?} ({:?})", f(want), got.map(f)), t / subgroup);
                    }
                }
            }
        }
    }
    compared
}

fn is_vertex_block(v: &Val) -> bool {
    matches!(v, Val::Comp(m) if m.first().is_some_and(|p| vec4_bits(p).is_some()))
}

fn vec4_bits(v: &Val) -> Option<[u32; 4]> {
    let Val::Comp(c) = v else { return None };
    let f = |x: &Val| match x {
        Val::Float(f) => Some(f.to_bits()),
        _ => None,
    };
    match c.as_slice() {
        [a, b, c, d] => Some([f(a)?, f(b)?, f(c)?, f(d)?]),
        _ => None,
    }
}
