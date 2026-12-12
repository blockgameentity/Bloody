//! Per meshlet of a captured frame's mesh draws: the vertex slots the
//! allocation names (`OpSetMeshOutputsEXT`) against the slots a lane wrote a
//! position to, primitives that name a slot nobody wrote, and positions far
//! outside the view (a spike's far vertex).
//!
//! `ARCHDIFF_CAPTURE=<frame.vcap> [CENSUS_STREAMS=66..89] [CENSUS_DRAWS=24]
//! [CENSUS_GROUPS=2] [CENSUS_MESH=<hash>] cargo nextest run -p victory-spirv-emit
//! capture_mesh_census --run-ignored all --no-capture`.
//!
//! One invocation per run (the simulator's limit): lane 0 runs first and its
//! counts are the workgroup's (as `run.rs` does); each lane then writes its own
//! vertex and primitive slot. Workgroup memory a lane would read from another
//! lane reads as zero, so "far" counts are an upper bound for programs that
//! share vertices through LDS.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;

use victory_vulkan::capture::model::memory_section;
use victory_vulkan::capture::{CmdRec, Opened};

use super::capture::{Captured, vec3};
use crate::emitter::sim::{self, Val};

/// What the module calls its outputs.
struct Ids {
    position: u32,
    prims: u32,
    local: u32,
}

fn ids(module: &[u8]) -> Option<Ids> {
    let insts = victory_spirv::parse::parse(module)?;
    let (mut pos_struct, mut prims, mut local) = (None, None, 64);
    let mut arrays: HashMap<u32, u32> = HashMap::new();
    let mut pointers: HashMap<u32, u32> = HashMap::new();
    let mut position = None;
    for i in &insts {
        let o = &i.operands;
        match i.op {
            // OpDecorate %v BuiltIn PrimitiveTriangleIndicesEXT
            71 if o.get(1) == Some(&11) && o.get(2) == Some(&5296) => prims = Some(o[0]),
            // OpMemberDecorate %struct 0 BuiltIn Position
            72 if o.get(2) == Some(&11) && o.get(3) == Some(&0) => pos_struct = Some(o[0]),
            // OpExecutionMode %main LocalSize x y z
            16 if o.get(1) == Some(&17) => local = o[2] * o[3].max(1) * o[4].max(1),
            28 => {
                arrays.insert(o[0], o[1]);
            }
            // OpTypePointer %p Output %t
            32 if o.get(1) == Some(&3) => {
                pointers.insert(o[0], o[2]);
            }
            59 if o.get(2) == Some(&3) => {
                let pointee = pointers.get(&o[0]).copied();
                if pointee.and_then(|a| arrays.get(&a)).copied() == pos_struct && pos_struct.is_some() {
                    position = Some(o[1]);
                }
            }
            _ => {}
        }
    }
    Some(Ids { position: position?, prims: prims?, local })
}

fn item(v: &Val, k: usize) -> Option<&Val> {
    if let Val::Comp(items) = v { items.get(k) } else { None }
}

fn floats(v: &Val) -> Option<[f32; 4]> {
    let Val::Comp(c) = v else { return None };
    let f: Vec<f32> = c.iter().filter_map(|x| if let Val::Float(f) = x { Some(*f) } else { None }).collect();
    f.get(..4).map(|s| [s[0], s[1], s[2], s[3]])
}

fn ints(v: &Val) -> Option<[u32; 3]> {
    let Val::Comp(c) = v else { return None };
    let n: Vec<u32> = c.iter().filter_map(|x| if let Val::Int(n) = x { Some(*n) } else { None }).collect();
    n.get(..3).map(|s| [s[0], s[1], s[2]])
}

/// Outside the view by far, or not a number: what a spike's far vertex looks like.
fn far(p: [f32; 4]) -> bool {
    let [x, y, z, w] = p;
    !(x.is_finite() && y.is_finite() && z.is_finite() && w.is_finite()) || w.abs() < 1e-6 || (x / w).abs() > 8.0 || (y / w).abs() > 8.0
}

#[derive(Default, Debug)]
struct Tally {
    groups: u64,
    no_alloc: u64,
    slots: u64,
    unwritten: u64,
    prims: u64,
    degenerate: u64,
    to_unwritten: u64,
    far_verts: u64,
    to_far: u64,
    misses: u64,
    panics: u64,
}

struct Draw {
    at: (usize, usize),
    mesh: String,
    module_blob: String,
    ring: u64,
    groups: [u32; 3],
}

fn draws(open: &Opened<File>, streams: (usize, usize), only: Option<&str>) -> Vec<Draw> {
    let meta = &open.meta;
    let mut out = Vec::new();
    let (mut bound, mut ring, mut last_off, mut last_dyn) = (None::<u64>, None::<u64>, None::<u64>, None::<u64>);
    let mut skips = [0u32; 4];
    for (si, sub) in open.submissions.iter().enumerate() {
        for (ci, c) in sub.iter().enumerate() {
            let kept = || {
                meta.host_args.iter().find(|a| a.submission as usize == si && a.command as usize == ci).and_then(|a| {
                    a.bytes.get(..12).map(|w| [0, 4, 8].map(|o| u32::from_le_bytes(w[o..o + 4].try_into().unwrap())))
                })
            };
            let groups = match c {
                CmdRec::BindPipeline { compute: false, pipeline, .. } => {
                    bound = Some(*pipeline);
                    None
                }
                CmdRec::PushDescriptorBuffer { buffer, offset, .. } if meta.buffers.iter().any(|b| b.handle == *buffer && b.kind == "ring") => {
                    ring = Some(*offset);
                    None
                }
                CmdRec::SetDescriptorOffsets { offsets, .. } => {
                    last_off = offsets.first().copied();
                    None
                }
                CmdRec::BindDescriptorSets { dynamic_offsets, .. } if !dynamic_offsets.is_empty() => {
                    last_dyn = dynamic_offsets.first().map(|v| u64::from(*v));
                    None
                }
                CmdRec::DrawMeshTasks { x, y, z } => Some([*x, *y, *z]),
                CmdRec::DrawMeshTasksIndirect { .. } | CmdRec::DrawMeshTasksIndirectCount { .. } => {
                    kept().or_else(|| {
                        skips[0] += 1;
                        None
                    })
                }
                _ => None,
            };
            let (Some(groups), true) = (groups, (streams.0..=streams.1).contains(&si)) else { continue };
            let Some(p) = meta.pipelines.iter().find(|p| Some(p.handle) == bound) else {
                skips[1] += 1;
                continue;
            };
            let Some(st) = p.stages.iter().find(|s| s.stage == "mesh") else { continue };
            if only.is_some_and(|h| h != st.hash) || groups[0] == 0 {
                skips[2] += 1;
                continue;
            }
            let Some(ring) = ring.or(last_off).or(last_dyn) else {
                skips[3] += 1;
                continue;
            };
            out.push(Draw { at: (si, ci), mesh: st.hash.clone(), module_blob: st.spirv.clone(), ring, groups });
        }
    }
    println!("draws left out: no kept args {}, no pipeline {}, filtered or zero groups {}, no ring offset {}", skips[0], skips[1], skips[2], skips[3]);
    out
}

fn env_num(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn group(cap: &mut Captured, module: &[u8], ids: &Ids, g: u32, t: &mut Tally) {
    t.groups += 1;
    cap.sync = None;
    cap.lane = 0;
    let lane0 = [(41, Val::Int(0)), (29, Val::Int(0)), (26, vec3([g, 0, 0])), (27, vec3([0, 0, 0]))];
    let o = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sim::run_hooked(module, &lane0, cap))) {
        Ok(o) => o,
        Err(p) => {
            t.panics += 1;
            let text = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned())).unwrap_or_default();
            if t.panics == 1 {
                println!("  lane 0 of meshlet {g}: the simulator stopped: {}", text.chars().take(200).collect::<String>());
            }
            return;
        }
    };
    let counts = o.vars.values().find_map(|v| match v {
        Val::Comp(i) if i.len() == 5 && i.iter().all(|x| matches!(x, Val::Int(_))) => {
            Some(i.iter().map(|x| if let Val::Int(n) = x { *n } else { 0 }).collect::<Vec<u32>>())
        }
        _ => None,
    });
    let Some(mut c) = counts.filter(|c| c[2] != 0) else {
        t.no_alloc += 1;
        return;
    };
    c[2] = 2;
    let (verts, prims) = (c[0], c[1]);
    let verbose = std::env::var_os("CENSUS_VERBOSE").is_some();
    if verbose {
        println!("  meshlet {g}: mesh_sync {c:?}, reads {} misses {}", cap.reads, cap.misses);
    }
    cap.sync = Some(c);
    let mut written = BTreeSet::new();
    let mut far_set = BTreeSet::new();
    let mut tris = Vec::new();
    for lane in 0..ids.local.max(verts).max(prims) {
        cap.lane = lane % 32;
        let b = [(41, Val::Int(lane % 32)), (29, Val::Int(lane)), (26, vec3([g, 0, 0])), (27, vec3([lane, 0, 0]))];
        let m0 = cap.misses;
        let Ok(o) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sim::run_hooked(module, &b, cap))) else { continue };
        t.misses += cap.misses - m0;
        if o.stores.get(&ids.position).copied().unwrap_or(0) > 0 && lane < verts {
            written.insert(lane);
            let p = o.vars.get(&ids.position).and_then(|v| item(v, lane as usize)).and_then(|s| item(s, 0)).and_then(floats);
            if verbose && lane < 4 {
                println!("    lane {lane}: position {p:?}");
            }
            if p.is_some_and(far) {
                far_set.insert(lane);
            }
        }
        if o.stores.get(&ids.prims).copied().unwrap_or(0) > 0 && lane < prims {
            if let Some(tri) = o.vars.get(&ids.prims).and_then(|v| item(v, lane as usize)).and_then(ints) {
                tris.push(tri);
            }
        }
    }
    t.slots += u64::from(verts);
    t.unwritten += u64::from(verts) - written.len() as u64;
    t.far_verts += far_set.len() as u64;
    for tri in tris {
        t.prims += 1;
        if tri[0] == tri[1] && tri[1] == tri[2] {
            t.degenerate += 1;
            continue;
        }
        if tri.iter().any(|i| !written.contains(i)) {
            t.to_unwritten += 1;
        }
        if tri.iter().any(|i| far_set.contains(i)) {
            t.to_far += 1;
        }
    }
}

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE=<frame.vcap>"]
fn capture_mesh_census() {
    let Ok(path) = std::env::var("ARCHDIFF_CAPTURE") else { return };
    let mut open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let streams = std::env::var("CENSUS_STREAMS")
        .ok()
        .and_then(|v| v.split_once("..").and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))))
        .unwrap_or((0, usize::MAX));
    let only = std::env::var("CENSUS_MESH").ok();
    let all = draws(&open, streams, only.as_deref());
    let want = env_num("CENSUS_DRAWS", 24).max(1);
    let step = (all.len() / want).max(1);
    let picked: Vec<&Draw> = all.iter().step_by(step).take(want).collect();
    println!("{} mesh draws in streams {streams:?}; simulating {} of them", all.len(), picked.len());
    let mut ranges: Vec<(u64, u64, String)> =
        open.meta.memory.iter().filter_map(|m| Some((m.device_address?, m.len, memory_section(m.base)))).collect();
    ranges.sort();
    let section = open.meta.ring.first().map(|r| r.section.clone()).expect("a ring");
    let whole = open.blob(&section).expect("ring blob");
    let max_groups = env_num("CENSUS_GROUPS", 2) as u32;
    let mut modules: HashMap<String, Vec<u8>> = HashMap::new();
    for d in &picked {
        if !modules.contains_key(&d.module_blob) {
            modules.insert(d.module_blob.clone(), open.blob(&d.module_blob).expect("module"));
        }
    }
    let mut cap = Captured {
        open,
        ranges,
        cache: HashMap::new(),
        block: Vec::new(),
        lane: 0,
        misses: 0,
        reads: 0,
        first_miss: None,
        miss_pages: Default::default(),
        sync: None,
        pokes: HashMap::new(),
        current: 0,
        trace: None,
        refused: HashMap::new(),
        header: 0,
        pd: Default::default(),
    };
    let mut total = Tally::default();
    for d in picked {
        let module = &modules[&d.module_blob];
        if let Ok(dir) = std::env::var("CENSUS_DUMP") {
            let _ = std::fs::write(format!("{dir}/{}.spv", d.mesh), module);
        }
        let Some(ids) = ids(module) else {
            println!("{:?} {}: no position / primitive outputs found", d.at, d.mesh);
            continue;
        };
        let at = d.ring as usize;
        cap.block = whole[at..(at + 4096).min(whole.len())].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        if let Some(&header) = cap.block.get(62).filter(|h| **h != 0) {
            cap.pokes.clear();
            cap.install_guard(header);
        }
        let mut t = Tally::default();
        for g in 0..d.groups[0].min(max_groups) {
            group(&mut cap, module, &ids, g, &mut t);
        }
        println!(
            "{:?} {} groups {:?}: {} meshlets ({} no alloc, {} sim stopped), slots {} unwritten {}, prims {} (degenerate {}) to unwritten {}, far verts {} prims to far {}, misses {} first miss {:#x?} block[0..4] {:x?}",
            d.at, d.mesh, d.groups, t.groups, t.no_alloc, t.panics, t.slots, t.unwritten, t.prims, t.degenerate, t.to_unwritten, t.far_verts, t.to_far, t.misses, cap.first_miss, &cap.block[..4.min(cap.block.len())]
        );
        for (a, b) in [
            (&mut total.groups, t.groups),
            (&mut total.no_alloc, t.no_alloc),
            (&mut total.slots, t.slots),
            (&mut total.unwritten, t.unwritten),
            (&mut total.prims, t.prims),
            (&mut total.degenerate, t.degenerate),
            (&mut total.to_unwritten, t.to_unwritten),
            (&mut total.far_verts, t.far_verts),
            (&mut total.to_far, t.to_far),
            (&mut total.misses, t.misses),
            (&mut total.panics, t.panics),
        ] {
            *a += b;
        }
    }
    println!("total: {total:?}");
}

/// Where a missed address is in the capture's memory records: by title address, and the
/// nearest device range below it.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE=<frame.vcap> and CENSUS_WHERE=<hex>"]
fn capture_where() {
    let (Ok(path), Ok(hex)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("CENSUS_WHERE")) else { return };
    let a = u64::from_str_radix(hex.trim_start_matches("0x"), 16).expect("hex");
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let m = &open.meta.memory;
    println!("{} records, {} with a device address", m.len(), m.iter().filter(|r| r.device_address.is_some()).count());
    for r in m.iter().filter(|r| r.base <= a && a < r.base + r.len) {
        println!("by title: base {:#x} len {:#x} device {:x?}", r.base, r.len, r.device_address);
    }
    let below = m.iter().filter_map(|r| Some((r.device_address?, r))).filter(|(d, _)| *d <= a).max_by_key(|(d, _)| *d);
    if let Some((d, r)) = below {
        println!("nearest device range below: {d:#x} len {:#x} (title {:#x}), ends {:#x}", r.len, r.base, d + r.len);
    }
    let lowest = m.iter().filter_map(|r| r.device_address).min();
    println!("lowest device address {lowest:x?}");
}
