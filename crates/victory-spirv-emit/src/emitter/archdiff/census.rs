//! Per meshlet of a captured frame's mesh draws: the vertex slots the
//! allocation names (`OpSetMeshOutputsEXT`) against the slots a lane wrote a
//! position to, primitives that name a slot nobody wrote, and positions far
//! outside the view (a spike's far vertex).
//!
//! `ARCHDIFF_CAPTURE=<frame.vcap> [CENSUS_STREAMS=66..89] [CENSUS_DRAWS=24]
//! [CENSUS_GROUPS=2] [CENSUS_MESH=<hash>] cargo nextest run -p victory-spirv-emit
//! capture_mesh_census --run-ignored all --no-capture`.
//!
//! CENSUS_POST_ARGS=1 with CENSUS_MESH checks GPU-written argument records
//! in end-of-frame memory. A later write can change these, so compare both.
//! Run all lanes together so LDS, barriers and allocation counts are shared.
//! ARCHDIFF_RETRANSLATE=1 uses the current translator (ARCHDIFF_HOST=32)
//! with the inputs and guard ranges from the captured draw.

mod clip;

use std::collections::{BTreeSet, HashMap};
use std::fs::File;

use victory_vulkan::capture::model::memory_section;
use victory_vulkan::capture::{CmdRec, Opened};

use super::capture::Captured;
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
    far_visible: u64,
    invalid_clip: u64,
    large: u64,
    max_area: f64,
    max_width: f64,
    wide: u64,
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
    let post = only.is_some() && env_num("CENSUS_POST_ARGS", 0) == 1;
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
            if only.is_some_and(|h| h != st.hash) || (groups[0] == 0 && !post) {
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
    let local = [ids.local, 1, 1];
    let invs: Vec<_> = (0..ids.local).map(|i| sim::group::builtins(i, local, [g, 0, 0], 32)).collect();
    let before = cap.misses;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        sim::group::run_group(module, &invs, 32, 64, cap)
    }));
    t.misses += cap.misses - before;
    let Ok(out) = result else {
        t.panics += 1;
        return;
    };
    let Some((verts, prims)) = out.mesh.iter().flatten().next().copied() else {
        t.no_alloc += 1;
        return;
    };
    let verbose = std::env::var_os("CENSUS_VERBOSE").is_some();
    if verbose {
        println!("  meshlet {g}: {verts} vertices {prims} primitives, notes {:?}", out.notes);
    }
    let mut positions = HashMap::new();
    let mut written = BTreeSet::new();
    let mut far_set = BTreeSet::new();
    let mut tris = Vec::new();
    for (i, stores) in out.stores.iter().enumerate() {
        let lane = i as u32;
        if lane < verts && stores.get(&ids.position).copied().unwrap_or(0) > 0 {
            let p = out.shared.get(&ids.position).and_then(|v| item(v, i)).and_then(|s| item(s, 0)).and_then(floats);
            if let Some(p) = p {
                positions.insert(lane, p);
                written.insert(lane);
                if verbose && (lane < 4 || far(p)) {
                    println!("    lane {lane}: position {p:?}");
                }
                if far(p) { far_set.insert(lane); }
            }
        }
        if lane < prims && stores.get(&ids.prims).copied().unwrap_or(0) > 0
            && let Some(tri) = out.shared.get(&ids.prims).and_then(|v| item(v, i)).and_then(ints)
        {
            tris.push(tri);
        }
    }
    t.slots += u64::from(verts);
    t.unwritten += u64::from(verts) - written.len() as u64;
    t.far_verts += far_set.len() as u64;
    for tri in tris {
        t.prims += 1;
        if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
            t.degenerate += 1;
            continue;
        }
        if tri.iter().any(|i| !written.contains(i)) {
            t.to_unwritten += 1;
            continue;
        }
        let touches_far = tri.iter().any(|i| far_set.contains(i));
        t.to_far += u64::from(touches_far);
        let points = tri.map(|i| positions[&i]);
        let Some((area, width)) = clip::footprint(points) else {
            t.invalid_clip += 1;
            continue;
        };
        t.far_visible += u64::from(touches_far && area > 0.0);
        t.max_area = t.max_area.max(area);
        t.max_width = t.max_width.max(width);
        if width >= 0.5 {
            if t.wide == 0 || (verbose && width == t.max_width) {
                println!("  wide triangle group {g} indices {tri:?} width {width:.5} area {area:.7} clip {points:?}");
            }
            t.wide += 1;
        }
        if area >= 0.05 {
            if t.large == 0 || (verbose && area == t.max_area) {
                println!("  large triangle group {g} indices {tri:?} area {area:.5} clip {points:?}");
            }
            t.large += 1;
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
    let mut all = draws(&open, streams, only.as_deref());
    if only.is_some() && env_num("CENSUS_POST_ARGS", 0) == 1 {
        let mut blobs = HashMap::new();
        for d in &mut all {
            let Some(a) = open.meta.host_args.iter().find(|a| (a.submission as usize, a.command as usize) == d.at) else { continue };
            let addr = a.title;
            let Some(m) = open.meta.memory.iter().find(|m| addr >= m.base && addr - m.base < m.len) else { continue };
            let base = m.base;
            let bytes = blobs.entry(base).or_insert_with(|| open.blob(&memory_section(base)).ok());
            let Some(w) = bytes.as_ref().and_then(|b| b.get((addr - base) as usize..)?.get(..12)) else { continue };
            let end = [0, 4, 8].map(|i| u32::from_le_bytes(w[i..i+4].try_into().unwrap()));
            println!("  {:?} args {addr:#x} submission {:?} post {end:?}", d.at, d.groups);
            if matches!(end, [0..=65535, 1, 1] | [0, 0, 0]) {
                d.groups = end;
            }
        }
        all.retain(|d| d.groups[0] > 0);
    }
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
    if env_num("ARCHDIFF_RETRANSLATE", 0) != 0 {
        let wanted = picked.iter().map(|d| d.mesh.clone()).collect();
        let translated = super::capture_cs::retranslate_hashes(&wanted, victory_shader::native::HwStage::Ms);
        for d in &picked {
            modules.insert(d.module_blob.clone(), translated[&d.mesh].clone());
        }
    }
    let mut cap = Captured::new(open, ranges, Vec::new());
    let header = 0x7000_0000;
    cap.install_real(header);
    let mut total = Tally::default();
    for d in picked {
        cap.at_submission(d.at.0);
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
        if let Some(slot) = cap.block.get_mut(62) {
            *slot = header;
        }
        cap.first_miss = None;
        let mut t = Tally::default();
        for g in 0..d.groups[0].min(max_groups) {
            group(&mut cap, module, &ids, g, &mut t);
        }
        println!(
            "{:?} {} groups {:?}: {} meshlets ({} no alloc, {} sim stopped), slots {} unwritten {}, prims {} (degenerate {}) to unwritten {}, far verts {} prims to far {}, misses {} first miss {:#x?} block[0..4] {:x?}",
            d.at, d.mesh, d.groups, t.groups, t.no_alloc, t.panics, t.slots, t.unwritten, t.prims, t.degenerate, t.to_unwritten, t.far_verts, t.to_far, t.misses, cap.first_miss, &cap.block[..4.min(cap.block.len())]
        );
        println!("  projected {:?}: largest {:.5}%, >=5% {}, far with area {}, invalid {}", d.at, t.max_area * 100., t.large, t.far_visible, t.invalid_clip);
        println!("  horizontal span {:.3}%, >=50% {}", t.max_width * 100., t.wide);
        total.max_width = total.max_width.max(t.max_width);
        total.wide += t.wide;
        total.max_area = total.max_area.max(t.max_area);
        for (a, b) in [
            (&mut total.large, t.large),
            (&mut total.far_visible, t.far_visible),
            (&mut total.invalid_clip, t.invalid_clip),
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
