//! The frame graph and the elision plan on a real capture:
//! `VICTORY_GRAPH_CAPTURE=<frame.vcap> cargo nextest run -p victory-vulkan
//! frame_graph::capture_tests --run-ignored all --no-capture`.

use std::collections::BTreeMap;
use std::fs::File;

use crate::capture::decode::{Identity, decode};
use crate::capture::{CmdRec, Opened};
use crate::command::Barrier;
use crate::stream::{Command, Stream};

use super::elide::plan;

/// The capture's submissions as the recorder holds them (decoded, adjacent
/// barriers coalesced by `Stream::push`).
pub(super) fn streams(subs: &[Vec<CmdRec>]) -> Vec<Stream> {
    subs.iter()
        .map(|sub| {
            let mut s = Stream::new();
            s.extend(sub.iter().map(|c| decode(c, &Identity).expect("identity decode")));
            s
        })
        .collect()
}

/// Bytes of mip 0 (all layers / slices) plus a third for a mip chain; 0 when the
/// format's size is not known.
fn image_bytes(i: &crate::capture::model::ImageRec) -> u64 {
    let f = ash::vk::Format::from_raw(i.format);
    let Some((bx, by, bytes)) = crate::footprint::block_size(f) else { return 0 };
    let base = u64::from(i.width.div_ceil(bx)) * u64::from(i.height.div_ceil(by)) * bytes * u64::from(i.layers.max(1)) * u64::from(i.depth.max(1));
    if i.mips > 1 { base + base / 3 } else { base }
}

#[test]
#[ignore = "needs VICTORY_GRAPH_CAPTURE=<frame.vcap>"]
fn capture_frame_graph() {
    use super::analysis::{dead, l2, overlap, round_trips};
    use super::capture_shaders::CaptureShaders;
    use super::graph::{Kind, NoShaders, build};
    let Ok(path) = std::env::var("VICTORY_GRAPH_CAPTURE") else { return };
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let subs = open.submissions.clone();
    let meta = open.meta.clone();
    let mut shaders = CaptureShaders::new(open);
    let g = build(&subs, &mut shaders);
    let strict = build(&subs, &mut NoShaders);
    let mut kinds: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for n in &g.nodes {
        let e = kinds.entry(format!("{:?}", n.kind)).or_default();
        e.0 += 1;
        e.1 += n.work;
    }
    let with_reads = g.nodes.iter().filter(|n| n.kind != Kind::Copy && !n.reads.is_empty()).count();
    println!("nodes by kind (count, work): {kinds:?}; title barriers {}", g.barriers.len());
    println!(
        "slot-resolved shader images: {} commands without a ring block, {} table pointers outside captured memory, {with_reads} nodes read an image",
        shaders.no_block, shaders.unmapped_tables
    );
    let presented = meta.presented_image;
    let d = dead(&g, presented);
    println!("(1) dead: {d:?}");
    let ds = dead(&strict, presented);
    println!("(1) dead, attachments/copies only (no shader reads known): {ds:?}");
    println!("(2) round trips (slot): {:?}", round_trips(&g));
    let kinds_q: Vec<u32> = meta.submissions.iter().map(|s| s.queue_kind).collect();
    println!("(3) overlap: {:?}", overlap(&g, &kinds_q));
    let sizes: std::collections::HashMap<u64, u64> = meta.images.iter().map(|i| (i.handle, image_bytes(i))).collect();
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let sum = |v: &[super::analysis::Handoff]| v.iter().map(|h| h.bytes).sum::<u64>();
    let (resident, evicted) = l2(&strict, &sizes, 32 << 20, 72 << 20);
    println!(
        "(4) L2, attachment loads and copies only: handoffs <= 32 MiB: {} with < 72 MiB between ({:.1} MiB), {} evicted between ({:.1} MiB)",
        resident.len(),
        mb(sum(&resident)),
        evicted.len(),
        mb(sum(&evicted))
    );
    let apart: Vec<usize> = resident.iter().map(|h| h.consumer - h.producer).collect();
    println!(
        "    resident handoffs: {} adjacent, median {} nodes apart",
        apart.iter().filter(|a| **a == 1).count(),
        { let mut a = apart.clone(); a.sort_unstable(); a.get(a.len() / 2).copied().unwrap_or(0) }
    );
    for h in &evicted {
        let (p, c) = (&strict.nodes[h.producer], &strict.nodes[h.consumer]);
        println!(
            "    evicted: image {:#x} {:.1} MiB {:?} sub {} #{} -> {:?} sub {} #{} ({} nodes, {:.0} MiB between)",
            h.image, mb(h.bytes), p.kind, p.sub, p.first, c.kind, c.sub, c.first, h.consumer - h.producer, mb(h.between)
        );
    }
    println!("(2) round trips (attachments only): {:?}", round_trips(&strict));
    let mut imageless: std::collections::HashMap<u64, bool> = std::collections::HashMap::new();
    for p in &meta.pipelines {
        let uses = p.stages.iter().any(|s| shaders.blob(&s.spirv).is_none_or(|b| super::spirv_scan::bytes_use_images(&b)));
        imageless.insert(p.handle, !uses && !p.stages.is_empty());
    }
    let n_imageless = imageless.values().filter(|v| **v).count();
    let proven = super::analysis::provable_round_trips(&strict, &|p| imageless.get(&p).copied().unwrap_or(false));
    println!("(2) imageless pipelines {n_imageless} of {}; reopen round trips with work between, provably untouched: {proven}", imageless.len());
    let eligible = streams(&subs)
        .iter()
        .zip(&meta.submissions)
        .filter(|(s, m)| m.queue_kind == 2 && crate::command::streams_are_compute_eligible(std::slice::from_ref(*s)))
        .count();
    println!("(3) title compute-queue submissions eligible for the async compute lane (VICTORY_ASYNC_COMPUTE=1): {eligible}");
    let (resident, evicted) = l2(&g, &sizes, 32 << 20, 72 << 20);
    println!(
        "(4) L2, slot-resolved: handoffs <= 32 MiB: {} with < 72 MiB between ({:.1} MiB), {} evicted between ({:.1} MiB)",
        resident.len(),
        mb(sum(&resident)),
        evicted.len(),
        mb(sum(&evicted))
    );
    let mut top = evicted.clone();
    top.sort_by_key(|h| std::cmp::Reverse(h.bytes));
    top.dedup_by_key(|h| h.image);
    for h in top.iter().take(12) {
        let (p, c) = (&g.nodes[h.producer], &g.nodes[h.consumer]);
        println!(
            "    image {:#x} {:.1} MiB: {:?} sub {} #{} -> {:?} sub {} #{} ({} nodes apart, {:.0} MiB between)",
            h.image,
            mb(h.bytes),
            p.kind,
            p.sub,
            p.first,
            c.kind,
            c.sub,
            c.first,
            h.consumer - h.producer,
            mb(h.between)
        );
    }
}

#[test]
#[ignore = "needs VICTORY_GRAPH_CAPTURE=<frame.vcap>"]
fn capture_barrier_elision() {
    let Ok(path) = std::env::var("VICTORY_GRAPH_CAPTURE") else { return };
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let streams = streams(&open.submissions);
    let (mut judged, mut dropped, mut commands, mut later) = (0, 0, 0, 0);
    let mut why: BTreeMap<String, usize> = BTreeMap::new();
    for s in &streams {
        let p = plan(s.commands());
        judged += p.judged;
        later += p.by_later;
        dropped += p.dropped.len();
        commands += s.commands().iter().filter(|c| matches!(c, Command::Barrier(_))).count();
        for &(ci, e) in &p.dropped {
            let Command::Barrier(bs) = &s.commands()[ci] else { unreachable!() };
            if let Barrier::MemoryScoped { src_stage, dst_stage, .. } = bs[e] {
                *why.entry(format!("{:#x}->{:#x}", src_stage.as_raw(), dst_stage.as_raw())).or_default() += 1;
            }
            assert!(!p.keeps(ci, e));
        }
        // The proof restated per work item, on the real stream.
        super::verify::verify(s.commands(), &p).expect("every dropped barrier is proven");
    }
    println!("barrier commands {commands}, global entries judged {judged}, dropped {dropped} ({later} covered by a later barrier)");
    for (k, v) in &why {
        println!("  {v:5} dropped {k}");
    }
}

/// What the indirect clamp costs in commands on a real frame, per `VICTORY_DISPATCH_BARRIERS` mode:
/// batches (each one a dispatch and a COMPUTE -> DRAW_INDIRECT barrier, and in `all` mode also an
/// ALL_COMMANDS drain in front) against the title's own barriers.
#[test]
#[ignore = "needs VICTORY_GRAPH_CAPTURE=<frame.vcap>"]
fn capture_clamp_batches() {
    use crate::indirect_clamp::{Barriers, Kind, plan_with};
    let Ok(path) = std::env::var("VICTORY_GRAPH_CAPTURE") else { return };
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let streams = streams(&open.submissions);
    let (mut title, mut indirect_dispatch, mut indirect_draw) = (0usize, 0usize, 0usize);
    let (mut all, mut span) = ([0usize; 3], [0usize; 3]);
    for s in &streams {
        for c in s.commands() {
            match c {
                Command::Barrier(b) => title += b.len(),
                Command::DispatchIndirect { .. } => indirect_dispatch += 1,
                Command::DrawIndirect { .. }
                | Command::DrawIndexedIndirect { .. }
                | Command::DrawIndirectCount { .. }
                | Command::DrawIndexedIndirectCount { .. }
                | Command::DrawMeshTasksIndirect { .. }
                | Command::DrawMeshTasksIndirectCount { .. } => indirect_draw += 1,
                _ => {}
            }
        }
        for (mode, out) in [(Barriers::All, &mut all), (Barriers::Title, &mut span)] {
            for b in &plan_with(s.commands(), mode).batches {
                out[match b.kind {
                    Kind::Dispatch => 0,
                    Kind::Mesh => 1,
                    Kind::Draw => 2,
                }] += 1;
            }
        }
    }
    println!("title barrier entries {title}; indirect dispatches {indirect_dispatch}, indirect draws {indirect_draw}");
    println!("clamp batches [dispatch, mesh, draw]: all {all:?} (2 barriers each, one an ALL_COMMANDS drain), title {span:?}");
}
