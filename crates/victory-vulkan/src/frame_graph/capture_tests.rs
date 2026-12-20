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

/// Indirect dispatches per compute pipeline bind of a frame, by pipeline label: the GPU
/// timestamps charge one bind interval with every clamp batch recorded inside it, so a pipeline
/// that dispatches many times per bind pays the clamp's fixed cost that many times.
#[test]
#[ignore = "needs VICTORY_GRAPH_CAPTURE=<frame.vcap>"]
fn capture_indirect_dispatches_per_bind() {
    use ash::vk::Handle as _;
    let Ok(path) = std::env::var("VICTORY_GRAPH_CAPTURE") else { return };
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let labels: BTreeMap<u64, String> = open.meta.pipelines.iter().map(|p| (p.handle, p.label.clone())).collect();
    let mut by: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for s in &streams(&open.submissions) {
        let mut cur: Option<u64> = None;
        for c in s.commands() {
            match c {
                Command::BindPipeline { point: ash::vk::PipelineBindPoint::COMPUTE, pipeline, .. } => {
                    cur = Some(pipeline.as_raw());
                    by.entry(labels.get(&pipeline.as_raw()).cloned().unwrap_or_default()).or_default().0 += 1;
                }
                Command::DispatchIndirect { .. } => {
                    if let Some(p) = cur {
                        by.entry(labels.get(&p).cloned().unwrap_or_default()).or_default().1 += 1;
                    }
                }
                _ => {}
            }
        }
    }
    let mut rows: Vec<_> = by.into_iter().filter(|(_, (_, d))| *d > 0).collect();
    rows.sort_by_key(|(_, (_, d))| std::cmp::Reverse(*d));
    for (label, (binds, disp)) in rows.iter().filter(|(l, _)| std::env::var("CLAMP_LABEL").is_ok_and(|w| l.contains(&w))).chain(rows.iter().take(8)) {
        println!("ind-per-bind {disp:5} indirect dispatches in {binds:4} binds ({:.1}/bind) {label}", *disp as f64 / (*binds).max(1) as f64);
    }
}

/// For every `title`-mode dispatch batch: does the title barrier governing it (the last barrier
/// command before it, as the replay would narrow it) make the writes of earlier work visible to a
/// compute shader's storage read, which is how the clamp reads the records? Prints how many do
/// and the scopes of those that do not.
#[test]
#[ignore = "needs VICTORY_GRAPH_CAPTURE=<frame.vcap>"]
fn capture_title_barrier_covers_clamp_read() {
    use crate::indirect_clamp::{Barriers, Kind, covers_clamp_read, plan_with};
    let Ok(path) = std::env::var("VICTORY_GRAPH_CAPTURE") else { return };
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let (mut batches, mut covered, mut none_before) = (0, 0, 0);
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut bad: BTreeMap<String, usize> = BTreeMap::new();
    for s in &streams(&open.submissions) {
        let cmds = s.commands();
        for c in cmds {
            if let Command::Barrier(bs) = c {
                for b in bs {
                    let k = match b {
                        Barrier::Memory { .. } => "memory (generic)".to_owned(),
                        Barrier::MemoryScoped { src_stage, dst_stage, .. } => format!("scoped {src_stage:?} -> {dst_stage:?}"),
                        Barrier::Image { .. } => "image".to_owned(),
                    };
                    *kinds.entry(k).or_default() += 1;
                }
            }
        }
        for b in plan_with(cmds, Barriers::Title).batches.iter().filter(|b| b.kind == Kind::Dispatch) {
            batches += 1;
            let governing = cmds[..b.start].iter().rev().find_map(|c| match c {
                Command::Barrier(bs) => Some(bs),
                _ => None,
            });
            let Some(bs) = governing else {
                none_before += 1;
                continue;
            };
            if bs.iter().any(covers_clamp_read) {
                covered += 1;
            } else {
                *bad.entry(format!("{bs:?}")).or_default() += 1;
            }
        }
    }
    println!("title dispatch batches {batches}: governing barrier covers the clamp's read {covered}, no barrier before {none_before}, not covered {}", batches - covered - none_before);
    for (k, v) in &bad {
        println!("  {v:4} x {k}");
    }
    let mut top: Vec<_> = kinds.iter().collect();
    top.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    for (k, n) in top.iter().take(8) {
        println!("  barrier entries {n:4}: {}", &k[..k.len().min(150)]);
    }
}

/// What `VICTORY_DISPATCH_BARRIERS=title` assumes, counted on a real frame: an indirect dispatch
/// recorded after another dispatch of its span (no title barrier between) reads its record from
/// the batch at the span's first indirect dispatch, i.e. *before* that other dispatch ran. If
/// that dispatch wrote the record, the title raced; `all` mode's drain would have hidden it.
/// Prints how many dispatches are exposed that way and the distinct pipeline pairs involved.
#[test]
#[ignore = "needs VICTORY_GRAPH_CAPTURE=<frame.vcap>"]
fn capture_span_exposure() {
    use crate::indirect_clamp::{Barriers, Kind, plan_with};
    use ash::vk::Handle as _;
    use std::collections::BTreeSet;
    let Ok(path) = std::env::var("VICTORY_GRAPH_CAPTURE") else { return };
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let (mut ind, mut first, mut exposed, mut by_ind, mut by_direct) = (0, 0, 0, 0, 0);
    let mut pairs: BTreeSet<(u64, u64)> = BTreeSet::new();
    for s in &streams(&open.submissions) {
        let cmds = s.commands();
        let p = plan_with(cmds, Barriers::Title);
        let mut compute = 0u64;
        // Compute pipelines of the dispatches since the batch point.
        let mut seen: Vec<u64> = Vec::new();
        let mut in_span = false;
        for (i, c) in cmds.iter().enumerate() {
            if let Command::BindPipeline { point: ash::vk::PipelineBindPoint::COMPUTE, pipeline, .. } = c {
                compute = pipeline.as_raw();
            }
            let is_d = matches!(c, Command::Dispatch { .. } | Command::DispatchIndirect { .. });
            if p.batch_at(i).is_some_and(|(_, b)| b.kind == Kind::Dispatch) {
                in_span = true;
                seen.clear();
            } else if in_span && !is_d && !crate::stream_opt::is_pure_state(c) {
                in_span = false;
                seen.clear();
            }
            if in_span && matches!(c, Command::DispatchIndirect { .. }) && p.redirect(i).is_some() {
                ind += 1;
                if seen.is_empty() {
                    first += 1;
                } else {
                    exposed += 1;
                    pairs.extend(seen.iter().filter(|&&w| w != compute).map(|&w| (w, compute)));
                }
            }
            if in_span && is_d {
                seen.push(compute);
                if matches!(c, Command::DispatchIndirect { .. }) {
                    by_ind += 1;
                } else {
                    by_direct += 1;
                }
            }
        }
    }
    println!("span indirect dispatches {ind}: {first} at their batch's point, {exposed} after an earlier dispatch of the span");
    println!("span dispatches: {by_ind} indirect, {by_direct} direct; distinct (earlier pipeline, consumer pipeline) pairs: {}", pairs.len());
}

/// `VICTORY_DISPATCH_BARRIERS=exact` on a real frame: clamp dispatch batches under `all`,
/// `title` and `exact` (the module scan of each captured compute pipeline decides which may
/// write), plus how many compute pipelines the scan found writing.
#[test]
#[ignore = "needs VICTORY_GRAPH_CAPTURE=<frame.vcap>"]
fn capture_exact_batches() {
    use crate::indirect_clamp::{Barriers, Kind, plan_oracle, writes};
    use std::collections::HashMap;
    let Ok(path) = std::env::var("VICTORY_GRAPH_CAPTURE") else { return };
    let mut open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let mut writing: HashMap<u64, bool> = HashMap::new();
    let (mut ptr_only, mut img_only, mut both, mut none) = (0, 0, 0, 0);
    let pipes: Vec<_> = open.meta.pipelines.iter().filter(|p| p.compute).cloned().collect();
    for p in &pipes {
        let Some(st) = p.stages.first() else { continue };
        let Ok(bytes) = open.blob(&st.spirv) else { continue };
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let w = writes::scan(&words);
        match (w.pointer, w.image) {
            (true, true) => both += 1,
            (true, false) => ptr_only += 1,
            (false, true) => img_only += 1,
            _ => none += 1,
        }
        writing.insert(p.handle, w.any());
    }
    println!("compute pipelines {}: pointer+image {both}, pointer only {ptr_only}, image only {img_only}, no write {none}", pipes.len());
    let oracle = |h: u64| writing.get(&h).copied().unwrap_or(true);
    let streams = streams(&open.submissions);
    let count = |mode| -> usize {
        streams.iter().map(|s| plan_oracle(s.commands(), mode, &oracle).batches.iter().filter(|b| b.kind == Kind::Dispatch).count()).sum()
    };
    println!("dispatch batches: all {}, title {}, exact {}", count(Barriers::All), count(Barriers::Title), count(Barriers::Exact));
    // Who `exact` separates: for every indirect dispatch that follows a possible writer inside a
    // `title` span, the (writer label -> consumer label) pairs, most frequent first.
    let labels: HashMap<u64, String> = open.meta.pipelines.iter().map(|p| (p.handle, p.label.clone())).collect();
    let name = |h: u64| labels.get(&h).filter(|l| !l.is_empty()).cloned().unwrap_or_else(|| format!("{h:#x}"));
    let mut pairs: BTreeMap<(String, String), usize> = BTreeMap::new();
    let (mut split, mut self_only) = (0usize, 0usize);
    for s in &streams {
        let cmds = s.commands();
        let plan = plan_oracle(cmds, Barriers::Title, &oracle);
        let (mut cur, mut in_span, mut seen): (u64, bool, Vec<u64>) = (0, false, Vec::new());
        for (i, c) in cmds.iter().enumerate() {
            use ash::vk::Handle as _;
            if let Command::BindPipeline { point: ash::vk::PipelineBindPoint::COMPUTE, pipeline, .. } = c {
                cur = pipeline.as_raw();
            }
            let is_d = matches!(c, Command::Dispatch { .. } | Command::DispatchIndirect { .. });
            if plan.batch_at(i).is_some_and(|(_, b)| b.kind == Kind::Dispatch) {
                in_span = true;
                seen.clear();
            } else if in_span && !is_d && !crate::stream_opt::is_pure_state(c) {
                in_span = false;
            }
            if in_span && matches!(c, Command::DispatchIndirect { .. }) && plan.redirect(i).is_some() {
                let mut writers: Vec<u64> = seen.iter().copied().filter(|&w| oracle(w)).collect();
                writers.sort_unstable();
                writers.dedup();
                if !writers.is_empty() {
                    split += 1;
                    if writers.iter().all(|&w| w == cur) {
                        self_only += 1;
                    }
                    for w in writers {
                        *pairs.entry((name(w), name(cur))).or_default() += 1;
                    }
                }
            }
            if in_span && is_d {
                seen.push(cur);
            }
        }
    }
    println!("indirect dispatches behind a possible writer in their span: {split} ({self_only} only behind their own pipeline)");
    let mut rows: Vec<_> = pairs.into_iter().collect();
    rows.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    for ((w, c), n) in rows.iter().take(25) {
        println!("  {n:4} x {w} -> {c}");
    }
}

/// `VICTORY_DISPATCH_BARRIERS=precise` on a real frame. The captures made before the hint existed
/// carry no write sets, so this prints batch counts for `all` / `title` / `exact` / `precise`
/// twice: as captured (no hints: precise = exact), and with *surrogate* hints, where a dispatch of
/// an unlabelled pipeline or of an args-producing family (`meshlet_culling`, `instancecull`,
/// `indirectargs`) writes "unknown" and every other pipeline writes nothing a later record lives
/// in. The second row is the best case if only those families write records (inferred from
/// names, not proof); a capture made with hints in it counts from its own hints in the first row.
#[test]
#[ignore = "needs VICTORY_GRAPH_CAPTURE=<frame.vcap>"]
fn capture_precise_batches() {
    use crate::indirect_clamp::precise::{DispatchHint, WriteSet};
    use crate::indirect_clamp::{Barriers, Kind, plan_oracle, writes};
    use std::collections::HashMap;
    let Ok(path) = std::env::var("VICTORY_GRAPH_CAPTURE") else { return };
    let mut open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let mut writing: HashMap<u64, bool> = HashMap::new();
    let mut producer: HashMap<u64, bool> = HashMap::new();
    // hash -> lowercase name, from the shader-names table beside the cache.
    let names: HashMap<String, String> = std::env::var("HOME")
        .ok()
        .and_then(|h| std::fs::read_to_string(format!("{h}/.cache/victory/cache/shader-names/shaders.names")).ok())
        .map(|t| t.lines().filter_map(|l| l.split_once(' ')).map(|(h, n)| (h.to_owned(), n.to_ascii_lowercase())).collect())
        .unwrap_or_default();
    for p in open.meta.pipelines.iter().filter(|p| p.compute).cloned().collect::<Vec<_>>() {
        let Some(st) = p.stages.first() else { continue };
        let Ok(bytes) = open.blob(&st.spirv) else { continue };
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        writing.insert(p.handle, writes::scan(&words).any());
        let l = names.get(p.label.trim_start_matches("compute:")).cloned().unwrap_or_default();
        producer.insert(p.handle, l.is_empty() || l.contains("meshlet_culling") || l.contains("instanceculling") || l.contains("indirectargs"));
    }
    for p in open.meta.pipelines.iter().filter(|p| p.compute).take(3) {
        println!("label sample: {:?}", p.label);
    }
    println!(
        "compute pipelines {}, surrogate producers {} (label has cull / indirectargs / initargs, or no label)",
        producer.len(),
        producer.values().filter(|&&p| p).count()
    );
    let oracle = |h: u64| writing.get(&h).copied().unwrap_or(true);
    let streams = streams(&open.submissions);
    let hinted = streams.iter().flat_map(|s| s.commands()).filter(|c| matches!(c, Command::DispatchHint(_))).count();
    let count = |cmds: &[&[Command]], mode| -> usize {
        cmds.iter().map(|c| plan_oracle(c, mode, &oracle).batches.iter().filter(|b| b.kind == Kind::Dispatch).count()).sum()
    };
    let plain: Vec<&[Command]> = streams.iter().map(|s| s.commands()).collect();
    let row = |name: &str, cmds: &[&[Command]]| {
        println!(
            "{name}: all {}, title {}, exact {}, precise {}",
            count(cmds, Barriers::All),
            count(cmds, Barriers::Title),
            count(cmds, Barriers::Exact),
            count(cmds, Barriers::Precise)
        );
    };
    println!("hints in the capture: {hinted}");
    row("as captured", &plain);
    let mut owned: Vec<Vec<Command>> = Vec::new();
    for s in &streams {
        let mut out = Vec::with_capacity(s.len() * 2);
        let mut cur = 0u64;
        for c in s.commands() {
            use ash::vk::Handle as _;
            if let Command::BindPipeline { point: ash::vk::PipelineBindPoint::COMPUTE, pipeline, .. } = c {
                cur = pipeline.as_raw();
            }
            if matches!(c, Command::Dispatch { .. } | Command::DispatchIndirect { .. }) {
                let unknown = producer.get(&cur).copied().unwrap_or(true);
                let writes = if unknown { WriteSet::Unknown } else { WriteSet::Known(Vec::new().into()) };
                out.push(Command::DispatchHint(DispatchHint { writes, args: None, access: None, args_in_uav: true }));
            }
            out.push(c.clone());
        }
        owned.push(out);
    }
    let surrogate: Vec<&[Command]> = owned.iter().map(|v| v.as_slice()).collect();
    row("surrogate hints (producer families unknown, the rest write no record)", &surrogate);
}
