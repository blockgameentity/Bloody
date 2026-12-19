//! The cross-queue model on a real frame's submissions:
//! `VICTORY_GRAPH_CAPTURE=<frame.vcap> cargo nextest run -p victory-gpu
//! record::xqueue::capture_tests --run-ignored all --no-capture`.
//!
//! A capture records each submission's title queue kind and commands, not the
//! title's fences. The fences are rebuilt from what the frame graph sees: an
//! image one title queue writes and the other reads or writes later in the
//! capture (or reads, then the other writes) must have been fenced by the
//! title, since the console runs its queues concurrently. Each queue signals
//! its own fence after every submission; the later queue waits for the last
//! hazard's value before its submission. That program, which the capture's
//! own order proves free of deadlock, is fed to the model in random
//! interleavings (the waiting queue's `Wait` often arrives before the
//! `Signal`), with the compute-eligible title compute submissions on the
//! compute lane, as `VICTORY_ASYNC_COMPUTE=1` routes them.
//!
//! Two hazard sets: the slot-resolved graph (shader image reads and writes
//! through descriptor tables; may over-count) and attachments and copies only
//! (misses shader accesses; under-counts). The overlap the model leaves lies
//! between the two.

use std::collections::BTreeSet;
use std::fs::File;

use victory_vulkan::capture::Opened;
use victory_vulkan::capture::decode::{Identity, decode};
use victory_vulkan::frame_graph::capture_shaders::CaptureShaders;
use victory_vulkan::frame_graph::graph::{Graph, Kind, NoShaders, build};
use victory_vulkan::stream::Stream;

use super::sim::{Config, Ev, Program, Rng, run_checked};
use crate::record::submit2::{D3D12_COMMAND_LIST_TYPE_COMPUTE, QueueLane, select_lane};

const DIRECT: usize = 0x1000;
const COMPUTE: usize = 0x1001;

fn fence_of(q: usize) -> usize {
    0xF000 + q
}

struct Frame {
    n: usize,
    compute_queue: Vec<bool>,
    lane: Vec<QueueLane>,
}

impl Frame {
    fn queue(&self, s: usize) -> usize {
        if self.compute_queue[s] { COMPUTE } else { DIRECT }
    }
}

/// Cross-queue image hazards `(a, b)`, `a` before `b` in the capture.
fn hazards(g: &Graph, f: &Frame) -> Vec<(usize, usize)> {
    let mut reads = vec![BTreeSet::new(); f.n];
    let mut writes = vec![BTreeSet::new(); f.n];
    for node in &g.nodes {
        reads[node.sub].extend(node.reads.iter().copied());
        writes[node.sub].extend(node.writes.iter().copied());
    }
    let mut deps = Vec::new();
    for b in 0..f.n {
        for a in (0..b).filter(|&a| f.queue(a) != f.queue(b)) {
            let raw_waw = writes[a].iter().any(|x| reads[b].contains(x) || writes[b].contains(x));
            let war = reads[a].iter().any(|x| writes[b].contains(x));
            if raw_waw || war {
                deps.push((a, b));
            }
        }
    }
    deps
}

/// The title program the hazards ask for: per queue, `[Wait]`, Submit, Signal.
fn program(f: &Frame, deps: &[(usize, usize)]) -> (Program, Vec<String>) {
    let mut index = vec![0u64; f.n];
    let mut count = [0u64; 2];
    for (s, i) in index.iter_mut().enumerate() {
        let qi = usize::from(f.compute_queue[s]);
        count[qi] += 1;
        *i = count[qi];
    }
    let mut actors: Vec<(Option<usize>, Vec<Ev>)> = vec![(Some(DIRECT), Vec::new()), (Some(COMPUTE), Vec::new())];
    let mut waited = [0u64; 2];
    let mut said = Vec::new();
    for b in 0..f.n {
        let qi = usize::from(f.compute_queue[b]);
        let by: Vec<usize> = deps.iter().filter(|d| d.1 == b).map(|d| d.0).collect();
        let need = by.iter().map(|&a| index[a]).max().unwrap_or(0);
        if need > waited[qi] {
            waited[qi] = need;
            actors[qi].1.push(Ev::Wait { fence: fence_of(f.queue(b) ^ 1), value: need });
            let who = if qi == 1 { "compute" } else { "direct" };
            said.push(format!("{who} sub {b} waits for the other queue's #{need} (hazards from subs {by:?})"));
        }
        actors[qi].1.push(Ev::Submit { sub: b, lane: f.lane[b], slices: 1 });
        actors[qi].1.push(Ev::Signal { fence: fence_of(f.queue(b)), value: index[b] });
    }
    (Program { actors, subs: f.n }, said)
}

fn check(label: &str, g: &Graph, f: &Frame) {
    let deps = hazards(g, f);
    let (prog, waits) = program(f, &deps);
    println!("{label}: {} cross-queue image hazards, {} title waits rebuilt", deps.len(), waits.len());
    for w in &waits {
        println!("  {w}");
    }
    let on_compute: Vec<usize> = (0..f.n).filter(|&s| f.lane[s] == QueueLane::Compute).collect();
    let dispatches = |s: usize| g.nodes.iter().filter(|x| x.sub == s && x.kind == Kind::Dispatch).count();
    let work = |s: usize| g.nodes.iter().filter(|x| x.sub == s).map(|x| x.work).sum::<usize>();
    let mut rng = Rng(0x5eed_b5_3675);
    let (mut holds, mut cross) = (0u64, 0u64);
    let mut overlap_work = Vec::new();
    let runs = 300;
    for i in 0..runs {
        let cfg = Config { holds: true, late: i % 2 == 0, ring: 1 << 16, worker_eager: [5, 30, 90][i % 3], defer: None };
        let out = run_checked(&prog, cfg, &mut rng, Some(&deps));
        assert!(!out.deadlocked, "{label} run {i}: deadlocked {:?}", &out.violations[..out.violations.len().min(4)]);
        assert!(out.violations.is_empty(), "{label} run {i}: {:?}", &out.violations[..out.violations.len().min(6)]);
        holds += out.holds;
        cross += out.cross_waits;
        // Graphics work (draws + dispatches) some compute-lane submission may run beside.
        let beside: BTreeSet<usize> = (0..f.n)
            .filter(|&b| f.lane[b] == QueueLane::Graphics && out.concurrent[b] > 0)
            .collect();
        overlap_work.push(beside.iter().map(|&b| work(b)).sum::<usize>());
        if i == 0 {
            let per: Vec<usize> = on_compute.iter().map(|&s| out.concurrent[s]).collect();
            println!("  graphics submissions each compute-lane submission may overlap: {per:?}");
            let mut subs: Vec<(usize, usize)> = beside.iter().map(|&b| (b, work(b))).collect();
            subs.sort_by_key(|s| std::cmp::Reverse(s.1));
            println!(
                "  {} graphics submissions beside compute-lane work; the biggest (sub, draws+dispatches): {:?}",
                subs.len(),
                &subs[..subs.len().min(8)]
            );
        }
    }
    overlap_work.sort_unstable();
    println!(
        "  {runs} interleavings: 0 deadlocks, 0 violations of {} hazards or queue order; {holds} wait-before-signal holds, {cross} cross-lane GPU waits; compute-lane dispatches {}; graphics draws+dispatches that may overlap them: min {} median {} max {}",
        deps.len(),
        on_compute.iter().map(|&s| dispatches(s)).sum::<usize>(),
        overlap_work[0],
        overlap_work[runs / 2],
        overlap_work[runs - 1]
    );
}

#[test]
#[ignore = "needs VICTORY_GRAPH_CAPTURE=<frame.vcap>"]
fn capture_streams_keep_every_cross_queue_hazard() {
    let Ok(path) = std::env::var("VICTORY_GRAPH_CAPTURE") else { return };
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let subs = open.submissions.clone();
    let meta = open.meta.clone();
    let mut shaders = CaptureShaders::new(open);
    let g = build(&subs, &mut shaders);
    let strict = build(&subs, &mut NoShaders);
    let n = subs.len();
    let streams: Vec<Stream> = subs
        .iter()
        .map(|sub| {
            let mut s = Stream::new();
            s.extend(sub.iter().map(|c| decode(c, &Identity).expect("identity decode")));
            s
        })
        .collect();
    let kind: Vec<u32> = meta.submissions.iter().map(|s| s.queue_kind).collect();
    let f = Frame {
        n,
        compute_queue: kind.iter().map(|&k| k == D3D12_COMMAND_LIST_TYPE_COMPUTE).collect(),
        lane: (0..n).map(|s| select_lane(kind[s], true, std::slice::from_ref(&streams[s]))).collect(),
    };
    let compute_queue: Vec<usize> = (0..n).filter(|&s| f.compute_queue[s]).collect();
    println!(
        "{n} submissions; title compute queue at {compute_queue:?}; {} of them on the compute lane",
        (0..n).filter(|&s| f.lane[s] == QueueLane::Compute).count()
    );
    check("slot-resolved graph", &g, &f);
    check("attachments and copies only", &strict, &f);
}
