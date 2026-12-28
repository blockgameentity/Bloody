//! What the graph says about the frame: dead work, avoidable layout round
//! trips, compute the title left independent of graphics, and producer ->
//! consumer pairs an L2 could hold.
//!
//! "Strict" figures assume nothing about shaders (any draw or dispatch may read
//! any image); "slot" figures trust the slot-resolved shader reads the graph
//! was built with (see [`super::graph`]).

use std::collections::{BTreeMap, HashMap};

use super::graph::{Graph, Kind, Node};

/// Stages of graphics shading and output (raw `VkPipelineStageFlagBits2`).
const GRAPHICS_STAGES: u64 = 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x100 | 0x200 | 0x400 | 0x8000 | 0x80000 | 0x100000 | (1 << 37) | (1 << 36) | (1 << 38);
const COMPUTE_STAGE: u64 = 0x800;
const ALL_COMMANDS: u64 = 0x10000;

/// Dead work candidates.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Dead {
    /// Passes that draw and clear nothing (load + store only).
    pub empty_passes: usize,
    /// Clears whose image is overwritten again before anything can read it, with no
    /// draw or dispatch in between at all.
    pub redundant_clears_strict: usize,
    /// The same, trusting slot-resolved shader reads.
    pub redundant_clears_slot: usize,
    /// Nodes all of whose image outputs are overwritten (cyclically, next frame
    /// included) or never read before frame end, by slot-resolved reads; every one
    /// may write title memory, so none is proven dead: `(kind, nodes, draws)`.
    pub image_dead_candidates: BTreeMap<String, (usize, usize)>,
}

fn is_shader_work(n: &Node) -> bool {
    matches!(n.kind, Kind::Pass | Kind::Dispatch) && n.work > 0
}

/// The next node after `i` (cyclically, wrapping into the next frame) that reads
/// or overwrites `image`, and whether it reads; `strict` treats every shader node
/// as a reader.
fn next_use(nodes: &[Node], i: usize, image: u64, strict: bool) -> Option<(usize, bool)> {
    let n = nodes.len();
    for k in 1..n {
        let j = (i + k) % n;
        let node = &nodes[j];
        let reads = node.reads.contains(&image) || (strict && is_shader_work(node));
        if reads {
            return Some((j, true));
        }
        if node.overwrites.contains(&image) {
            return Some((j, false));
        }
    }
    None
}

/// Dead work in `g`; `presented` is never dead.
pub fn dead(g: &Graph, presented: Option<u64>) -> Dead {
    let mut d = Dead::default();
    let nodes = &g.nodes;
    for (i, node) in nodes.iter().enumerate() {
        if node.kind == Kind::Pass && node.empty {
            d.empty_passes += 1;
            continue;
        }
        if node.kind == Kind::Clear {
            let img = *node.overwrites.iter().next().expect("a clear overwrites its image");
            if Some(img) != presented {
                if matches!(next_use(nodes, i, img, true), Some((_, false))) {
                    d.redundant_clears_strict += 1;
                }
                if matches!(next_use(nodes, i, img, false), Some((_, false))) {
                    d.redundant_clears_slot += 1;
                }
            }
        }
        if node.writes.is_empty() || node.writes.iter().any(|w| Some(*w) == presented) {
            continue;
        }
        // Every output is overwritten before a read, or never read at all.
        let unread = node.writes.iter().all(|w| !matches!(next_use(nodes, i, *w, false), Some((_, true))));
        if unread && node.kind != Kind::Clear {
            let e = d.image_dead_candidates.entry(format!("{:?}", node.kind)).or_default();
            e.0 += 1;
            e.1 += node.work;
        }
    }
    d
}

/// Layout round trips the recorder makes: a pass closes (attachment ->
/// `GENERAL`) and a later pass opens the same image again (-> attachment).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct RoundTrips {
    /// Attachment opens whose image was last touched by an earlier pass's close.
    pub reopened: usize,
    /// Of those, with no draw or dispatch in between at all (the recorder already
    /// collapses most of these when no work separates them).
    pub strict: usize,
    /// With no slot-resolved read of the image in between.
    pub slot: usize,
    /// With no node at all in between (collapsed by `PendingBarriers` today).
    pub adjacent: usize,
    /// Attachment transitions the recorder emits (opens + closes).
    pub transitions: usize,
}

/// Round trips in `g` (within one submission: layouts are per stream here).
pub fn round_trips(g: &Graph) -> RoundTrips {
    let mut r = RoundTrips::default();
    let nodes = &g.nodes;
    for (i, node) in nodes.iter().enumerate().filter(|(_, n)| n.kind == Kind::Pass) {
        r.transitions += 2 * node.attachments.len();
        for &img in &node.attachments {
            let mut strict = true;
            let mut slot = true;
            for j in (0..i).rev() {
                let prev = &nodes[j];
                if prev.sub != node.sub {
                    break;
                }
                if prev.kind == Kind::Pass && prev.attachments.contains(&img) {
                    r.reopened += 1;
                    r.strict += usize::from(strict);
                    r.slot += usize::from(slot);
                    r.adjacent += usize::from(j + 1 == i);
                    break;
                }
                if prev.reads.contains(&img) || prev.writes.contains(&img) {
                    break;
                }
                strict &= !is_shader_work(prev);
                slot &= !prev.reads.contains(&img);
            }
        }
    }
    r
}

/// Reopens (as [`round_trips`]) where every node in between provably leaves the
/// image alone: no explicit access, and every pipeline it binds is imageless
/// (`imageless(pipeline)`, from [`super::spirv_scan::uses_images`]). `g` must be
/// built without shader images ([`super::graph::NoShaders`]): only explicit accesses count.
pub fn provable_round_trips(g: &Graph, imageless: &dyn Fn(u64) -> bool) -> usize {
    let nodes = &g.nodes;
    let mut proven = 0;
    for (i, node) in nodes.iter().enumerate().filter(|(_, n)| n.kind == Kind::Pass) {
        for &img in &node.attachments {
            for j in (0..i).rev() {
                let prev = &nodes[j];
                if prev.sub != node.sub {
                    break;
                }
                if prev.kind == Kind::Pass && prev.attachments.contains(&img) {
                    proven += usize::from(j + 1 < i);
                    break;
                }
                let explicit = prev.reads.contains(&img) || prev.writes.contains(&img);
                if explicit || !prev.pipelines.iter().all(|p| imageless(*p)) {
                    break;
                }
            }
        }
    }
    proven
}

/// Compute the title left free to overlap graphics.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Overlap {
    /// Dispatches in submissions the title made on its compute queue.
    pub compute_queue_dispatches: usize,
    pub compute_queue_submissions: usize,
    /// Runs of consecutive dispatches in graphics submissions, and their dispatches.
    pub runs: usize,
    pub run_dispatches: usize,
    /// Runs no title barrier ties to the graphics before or after them, and whose
    /// images (slot-resolved) are not written by the neighbouring passes.
    pub independent_runs: usize,
    pub independent_dispatches: usize,
}

fn ties(src: u64, dst: u64, from: u64, to: u64) -> bool {
    let has = |m: u64, s: u64| m & ALL_COMMANDS != 0 || m & s != 0;
    has(src, from) && has(dst, to)
}

/// Overlap opportunities; `queue_kind[s]` is submission `s`'s title queue (2 = compute).
pub fn overlap(g: &Graph, queue_kind: &[u32]) -> Overlap {
    let mut o = Overlap {
        compute_queue_submissions: queue_kind.iter().filter(|k| **k == 2).count(),
        ..Default::default()
    };
    let nodes = &g.nodes;
    let mut i = 0;
    while i < nodes.len() {
        if nodes[i].kind != Kind::Dispatch {
            i += 1;
            continue;
        }
        let sub = nodes[i].sub;
        let mut j = i;
        while j + 1 < nodes.len() && nodes[j + 1].kind == Kind::Dispatch && nodes[j + 1].sub == sub {
            j += 1;
        }
        let n = j - i + 1;
        if queue_kind.get(sub) == Some(&2) {
            o.compute_queue_dispatches += n;
        } else {
            o.runs += 1;
            o.run_dispatches += n;
            let before = (0..i).rev().find(|&k| nodes[k].sub == sub && nodes[k].kind == Kind::Pass);
            let after = (j + 1..nodes.len()).find(|&k| nodes[k].sub == sub && nodes[k].kind == Kind::Pass);
            // A barrier from the previous pass's end to the run's last dispatch that
            // orders graphics before compute ties the run to what came before; one
            // from the run's first dispatch to the next pass that orders compute
            // before graphics ties it to what follows.
            let lo = before.map_or(0, |k| nodes[k].last);
            let hi = after.map_or(usize::MAX, |k| nodes[k].first);
            let in_sub = |b: &&super::graph::TitleBarrier| b.sub == sub;
            let tied_before = g.barriers.iter().filter(in_sub).any(|b| {
                b.cmd >= lo && b.cmd < nodes[j].last && ties(b.src_stage, b.dst_stage, GRAPHICS_STAGES, COMPUTE_STAGE)
            });
            let tied_after = g.barriers.iter().filter(in_sub).any(|b| {
                b.cmd > nodes[i].first && b.cmd < hi && ties(b.src_stage, b.dst_stage, COMPUTE_STAGE, GRAPHICS_STAGES)
            });
            let run = &nodes[i..=j];
            let image_tie = |k: Option<usize>| {
                k.is_some_and(|k| run.iter().any(|d| d.reads.iter().chain(&d.writes).any(|x| nodes[k].writes.contains(x) || nodes[k].reads.contains(x))))
            };
            if !tied_before && !tied_after && !image_tie(before) && !image_tie(after) {
                o.independent_runs += 1;
                o.independent_dispatches += n;
            }
        }
        i = j + 1;
    }
    o
}

/// One image handed from a producer to a consumer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Handoff {
    pub image: u64,
    pub bytes: u64,
    pub producer: usize,
    pub consumer: usize,
    /// Bytes of other images written between them (distinct images).
    pub between: u64,
}

/// Producer -> consumer handoffs of images up to `small` bytes, by whether the
/// traffic between them stays under `cache` bytes (likely still in L2) or not
/// (a reordering candidate): `(resident, evicted)`.
pub fn l2(g: &Graph, sizes: &HashMap<u64, u64>, small: u64, cache: u64) -> (Vec<Handoff>, Vec<Handoff>) {
    let mut last_writer: HashMap<u64, usize> = HashMap::new();
    let (mut resident, mut evicted) = (Vec::new(), Vec::new());
    for (c, node) in g.nodes.iter().enumerate() {
        for img in &node.reads {
            // The first read after a write is the handoff; later readers count the
            // image as already pulled back.
            let (Some(p), Some(&bytes)) = (last_writer.remove(img), sizes.get(img)) else { continue };
            if bytes == 0 || bytes > small || p == c {
                continue;
            }
            let mut seen = std::collections::HashSet::new();
            let between: u64 = g.nodes[p + 1..c]
                .iter()
                .flat_map(|n| n.writes.iter().chain(&n.reads))
                .filter(|x| **x != *img && seen.insert(**x))
                .map(|x| sizes.get(x).copied().unwrap_or(0))
                .sum();
            let h = Handoff { image: *img, bytes, producer: p, consumer: c, between };
            if between < cache { resident.push(h) } else { evicted.push(h) }
        }
        for img in &node.writes {
            last_writer.insert(*img, c);
        }
    }
    (resident, evicted)
}
