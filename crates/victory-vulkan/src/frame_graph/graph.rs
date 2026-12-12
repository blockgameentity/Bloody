//! The frame as nodes (one per pass, dispatch, copy or clear) with the images
//! each reads and writes, built from a capture's recorded submissions.
//!
//! What a node touches is known exactly for attachments, clears and copies. A
//! shader's images come from the caller ([`Shaders`]): the frame capture can
//! say which Set 1 / Set 2 slots a command's root tables name, which is an
//! approximation (slot contents are a snapshot, the bindless heap is not
//! scanned). Buffer accesses through device addresses are never known: every
//! draw and dispatch is marked as possibly writing title memory.

use std::collections::BTreeSet;

use crate::capture::CmdRec;

/// What kind of work a node is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// `BeginTarget` .. `EndRendering`: its draws and in-pass clears.
    Pass,
    Dispatch,
    /// Image or buffer copies, depth copies, readbacks.
    Copy,
    /// A clear outside any pass.
    Clear,
}

/// One unit of GPU work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub kind: Kind,
    /// Submission, and the command range in it (inclusive).
    pub sub: usize,
    pub first: usize,
    pub last: usize,
    /// Images read (attachment loads, copy sources, shader reads).
    pub reads: BTreeSet<u64>,
    /// Images written (attachments, copy destinations, clears, storage images).
    pub writes: BTreeSet<u64>,
    /// Images whose every texel this node overwrites before reading any (clears).
    pub overwrites: BTreeSet<u64>,
    /// A pass's colour and depth attachments.
    pub attachments: BTreeSet<u64>,
    /// Draws (a pass) or 1 (a dispatch).
    pub work: usize,
    /// Pipelines the node's draws or dispatch bound.
    pub pipelines: BTreeSet<u64>,
    /// May read or write title memory the graph cannot see (any shader; buffer copies; readbacks).
    pub opaque_memory: bool,
    /// Pass with no attachment written by a draw or clear and no draw.
    pub empty: bool,
}

impl Node {
    fn new(kind: Kind, sub: usize, at: usize) -> Node {
        Node {
            kind,
            sub,
            first: at,
            last: at,
            reads: BTreeSet::new(),
            writes: BTreeSet::new(),
            overwrites: BTreeSet::new(),
            attachments: BTreeSet::new(),
            work: 0,
            pipelines: BTreeSet::new(),
            opaque_memory: false,
            empty: false,
        }
    }
}

/// The images a draw or dispatch's shaders may touch: `(reads, writes)`.
pub trait Shaders {
    fn images(&mut self, sub: usize, cmd: usize, compute: bool) -> (Vec<u64>, Vec<u64>);
}

/// No shader image is known.
pub struct NoShaders;

impl Shaders for NoShaders {
    fn images(&mut self, _: usize, _: usize, _: bool) -> (Vec<u64>, Vec<u64>) {
        (Vec::new(), Vec::new())
    }
}

/// A title barrier: where it is, and its two stage masks (raw).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TitleBarrier {
    pub sub: usize,
    pub cmd: usize,
    pub src_stage: u64,
    pub dst_stage: u64,
}

/// Every node and title barrier of a frame, in submission order.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub barriers: Vec<TitleBarrier>,
}

fn is_draw(c: &CmdRec) -> bool {
    let n = c.name();
    n.starts_with("draw") || n.starts_with("multi_draw")
}

/// Builds the graph of `subs` (a capture's submissions).
pub fn build(subs: &[Vec<CmdRec>], shaders: &mut dyn Shaders) -> Graph {
    let mut g = Graph::default();
    for (si, sub) in subs.iter().enumerate() {
        let mut pass: Option<Node> = None;
        // Attachments of the open pass not yet written by a clear: a draw loads them.
        let mut unloaded: BTreeSet<u64> = BTreeSet::new();
        let (mut gpipe, mut cpipe) = (0u64, 0u64);
        for (ci, c) in sub.iter().enumerate() {
            match c {
                CmdRec::BeginTarget { color, depth, .. } => {
                    if let Some(p) = pass.take() {
                        g.nodes.push(finish(p));
                    }
                    let mut p = Node::new(Kind::Pass, si, ci);
                    unloaded = color.iter().map(|a| a.0).chain(depth.iter().map(|a| a.0)).collect();
                    p.writes.clone_from(&unloaded);
                    p.attachments.clone_from(&unloaded);
                    pass = Some(p);
                }
                CmdRec::EndRendering => {
                    if let Some(mut p) = pass.take() {
                        p.last = ci;
                        g.nodes.push(finish(p));
                    }
                }
                CmdRec::BindPipeline { compute, pipeline, .. } => {
                    if *compute { cpipe = *pipeline } else { gpipe = *pipeline }
                }
                CmdRec::ClearTarget { image, .. } => {
                    if let Some(p) = pass.as_mut().filter(|p| p.attachments.contains(image)) {
                        p.last = ci;
                        if unloaded.remove(image) {
                            p.overwrites.insert(*image);
                        }
                    } else {
                        let mut n = Node::new(Kind::Clear, si, ci);
                        n.writes.insert(*image);
                        n.overwrites.insert(*image);
                        g.nodes.push(n);
                    }
                }
                CmdRec::ClearColorImage { image, .. } => {
                    let mut n = Node::new(Kind::Clear, si, ci);
                    n.writes.insert(*image);
                    n.overwrites.insert(*image);
                    g.nodes.push(n);
                }
                _ if is_draw(c) => {
                    let Some(p) = pass.as_mut() else { continue };
                    p.last = ci;
                    p.work += 1;
                    p.opaque_memory = true;
                    p.pipelines.insert(gpipe);
                    p.reads.extend(std::mem::take(&mut unloaded));
                    let (r, w) = shaders.images(si, ci, false);
                    p.reads.extend(r);
                    p.writes.extend(w);
                }
                CmdRec::Dispatch { .. } | CmdRec::DispatchIndirect { .. } => {
                    let mut n = Node::new(Kind::Dispatch, si, ci);
                    n.work = 1;
                    n.opaque_memory = true;
                    n.pipelines.insert(cpipe);
                    let (r, w) = shaders.images(si, ci, true);
                    n.reads.extend(r);
                    n.writes.extend(w);
                    g.nodes.push(n);
                }
                CmdRec::CopyImage { from, to, .. } | CmdRec::CopyImageRegion { from, to, .. } => {
                    let mut n = Node::new(Kind::Copy, si, ci);
                    n.reads.insert(*from);
                    n.writes.insert(*to);
                    g.nodes.push(n);
                }
                CmdRec::CopyDepthFromImage { src_image, dst_image, .. } => {
                    let mut n = Node::new(Kind::Copy, si, ci);
                    n.reads.insert(*src_image);
                    n.writes.insert(*dst_image);
                    g.nodes.push(n);
                }
                CmdRec::CopyBufferToImage { image, .. } => {
                    let mut n = Node::new(Kind::Copy, si, ci);
                    n.writes.insert(*image);
                    n.opaque_memory = true;
                    g.nodes.push(n);
                }
                CmdRec::CopyImageToBuffer { image, .. } => {
                    let mut n = Node::new(Kind::Copy, si, ci);
                    n.reads.insert(*image);
                    n.opaque_memory = true;
                    g.nodes.push(n);
                }
                CmdRec::CopyBuffer { .. } => {
                    let mut n = Node::new(Kind::Copy, si, ci);
                    n.opaque_memory = true;
                    g.nodes.push(n);
                }
                CmdRec::Barrier(bs) => {
                    for b in bs {
                        if let crate::capture::cmd::BarrierRec::Scoped { src_stage, dst_stage, .. } = b {
                            g.barriers.push(TitleBarrier { sub: si, cmd: ci, src_stage: *src_stage, dst_stage: *dst_stage });
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(p) = pass.take() {
            g.nodes.push(finish(p));
        }
    }
    g
}

/// A pass is empty when nothing drew or cleared in it: its attachments' load
/// and store leave them as they were.
fn finish(mut p: Node) -> Node {
    p.empty = p.work == 0 && p.overwrites.is_empty();
    p
}
