//! The `placement` section: for the top GPU pipelines of `perf gpu`, which of their views live over PCIe,
//! and what that costs. Title GPU buffers are host RAM imported into Vulkan unless promoted to VRAM tiles;
//! a kernel that reads 6 MB and writes 6 MB of host views pays ~4 ms for it where the same kernel with
//! VRAM views takes 0.05 ms (gate `g14_real`, the real `fa264909`).
//!
//! Two sources, both read after the run (never during it):
//! * a `--frame-dump` with `[VIEWS]` blocks (`VICTORY_DUMP_VIEWS=top` dumps the busiest pipelines of the last
//!   GPU time window): every view of the pipeline's root tables with its placement, joined to the console
//!   program's `UsedResource` list (`placement_used`) for read vs write. This is `scripts/kernel_views.py`
//!   in Rust, for all of `perf gpu` at once.
//! * the runtime `placement.*` counters of `victory-gpu` (`placement.rs` there): per census frame, view bytes
//!   crossing PCIe by access and by the reason a view is not in VRAM. No dump needed.
//!
//! The cost is a model, not a measurement: `ms = host MB x 0.325` (fa264909: 3.9 ms over 12 MB of host
//! views) as the estimate and `x 4.57` on written bytes (a byte-scattered UAV: GatherCopy 27.4 ms over 6 MB)
//! as the pessimistic end, each pipeline capped at its own ms/frame. View bytes are the stamped lengths, an
//! upper bound of what a kernel touches.

use crate::pipe_key;
use crate::placement_used::{Access, Table, Used};
use crate::placement_views::{Dump, Place, View};
use crate::tax::Pipe;

/// ms per MB of host views over PCIe (`g14_real` fa264909: 3.91 ms live placement over 12 MB).
pub const READ_MS_PER_MB: f64 = 3.9 / 12.0;
/// ms per MB of a byte-scattered written view (GatherCopy-shaped UAV: 27.4 ms over 6 MB in host memory).
pub const SCATTER_MS_PER_MB: f64 = 27.4 / 6.0;
pub const TOP: usize = 40;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Model {
    pub read: f64,
    pub scatter: f64,
}

impl Model {
    pub fn from_env() -> Model {
        let env = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).filter(|v: &f64| v.is_finite() && *v >= 0.0).unwrap_or(d);
        Model { read: env("SOAK_PCIE_MS_PER_MB", READ_MS_PER_MB), scatter: env("SOAK_PCIE_SCATTER_MS_PER_MB", SCATTER_MS_PER_MB) }
    }
}

/// One view of a pipeline's heaviest dispatch.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewRow {
    pub table: u32,
    pub offset: u32,
    /// `None`: the console program was not found (or does not name this slot).
    pub access: Option<Access>,
    pub place: Place,
    pub bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Row {
    pub key: String,
    pub label: String,
    pub ms_frame: f64,
    /// Dispatches or draws of the frame dump with this pipeline's views.
    pub dispatches: u64,
    /// Whether the console program said which slots it uses (else every buffer view counts as read).
    pub access_known: bool,
    /// Bytes per frame, summed over the dispatches: `[read, write]` over PCIe and in VRAM.
    pub host: [u64; 2],
    pub vram: [u64; 2],
    /// View bytes of the dump's block that no used slot names (heap-indexed or neighbour slots).
    pub unnamed: u64,
    pub est_lo: f64,
    pub est_hi: f64,
    /// The host views of the heaviest dispatch, biggest first.
    pub top_views: Vec<ViewRow>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Runtime {
    /// Census frames the counters summed over.
    pub frames: u64,
    pub every: u64,
    /// `(access, cell, bytes)`: cell is `tile`, `pool` or `host.<why>`.
    pub cells: Vec<(String, String, u64)>,
    pub stamps: [u64; 4],
    /// `(access, state, bytes)` of the `not_promoted` host views by promotion-queue state (`placement.np.*`).
    pub np: Vec<(String, String, u64)>,
    /// Host bytes `[read, written]` that are only the 16 MiB given to raw pointers of unknown size (`None`: the run predates the counter).
    pub unsized_host: Option<[u64; 2]>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Placement {
    pub rows: Vec<Row>,
    pub model: Option<Model>,
    pub runtime: Option<Runtime>,
    pub notes: Vec<String>,
}

fn mb(b: u64) -> f64 {
    b as f64 / 1e6
}

/// The used descriptors of every stage of `key` (union), or `None` when no stage is in the table.
fn used_of(key: &str, table: Option<&Table>) -> Option<Vec<Used>> {
    let table = table?;
    let mut all: Option<Vec<Used>> = None;
    for c in pipe_key::components(key) {
        if let Some(u) = crate::placement_used::lookup(table, &c.kind, &c.hash) {
            let all = all.get_or_insert_with(Vec::new);
            for x in u {
                if !all.iter().any(|y| y.table == x.table && y.offset == x.offset) {
                    all.push(*x);
                } else if x.access == Access::Write {
                    all.iter_mut().filter(|y| y.table == x.table && y.offset == x.offset).for_each(|y| y.access = Access::Write);
                }
            }
        }
    }
    all
}

struct Tally {
    host: [u64; 2],
    vram: [u64; 2],
    unnamed: u64,
    views: Vec<ViewRow>,
}

fn tally(block: &[View], used: Option<&[Used]>) -> Tally {
    let mut t = Tally { host: [0; 2], vram: [0; 2], unnamed: 0, views: Vec::new() };
    for v in block.iter().filter(|v| !v.neighbor && matches!(v.place, Place::Host | Place::Tile | Place::Pool)) {
        let access = match used {
            Some(u) => match u.iter().find(|u| u.table == v.table && u.offset == v.offset) {
                Some(u) => Some(u.access),
                None => {
                    t.unnamed += v.bytes;
                    continue;
                }
            },
            None => None,
        };
        let w = usize::from(access == Some(Access::Write));
        if v.place == Place::Host {
            t.host[w] += v.bytes;
        } else {
            t.vram[w] += v.bytes;
        }
        t.views.push(ViewRow { table: v.table, offset: v.offset, access, place: v.place, bytes: v.bytes });
    }
    t
}

/// The model's `(estimate, pessimistic)` ms of host bytes `[read, write]`, one dispatch.
pub fn cost(m: &Model, host: [u64; 2]) -> (f64, f64) {
    (mb(host[0] + host[1]) * m.read, mb(host[0]) * m.read + mb(host[1]) * m.scatter)
}

/// The placement of the top `top` pipelines (those naming a shader) of `pipes`.
pub fn compute(pipes: &[Pipe], dump: &Dump, used: Option<&Table>, model: Model, top: usize) -> Placement {
    let mut out = Placement { model: Some(model), ..Placement::default() };
    if dump.instances.is_empty() {
        out.notes.push("no [VIEWS] block in the frame dump (run with --frame-dump and VICTORY_DUMP_VIEWS=top, VICTORY_GPU_TIMESTAMPS=1)".to_owned());
    }
    if used.is_none() {
        out.notes.push("read/write unknown: no shaders.rpf or cache dir, every buffer view counts as read".to_owned());
    }
    let mut ranked: Vec<&Pipe> = pipes.iter().filter(|p| !pipe_key::components(&p.key).is_empty()).collect();
    ranked.sort_by(|a, b| {
        let c = |p: &Pipe| if p.ms_frame.is_finite() { p.ms_frame } else { f64::NEG_INFINITY };
        c(b).total_cmp(&c(a))
    });
    for p in ranked.into_iter().take(top) {
        let want = pipe_key::hash_key(&p.key);
        let mut row = Row { key: p.key.clone(), label: p.label.clone(), ms_frame: p.ms_frame, ..Row::default() };
        let used_list = used_of(&p.key, used);
        row.access_known = used_list.is_some();
        let (mut lo, mut hi, mut heaviest) = (0.0, 0.0, 0u64);
        for inst in dump.instances.iter().filter(|i| pipe_key::hash_key(&i.label) == want) {
            let Some(block) = inst.block.and_then(|b| dump.blocks.get(b)) else { continue };
            let t = tally(block, used_list.as_deref());
            row.dispatches += 1;
            for w in 0..2 {
                row.host[w] += t.host[w];
                row.vram[w] += t.vram[w];
            }
            row.unnamed += t.unnamed;
            let (l, h) = cost(&model, t.host);
            (lo, hi) = (lo + l, hi + h);
            if t.host[0] + t.host[1] >= heaviest {
                heaviest = t.host[0] + t.host[1];
                row.top_views = t.views.into_iter().filter(|v| v.place == Place::Host).collect();
            }
        }
        row.top_views.sort_by_key(|v| std::cmp::Reverse(v.bytes));
        row.top_views.truncate(6);
        let cap = if p.ms_frame.is_finite() { p.ms_frame } else { f64::INFINITY };
        row.est_lo = lo.min(cap);
        row.est_hi = hi.min(cap);
        out.rows.push(row);
    }
    out
}

impl Placement {
    pub fn totals(&self) -> (u64, u64, f64, f64, f64) {
        let host_r = self.rows.iter().map(|r| r.host[0]).sum();
        let host_w = self.rows.iter().map(|r| r.host[1]).sum();
        let lo = self.rows.iter().map(|r| r.est_lo).sum();
        let hi = self.rows.iter().map(|r| r.est_hi).sum();
        let ms = self.rows.iter().map(|r| r.ms_frame).filter(|m| m.is_finite()).sum();
        (host_r, host_w, lo, hi, ms)
    }
}

#[path = "placement_fmt.rs"]
mod fmt;
pub use fmt::{after_run, offline};

#[cfg(test)]
#[path = "placement_tests.rs"]
mod tests;
