//! `VICTORY_TEX_TRACE=<name>[,...]` (off by default): the texture views a compute dispatch's root
//! tables hold at the moment the title calls `Dispatch`, for dispatches whose shader label contains
//! one of the names. A name `uav:<W>x<H>` instead logs (once per label) every dispatch that holds an
//! unordered texture view of that size: the candidates that write such a target.
//!
//! Each line names the root, table slot, SRV/UAV, the resource (key, dimension, DXGI format, size,
//! mips, flags), the title memory it shows and the texture slot our stamp left in the record's word 6
//! (`slot | dim bits | UINT bit`): the same identity a frame capture's `sampled_slots` resolve.
//! `VICTORY_TEX_TRACE_MAX` bounds the traced dispatches (default 64).

use std::collections::HashSet;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

use parking_lot::Mutex;

use crate::descriptor::View;

struct Config {
    names: Vec<String>,
    uav_sizes: Vec<(u64, u32)>,
    max: u64,
}

fn config() -> &'static Option<Config> {
    static C: OnceLock<Option<Config>> = OnceLock::new();
    C.get_or_init(|| {
        let raw = std::env::var("VICTORY_TEX_TRACE").ok().filter(|v| !v.is_empty() && v != "0")?;
        let (mut names, mut uav_sizes) = (Vec::new(), Vec::new());
        for part in raw.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            match part.strip_prefix("uav:").and_then(|s| s.split_once('x')) {
                Some((w, h)) => {
                    if let (Ok(w), Ok(h)) = (w.parse(), h.parse()) {
                        uav_sizes.push((w, h));
                    }
                }
                None => names.push(part.to_owned()),
            }
        }
        let max = std::env::var("VICTORY_TEX_TRACE_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
        Some(Config { names, uav_sizes, max })
    })
}

/// One texture view of a table: `(kind, resource)`, or `None` for anything else.
fn texture_of(view: &View) -> Option<(&'static str, usize, u32)> {
    let (kind, r, view_dxgi) = match view {
        View::Shader(r, d) => ("srv", *r, d.map_or(0, |d| d[0])),
        View::Unordered(r, _, d) => ("uav", *r, d.map_or(0, |d| d[0])),
        _ => return None,
    };
    crate::resource::buffer_address(r as _).is_none().then_some((kind, r, view_dxgi))
}

fn record_words(at: u64) -> Option<[u32; 8]> {
    let end = crate::resource::readable_end(at)?;
    // SAFETY: 32 readable bytes, checked against the readable end.
    (at + 32 <= end).then(|| unsafe { (at as *const [u32; 8]).read_unaligned() })
}

/// Whether `VICTORY_TEX_TRACE` is set.
pub(crate) fn active() -> bool {
    config().is_some()
}

/// A graphics indirect draw of list `this`: its bound shaders' names are the label (so
/// `VICTORY_TEX_TRACE=TL_PS_PBR_MATERIAL_STANDARD` names the tiled-lighting draws), the
/// graphics root tables the tables walked.
pub(crate) fn draw(this: crate::object::This) {
    if !active() {
        return;
    }
    let state = crate::pipeline::draw_state::snapshot(this);
    let Some((_, shaders)) = state.bind.as_ref() else { return };
    let label: Vec<String> = shaders
        .iter()
        .map(|s| format!("{}({})", s.hash(), victory_shaders::names::name_of(s.hash()).unwrap_or_default()))
        .collect();
    dispatch(&label.join("+"), &crate::list::roots::parameters_in(this, false));
}

/// Called at every compute dispatch with the dispatch's root tables (`(root, title address)`).
pub(crate) fn dispatch(label: &str, params: &[(u32, u64)]) {
    let Some(cfg) = config() else { return };
    static N: AtomicU64 = AtomicU64::new(0);
    static WRITERS: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let named = cfg.names.iter().any(|n| label.contains(n.as_str()));
    if !named && cfg.uav_sizes.is_empty() {
        return;
    }
    let mut lines = String::new();
    let mut writes_size = None;
    for &(root, table) in params {
        let Some(end) = crate::resource::readable_end(table) else { continue };
        for slot in 0..(end.saturating_sub(table) / 32).min(160) {
            let at = table + slot * 32;
            let Some(view) = crate::descriptor::view(at) else { continue };
            if let View::Placed(uav, res, desc) = &view {
                let addr = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
                let d = crate::resource::ResourceDesc::from_words(*res);
                let (dim, fmt, w, h, mips, flags) = d.shape_summary();
                if dim == 1 {
                    continue;
                }
                if *uav && res[0] != 1 && cfg.uav_sizes.contains(&(w, h)) {
                    writes_size = Some((w, h, fmt));
                }
                if named {
                    let w6 = record_words(at).map_or(0, |w| w[6]);
                    let kind = if *uav { "placed-uav" } else { "placed-srv" };
                    let _ = write!(
                        lines,
                        "\n  root {root} table {table:#x} slot {slot} {kind} dim={dim} fmt={fmt} {w}x{h} mips={mips} flags={flags:#x} view_dxgi={} mem={addr:#x} stamped_slot={} enc={w6:#x}",
                        desc[0],
                        w6 & (victory_vulkan::pipeline::SAMPLED_COUNT - 1),
                    );
                }
                continue;
            }
            let Some((kind, r, view_dxgi)) = texture_of(&view) else { continue };
            let Some((ptr, d)) = crate::resource::texture_memory(r as _) else { continue };
            let (dim, fmt, w, h, mips, flags) = d.shape_summary();
            if kind == "uav" && cfg.uav_sizes.contains(&(w, h)) {
                writes_size = Some((w, h, fmt));
            }
            if named {
                let w6 = record_words(at).map_or(0, |w| w[6]);
                let _ = write!(
                    lines,
                    "\n  root {root} table {table:#x} slot {slot} {kind} res={r:#x} dim={dim} fmt={fmt} {w}x{h} mips={mips} flags={flags:#x} view_dxgi={view_dxgi} mem={:#x} stamped_slot={} enc={w6:#x}",
                    ptr as u64,
                    w6 & (victory_vulkan::pipeline::SAMPLED_COUNT - 1),
                );
            }
        }
    }
    if let Some((w, h, fmt)) = writes_size {
        let fresh = WRITERS.lock().get_or_insert_with(HashSet::new).insert(label.to_owned());
        if fresh {
            tracing::info!("tex trace: {label} writes a {w}x{h} fmt={fmt} UAV (frame {})", crate::frame::current());
        }
    }
    if named && N.fetch_add(1, Relaxed) < cfg.max {
        tracing::info!("tex trace: dispatch of {label} frame={}{lines}", crate::frame::current());
    }
}
