//! Who reads the views `VICTORY_SHADOW_AUDIT_ALL=1` watches: the hooks of dispatches, draws and indirect calls.
//!
//! A dispatch's own hook (and the hook of its indirect arguments) runs before its tables are flushed, and the flush is what
//! records its views: a dispatch is never matched against its own views. A later dispatch of the same kernel that reads what an
//! earlier one wrote is a consumer, and its line says `same_kernel=true`.

use std::sync::{Arc, LazyLock};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::state::{ALL_STATE, CONSUMER_LINES, Consumer, emit_summaries};
use super::{all_enabled, consumers_active, is_cpu_read_kernel};

/// Graphics shader label bound on each command list (only updated while `all_enabled()`).
const GFX_SHARDS: usize = 32;
static GRAPHICS_LABELS: [LazyLock<Mutex<FxHashMap<usize, Arc<str>>>>; GFX_SHARDS] =
    [const { LazyLock::new(Default::default) }; GFX_SHARDS];

#[inline]
fn gfx_shard(list: usize) -> &'static Mutex<FxHashMap<usize, Arc<str>>> {
    let idx = (list.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 59) as usize & (GFX_SHARDS - 1);
    &GRAPHICS_LABELS[idx]
}

/// Records the graphics pipeline shader label bound on `list` (only when `VICTORY_SHADOW_AUDIT_ALL=1`).
pub(crate) fn note_graphics_bind<'a>(list: usize, stages: impl Iterator<Item = (&'a str, &'a str)>) {
    if !all_enabled() {
        return;
    }
    let mut main_hash: Option<&str> = None;
    let mut pixel_hash: Option<&str> = None;
    for (stage, hash) in stages {
        match stage {
            "mesh" | "vertex" => main_hash = Some(hash),
            "pixel" => pixel_hash = Some(hash),
            _ => {}
        }
    }
    let label: Arc<str> = match (main_hash, pixel_hash) {
        (Some(m), Some(p)) => Arc::from(format!("{}+{}", victory_shaders::names::label(m), victory_shaders::names::label(p))),
        (Some(m), None) => Arc::from(victory_shaders::names::label(m)),
        (None, Some(p)) => Arc::from(victory_shaders::names::label(p)),
        (None, None) => Arc::from("gfx:unknown"),
    };
    let mut map = gfx_shard(list).lock();
    if map.len() > 1024 {
        map.clear();
    }
    map.insert(list, label);
}

fn graphics_label(list: usize) -> Arc<str> {
    gfx_shard(list).lock().get(&list).cloned().unwrap_or_else(|| Arc::from("gfx:unknown"))
}

fn look(frame: u64, who: Consumer, reads: &[(u64, u64)], writes: &[(u64, u64)]) {
    let (hits, summaries) = ALL_STATE.lock().match_consumer(frame, who, reads, writes);
    emit_summaries(summaries);
    for hit in hits {
        if !CONSUMER_LINES.take() {
            continue;
        }
        tracing::info!(
            "shadow-audit-consumer|{}|frame={frame}|root={}|slot={}|view={:#x}+{}|by={}|consumer={}|range={:#x}+{}|access={}|cpu_read={}|same_kernel={}",
            hit.producer,
            hit.root,
            hit.slot,
            hit.host,
            hit.len,
            who.by,
            who.label,
            hit.range.0,
            hit.range.1,
            hit.access,
            hit.cpu_read,
            hit.same_kernel,
        );
    }
}

/// Checks whether a compute dispatch (direct or indirect) reads an audited view of the current frame.
pub(crate) fn on_dispatch(list: usize) {
    if !consumers_active() {
        return;
    }
    let Some((hash, label, _)) = crate::indirect_audit::current_compute_shader(list) else {
        return;
    };
    let frame = crate::frame::current();
    let (mut writes, mut reads) = (Vec::new(), Vec::new());
    crate::taint::with_written_and_read_after_hook(list, &mut writes, &mut reads, |writes, reads| {
        if reads.is_empty() && (writes.is_empty() || !is_cpu_read_kernel(&hash, &label)) {
            return;
        }
        look(frame, Consumer { kind: 1, by: "dispatch", hash: &hash, label: &label }, reads, writes);
    });
}

/// Checks whether a direct draw / mesh draw reads an audited view of the current frame.
pub(crate) fn on_draw(list: usize, by: &'static str) {
    if !consumers_active() {
        return;
    }
    let (_, reads) = crate::taint::written_and_read(list, false);
    if reads.is_empty() {
        return;
    }
    let label = graphics_label(list);
    look(crate::frame::current(), Consumer { kind: 2, by, hash: "", label: &label }, &reads, &[]);
}

/// Checks whether an `ExecuteIndirect` call reads an audited view via its argument buffer, count buffer, or draw views.
pub(crate) fn on_indirect(list: usize, kind: u32, address: u64, needed: u64, counter: Option<u64>) {
    if !consumers_active() {
        return;
    }
    let frame = crate::frame::current();
    let (hash, label): (String, Arc<str>) = match kind {
        2 | 105 => crate::indirect_audit::current_compute_shader(list)
            .map_or_else(|| (String::new(), Arc::from("cs:unknown")), |(h, l, _)| (h, Arc::from(l))),
        _ => (String::new(), graphics_label(list)),
    };
    let (args_by, count_by, read_by) = match kind {
        0 => ("indirect_draw_args", "indirect_draw_count", Some("indirect_draw")),
        1 => ("indirect_draw_indexed_args", "indirect_draw_indexed_count", Some("indirect_draw_indexed")),
        10 => ("indirect_mesh_args", "indirect_mesh_count", Some("indirect_mesh")),
        _ => ("indirect_dispatch_args", "indirect_dispatch_count", None),
    };
    let who = |kind, by| Consumer { kind, by, hash: &hash, label: &label };
    look(frame, who(3, args_by), &[(address, needed)], &[]);
    if let Some(count) = counter {
        look(frame, who(4, count_by), &[(count, 4)], &[]);
    }
    if let Some(by) = read_by {
        let (_, reads) = crate::taint::written_and_read(list, false);
        if !reads.is_empty() {
            look(frame, who(5, by), &reads, &[]);
        }
    }
}
