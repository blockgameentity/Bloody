//! The frame summary `frame-dump.txt` is written from, on present.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::{Duration, Instant};

use super::{
    DrawKey, LABELS, Slot4Value, dump_path, order, pass_targets_enabled, passes, pipelines,
    preview, probe_path, state, write_probe_list,
};

/// Flushes the completed frame's pass/draw summary on present, throttled to
/// ~1/s so `frame-dump.txt` tracks the latest presented frame with low overhead.
pub(crate) fn on_present(frame: u64, shown: Option<usize>) {
    let dump = dump_path();
    if dump.is_none() && !pass_targets_enabled() && probe_path().is_none() {
        return;
    }
    if KEPT.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let mut st = state().lock();
    let passes = std::mem::take(&mut st.passes);
    let dispatches = std::mem::take(&mut st.dispatches);
    let (dispatch_log, dispatch_values) = super::dispatches::take();
    let draw_inputs = std::mem::take(&mut st.draw_inputs);
    let pass_indirects = std::mem::take(&mut st.pass_indirects);
    // Retain `root_constants_slot4` across presents: frame N+1 command lists
    // are often recorded before Present(N) runs, so wiping on present drops
    // frame N+1's slot-4 metadata. Growth is bounded by `MAX_SLOT4_ENTRIES`.
    if !passes.is_empty() {
        let labels = LABELS.get().map(|m| m.lock());
        st.last_pass_metas = passes::collect_pass_metas(&passes, labels.as_deref());
    }
    let Some(path) = dump else {
        // A probe asked for alone needs no dump: the pass list is the whole
        // of what it writes, and it is rewritten at the dump's own pace.
        if let Some(probe) = probe_path()
            && st
                .last_written
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
        {
            st.last_written = Some(Instant::now());
            write_probe_list(probe, &passes);
        }
        return;
    };
    let total_draws: usize = passes.iter().map(|p| p.draws.len()).sum();
    if passes.is_empty() && dispatches == 0 {
        return;
    }
    // At least a second apart, and 20x the last dump's own cost apart: a dump with views and constant
    // buffers took seconds on the title's submit thread (b22d: guest-20 at 84 % of a core).
    let min_gap = Duration::from_secs(1).max(Duration::from_micros(LAST_COST_US.load(std::sync::atomic::Ordering::Relaxed).saturating_mul(duty_factor())));
    let early = crate::settled::since_first_present().unwrap_or(0.0) < dump_after();
    let periodic = !early && st.last_written.is_none_or(|t| t.elapsed() >= min_gap && total_draws > 0);
    // An image dump round opened at frame `r` (`VICTORY_DUMP_IMAGES`, `VICTORY_DUMP_AFTER`): its images are of that
    // frame, so the views and buffers are written for it too, once, whatever the cadence says (w147/p3-hair: images
    // of frame 13153, the newest periodic dump 13200). `VICTORY_DUMP_SYNC=0` = the cadence only.
    let synced = total_draws > 0 && sync_due(crate::img_dump::round_frame(), frame);
    if !periodic && !synced {
        super::jobs::on_present(None);
        return;
    }
    super::jobs::on_present(Some(path));
    st.last_written = Some(Instant::now());
    super::views::begin_dump(frame);
    let built = Instant::now();

    let pipes = pipelines().lock();
    let mut out = String::new();
    let shown_str = shown.map_or_else(|| "none".to_owned(), |k| format!("{k:#x}"));
    out.push_str(&format!(
        "frame={frame} shown={shown_str} passes={} draws={total_draws} dispatches={dispatches}\n",
        passes.len()
    ));
    out.push_str(&super::dispatches::format_section(&dispatch_log, &dispatch_values, &st.root_tables));
    out.push_str(&preview::audit_material_chain(
        &passes,
        &st.root_constants_slot4,
        &st.root_tables,
        &pipes,
    ));
    out.push_str(&super::proxy_audit::audit(&passes, &st.root_tables, &pipes));

    let shader_dir = path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("frame-shaders");
    let mut frame_pipes: BTreeSet<u64> = BTreeSet::new();

    for (idx, pass) in passes.iter().enumerate() {
        let is_presented = shown.is_some() && pass.target_key == shown;
        let target_label = match (pass.target_key, pass.target_image_raw) {
            (Some(k), _) => format!("{k:#x}"),
            (None, Some(img)) => format!("img:{img:#x}"),
            (None, None) => "unknown".to_owned(),
        };
        let tag = if is_presented { " [PRESENTED]" } else { "" };
        let clear_ds_str = pass.clear_ds.map_or_else(String::new, |(d, s)| {
            format!(" clear_ds=({d:?},{s:?})")
        });
        let wm_str = pass.write_masks.as_ref().map_or_else(String::new, |m| {
            let s: Vec<String> = m.iter().map(|v| format!("{v:x}")).collect();
            format!(" writes=[{}]", s.join(","))
        });
        let bl_str = pass.blend_enable.as_ref().map_or_else(String::new, |b| {
            let s: Vec<&str> = b.iter().map(|&v| if v { "1" } else { "0" }).collect();
            format!(" blend=[{}]", s.join(","))
        });
        let ds_str = format!(
            " depth_test={:?} depth_write={:?} depth_cmp={} stencil_test={:?} stencil_cmp={} cull={}{wm_str}{bl_str}{clear_ds_str}{}",
            pass.depth_test,
            pass.depth_write,
            super::draw_ds::named(pass.depth_compare),
            pass.stencil_test,
            super::draw_ds::named(pass.stencil_compare),
            super::draw_ds::named(pass.cull_mode),
            pass.view,
        );
        out.push_str(&format!(
            "pass #{idx}: target={target_label} {}x{} fmts={:?} depth={:?} clear=[{:.2},{:.2},{:.2},{:.2}]{ds_str} draws={}{tag}\n",
            pass.extent.0,
            pass.extent.1,
            pass.formats,
            pass.depth_format,
            pass.clear[0],
            pass.clear[1],
            pass.clear[2],
            pass.clear[3],
            pass.draws.len(),
        ));

        out.push_str(&order::order_line(pass, &pipes));
        out.push_str(&super::draw_ds::lines(pass, &pipes));
        out.push_str(&super::rects::rows_lines(pass, &pipes, idx));
        if let Some(refs) = pass_indirects.get(&idx) {
            for audit in crate::indirect_audit::summarize_pass_indirects(idx, refs) {
                out.push_str(&crate::indirect_audit::format_audit_line(&audit));
            }
        }
        let mut blend_dumped: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut grouped: BTreeMap<DrawKey, (usize, Option<u64>)> = BTreeMap::new();
        for d in &pass.draws {
            if d.key.pipeline_raw != 0 {
                frame_pipes.insert(d.key.pipeline_raw);
            }
            let entry = grouped.entry(d.key.clone()).or_insert((0, d.param_offset));
            entry.0 += 1;
            entry.1 = d.param_offset;
        }
        for (k, (times, off)) in grouped {
            let pipe_str = pipes
                .get(&k.pipeline_raw)
                .map(|m| format!("{} topo={} {}", m.label, m.topology, m.state))
                .unwrap_or_else(|| format!("pipe:{:#x}", k.pipeline_raw));
            let off_str = off.map_or_else(|| "none".to_owned(), |o| format!("+{o}"));
            let rc4_str = off
                .and_then(|o| st.root_constants_slot4.get(&o))
                .map_or_else(String::new, |v| match *v {
                    Slot4Value::Constants([w0, w1]) => format!(" rc4=[{w0:#x},{w1:#x}]"),
                    Slot4Value::Address(addr) => format!(" r4={addr:#x}"),
                });
            let range = if k.kind == "draw_indexed" {
                format!(" first={} base={}", k.first_index, k.vertex_offset)
            } else if k.first_index != 0 {
                format!(" first={}", k.first_index)
            } else {
                String::new()
            };
            out.push_str(&format!(
                "  {}x {}({}x{}{range}) param={off_str}{rc4_str} {pipe_str}\n",
                times, k.kind, k.count, k.instances
            ));
            if let Some(meta) = pipes.get(&k.pipeline_raw) {
                // `VICTORY_DUMP_BLEND`: the pixel program's colour-output state, once per pass.
                let pixel = meta.label.split('+').find_map(|s| s.strip_prefix("pixel:")).and_then(|s| s.split('(').next());
                if let Some(lines) = pixel.and_then(crate::pipeline::description_dump_blend::lines_for)
                    && blend_dumped.insert(pixel.unwrap_or_default().to_owned())
                {
                    for l in lines.iter() {
                        out.push_str(&format!("    blend-dump {}: {l}\n", pixel.unwrap_or_default()));
                    }
                }
                out.push_str(&super::views::for_param(&meta.label, off, &st.root_tables));
            }
            if k.kind == "draw_indexed"
                && let Some(preview) = draw_inputs.get(&(k.count, k.first_index, k.vertex_offset))
            {
                out.push_str(&format!("    inputs: {preview}\n"));
            }
        }
    }

    // Write SPIR-V binaries for every pipeline used in the dumped frame.
    if !frame_pipes.is_empty() {
        let _ = std::fs::create_dir_all(&shader_dir);
        let mut dumped = Vec::new();
        for pipe_raw in frame_pipes {
            if let Some(meta) = pipes.get(&pipe_raw) {
                for (stage, hash, spv) in &meta.stages {
                    let fname = format!("{stage}-{hash}.spv");
                    if st.written_shaders.insert(fname.clone()) {
                        let _ = std::fs::write(shader_dir.join(&fname), spv);
                        if let Some(asm) = victory_spirv_emit::disasm::disassemble_spv(spv) {
                            let _ = std::fs::write(
                                shader_dir.join(format!("{stage}-{hash}.spvasm")),
                                asm,
                            );
                        }
                    }
                    dumped.push(fname);
                }
            }
        }
        if !dumped.is_empty() {
            dumped.sort();
            dumped.dedup();
            out.push_str(&format!(
                "frame shaders ({}): {}\n",
                shader_dir.display(),
                dumped.join(", ")
            ));
        }
    }

    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
        crate::buffer_dump::dump_on_present(frame, parent);
    } else {
        crate::buffer_dump::dump_on_present(frame, Path::new("."));
    }
    out.push_str(&crate::list::stamp_census::lines());
    LAST_COST_US.store(built.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    out.push_str(&format!(
        "dump cost: built in {} ms, {:.1} MiB of text
{}",
        built.elapsed().as_millis(),
        out.len() as f64 / 1_048_576.0,
        super::views::cost_line()
    ));
    let _ = std::fs::write(path, &out);
    super::views_bin::end_dump(&out);
    if let Some(line) = keep_match(&out) {
        KEPT.store(true, std::sync::atomic::Ordering::Relaxed);
        tracing::info!(frame, line, "frame dump kept: VICTORY_FRAME_DUMP_KEEP matched");
    }
}

/// The last round frame a forced dump was written for.
static LAST_SYNC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a dump for the image round opened at `round` is still owed at present `frame`; claims it.
fn sync_due(round: Option<u64>, frame: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("VICTORY_DUMP_SYNC").map_or(true, |v| v != "0"));
    let Some(r) = round.filter(|_| on) else { return false };
    frame >= r && LAST_SYNC.fetch_max(r, Relaxed) < r
}

/// `VICTORY_FRAME_DUMP_AFTER=<s>`: no dump before that many seconds after the first present (the clock of
/// `--dump-at`), so a dump with views does not slow the load down on the way to the scene it is for.
fn dump_after() -> f64 {
    static S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("VICTORY_FRAME_DUMP_AFTER").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0))
}

/// Microseconds the last dump took to build.
static LAST_COST_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `VICTORY_FRAME_DUMP_DUTY` (default 20): the next dump waits this many times the last one's build time
/// (`=0` = the old once-a-second cadence).
fn duty_factor() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_FRAME_DUMP_DUTY").ok().and_then(|v| v.parse().ok()).unwrap_or(20))
}

/// Set once a dump matched `VICTORY_FRAME_DUMP_KEEP`: later frames no longer
/// overwrite it (or the pass list the pass-target captures follow).
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `VICTORY_FRAME_DUMP_KEEP=<needle>`: the first line of `out` holding the
/// needle, skipping indirect-audit lines whose draws were all empty
/// (`nonzero=0/`), so `/180 (` keeps the first frame whose 180 lighting
/// draws had any work. Pair with `--stop-on "frame dump kept"`.
fn keep_match(out: &str) -> Option<&str> {
    static NEEDLE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let needle = NEEDLE
        .get_or_init(|| std::env::var("VICTORY_FRAME_DUMP_KEEP").ok().filter(|s| !s.is_empty()))
        .as_deref()?;
    out.lines()
        .find(|l| l.contains(needle) && !l.contains("nonzero=0/"))
        .map(str::trim)
}

#[cfg(test)]
mod sync_tests {
    use super::sync_due;

    /// One forced dump per image round, at the first present on or after the round's frame; none without a round.
    #[test]
    fn a_round_owes_one_dump_at_its_own_frame() {
        assert!(!sync_due(None, 90_000));
        assert!(!sync_due(Some(90_100), 90_099), "the round's frame has not been presented yet");
        assert!(sync_due(Some(90_100), 90_101));
        assert!(!sync_due(Some(90_100), 90_102), "paid once");
        assert!(sync_due(Some(90_300), 90_300), "the next round owes its own");
        assert!(!sync_due(Some(90_200), 90_400), "an older round is never owed again");
    }
}
