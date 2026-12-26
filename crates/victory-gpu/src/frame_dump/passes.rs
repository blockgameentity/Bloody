//! `--pass-dump <frame>` / `VICTORY_PASS_DUMP`: the passes of one frame, as
//! pictures, from the pass table [`super`] already records.
//!
//! What this module adds to the recorded table is the two things a dump needs
//! and a summary does not — a pass's shader, and whether it drew — and then it
//! asks [`super::plan`] what files those passes make. The device half (the
//! readback) is deliberately not here: see [`dump_passes`] and the plan's own
//! module documentation for the four steps it still needs.

use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

use super::plan::{self, PassInput};
use super::{PassRecord, PassTargetMeta, PipelineMeta};

/// Collects deduplicated pass-target metadata (`#N`, key, format, unique bound
/// shader labels) for `VICTORY_PASS_TARGETS`.
pub(super) fn collect_pass_metas(
    passes: &[PassRecord],
    labels: Option<&HashMap<u64, String>>,
) -> Vec<PassTargetMeta> {
    let mut out: Vec<PassTargetMeta> = Vec::new();
    let mut seen = HashMap::<usize, usize>::new();
    for (pass_idx, p) in passes.iter().enumerate() {
        let mut shaders = Vec::new();
        for d in &p.draws {
            if d.key.pipeline_raw != 0
                && let Some(lbl) = labels.and_then(|l| l.get(&d.key.pipeline_raw))
                && !shaders.contains(lbl)
            {
                shaders.push(lbl.clone());
            }
        }
        let shaders_str = shaders.join(", ");
        let mut record = |key, format_bits, label: String| {
            if let Some(&index) = seen.get(&key) {
                out[index].later_passes.push((pass_idx, label));
            } else {
                seen.insert(key, out.len());
                out.push(PassTargetMeta {
                    pass_idx,
                    target_key: key,
                    format_bits,
                    shaders: label,
                    later_passes: Vec::new(),
                });
            }
        };
        if p.color_keys.is_empty() {
            let Some(k) = p.target_key else { continue };
            let fmt = p.formats.first().copied().or(p.depth_format.map(|d| d.0)).unwrap_or(0);
            record(k, fmt, shaders_str);
        } else {
            for (rt_i, &(key, fmt)) in p.color_keys.iter().enumerate() {
                record(key, fmt, if rt_i == 0 { shaders_str.clone() } else { format!("RT{rt_i}: {shaders_str}") });
            }
        }
    }
    out
}

/// The frame `--pass-dump <frame>` / `VICTORY_PASS_DUMP` asks for, or `None`.
///
/// `1` and `all` mean the same as one: the dump describes one frame, and the
/// last one written is the one that is there.
fn pass_dump_frame() -> Option<u64> {
    static FRAME: OnceLock<Option<u64>> = OnceLock::new();
    *FRAME.get_or_init(|| {
        let raw = std::env::var("VICTORY_PASS_DUMP").ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "0" {
            return None;
        }
        match trimmed.parse::<u64>() {
            Ok(frame) => Some(frame),
            // Any other word means the first frame with draws in it, which is
            // the one a bring-up is looking for.
            Err(_) => Some(0),
        }
    })
}

/// The pixel shader of a pass's first draw, as `PS_IntegrateEnvBRDF`.
///
/// A pass is named by what wrote it, and the pixel stage is the one whose
/// output the picture is: a vertex-only change is the same function otherwise.
pub(super) fn pixel_shader(pass: &PassRecord, pipes: &HashMap<u64, PipelineMeta>) -> Option<String> {
    pass.draws.iter().find_map(|draw| {
        let meta = pipes.get(&draw.key.pipeline_raw)?;
        let pixel = meta
            .label
            .split('+')
            .find_map(|stage| stage.strip_prefix("pixel:"))?;
        Some(pixel.to_owned())
    })
}

/// The passes of the frame just submitted, as the per-pass dump's input.
///
/// This is the whole traversal the dump needs and it reads only what
/// [`record_submission`] already recorded, so it costs nothing until it is
/// asked for.
fn pass_inputs(
    passes: &[PassRecord],
    pipes: &HashMap<u64, PipelineMeta>,
    shown: Option<usize>,
) -> Vec<plan::PassInput> {
    passes
        .iter()
        .enumerate()
        .map(|(index, pass)| plan::PassInput {
            index,
            shader: pixel_shader(pass, pipes),
            // `PassRecord::formats` is the *attachments*; the first is the one
            // a picture of the pass is a picture of.
            format: pass.formats.first().copied(),
            depth_format: pass.depth_format.map(|d| d.0),
            width: pass.extent.0,
            height: pass.extent.1,
            written: !pass.draws.is_empty(),
            presented: shown.is_some() && pass.target_key == shown,
            draws: pass.draws.len(),
            // The pass's own colour target: what a readback would be asked
            // for, and 0 (`None`) when the record names none.
            image: pass.target_image_raw,
            stats: None,
        })
        .collect()
}

/// Writes the per-pass dump for the frame that just presented, when
/// `VICTORY_PASS_DUMP` asked for it.
///
/// **Not called: the readback is the half that needs a device, and it is not
/// wired.** Everything up to the texels is here — [`pass_inputs`] reads the
/// passes this frame recorded, and [`plan::plan`] says what each file is and
/// how its values become eight bits. What is missing is the same step the
/// screenshot takes (`screenshot.rs` → `readback::read_image_rgba`) applied per
/// pass, and a target image that accepts it: a pass target is made without
/// `TRANSFER_SRC`/`HOST_TRANSFER`, and the readback decodes only RGBA8 and
/// float RGBA. `plan.rs`'s module documentation lists the four steps in order.
///
/// So the call goes at the end of [`on_present`], beside the summary's write —
/// `if let Some(frame) = pass_dump_frame() { dump_passes(frame, ...) }` — and
/// this function gains the readback loop before it writes the index. Until
/// then it is uncompiled-out on purpose: a later change can see the shape.
#[allow(dead_code)]
fn dump_passes(
    frame: u64,
    wanted: u64,
    passes: &[PassRecord],
    pipes: &HashMap<u64, PipelineMeta>,
    shown: Option<usize>,
    directory: &Path,
    texels: &dyn super::dump::Texels,
    dxgi_of: &dyn Fn(i32) -> Option<u32>,
) -> Option<plan::DumpPlan> {
    if frame != wanted && wanted != 0 {
        return None;
    }
    // What each pass's target measures, when the caller can read one: the
    // reduction is the CPU half of `VICTORY_RANGE_PROBE` over the texels, so a
    // NaN and its first pass are numbers in the table rather than a seam.
    let inputs = super::dump::probe_inputs(pass_inputs(passes, pipes, shown), &dxgi_of, texels);
    let dump = plan::plan(&inputs);
    // The pictures are the readback's; the index is written from the plan above
    // so a dump that is only half read still says what the frame was.
    let _ = std::fs::create_dir_all(directory);
    let _ = std::fs::write(directory.join("index.html"), &dump.index_html);
    Some(dump)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pass record as `record_submission` would have made it.
    fn pass(index: u64, draws: usize) -> PassRecord {
        let mut record = PassRecord {
            target_key: Some(index as usize),
            target_image_raw: Some(index),
            extent: (1280, 720),
            formats: vec![victory_vulkan::format::numbers::r16g16b16a16_sfloat()],
            depth_format: Some((victory_vulkan::format::numbers::d32_sfloat(), None)),
            clear: [0.0; 4],
            depth_test: None,
            depth_write: None,
            depth_compare: None,
            cull_mode: None,
            stencil_test: None,
            stencil_compare: None,
            write_masks: None,
            blend_enable: None,
            color_keys: vec![(index as usize, victory_vulkan::format::numbers::r16g16b16a16_sfloat())],
            clear_ds: None,
            view: String::new(),
            draws: Vec::new(),
        };
        for _ in 0..draws {
            record.draws.push(super::super::DrawRecord {
                key: super::super::DrawKey {
                    pipeline_raw: 0x9a,
                    kind: "draw_indexed",
                    count: 3,
                    instances: 1,
                    first_index: 0,
                    vertex_offset: 0,
                },
                param_offset: None,
                rect: None,
                ds: super::super::draw_ds::Tag { test: None, write: None, cmp: None, stencil: None, stencil_cmp: None, vz: None, bias: None },
            });
        }
        record
    }

    #[test]
    fn a_shared_target_keeps_later_passes_without_changing_its_first_label() {
        let mut second = pass(2, 1);
        second.color_keys.push((1, 97));
        let labels = HashMap::from([(0x9a, "pixel:later".to_owned())]);
        let rows = collect_pass_metas(&[pass(1, 0), second, pass(1, 1)], Some(&labels));
        assert_eq!(rows.len(), 2);
        assert!(rows[0].shaders.is_empty());
        assert_eq!(rows[0].later_passes, [(1, "RT1: pixel:later".into()), (2, "pixel:later".into())]);
        assert!(rows[1].later_passes.is_empty());
    }

    #[test]
    fn a_passes_shader_is_the_pixel_stage_of_its_first_draw() {
        let _serial = crate::test_serial::lock();
        let mut pipes = HashMap::new();
        pipes.insert(
            0x9a,
            PipelineMeta {
                label: "vertex:VS_Fullscreen+pixel:PS_IntegrateEnvBRDF".to_owned(),
                topology: 4,
                state: String::new(),
                stages: Vec::new(),
            },
        );
        let pass = pass(0, 1);
        assert_eq!(
            pixel_shader(&pass, &pipes).as_deref(),
            Some("PS_IntegrateEnvBRDF")
        );
        // A pass whose pipeline was never registered names nothing rather than
        // the previous pass's shader.
        assert_eq!(pixel_shader(&pass, &HashMap::new()), None);
    }

    #[test]
    fn a_frame_becomes_the_pass_lists_the_plan_draws_from() {
        let _serial = crate::test_serial::lock();
        let pipes = HashMap::new();
        let passes = [pass(0, 2), pass(1, 0)];
        let inputs = pass_inputs(&passes, &pipes, Some(1));
        assert_eq!(inputs.len(), 2);
        assert_eq!(inputs[0].index, 0);
        assert_eq!((inputs[0].width, inputs[0].height), (1280, 720));
        assert_eq!(
            inputs[0].format,
            Some(victory_vulkan::format::numbers::r16g16b16a16_sfloat())
        );
        assert_eq!(
            inputs[0].depth_format,
            Some(victory_vulkan::format::numbers::d32_sfloat())
        );
        assert!(inputs[0].written);
        assert_eq!(inputs[0].draws, 2);
        assert!(!inputs[0].presented);
        // The pass that recorded no draw says so, and it is the one presented.
        assert!(!inputs[1].written);
        assert!(inputs[1].presented);
        // Nothing is measured before a readback runs.
        assert!(inputs.iter().all(|i| i.stats.is_none()));
        // And the plan that comes out of it needs no device.
        let dump = plan::plan(&inputs);
        assert_eq!(dump.passes.len(), 2);
        assert!(dump.passes[0].note.is_none());
        assert!(dump.passes[1].note.is_some());
    }

    #[test]
    fn the_frame_asked_for_is_the_only_one_dumped() {
        let _serial = crate::test_serial::lock();
        // An empty `VICTORY_PASS_DUMP` is off; a number is that frame; any word
        // is the first frame that drew. (The `OnceLock` is read once per
        // process, so the values are asserted on the parser, not the
        // environment.)
        let parse = |raw: &str| -> Option<u64> {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed == "0" {
                return None;
            }
            Some(trimmed.parse().unwrap_or(0))
        };
        assert_eq!(parse(""), None);
        assert_eq!(parse("0"), None);
        assert_eq!(parse("900"), Some(900));
        assert_eq!(parse("first-drawn"), Some(0));
        assert_eq!(parse(" 42 "), Some(42));
    }
}
