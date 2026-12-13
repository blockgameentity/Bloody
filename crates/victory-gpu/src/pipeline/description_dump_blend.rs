//! `VICTORY_DUMP_BLEND=<pixel hash or name part>,...`: for each matching pixel program, what its
//! console description says about colour output, logged at pipeline creation and repeated under
//! the pass header of the frame dump: per target the raw `CB_BLEND<n>_CONTROL`, its decode by
//! `gfx10_blend` (colour/alpha factors and op, the separate-alpha bit, whether the whole blend is
//! dropped to opaque because a factor is unmapped), the write mask the pipeline got (census
//! applied; raw word where the census knows where it is) and the program's `CB_SHADER_MASK`.
//! Render-target formats are not part of a description: the pass header's `fmts=` has them.
//! `SPI_SHADER_COL_FORMAT` is not decoded (not located in the state block).

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

use crate::pipeline::Shader;

/// The patterns of `VICTORY_DUMP_BLEND`, lower-cased; empty = off.
fn patterns() -> &'static [String] {
    static P: OnceLock<Vec<String>> = OnceLock::new();
    P.get_or_init(|| {
        std::env::var("VICTORY_DUMP_BLEND")
            .map(|v| v.split(',').map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect())
            .unwrap_or_default()
    })
}

pub(crate) fn enabled() -> bool {
    !patterns().is_empty()
}

fn matches(label: &str, patterns: &[String]) -> bool {
    let label = label.to_ascii_lowercase();
    patterns.iter().any(|p| label.contains(p.as_str()))
}

const FACTORS: [&str; 21] = [
    "ZERO", "ONE", "SRC_COLOR", "INV_SRC_COLOR", "SRC_ALPHA", "INV_SRC_ALPHA", "DST_ALPHA", "INV_DST_ALPHA", "DST_COLOR", "INV_DST_COLOR",
    "SRC_ALPHA_SATURATE", "?11", "?12", "CONSTANT_COLOR", "INV_CONSTANT_COLOR", "SRC1_COLOR", "INV_SRC1_COLOR", "SRC1_ALPHA", "INV_SRC1_ALPHA",
    "CONSTANT_ALPHA", "INV_CONSTANT_ALPHA",
];
const OPS: [&str; 5] = ["ADD", "SUB", "MIN", "MAX", "REVSUB"];

fn factor(n: u32) -> String {
    FACTORS.get(n as usize).map_or_else(|| format!("?{n}"), |s| (*s).to_owned())
}

fn op(n: u32) -> String {
    OPS.get(n as usize).map_or_else(|| format!("?{n}"), |s| (*s).to_owned())
}

/// One target's blend: `blend0 0xe5010504 on colour SRC_ALPHA,INV_SRC_ALPHA,ADD alpha=colour (bit29 0)`.
pub(crate) fn describe_blend(target: usize, control: u32) -> String {
    let field = |at: u32, bits: u32| control >> at & ((1 << bits) - 1);
    let enabled = control >> 30 & 1 == 1;
    let separate = control >> 29 & 1 == 1;
    let colour = format!("{},{},{}", factor(field(0, 5)), factor(field(8, 5)), op(field(5, 3)));
    let alpha = if separate {
        format!("{},{},{}", factor(field(16, 5)), factor(field(24, 5)), op(field(21, 3)))
    } else {
        "= colour".to_owned()
    };
    let dropped = if enabled && victory_vulkan::translate::gfx10_blend(control).is_none() { " DROPPED-to-opaque(unmapped factor/op)" } else { "" };
    format!(
        "blend{target} {control:#010x} {} colour {colour} alpha {alpha} (separate-alpha bit {}){dropped}",
        if enabled { "on" } else { "off" },
        u8::from(separate)
    )
}

/// The whole line set of one pipeline: blends, masks, program mask.
pub(crate) fn describe(blends: &[u32], applied: [u8; 8], raw_mask: Option<u32>, shader_mask: Option<u32>, tail_end: usize) -> Vec<String> {
    let mut v = Vec::new();
    let targets = shader_mask.map_or(blends.len(), |m| (0..8).filter(|t| m >> (4 * t) & 0xf != 0).map(|t| t + 1).max().unwrap_or(0) as usize);
    for (t, &c) in blends.iter().enumerate().take(targets.max(1)) {
        v.push(describe_blend(t, c));
    }
    let hex = |o: Option<u32>| o.map_or("-".to_owned(), |w| format!("{w:#x}"));
    v.push(format!(
        "write mask applied [{}] raw CB_TARGET_MASK word {} (tail_end {tail_end:#x}); CB_SHADER_MASK {}",
        applied.iter().map(|m| format!("{m:x}")).collect::<Vec<_>>().join(","),
        hex(raw_mask),
        hex(shader_mask)
    ));
    v
}

static LINES: Mutex<BTreeMap<String, Arc<Vec<String>>>> = Mutex::new(BTreeMap::new());

/// Logs (and keeps for the frame dump) the colour-output state of `pixel`'s description.
pub(crate) fn note(
    blocks: &[super::description::Block],
    read: &dyn Fn(usize, &mut [u8]) -> bool,
    shaders: &[Arc<Shader>],
    applied: [u8; 8],
) {
    let pats = patterns();
    if pats.is_empty() {
        return;
    }
    let Some(pixel) = shaders.iter().find(|s| s.stage == "pixel") else { return };
    let label = victory_shaders::names::label(pixel.hash());
    if !matches(&label, pats) {
        return;
    }
    let Some((words, tail_end)) = super::description::state_words(blocks, read) else {
        tracing::info!(pixel = %label, "VICTORY_DUMP_BLEND: no graphics-state block");
        return;
    };
    let at = |back: usize| tail_end.checked_sub(back).and_then(|b| words.get(b / 4)).copied();
    // Target 0 at tail_end - 76, targets 1..7 at - 72 ..= - 48 (`description::blend`, `blend_rest`).
    let blends: Vec<u32> = std::iter::once(76).chain((0..7).map(|i| 72 - 4 * i)).filter_map(at).collect();
    let raw_mask = super::description::masks::decided_word(&words, tail_end);
    let shader_mask = super::description::masks::shader_mask(pixel.container());
    let lines = describe(&blends, applied, raw_mask, shader_mask, tail_end);
    for l in &lines {
        tracing::info!(pixel = %label, "VICTORY_DUMP_BLEND: {l}");
    }
    LINES.lock().insert(pixel.hash().to_owned(), Arc::new(lines));
}

/// The lines kept for a pixel hash (`present.rs`, under a pass header).
pub(crate) fn lines_for(pixel_hash: &str) -> Option<Arc<Vec<String>>> {
    if !enabled() {
        return None;
    }
    LINES.lock().get(pixel_hash).cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_a_text_blend_and_names_an_unmapped_factor() {
        let l = describe_blend(0, 0xe501_0504);
        assert!(l.contains("on colour SRC_ALPHA,INV_SRC_ALPHA,ADD"), "{l}");
        assert!(l.contains("separate-alpha bit 1") && !l.contains("DROPPED"), "{l}");
        let off = describe_blend(1, 0x8000_0000);
        assert!(off.starts_with("blend1 0x80000000 off"), "{off}");
        // Factor 11 is not mapped: the whole blend is dropped to opaque.
        let bad = describe_blend(0, 0xc000_000b);
        assert!(bad.contains("?11") && bad.contains("DROPPED"), "{bad}");
        // Separate-alpha bit clear: alpha follows the colour equation.
        assert!(describe_blend(0, 0xc000_0104).contains("alpha = colour (separate-alpha bit 0)"));
    }

    #[test]
    fn a_pipeline_gets_blend_lines_per_shader_target_and_a_mask_line() {
        let v = describe(&[0xc000_0000 | 0x0504, 0x8000_0000, 0x8000_0000], [0xf, 0xf, 0, 0, 0, 0, 0, 0], Some(0xff), Some(0xff), 0x170);
        assert_eq!(v.len(), 3, "{v:?}");
        assert!(v[2].contains("applied [f,f,0,0,0,0,0,0] raw CB_TARGET_MASK word 0xff") && v[2].contains("CB_SHADER_MASK 0xff"), "{v:?}");
    }

    #[test]
    fn patterns_match_hash_or_name_part() {
        let p = vec!["703c".to_owned(), "ps_textured".to_owned()];
        assert!(matches("703c0f712b48e338", &p));
        assert!(matches("1234(PS_Textured_Eight)", &p));
        assert!(!matches("beef(PS_Other)", &p));
    }
}
