//! Textures made from title memory, by the console swizzle mode of their
//! description (`texture.mode.<mode>` in `counters-*.json`, `none` when the
//! description has no layout), and the CPU detiles that refused a level
//! (`texture.detile_failed`, and `texture.detile_failed.<mode>`). The XOR
//! modes (`_X`, `_T`) were refused by every detile until `texture_layout`
//! configured them; these say how many a run makes and that none fail.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::resource::ResourceDesc;

/// Swizzle numbers counted one by one (GFX10's are 0..=27); the slot after
/// them is "no layout".
const MODES: usize = 32;
const NONE: usize = MODES;

static MADE: [AtomicU64; MODES + 1] = [const { AtomicU64::new(0) }; MODES + 1];
static FAILED: [AtomicU64; MODES + 1] = [const { AtomicU64::new(0) }; MODES + 1];

fn slot(desc: &ResourceDesc) -> usize {
    crate::resource::texture_mode(desc)
        .map(|(_, s)| s.0 as usize)
        .filter(|&m| m < MODES)
        .unwrap_or(NONE)
}

/// A texture image was made from title memory with this description.
pub(crate) fn made(desc: &ResourceDesc) {
    MADE[slot(desc)].fetch_add(1, Relaxed);
}

/// The CPU detile refused a level of a texture with this description, so
/// its bytes went up as they lie in memory (or the level was left out).
pub(crate) fn detile_failed(desc: &ResourceDesc) {
    FAILED[slot(desc)].fetch_add(1, Relaxed);
}

fn name(i: usize) -> String {
    if i == NONE {
        return "none".into();
    }
    match victory_formats::texture::Swizzle(i as u32).name() {
        "?" => format!("sw{i}"),
        n => n.into(),
    }
}

/// `(name, value)` for the counter dump: every mode seen, the failures by
/// mode, and the failure total (always written, so a 0 is evidence).
pub(crate) fn counts() -> Vec<(String, u64)> {
    let mut out = Vec::new();
    let mut failed_total = 0;
    for i in 0..=MODES {
        let n = MADE[i].load(Relaxed);
        if n > 0 {
            out.push((format!("texture.mode.{}", name(i)), n));
        }
        let f = FAILED[i].load(Relaxed);
        failed_total += f;
        if f > 0 {
            out.push((format!("texture.detile_failed.{}", name(i)), f));
        }
    }
    out.push(("texture.detile_failed".into(), failed_total));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_cover_every_slot() {
        assert_eq!(name(27), "64KB_R_X");
        assert_eq!(name(5), "4KB_S");
        assert_eq!(name(3), "sw3");
        assert_eq!(name(NONE), "none");
    }

    #[test]
    fn a_made_xor_texture_is_counted_by_its_mode() {
        let desc = ResourceDesc::sampled(28, 64, 64).with_layout(0x100 | 25);
        let before = MADE[25].load(Relaxed);
        made(&desc);
        assert_eq!(MADE[25].load(Relaxed), before + 1);
        let all = counts();
        assert!(all.iter().any(|(k, v)| k == "texture.mode.64KB_S_X" && *v > before));
        assert!(all.iter().any(|(k, _)| k == "texture.detile_failed"));
    }
}
