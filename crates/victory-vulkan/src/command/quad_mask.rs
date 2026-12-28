//! The run-time quad mask (`VICTORY_QUAD_MASK_DYNAMIC`): one push-constant word a draw.
//!
//! A masked pixel twin (`victory_gpu::pipeline::quad_mask`) reads which pixels of a 2x2 quad to leave out
//! from the last word of the 128 bytes every device has. The word holds the **left-out** pixels, so zero
//! keeps all. Only a twin reads it: a draw through any other pipeline cannot be changed by it.
//!
//! A raw compute push of our own (`indirect_clamp`) between the word's push and the draw may disturb it, so
//! every draw states it again; the state cache drops the call while it still stands.

use ash::vk;

use super::CommandBuffer;

/// Where the word is. The title layout has no other range; `wg_fold`'s word is at 128 and the pushes of our
/// own passes (own layouts, compute) end below it.
pub const QUAD_MASK_OFFSET: u32 = 124;

/// The stages that see it.
pub const QUAD_MASK_STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::FRAGMENT;

fn on(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| ["1", "on", "true"].iter().any(|on| v.trim().eq_ignore_ascii_case(on)))
}

/// [`quad_mask_dynamic`] for the value of the variable.
pub fn quad_mask_dynamic_from(raw: Option<&str>) -> bool {
    on(raw)
}

/// `VICTORY_QUAD_MASK_DYNAMIC` (default off; `1`, `on` or `true`): one pixel twin per program for every quad
/// mask, and the title layout declares the word.
pub fn quad_mask_dynamic() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on(std::env::var("VICTORY_QUAD_MASK_DYNAMIC").ok().as_deref()))
}

/// The title layout's range for the word.
pub(crate) fn range() -> vk::PushConstantRange {
    vk::PushConstantRange::default().stage_flags(QUAD_MASK_STAGES).offset(QUAD_MASK_OFFSET).size(4)
}

/// The word a push carries, when it is a push of the quad mask.
pub(super) fn word_of(stages: vk::ShaderStageFlags, offset: u32, constants: &[u32]) -> Option<u32> {
    match constants {
        [word] if offset == QUAD_MASK_OFFSET && stages == QUAD_MASK_STAGES => Some(*word),
        _ => None,
    }
}

impl CommandBuffer<'_> {
    /// Before a draw: the quad mask in force, pushed again if anything may have disturbed it.
    pub(super) fn restate_quad_mask(&self) {
        if let Some((layout, word)) = self.quad_mask.get() {
            self.push_constants(layout, QUAD_MASK_STAGES, QUAD_MASK_OFFSET, &[word]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::state_cache::StateCache;
    use super::*;
    use ash::vk::Handle as _;

    #[test]
    fn the_word_fits_every_device_and_meets_no_other_push() {
        const { assert!(QUAD_MASK_OFFSET + 4 <= super::super::PUSH_CONSTANT_BYTES) };
        const { assert!(QUAD_MASK_OFFSET + 4 <= crate::wg_fold::X_PUSH_OFFSET) };
        assert_eq!(word_of(QUAD_MASK_STAGES, QUAD_MASK_OFFSET, &[5]), Some(5));
        assert_eq!(word_of(vk::ShaderStageFlags::ALL, crate::wg_fold::X_PUSH_OFFSET, &[5]), None);
        assert_eq!(word_of(QUAD_MASK_STAGES, QUAD_MASK_OFFSET, &[5, 6]), None);
    }

    #[test]
    fn the_switch_is_off_unless_asked_for() {
        for off in [None, Some(""), Some("0"), Some("off")] {
            assert!(!quad_mask_dynamic_from(off), "{off:?}");
        }
        for on in ["1", " on ", "TRUE"] {
            assert!(quad_mask_dynamic_from(Some(on)), "{on}");
        }
    }

    /// The push a draw repeats is dropped while it stands and made again after a raw compute push.
    #[test]
    fn a_raw_compute_push_makes_the_next_draw_state_the_mask_again() {
        let layout = vk::PipelineLayout::from_raw(7);
        let mut state = StateCache::new();
        let draw = |state: &mut StateCache| {
            !state.same_or_set_push_constants(layout, QUAD_MASK_STAGES, QUAD_MASK_OFFSET, &3u32.to_le_bytes())
        };
        assert!(draw(&mut state), "the first draw pushes");
        assert!(!draw(&mut state), "the second has it");
        state.invalidate_compute_raw();
        assert!(draw(&mut state), "stated again after an indirect clamp");
        assert!(!draw(&mut state));
        state.invalidate_graphics();
        assert!(draw(&mut state), "and after a pass ended or our own depth copy drew");
    }
}
