//! The faces the title culls and its front winding, from the pipeline's own state (`victory_vulkan::raster_mode`).
//!
//! In a native description `PA_SU_SC_MODE_CNTL` stands 124 bytes before the end of the render state (byte 160 of the
//! vertex layout: `0x201a40` / `0x201a42` in all 1,588 blocks of w259). The mesh layout keeps every register at the
//! same distance from its end; the word is checked for the register's fixed bits, and a block that fails is drawn as
//! before (both faces). A D3D12 stream says it in its rasterizer subobject.
//!
//! `VICTORY_CULL=0`: both faces and a clockwise front for everything, the behaviour until 2026-12-25. `=front`: the
//! title's winding, no culling (tells a wrong winding from a wrong cull mode). Dynamic state: no pipeline differs.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_vulkan::dynamic::DynamicState;

use super::description::{Block, state_words};
use super::draw_state::State;

/// Bytes from the register to the end of the render state.
const FROM_END: usize = 124;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Off,
    FrontOnly,
    On,
}

fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("0" | "off") => Mode::Off,
        Some("front") => Mode::FrontOnly,
        _ => Mode::On,
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse(std::env::var("VICTORY_CULL").ok().as_deref()))
}

/// Pipelines by what they cull: none, front, back, both; then blocks whose word is not the register.
static SEEN: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// `raster.*` counters.
pub(crate) fn counts() -> Vec<(String, u64)> {
    ["cull_none", "cull_front", "cull_back", "cull_both", "not_the_register"]
        .iter()
        .zip(&SEEN)
        .map(|(name, n)| (format!("raster.pipelines.{name}"), n.load(Relaxed)))
        .collect()
}

/// `PA_SU_SC_MODE_CNTL` of a native description.
pub(super) fn described(blocks: &[Block], read: &dyn Fn(usize, &mut [u8]) -> bool) -> Option<u32> {
    let Some((words, tail_end)) = state_words(blocks, read) else {
        super::depth_census::no_state_block();
        return None;
    };
    let word = at(&words, tail_end);
    let depth = super::description::depth_stencil(blocks, read).map(|[control, ..]| control);
    super::depth_census::native(&words, tail_end, depth, word);
    match word {
        Some(w) => SEEN[(w & 3) as usize].fetch_add(1, Relaxed),
        None => {
            let n = SEEN[4].fetch_add(1, Relaxed);
            if n < 4 {
                let found = tail_end.checked_sub(FROM_END).and_then(|b| words.get(b / 4)).copied();
                tracing::warn!(tail_end, word = ?found.map(|w| format!("{w:#x}")), "a state block whose cull register is not where it is known: both faces are drawn");
            }
            n
        }
    };
    word
}

fn at(words: &[u32], tail_end: usize) -> Option<u32> {
    let word = *words.get(tail_end.checked_sub(FROM_END)? / 4)?;
    victory_vulkan::raster_mode::plausible(word).then_some(word)
}

/// `PA_SU_SC_MODE_CNTL` for a `D3D12_RASTERIZER_DESC` (fill mode, cull mode, front counter-clockwise, ...).
/// `DepthClipEnable` (word 6, offset 24) is read separately by `super::depth_clip::stream`.
///
/// # Safety
///
/// `data` must point at a whole `D3D12_RASTERIZER_DESC`.
pub(super) unsafe fn stream(data: *const u8) -> u32 {
    // SAFETY: the caller vouches for the description; these are its first six words.
    let [_, cull, ccw, bias, clamp, slope] = unsafe { data.cast::<[u32; 6]>().read_unaligned() };
    super::depth_census::stream_raster(bias, clamp, slope);
    victory_vulkan::raster_mode::from_d3d12(cull, ccw != 0)
}

/// The two calls of `state`: cull mode, then front face.
pub(super) fn states(state: &State) -> [DynamicState; 2] {
    states_in(mode(), state)
}

fn states_in(mode: Mode, state: &State) -> [DynamicState; 2] {
    let word = match mode {
        Mode::Off => None,
        Mode::FrontOnly => state.raster.map(|w| w & !3),
        Mode::On => state.raster,
    };
    // A rectangle has no winding of its own: its fourth corner is the hardware's (here a stage's), and the
    // two triangles that stage makes need not turn the same way.
    let rectangle = state.topology == Some(super::topology::RECTANGLES)
        && state.bind.as_ref().is_some_and(|(_, shaders)| shaders.iter().any(|s| s.stage == "vertex"));
    victory_vulkan::raster_mode::states(if rectangle { word.map(|w| w & !3) } else { word })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::{CullModeFlags as Cull, FrontFace as Front};

    fn state(raster: Option<u32>) -> State {
        State { raster, ..State::default() }
    }

    #[test]
    fn the_register_is_found_in_both_layouts_and_nothing_else_is_taken_for_it() {
        for end in [0x11cusize, 0x170] {
            let mut words = vec![0x8000_0000u32; end / 4 + 8];
            assert_eq!(at(&words, end), None);
            words[(end - FROM_END) / 4] = 0x20_1a42;
            assert_eq!(at(&words, end), Some(0x20_1a42));
        }
        assert_eq!(at(&[0x20_1a42; 4], 0x11c), None);
        assert_eq!(at(&[0x20_1a42; 4], 8), None);
        assert_eq!((0x11c - FROM_END, 0x170 - FROM_END), (160, 244));
    }

    #[test]
    fn the_switch_gives_the_old_state_and_the_winding_alone() {
        let old = [DynamicState::CullMode(Cull::NONE), DynamicState::FrontFace(Front::CLOCKWISE)];
        assert_eq!(states_in(Mode::Off, &state(Some(0x20_1a42))), old);
        assert_eq!(states_in(Mode::On, &state(None)), old);
        let front = [DynamicState::CullMode(Cull::NONE), DynamicState::FrontFace(Front::COUNTER_CLOCKWISE)];
        assert_eq!(states_in(Mode::FrontOnly, &state(Some(0x20_1a42))), front);
        let on = [DynamicState::CullMode(Cull::BACK), DynamicState::FrontFace(Front::COUNTER_CLOCKWISE)];
        assert_eq!(states_in(Mode::On, &state(Some(0x20_1a42))), on);
        for (text, want) in [("0", Mode::Off), ("off", Mode::Off), ("front", Mode::FrontOnly), ("1", Mode::On)] {
            assert_eq!(parse(Some(text)), want);
        }
        assert_eq!(parse(None), Mode::On);
    }

    #[test]
    fn a_stream_description_is_read_from_its_first_three_words() {
        let desc: [u32; 11] = [3, 3, 1, 0, 0, 0, 1, 0, 0, 0, 0];
        // SAFETY: a whole `D3D12_RASTERIZER_DESC`.
        let word = unsafe { stream(desc.as_ptr().cast()) };
        assert_eq!(states_in(Mode::On, &state(Some(word))), states_in(Mode::On, &state(Some(0x20_1a42))));
    }
}
