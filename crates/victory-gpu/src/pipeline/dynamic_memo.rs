//! The dynamic-state block of a pipeline with no vertex stage, remembered per thread.
//!
//! Every graphics bind asks `dynamic::delta`, which built the whole block (four `Vec`s and the
//! shared slice) to find that the next pipeline sets what the last one did. With no vertex stage
//! the vertex input is empty whatever the stride and elements, so the block is a function of the
//! few state words below. `VICTORY_DYNAMIC_MEMO=0` builds it every time.

use std::cell::RefCell;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use rustc_hash::FxHasher;

use super::{Block, block_in};
use crate::pipeline::draw_state::State;
use crate::pipeline::dual_source;
use crate::pipeline::hook_switch::Switch;

pub(crate) static MEMO: Switch = Switch::new("VICTORY_DYNAMIC_MEMO");

const TARGETS: usize = 8;
const SLOTS: usize = 64;

/// Everything `block_in` reads of a state whose pipeline has no vertex stage.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    topology: Option<u32>,
    blend: Option<u32>,
    blend_factor: Option<[u32; 4]>,
    depth_stencil: Option<[u32; 3]>,
    /// Lengths of the three lists below, with `has_depth` and `SRC1_*` support.
    shape: (u8, u8, u8, bool, bool),
    blend_rest: [u32; TARGETS],
    writes: [u8; TARGETS],
    formats: [i32; TARGETS],
}

impl Key {
    /// `None` for a state the memo does not cover.
    fn of(state: &State, colors: usize, has_depth: bool) -> Option<Key> {
        let (_, shaders) = state.bind.as_ref()?;
        if shaders.iter().any(|s| s.stage == "vertex") {
            return None;
        }
        let formats = state.formats.as_ref().map_or(&[][..], |f| &f.0[..]);
        let fits = colors <= TARGETS
            && formats.len() <= TARGETS
            && state.blend_rest.len() <= TARGETS
            && state.writes.len() <= TARGETS;
        if !fits {
            return None;
        }
        let mut key = Key {
            topology: state.topology,
            blend: state.blend,
            blend_factor: state.blend_factor.map(|f| f.map(f32::to_bits)),
            depth_stencil: state.depth_stencil,
            shape: (colors as u8, state.blend_rest.len() as u8, state.writes.len() as u8, has_depth, dual_source::supported()),
            blend_rest: [0; TARGETS],
            writes: [0; TARGETS],
            formats: [i32::MIN; TARGETS],
        };
        key.blend_rest[..state.blend_rest.len()].copy_from_slice(&state.blend_rest);
        key.writes[..state.writes.len()].copy_from_slice(&state.writes);
        key.formats[..formats.len()].copy_from_slice(formats);
        Some(key)
    }

    fn slot(&self) -> usize {
        let mut hasher = FxHasher::default();
        self.hash(&mut hasher);
        (hasher.finish() >> 32) as usize % SLOTS
    }
}

thread_local! {
    static SEEN: RefCell<Vec<Option<(Key, Block)>>> = RefCell::new(vec![None; SLOTS]);
}

/// [`block_in`], shared between states that set the same thing.
pub(crate) fn block(state: &State, colors: usize, has_depth: bool) -> Option<Block> {
    if !MEMO.on() {
        return block_in(state, colors, has_depth);
    }
    let Some(key) = Key::of(state, colors, has_depth) else {
        return block_in(state, colors, has_depth);
    };
    let slot = key.slot();
    let hit = SEEN.with_borrow(|seen| match &seen[slot] {
        Some((k, block)) if *k == key => Some(Arc::clone(block)),
        _ => None,
    });
    if hit.is_some() {
        return hit;
    }
    let block = block_in(state, colors, has_depth)?;
    SEEN.with_borrow_mut(|seen| seen[slot] = Some((key, Arc::clone(&block))));
    Some(block)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;
    use victory_vulkan::stream::Command;

    fn pick<T: Clone>(seed: &mut u64, of: &[T]) -> T {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        of[(*seed % of.len() as u64) as usize].clone()
    }

    #[test]
    fn a_remembered_block_is_the_built_one() {
        let _serial = crate::test_serial::lock();
        MEMO.force.store(1, Relaxed);
        let mesh = crate::pipeline::test_shader_with_hash("mesh", "00000000000000cc");
        let vertex = crate::pipeline::test_shader_with_hash("vertex", "00000000000000dd");
        let shaders: [crate::pipeline::draw_state::Shaders; 3] = [Arc::from([mesh.clone()]), Arc::from([mesh]), Arc::from([vertex])];
        let words = [0, 0xe5010504, 0x80000000, 0x6c0a_0a0a];
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut hits = 0;
        for _ in 0..40_000 {
            let colors = pick(&mut seed, &[1usize, 2, 3]);
            let has_depth = pick(&mut seed, &[false, true]);
            let state = State {
                bind: Some((Command::Barrier(Vec::new()), pick(&mut seed, &shaders))),
                topology: pick(&mut seed, &[None, Some(4), Some(17)]),
                stride: pick(&mut seed, &[None, Some(16)]),
                blend: pick(&mut seed, &[None, Some(words[1]), Some(words[2])]),
                blend_rest: pick(&mut seed, &[Arc::from([]), Arc::from([words[1]]), Arc::from([words[3], words[2]])]),
                writes: pick(&mut seed, &[Arc::from([]), Arc::from([0xfu8; 8]), Arc::from([7u8, 8])]),
                depth_stencil: pick(&mut seed, &[None, Some([0x2f1, 0, 0x01ffff00]), Some([0, 0, 0])]),
                blend_factor: pick(&mut seed, &[None, Some([0.5; 4])]),
                formats: pick(&mut seed, &[None, Some(Arc::new((vec![97, 13, 37], None))), Some(Arc::new((vec![13], Some(126))))]),
                ..State::default()
            };
            let before = Key::of(&state, colors, has_depth).map(|k| k.slot());
            hits += usize::from(before.is_some_and(|slot| SEEN.with_borrow(|s| s[slot].is_some())));
            let got = block(&state, colors, has_depth);
            assert_eq!(got, block_in(&state, colors, has_depth));
        }
        MEMO.force.store(0, Relaxed);
        assert!(hits > 1000, "the memo was hardly used: {hits}");
    }
}
