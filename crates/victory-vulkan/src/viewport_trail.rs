//! Which viewport and scissor a pass inherits from the target before it.
//!
//! D3D12 keeps viewport and scissor across `OMSetRenderTargets` inside one
//! list, and the recorder replays what the title set last when a pass opens
//! (a viewport set *before* the targets is the common order). That also hands
//! the title's state for a small target (a 512x512 wind-ripple pass) to the
//! full-screen pass after it when the title stated nothing in between: the
//! tiled-lighting pass maps its whole tile grid over clip space, so the
//! lit target held content in a 517x517 square (b13).
//!
//! The rule (`VICTORY_VIEWPORT_INHERIT`): a viewport or scissor is carried
//! into a pass of *another size* only when the title stated it after the last
//! draw (so it was meant for the pass about to open); one a draw already used
//! belongs to the old target and the new pass gets its own full area. Passes
//! of the same size inherit as always. `1` = always inherit (old), `0` = never.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Auto,
    Always,
    Never,
}

impl Policy {
    pub fn from_env() -> Policy {
        static P: std::sync::OnceLock<Policy> = std::sync::OnceLock::new();
        *P.get_or_init(|| match std::env::var("VICTORY_VIEWPORT_INHERIT").as_deref() {
            Ok("1" | "always") => Policy::Always,
            Ok("0" | "never") => Policy::Never,
            _ => Policy::Auto,
        })
    }
}

/// What a pass opening does with the state in force.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Verdict {
    /// Put the title's last viewport back over the pass's own area.
    pub viewport: bool,
    /// Put the title's last scissor back.
    pub scissor: bool,
    /// The extent of the pass whose state was carried (or dropped) when it differs.
    pub other_extent: Option<(u32, u32)>,
}

#[derive(Clone, Debug)]
pub struct Trail {
    policy: Policy,
    extent: Option<(u32, u32)>,
    viewport: Option<vk::Viewport>,
    scissor: Option<vk::Rect2D>,
    viewport_fresh: bool,
    scissor_fresh: bool,
}

pub static DEFAULTED: AtomicU64 = AtomicU64::new(0);
pub static INHERITED_OTHER: AtomicU64 = AtomicU64::new(0);

impl Trail {
    pub fn new(policy: Policy) -> Trail {
        Trail { policy, extent: None, viewport: None, scissor: None, viewport_fresh: false, scissor_fresh: false }
    }
    pub fn set_viewport(&mut self, v: &[vk::Viewport]) {
        if let Some(v) = v.first() {
            self.viewport = Some(*v);
            self.viewport_fresh = true;
        }
    }
    pub fn set_scissor(&mut self, s: &[vk::Rect2D]) {
        if let Some(s) = s.first() {
            self.scissor = Some(*s);
            self.scissor_fresh = true;
        }
    }
    /// A draw used whatever is in force.
    pub fn draw(&mut self) {
        self.viewport_fresh = false;
        self.scissor_fresh = false;
    }
    /// A title pass of `extent` opens; the state the title never stated for it is dropped.
    pub fn begin(&mut self, extent: (u32, u32)) -> Verdict {
        let before = self.extent.replace(extent);
        let differs = before.is_some_and(|b| b != extent);
        let keep = |fresh: bool| match self.policy {
            Policy::Always => true,
            Policy::Never => false,
            Policy::Auto => fresh || !differs,
        };
        let mut v = Verdict { viewport: false, scissor: false, other_extent: before.filter(|_| differs) };
        if self.viewport.is_some() {
            v.viewport = keep(self.viewport_fresh);
            if !v.viewport {
                self.viewport = None;
                DEFAULTED.fetch_add(1, Relaxed);
            } else if differs && !self.viewport_fresh {
                INHERITED_OTHER.fetch_add(1, Relaxed);
            }
        }
        if self.scissor.is_some() {
            v.scissor = keep(self.scissor_fresh);
            if !v.scissor {
                self.scissor = None;
                DEFAULTED.fetch_add(1, Relaxed);
            }
        }
        v
    }
    /// The viewport in force for a draw of a pass of `extent`: `(x, y, w, h)` and where it came from.
    pub fn effective(&self, extent: (u32, u32)) -> ([f32; 4], &'static str) {
        match self.viewport {
            None => ([0.0, 0.0, extent.0 as f32, extent.1 as f32], "default"),
            Some(v) => ([v.x, v.y + v.height, v.width, -v.height], if self.viewport_fresh { "set" } else { "kept" }),
        }
    }
    pub fn effective_scissor(&self, extent: (u32, u32)) -> [i32; 4] {
        match self.scissor {
            None => [0, 0, extent.0 as i32, extent.1 as i32],
            Some(s) => [s.offset.x, s.offset.y, s.extent.width as i32, s.extent.height as i32],
        }
    }
}

/// `viewport inherited from another target`: said (throttled) when a kept viewport is smaller than the pass.
pub fn warn_if_small(trail: &Trail, extent: (u32, u32), other: Option<(u32, u32)>) {
    let (rect, _) = trail.effective(extent);
    let Some(other) = other else { return };
    if trail.viewport.is_some() && (rect[2] < extent.0 as f32 || rect[3] < extent.1 as f32) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::warn!(?rect, ?extent, previous_target = ?other, n,
                "viewport inherited from another target: the pass is larger than the viewport the title set for the one before it");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vp(w: f32, h: f32) -> [vk::Viewport; 1] {
        [vk::Viewport { x: 0.0, y: h, width: w, height: -h, min_depth: 0.0, max_depth: 1.0 }]
    }
    fn sc(w: u32, h: u32) -> [vk::Rect2D; 1] {
        [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } }]
    }

    /// ripple pass (512) states and uses a viewport; the lit pass (2560x1440) states none.
    fn ripple_then_lit(policy: Policy) -> (Verdict, Trail) {
        let mut t = Trail::new(policy);
        t.set_viewport(&vp(512.0, 512.0));
        t.set_scissor(&sc(512, 512));
        assert_eq!(t.begin((512, 512)), Verdict { viewport: true, scissor: true, other_extent: None });
        t.draw();
        let v = t.begin((2560, 1440));
        (v, t)
    }

    #[test]
    fn a_state_a_draw_used_is_not_carried_to_a_bigger_target() {
        let (v, t) = ripple_then_lit(Policy::Auto);
        assert!(!v.viewport && !v.scissor);
        assert_eq!(v.other_extent, Some((512, 512)));
        assert_eq!(t.effective((2560, 1440)), ([0.0, 0.0, 2560.0, 1440.0], "default"));
        assert_eq!(t.effective_scissor((2560, 1440)), [0, 0, 2560, 1440]);
    }

    #[test]
    fn the_old_rule_keeps_the_square() {
        let (v, t) = ripple_then_lit(Policy::Always);
        assert!(v.viewport && v.scissor);
        assert_eq!(t.effective((2560, 1440)).0, [0.0, 0.0, 512.0, 512.0]);
    }

    #[test]
    fn a_viewport_set_before_the_targets_is_kept() {
        let mut t = Trail::new(Policy::Auto);
        t.begin((512, 512));
        t.draw();
        t.set_viewport(&vp(2560.0, 1440.0));
        assert!(t.begin((2560, 1440)).viewport);
    }

    #[test]
    fn a_same_size_pass_inherits() {
        let mut t = Trail::new(Policy::Auto);
        t.set_viewport(&vp(1280.0, 720.0));
        t.begin((2560, 1440));
        t.draw();
        assert!(t.begin((2560, 1440)).viewport);
    }

    /// b14 passes #34..#38: five 512x512 passes, each states the full-atlas viewport and a different
    /// scissor before its draws (viewport and scissor set before or after the targets): every one keeps both.
    #[test]
    fn atlas_passes_with_a_full_viewport_and_tile_scissors_keep_both() {
        let mut t = Trail::new(Policy::Auto);
        t.begin((2048, 2048));
        t.draw();
        for tile in [(0, 0, 256, 512), (256, 0, 256, 512), (0, 256, 512, 256)] {
            t.set_viewport(&vp(512.0, 512.0));
            t.set_scissor(&sc(tile.2, tile.3));
            let v = t.begin((512, 512));
            assert!(v.viewport && v.scissor, "tile {tile:?}");
            assert_eq!(t.effective((512, 512)).0, [0.0, 0.0, 512.0, 512.0]);
            t.draw();
            t.draw();
        }
    }

    /// Sub-viewports stated between the draws of one pass, then a same-size pass that states nothing.
    #[test]
    fn sub_viewports_in_one_pass_carry_to_the_next_same_size_pass() {
        let mut t = Trail::new(Policy::Auto);
        t.begin((1024, 4096));
        for _ in 0..4 {
            t.set_viewport(&vp(1024.0, 1024.0));
            t.draw();
        }
        assert!(t.begin((1024, 4096)).viewport);
    }

    #[test]
    fn never_drops_even_a_fresh_one() {
        let mut t = Trail::new(Policy::Never);
        t.set_viewport(&vp(64.0, 64.0));
        assert!(!t.begin((64, 64)).viewport);
    }
}
