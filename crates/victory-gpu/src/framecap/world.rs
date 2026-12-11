//! `--capture world` and `--capture at:<s>`: latches that do not wait for the
//! lit milestone (`Latch::Lit`, 50-66 s into a load, past the hangs).
//!
//! The G-buffer pass is the render pass with four or more colour attachments
//! (`[43, 37, 37, 37, 83, 37]` at 2560x1440 in `world-warm2`). A frame is a
//! world frame once that pass has [`WORLD_MIN`] direct draws: `draw`, `draw_indexed`
//! and `draw_mesh` record their counts in the stream, so they are real geometry;
//! an indirect draw's argument buffer lives on the GPU (the culling kernels fill it,
//! `[INDIRECT AUDIT]` finds 2-5 % non-zero), so the stream cannot say it is
//! non-empty. `VICTORY_CAPTURE_WORLD_INDIRECT=1` counts indirect draws too.

use victory_vulkan::stream::Command;

use super::Frame;

/// Colour attachments that make a pass the G-buffer.
pub(crate) const GBUFFER_COLOURS: usize = 4;
/// Default draws a frame's G-buffer pass(es) must hold.
pub(crate) const WORLD_MIN: u64 = 50;

/// Draws into G-buffer passes, tallied as a frame's commands go by.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Gbuffer {
    pub direct: u64,
    pub indirect: u64,
    in_pass: bool,
}

impl Gbuffer {
    pub(crate) fn pass(&mut self, colours: usize) {
        self.in_pass = colours >= GBUFFER_COLOURS;
    }

    pub(crate) fn draw(&mut self, indirect: bool) {
        if self.in_pass {
            if indirect { self.indirect += 1 } else { self.direct += 1 }
        }
    }

    /// Whether the frame's G-buffer holds `min` draws (`any`: indirect ones count).
    pub(crate) fn is_world(&self, min: u64, any: bool) -> bool {
        self.direct + if any { self.indirect } else { 0 } >= min
    }
}

/// Whether `c` draws, and if so whether its arguments are on the GPU.
pub(crate) fn draw_kind(c: &Command) -> Option<bool> {
    Some(match c {
        Command::Draw { .. }
        | Command::DrawIndexed { .. }
        | Command::MultiDraw { .. }
        | Command::MultiDrawIndexed { .. }
        | Command::DrawMeshTasks { .. } => false,
        Command::DrawIndirect { .. }
        | Command::DrawIndexedIndirect { .. }
        | Command::DrawIndirectCount { .. }
        | Command::DrawIndexedIndirectCount { .. }
        | Command::DrawMeshTasksIndirect { .. }
        | Command::DrawMeshTasksIndirectCount { .. } => true,
        _ => return None,
    })
}

/// Seconds since the capture was armed (`at:<s>`).
pub(crate) fn elapsed() -> f64 {
    super::armed_at().elapsed().as_secs_f64()
}

/// `world`: why the frame is a world frame, or `None`. `VICTORY_CAPTURE_WORLD_SKIP=<k>` takes
/// the k-th world frame instead of the first: the first ones often hold the G-buffer draws of
/// pipelines still compiling (a flat green G-buffer, or a probed program not in it yet).
pub(crate) fn world_why(frame: &Frame, min: u64, any: bool) -> Option<String> {
    let g = &frame.gbuffer;
    (g.is_world(min, any) && past_skip()).then(|| {
        format!("world: {} direct + {} indirect draws in the G-buffer pass (min {min}{})", g.direct, g.indirect, if any { ", indirect counted" } else { "" })
    })
}

/// `at:<s>`: the first frame with work once `secs` have passed.
pub(crate) fn at_why(frame: &Frame, secs: f64, now: f64) -> Option<String> {
    (now >= secs && frame.work > 0).then(|| format!("at {secs} s (frame found at {now:.1} s, {} draws+dispatches)", frame.work))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Counts the G-buffer draws a `frame-dump.txt` excerpt holds: a `pass #` header with its `fmts=[..]`
    /// opens a pass; `Nx draw...` lines count N, `_indirect` ones as indirect.
    fn from_dump(text: &str) -> Frame {
        let mut g = Gbuffer::default();
        for line in text.lines() {
            let t = line.trim_start();
            if t.starts_with("pass #") {
                let fmts = t.split("fmts=[").nth(1).and_then(|s| s.split(']').next()).unwrap_or("");
                g.pass(fmts.split(',').filter(|s| !s.trim().is_empty()).count());
            } else if let Some((n, rest)) = t.split_once("x draw") {
                if let Ok(n) = n.parse::<u64>() {
                    let name = rest.split('(').next().unwrap_or("");
                    for _ in 0..n.min(1 << 20) {
                        g.draw(name.contains("indirect"));
                    }
                }
            }
        }
        Frame { gbuffer: g, work: g.direct + g.indirect, ..Default::default() }
    }

    // Trimmed from target/loop/world-warm2/frame-dump.txt (frame 7710: lit world, pass #6 has 257 draws).
    const WARM2: &str = "\
pass #4: target=0x20066c70800 128x128 fmts=[97] depth=None draws=1
  1x draw(3x1) param=+0 mesh:a+pixel:b topo=4
pass #6: target=0x20066c75800 2560x1440 fmts=[43, 37, 37, 37, 83, 37] depth=Some((130, None)) draws=257
  [INDIRECT AUDIT] draw_mesh_indirect nonzero=5/211 (2.4%)
  2x draw_mesh(44x1) param=+5191680 mesh:717e(MS_VS_TransformSkinD_NoDeform)+pixel:5da8(PS_VehicleLiveryOffOnlyDeferred_NoDeform)
  2x draw_mesh_indirect(1x1) param=+4163584 mesh:e87c(MS_VS_PedTransformPreSkinD_Packed)+pixel:8d18
  40x draw_mesh(1x1) param=+4226048 mesh:7bf7(MSNC_VS_TransformSkinD)+pixel:02d5(PS_DeferredTextured)
  25x draw_mesh_indirect(1x1) param=+4226048 mesh:7bf7(MSNC_VS_TransformSkinD)+pixel:02d5(PS_DeferredTextured)
pass #8: target=0x20066c75800 2560x1440 fmts=[43, 37, 83] depth=Some((130, None)) draws=141
  60x draw_indexed(36) param=+0 vertex:a+pixel:b
";

    // Trimmed from target/loop/world-rel-175-viewport/frame-dump.txt: a loading-style frame, small passes only.
    const REL175: &str = "\
pass #0: target=0x200605dc800 2560x1440 fmts=[83] depth=Some(130) draws=1
  1x draw(3x1) param=+0 vertex:a+pixel:b
pass #2: target=0x20025b00800 512x512 fmts=[43] depth=None draws=20
  20x draw(3x1) param=+0 vertex:a+pixel:b
pass #8: target=unknown 1024x4096 fmts=[] depth=Some(124) draws=7
  7x draw_indexed(36) param=+0 vertex:a
";

    #[test]
    fn a_world_dump_latches_and_a_loading_dump_does_not() {
        let _serial = crate::test_serial::lock();
        let w = from_dump(WARM2);
        assert_eq!((w.gbuffer.direct, w.gbuffer.indirect), (42, 27), "only the 6-colour pass counts; pass #8 has 3 colours");
        assert!(world_why(&w, 40, false).is_some());
        assert!(world_why(&w, 50, false).is_none(), "direct draws only: 42 < 50");
        assert!(world_why(&w, 50, true).unwrap().contains("indirect counted"));
        let l = from_dump(REL175);
        assert_eq!((l.gbuffer.direct, l.gbuffer.indirect), (0, 0));
        assert!(world_why(&l, 1, true).is_none());
    }

    #[test]
    fn at_waits_for_the_time_and_for_work() {
        let _serial = crate::test_serial::lock();
        let busy = Frame { work: 10, ..Default::default() };
        assert!(at_why(&busy, 30.0, 29.9).is_none());
        assert!(at_why(&busy, 30.0, 30.0).is_some());
        assert!(at_why(&Frame::default(), 30.0, 99.0).is_none(), "an empty frame is never taken");
    }

    #[test]
    fn draws_outside_a_gbuffer_pass_are_ignored() {
        let _serial = crate::test_serial::lock();
        let mut g = Gbuffer::default();
        g.draw(false);
        g.pass(6);
        g.draw(false);
        g.draw(true);
        g.pass(1);
        g.draw(false);
        assert_eq!((g.direct, g.indirect), (1, 1));
    }
}

/// Counts world frames against `VICTORY_CAPTURE_WORLD_SKIP` (default 0): true from the
/// (k+1)-th call on.
fn past_skip() -> bool {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEEN: AtomicU64 = AtomicU64::new(0);
    static SKIP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let skip = *SKIP.get_or_init(|| {
        std::env::var("VICTORY_CAPTURE_WORLD_SKIP").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    });
    SEEN.fetch_add(1, Ordering::Relaxed) >= skip
}
