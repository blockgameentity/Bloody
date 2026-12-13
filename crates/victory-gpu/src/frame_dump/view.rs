//! The viewport and scissor each pass really had, for the frame dump's pass header
//! (`viewport=0,0 2560x1440 (default) scissor=0,0 2560x1440`), and a flag on a pass
//! that inherited a viewport smaller than itself from a pass of another size
//! (`INHERITED-FROM-OTHER-TARGET`, see `victory_vulkan::viewport_trail`).

use victory_vulkan::viewport_trail::Trail;

use super::FrameState;

/// `viewport=x,y WxH (set|kept|default) scissor=x,y WxH`.
pub(super) fn view_note(trail: &Trail, extent: (u32, u32), other: Option<(u32, u32)>) -> String {
    let (v, src) = trail.effective(extent);
    let s = trail.effective_scissor(extent);
    let small = v[2] < extent.0 as f32 || v[3] < extent.1 as f32;
    let flag = if src == "kept" && small && other.is_some() { " INHERITED-FROM-OTHER-TARGET" } else { "" };
    format!(" viewport={},{} {}x{} ({src}) scissor={},{} {}x{}{flag}", v[0], v[1], v[2], v[3], s[0], s[1], s[2], s[3])
}

/// A viewport or scissor stated before the pass's first draw is the pass's.
pub(super) fn refresh_view(st: &mut FrameState, trail: &Trail) {
    if let Some(p) = st.passes.last_mut()
        && p.draws.is_empty()
    {
        p.view = view_note(trail, p.extent, None);
    }
}
