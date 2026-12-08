//! Bottom-right shader precompilation status HUD badge wired into the existing
//! `victory_vulkan::overlay` (`OverlayDrawList::push_status_line`).
//!
//! Displays `"Precompiling {done} of {total} shaders | {pct}%"` while
//! background shader precompilation is active and incomplete (`done < total`),
//! falling back to `warm_book::warm_status` if present, and emitting zero
//! overlay quads (Rule 2) once complete or idle.

use victory_gpu::pipeline::precompile_status::{self, PrecompileSnapshot};
use victory_vulkan::overlay::{GlyphAtlas, OverlayDrawList};

/// Resolves the active bottom-right status badge text, or `None` when hidden.
pub fn select_status_label(precompile: PrecompileSnapshot, warm_line: &str) -> Option<String> {
    if let Some(label) = precompile.label() {
        return Some(label);
    }
    (!warm_line.is_empty()).then(|| warm_line.to_owned())
}

/// Returns the current bottom-right status badge text for this frame.
pub fn active_status_label() -> Option<String> {
    let precompile = precompile_status::snapshot();
    #[cfg(not(windows))]
    let warm_line = victory_gpu::pipeline::warm_book::warm_status().format_line();
    #[cfg(windows)]
    let warm_line = String::new();
    select_status_label(precompile, &warm_line)
}

/// Pushes the bottom-right shader precompilation status badge into `list` when
/// active. Emits zero quads when idle or complete (`done == total`).
pub fn render_status_badge(
    atlas: &GlyphAtlas,
    viewport: (u32, u32),
    list: &mut OverlayDrawList,
) {
    if let Some(label) = active_status_label() {
        list.push_status_line(atlas, viewport, &label);
    }
}

/// Renders a bottom-right status badge for an explicit `PrecompileSnapshot`
/// (used by unit tests without touching global state).
#[cfg(test)]
fn render_status_badge_with(
    atlas: &GlyphAtlas,
    viewport: (u32, u32),
    precompile: PrecompileSnapshot,
    warm_line: &str,
    list: &mut OverlayDrawList,
) {
    if let Some(label) = select_status_label(precompile, warm_line) {
        list.push_status_line(atlas, viewport, &label);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_gpu::pipeline::precompile_status::PrecompileStatus;

    #[test]
    fn select_status_label_prefers_precompile_and_hides_when_complete() {
        let active = PrecompileSnapshot {
            done: 243,
            total: 24_291,
            active: true,
        };
        assert_eq!(
            select_status_label(active, "Preparing shaders · 1 of 10").as_deref(),
            Some("Precompiling 243 of 24291 shaders | 1%")
        );

        let complete = PrecompileSnapshot {
            done: 24_291,
            total: 24_291,
            active: true,
        };
        assert_eq!(select_status_label(complete, ""), None);
        assert_eq!(
            select_status_label(complete, "Preparing shaders · 1 of 10").as_deref(),
            Some("Preparing shaders · 1 of 10")
        );
    }

    #[test]
    fn overlay_badge_renders_in_bottom_right_and_hides_at_completion() {
        let atlas = GlyphAtlas::build_default();
        let viewport = (1920, 1080);
        let status = PrecompileStatus::new();

        // Idle: zero quads (Rule 2).
        let mut idle_list = OverlayDrawList::new();
        render_status_badge_with(&atlas, viewport, status.snapshot(), "", &mut idle_list);
        assert!(idle_list.is_empty());

        // Active: emits background pill + glyph quads in the bottom-right quadrant.
        status.begin(24_291);
        status.advance(243);
        let mut active_list = OverlayDrawList::new();
        render_status_badge_with(&atlas, viewport, status.snapshot(), "", &mut active_list);
        assert!(
            active_list.quads.len() > 10,
            "expected pill + text quads, got {}",
            active_list.quads.len()
        );
        let bg = active_list.quads[0];
        assert!(
            bg.x > viewport.0 as f32 * 0.5,
            "badge x={} should be in right half of {}",
            bg.x,
            viewport.0
        );
        assert!(
            bg.y > viewport.1 as f32 * 0.8,
            "badge y={} should be near bottom of {}",
            bg.y,
            viewport.1
        );
        assert!(
            bg.x + bg.w <= viewport.0 as f32 && bg.y + bg.h <= viewport.1 as f32,
            "badge must stay inside viewport bounds"
        );

        // Complete: automatically hides (zero quads).
        status.advance(24_291 - 243);
        let mut done_list = OverlayDrawList::new();
        render_status_badge_with(&atlas, viewport, status.snapshot(), "", &mut done_list);
        assert!(done_list.is_empty());
    }
}
