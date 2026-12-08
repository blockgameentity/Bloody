//! Step 10 UX polish primitives: toasts, 120-frame frame-time sparkline,
//! live setting A/B measurement (20s before vs 20s after), `F12` screenshot
//! pathing, and first-run welcome panel.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use victory_vulkan::overlay::{ButtonGlyph, Color, GlyphAtlas, OverlayDrawList, ui_scale};

/// Stick deadzone so idle analog drift never flips prompts back to Gamepad.
pub const STICK_DEADZONE: f32 = 0.25;
/// Trigger deadzone for gamepad activity detection.
pub const TRIGGER_DEADZONE: f32 = 0.15;

/// Active input device driving real-time controller <-> keyboard prompt glyphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ActiveInputDevice {
    Keyboard = 0,
    Gamepad = 1,
}

static ACTIVE_INPUT: AtomicU8 = AtomicU8::new(ActiveInputDevice::Keyboard as u8);

/// Returns the currently active input device (lock-free).
pub fn active_input_device() -> ActiveInputDevice {
    if ACTIVE_INPUT.load(Relaxed) == ActiveInputDevice::Gamepad as u8 {
        ActiveInputDevice::Gamepad
    } else {
        ActiveInputDevice::Keyboard
    }
}

/// Switches active prompts immediately to [`ActiveInputDevice::Keyboard`].
pub fn note_keyboard_activity() {
    ACTIVE_INPUT.store(ActiveInputDevice::Keyboard as u8, Relaxed);
}

/// Switches active prompts to [`ActiveInputDevice::Gamepad`] if any button is
/// pressed or any stick/trigger exceeds its deadzone (filtering drift).
pub fn note_gamepad_activity(
    buttons: u32,
    left: (f32, f32),
    right: (f32, f32),
    lt: f32,
    rt: f32,
) -> bool {
    let active = buttons != 0
        || left.0.abs() > STICK_DEADZONE
        || left.1.abs() > STICK_DEADZONE
        || right.0.abs() > STICK_DEADZONE
        || right.1.abs() > STICK_DEADZONE
        || lt > TRIGGER_DEADZONE
        || rt > TRIGGER_DEADZONE;
    if active {
        ACTIVE_INPUT.store(ActiveInputDevice::Gamepad as u8, Relaxed);
    }
    active
}

/// Returns dynamic menu footer prompts for the active input device.
pub fn menu_footer_prompts(device: ActiveInputDevice) -> [(ButtonGlyph, &'static str); 4] {
    match device {
        ActiveInputDevice::Gamepad => [
            (ButtonGlyph::A, "Select"),
            (ButtonGlyph::B, "Back"),
            (ButtonGlyph::DpadUp, "Navigate"),
            (ButtonGlyph::Menu, "Close"),
        ],
        ActiveInputDevice::Keyboard => [
            (ButtonGlyph::Key("ENTER"), "Select"),
            (ButtonGlyph::Key("ESC"), "Back"),
            (ButtonGlyph::Key("ARROWS"), "Navigate"),
            (ButtonGlyph::Key("O"), "Close"),
        ],
    }
}

/// Maximum simultaneous toasts displayed in the top-right corner.
pub const MAX_TOASTS: usize = 3;
/// Auto-expiry duration for each toast notification.
pub const TOAST_TTL: Duration = Duration::from_secs(4);
/// Frame-time sparkline capacity (120 frames).
pub const SPARKLINE_LEN: usize = 120;
/// Window length for "Measure this setting" (20s before vs 20s after).
pub const MEASURE_WINDOW: Duration = Duration::from_secs(20);

/// Top-right auto-expiring toast queue (max 3 visible, 4 s TTL).
#[derive(Debug, Default)]
pub struct ToastQueue {
    items: VecDeque<(String, Instant)>,
}

impl ToastQueue {
    pub fn push(&mut self, message: impl Into<String>, now: Instant) {
        self.prune(now);
        self.items.push_back((message.into(), now));
        while self.items.len() > MAX_TOASTS {
            self.items.pop_front();
        }
    }

    pub fn prune(&mut self, now: Instant) {
        while self
            .items
            .front()
            .is_some_and(|(_, at)| now.saturating_duration_since(*at) >= TOAST_TTL)
        {
            self.items.pop_front();
        }
    }

    #[cfg(test)]
    pub fn is_empty(&mut self, now: Instant) -> bool {
        self.prune(now);
        self.items.is_empty()
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn render(
        &mut self,
        atlas: &GlyphAtlas,
        viewport: (u32, u32),
        now: Instant,
        list: &mut OverlayDrawList,
    ) {
        self.prune(now);
        if self.items.is_empty() || viewport.0 == 0 || viewport.1 == 0 {
            return;
        }
        let scale = ui_scale(viewport);
        let margin = 20.0 * scale;
        let pad_x = 14.0 * scale;
        let pad_y = 8.0 * scale;
        let row_h = (atlas.line_height * scale * 0.85 + pad_y * 2.0).round();
        let mut y = margin;
        for (msg, _) in &self.items {
            let tw = atlas.measure_width(msg, scale * 0.85);
            let w = (tw + pad_x * 2.0).min(viewport.0 as f32 - margin * 2.0);
            let x = (viewport.0 as f32 - w - margin).max(margin);
            list.push_rect(atlas, x, y, w, row_h, Color::TOAST_BG);
            list.push_rect(atlas, x, y, 3.0 * scale, row_h, Color::ACCENT);
            list.push_text(atlas, x + pad_x, y + pad_y, scale * 0.85, Color::TEXT, msg);
            y += row_h + 8.0 * scale;
        }
    }
}

/// 120-frame frame-time sparkline drawn with overlay quads when toggled on.
#[derive(Debug, Default)]
pub struct Sparkline {
    pub enabled: bool,
    samples: VecDeque<f32>,
}

impl Sparkline {
    pub fn push(&mut self, dt_ms: f32) {
        if !dt_ms.is_finite() || dt_ms <= 0.0 {
            return;
        }
        if self.samples.len() >= SPARKLINE_LEN {
            self.samples.pop_front();
        }
        self.samples.push_back(dt_ms);
    }

    pub fn p50_p99(&self) -> Option<(f32, f32)> {
        percentiles(self.samples.iter().copied())
    }

    pub fn render(&self, atlas: &GlyphAtlas, viewport: (u32, u32), list: &mut OverlayDrawList) {
        if !self.enabled || self.samples.is_empty() || viewport.0 == 0 || viewport.1 == 0 {
            return;
        }
        let scale = ui_scale(viewport);
        let margin = 20.0 * scale;
        let bar_w = (2.0 * scale).max(1.0);
        let graph_w = SPARKLINE_LEN as f32 * bar_w;
        let graph_h = (52.0 * scale).round();
        let header_h = (22.0 * scale).round();
        let pad = 8.0 * scale;
        let box_w = graph_w + pad * 2.0;
        let box_h = graph_h + header_h + pad * 2.0;
        let x = (viewport.0 as f32 - box_w - margin).max(margin);
        let y = (viewport.1 as f32 - box_h - margin - 46.0 * scale).max(margin);

        list.push_rect(atlas, x, y, box_w, box_h, Color::PANEL_BG);
        if let Some((p50, p99)) = self.p50_p99() {
            let fps = if p50 > 0.0 { 1000.0 / p50 } else { 0.0 };
            let label = format!("{fps:.0} FPS  p50 {p50:.1}ms  p99 {p99:.1}ms");
            list.push_text(atlas, x + pad, y + 4.0 * scale, scale * 0.72, Color::TEXT, &label);
        }
        let base_y = y + pad + header_h + graph_h;
        let max_ms = 33.3f32;
        for (i, &ms) in self.samples.iter().enumerate() {
            let frac = (ms / max_ms).clamp(0.05, 1.0);
            let h = (frac * graph_h).round();
            let col = if ms <= 8.5 {
                Color::rgba(0.24, 0.82, 0.42, 0.92)
            } else if ms <= 16.8 {
                Color::rgba(0.95, 0.78, 0.22, 0.92)
            } else {
                Color::ACCENT
            };
            list.push_rect(atlas, x + pad + i as f32 * bar_w, base_y - h, (bar_w - 0.5).max(1.0), h, col);
        }
    }
}

/// "Measure this setting": compares 20 s of frame times before a live setting
/// change against up to 20 s after, formatting a concise delta for the help line.
#[derive(Debug, Default)]
pub struct SettingMeasure {
    recent: VecDeque<(Instant, f32)>,
    active: Option<ActiveMeasure>,
}

#[derive(Debug)]
struct ActiveMeasure {
    label: String,
    started: Instant,
    before_p50: f32,
    before_p99: f32,
    after: Vec<f32>,
}

impl SettingMeasure {
    pub fn record(&mut self, dt_ms: f32, now: Instant) {
        if !dt_ms.is_finite() || dt_ms <= 0.0 {
            return;
        }
        self.recent.push_back((now, dt_ms));
        while self
            .recent
            .front()
            .is_some_and(|(t, _)| now.saturating_duration_since(*t) > MEASURE_WINDOW)
        {
            self.recent.pop_front();
        }
        if let Some(m) = self.active.as_mut() {
            if now.saturating_duration_since(m.started) <= MEASURE_WINDOW {
                m.after.push(dt_ms);
            }
        }
    }

    pub fn begin(&mut self, label: impl Into<String>, now: Instant) {
        let (before_p50, before_p99) =
            percentiles(self.recent.iter().map(|&(_, ms)| ms)).unwrap_or((0.0, 0.0));
        self.active = Some(ActiveMeasure {
            label: label.into(),
            started: now,
            before_p50,
            before_p99,
            after: Vec::with_capacity(512),
        });
    }

    pub fn status_line(&self, now: Instant) -> Option<String> {
        let m = self.active.as_ref()?;
        let elapsed = now.saturating_duration_since(m.started).as_secs().min(20);
        let (after_p50, after_p99) = percentiles(m.after.iter().copied())?;
        let d50 = after_p50 - m.before_p50;
        let d99 = after_p99 - m.before_p99;
        Some(format!(
            "Measure {} ({elapsed}s/20s): p50 {:.1}->{:.1}ms ({:+.1}) p99 {:.1}->{:.1}ms ({:+.1})",
            m.label, m.before_p50, after_p50, d50, m.before_p99, after_p99, d99
        ))
    }
}

/// Optional first-run welcome overlay (shown when `VICTORY_FIRST_RUN=1` and
/// `<data>/first_run_done` does not yet exist).
#[derive(Debug)]
pub struct FirstRunScreen {
    marker: PathBuf,
    pub visible: bool,
}

impl FirstRunScreen {
    pub fn open(data_dir: &Path) -> Self {
        let marker = data_dir.join("first_run_done");
        let requested = std::env::var("VICTORY_FIRST_RUN").as_deref() == Ok("1");
        let visible = requested && !marker.exists();
        Self { marker, visible }
    }

    pub fn dismiss(&mut self) {
        self.visible = false;
        if let Some(parent) = self.marker.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(&self.marker, b"1\n");
    }

    pub fn render(&self, atlas: &GlyphAtlas, viewport: (u32, u32), list: &mut OverlayDrawList) {
        if !self.visible || viewport.0 == 0 || viewport.1 == 0 {
            return;
        }
        let scale = ui_scale(viewport);
        let w = (560.0 * scale).min(viewport.0 as f32 - 64.0 * scale);
        let h = (220.0 * scale).round();
        let x = ((viewport.0 as f32 - w) * 0.5).max(16.0);
        let y = ((viewport.1 as f32 - h) * 0.5).max(16.0);
        list.push_rect(atlas, x, y, w, h, Color::PANEL_BG);
        list.push_rect(atlas, x, y, w, 3.0 * scale, Color::ACCENT);
        list.push_text(atlas, x + 24.0 * scale, y + 20.0 * scale, scale * 1.1, Color::TEXT, "WELCOME TO BLOODY");
        list.push_text(
            atlas,
            x + 24.0 * scale,
            y + 68.0 * scale,
            scale * 0.85,
            Color::MUTED,
            "Open PC Settings from the Title Screen or Pause Menu (Esc / Menu).",
        );
        list.push_text(
            atlas,
            x + 24.0 * scale,
            y + 102.0 * scale,
            scale * 0.85,
            Color::MUTED,
            "Press F12 to save a screenshot. Gamepads work plug-and-play.",
        );
        let bx = x + 24.0 * scale;
        let by = y + h - 54.0 * scale;
        let glyph = match active_input_device() {
            ActiveInputDevice::Gamepad => ButtonGlyph::A,
            ActiveInputDevice::Keyboard => ButtonGlyph::Key("ENTER"),
        };
        let bw = list.push_button(atlas, bx, by, scale * 0.9, glyph);
        list.push_text(atlas, bx + bw + 10.0 * scale, by + 2.0 * scale, scale * 0.85, Color::TEXT, "Continue");
    }
}

/// Builds `<data_dir>/screenshots/victory-<epoch_ms>.png` and ensures the directory exists.
pub fn screenshot_output_path(data_dir: &Path) -> std::io::Result<PathBuf> {
    let dir = data_dir.join("screenshots");
    std::fs::create_dir_all(&dir)?;
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    Ok(dir.join(format!("victory-{ms}.png")))
}

fn percentiles(iter: impl Iterator<Item = f32>) -> Option<(f32, f32)> {
    let mut vals: Vec<f32> = iter.filter(|v| v.is_finite() && *v > 0.0).collect();
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f32::total_cmp);
    let p50 = vals[vals.len() / 2];
    let p99 = vals[(vals.len() * 99 / 100).min(vals.len() - 1)];
    Some((p50, p99))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toast_queue_caps_at_three_and_expires_after_four_seconds() {
        let t0 = Instant::now();
        let mut q = ToastQueue::default();
        for i in 0..5 {
            q.push(format!("toast {i}"), t0);
        }
        assert_eq!(q.len(), MAX_TOASTS);
        assert!(!q.is_empty(t0 + Duration::from_secs(3)));
        assert!(q.is_empty(t0 + TOAST_TTL));
    }

    #[test]
    fn sparkline_tracks_120_frames_and_computes_percentiles() {
        let mut s = Sparkline { enabled: true, ..Default::default() };
        for i in 1..=150 {
            s.push(i as f32 * 0.1);
        }
        let (p50, p99) = s.p50_p99().expect("percentiles");
        assert!(p50 > 8.0 && p99 >= p50);
        let atlas = GlyphAtlas::build_default();
        let mut list = OverlayDrawList::new();
        s.render(&atlas, (1920, 1080), &mut list);
        assert!(!list.is_empty());
    }

    #[test]
    fn setting_measure_reports_before_vs_after_delta() {
        let t0 = Instant::now();
        let mut m = SettingMeasure::default();
        for i in 0..10 {
            m.record(16.0, t0 + Duration::from_millis(i * 100));
        }
        let t1 = t0 + Duration::from_secs(2);
        m.begin("V-Sync", t1);
        for i in 0..10 {
            m.record(8.0, t1 + Duration::from_millis(i * 100));
        }
        let line = m.status_line(t1 + Duration::from_secs(1)).expect("line");
        assert!(line.contains("V-Sync") && line.contains("-8.0"), "{line}");
    }

    #[test]
    fn screenshot_path_creates_directory_and_first_run_dismisses() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = screenshot_output_path(dir.path()).expect("path");
        assert!(path.parent().unwrap().is_dir());
        assert_eq!(path.extension().and_then(|e| e.to_str()), Some("png"));
        let mut fr = FirstRunScreen {
            marker: dir.path().join("first_run_done"),
            visible: true,
        };
        fr.dismiss();
        assert!(!fr.visible && fr.marker.exists());
    }

    #[test]
    fn active_input_switches_instantly_and_filters_stick_drift() {
        note_keyboard_activity();
        assert_eq!(active_input_device(), ActiveInputDevice::Keyboard);
        assert_eq!(
            menu_footer_prompts(active_input_device())[0].0,
            ButtonGlyph::Key("ENTER")
        );

        // Stick drift below deadzone must NOT flip back to Gamepad.
        assert!(!note_gamepad_activity(0, (0.10, -0.18), (0.05, 0.0), 0.05, 0.0));
        assert_eq!(active_input_device(), ActiveInputDevice::Keyboard);

        // Real stick tilt or button press flips immediately to Gamepad.
        assert!(note_gamepad_activity(0, (0.65, 0.0), (0.0, 0.0), 0.0, 0.0));
        assert_eq!(active_input_device(), ActiveInputDevice::Gamepad);
        assert_eq!(menu_footer_prompts(active_input_device())[0].0, ButtonGlyph::A);

        // Any keyboard activity flips immediately back to Keyboard.
        note_keyboard_activity();
        assert_eq!(active_input_device(), ActiveInputDevice::Keyboard);
    }
}
