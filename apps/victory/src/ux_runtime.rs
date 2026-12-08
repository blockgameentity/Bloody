//! Step 3 UX runtime: wires `victory-settings` (`SettingsStore`, `FileWatcher`,
//! `MenuController`), `victory-vulkan::overlay` (`OverlayProvider`), A5 audio
//! controls (`victory-hle::linux::audio_out`), `WarmStatus` / `note_frame_ms`,
//! and Step 10 polish (`ux_polish`) into `apps/victory/src/windowed.rs`.

use std::collections::HashSet;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_settings::{
    Capabilities, FileWatcher, MenuAction, MenuController, MenuKey, RowKind, SettingsStore,
    open_folder,
};
use victory_vulkan::overlay::{
    GlyphAtlas, MenuPanel, MenuRowView as OverlayRow, OverlayDrawList, install_provider,
};
use victory_vulkan::presenter::Presenter;

use crate::keybinds_ui::KeybindsUi;
use crate::ux_polish::{
    FirstRunScreen, SettingMeasure, Sparkline, ToastQueue, active_input_device,
    menu_footer_prompts, note_gamepad_activity, note_keyboard_activity, screenshot_output_path,
};

// Virtual-key codes emitted by `victory_window::title::Shared::held_keys`.
const VK_RETURN: u8 = 0x0D;
const VK_ESCAPE: u8 = 0x1B;
const VK_LEFT: u8 = 0x25;
const VK_UP: u8 = 0x26;
const VK_RIGHT: u8 = 0x27;
const VK_DOWN: u8 = 0x28;
const VK_F1: u8 = 0x70;
const VK_F2: u8 = 0x71;
const VK_F12: u8 = 0x7B;

// GameInput button bitmasks for pad menu navigation & View+Menu chord.
const PAD_MENU: u32 = 1 << 2;
const PAD_VIEW: u32 = 1 << 3;
const PAD_A: u32 = 1 << 4;
const PAD_B: u32 = 1 << 5;
const PAD_DPAD_UP: u32 = 1 << 8;
const PAD_DPAD_DOWN: u32 = 1 << 9;
const PAD_DPAD_LEFT: u32 = 1 << 10;
const PAD_DPAD_RIGHT: u32 = 1 << 11;

struct State {
    store: Arc<SettingsStore>,
    watcher: FileWatcher,
    menu: MenuController,
    toasts: ToastQueue,
    sparkline: Sparkline,
    measure: SettingMeasure,
    first_run: FirstRunScreen,
    keybinds: KeybindsUi,
    pressed_mask: u32,
    first_frame_cleared: bool,
    last_watch_poll: Instant,
    prev_keys: HashSet<u8>,
    prev_pad_buttons: u32,
    prev_pad_count: usize,
}

static RUNTIME: OnceLock<Arc<Mutex<State>>> = OnceLock::new();

/// Initializes `SettingsStore`, `FileWatcher`, `MenuController`, and installs
/// the zero-overhead `victory_vulkan::overlay` provider. Safe to call once on
/// windowed startup.
pub fn init() {
    let Ok(store) = SettingsStore::open_default(Capabilities::default()) else {
        tracing::warn!("victory-settings store unavailable; overlay menu disabled");
        return;
    };
    let store = Arc::new(store);
    let snap = store.snapshot();
    victory_gpu::pipeline::set_vignette_enabled(snap.value("VICTORY_VIGNETTE") != Some("off"));
    let now = Instant::now();
    let mut toasts = ToastQueue::default();
    if let Some(msg) = snap.startup_toast.as_deref() {
        toasts.push(msg, now);
    }
    let watcher = FileWatcher::new(&store, Duration::from_millis(500));
    let first_run = FirstRunScreen::open(store.folder());
    let keybinds = KeybindsUi::open(store.folder());
    let menu = MenuController::new(snap.startup_toast.clone());
    let state = Arc::new(Mutex::new(State {
        store,
        watcher,
        menu,
        toasts,
        sparkline: Sparkline::default(),
        measure: SettingMeasure::default(),
        first_run,
        keybinds,
        pressed_mask: 0,
        first_frame_cleared: false,
        last_watch_poll: now,
        prev_keys: HashSet::new(),
        prev_pad_buttons: 0,
        prev_pad_count: 0,
    }));
    if RUNTIME.set(Arc::clone(&state)).is_ok() {
        let render_state = Arc::clone(&state);
        install_provider(Some(Arc::new(move |atlas, viewport| {
            render_overlay(&render_state, atlas, viewport)
        })));
    }
}

/// Updates the detected Xbox / PlayStation controller style from the active gamepad name.
pub fn note_connected_pad(name: Option<&str>) {
    if let Some(rt) = RUNTIME.get() {
        rt.lock().keybinds.note_pad_name(name);
    }
}

/// Per-frame hook called from `WindowSink::present` with frame delta, current
/// keyboard state, and gamepad count/buttons/axes.
pub fn on_frame(
    presenter: &mut Presenter,
    dt_ms: f64,
    held_keys: &[(u32, u8)],
    pad_count: usize,
    pad_buttons: u32,
    pad_left: (f32, f32),
    pad_right: (f32, f32),
    pad_triggers: (f32, f32),
) {
    // Feed rolling 1s p99 budget for in-process shader warm-up pacing (Step 5).
    victory_gpu::pipeline::async_make::note_frame_ms(dt_ms);

    // Real-time controller <-> keyboard prompt glyph switching (with deadzone).
    if !held_keys.is_empty() {
        note_keyboard_activity();
    }
    note_gamepad_activity(pad_buttons, pad_left, pad_right, pad_triggers.0, pad_triggers.1);

    let Some(rt) = RUNTIME.get() else {
        return;
    };
    let now = Instant::now();
    let mut s = rt.lock();

    if !s.first_frame_cleared {
        s.first_frame_cleared = true;
        if let Err(err) = s.store.clear_pending() {
            tracing::warn!(%err, "failed to clear pending crash-revert marker");
        }
    }

    s.sparkline.push(dt_ms as f32);
    s.measure.record(dt_ms as f32, now);

    let store = Arc::clone(&s.store);
    // Poll `victory.toml` for external edits.
    if now.saturating_duration_since(s.last_watch_poll) >= Duration::from_millis(500) {
        s.last_watch_poll = now;
        if let Ok(true) = s.watcher.poll(&store, now) {
            let reloaded = store.snapshot();
            victory_gpu::pipeline::set_vignette_enabled(
                reloaded.value("VICTORY_VIGNETTE") != Some("off"),
            );
            s.toasts.push("Reloaded victory.toml", now);
        }
    }

    // Detect controller disconnect transitions (Step 10 toast).
    if pad_count < s.prev_pad_count {
        s.toasts.push("Controller disconnected", now);
    }
    s.prev_pad_count = pad_count;

    // Edge-trigger keyboard keys and track live pressed gamepad bits + triggers.
    let current_keys: HashSet<u8> = held_keys.iter().map(|&(_, vk)| vk).collect();
    let prev_keys = std::mem::replace(&mut s.prev_keys, current_keys.clone());
    let newly_pressed = |vk: u8| current_keys.contains(&vk) && !prev_keys.contains(&vk);
    let mut newly_pressed_vks: Vec<u8> = current_keys
        .iter()
        .copied()
        .filter(|vk| !prev_keys.contains(vk))
        .collect();
    newly_pressed_vks.sort_unstable();
    let live_mask = pad_buttons
        | if pad_triggers.0 > 0.15 { 0x0400 } else { 0 }
        | if pad_triggers.1 > 0.15 { 0x0800 } else { 0 };
    s.pressed_mask = live_mask;

    if newly_pressed(VK_F2) {
        s.sparkline.enabled = !s.sparkline.enabled;
    }
    if newly_pressed(VK_F12) {
        match screenshot_output_path(store.folder()) {
            Ok(path) => {
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("screenshot.png");
                s.toasts.push(format!("Screenshot path ready: {name}"), now);
            }
            Err(err) => s.toasts.push(format!("Screenshot failed: {err}"), now),
        }
    }

    // Dismiss first-run welcome screen on Enter / A / Esc.
    let pad_new = pad_buttons & !s.prev_pad_buttons;
    if s.first_run.visible {
        if newly_pressed(VK_RETURN) || newly_pressed(VK_ESCAPE) || pad_new & (PAD_A | PAD_B) != 0 {
            s.first_run.dismiss();
        }
        s.prev_pad_buttons = pad_buttons;
        return;
    }

    // View + Menu 1s gamepad chord toggles the settings menu.
    if s.menu.update_gamepad_chord(
        pad_buttons & PAD_VIEW != 0,
        pad_buttons & PAD_MENU != 0,
        now,
    ) {
        victory_gpu::SETTINGS_MENU_OPEN.store(s.menu.is_open(), Relaxed);
    }

    let mut logical_keys = Vec::new();
    if newly_pressed(VK_F1) {
        s.keybinds.open = false;
        s.keybinds.listening = false;
        logical_keys.push(MenuKey::ToggleF1);
    } else if s.menu.is_open() && s.keybinds.open {
        let mut kb = std::mem::replace(&mut s.keybinds, KeybindsUi::open(store.folder()));
        let mut toasts = std::mem::take(&mut s.toasts);
        kb.handle_inputs(&newly_pressed_vks, pad_new, &mut toasts, now);
        s.keybinds = kb;
        s.toasts = toasts;
    } else if s.menu.is_open() {
        if newly_pressed(VK_UP) || pad_new & PAD_DPAD_UP != 0 {
            logical_keys.push(MenuKey::Up);
        }
        if newly_pressed(VK_DOWN) || pad_new & PAD_DPAD_DOWN != 0 {
            logical_keys.push(MenuKey::Down);
        }
        if newly_pressed(VK_LEFT) || pad_new & PAD_DPAD_LEFT != 0 {
            logical_keys.push(MenuKey::Left);
        }
        if newly_pressed(VK_RIGHT) || pad_new & PAD_DPAD_RIGHT != 0 {
            logical_keys.push(MenuKey::Right);
        }
        if newly_pressed(VK_RETURN) || pad_new & PAD_A != 0 {
            logical_keys.push(MenuKey::Confirm);
        }
        if newly_pressed(VK_ESCAPE) || pad_new & PAD_B != 0 {
            logical_keys.push(MenuKey::Cancel);
        }
    }

    for key in logical_keys {
        let action = s.menu.handle_key(key, &store);
        victory_gpu::SETTINGS_MENU_OPEN.store(s.menu.is_open(), Relaxed);
        apply_menu_action(&mut s, presenter, action, now);
    }

    s.prev_pad_buttons = pad_buttons;
}

fn apply_menu_action(
    s: &mut State,
    presenter: &mut Presenter,
    action: MenuAction,
    now: Instant,
) {
    match action {
        MenuAction::AppliedLive { key, value } => match key {
            "VICTORY_VSYNC" => {
                let mode = if value == "on" || value == "1" || value == "fifo" {
                    victory_vulkan::PresentMode::FIFO
                } else {
                    victory_vulkan::PresentMode::IMMEDIATE
                };
                match presenter.set_present_mode(mode) {
                    Ok(_) => {
                        s.measure.begin("V-Sync", now);
                        s.toasts.push(format!("V-Sync: {value}"), now);
                    }
                    Err(err) => s.toasts.push(format!("V-Sync failed: {err}"), now),
                }
            }
            "VICTORY_AUDIO_ENDPOINT" => {
                apply_audio_endpoint(&value, &mut s.toasts, now);
            }
            "VICTORY_WINDOW_MODE" => {
                s.measure.begin("Window Mode", now);
                s.toasts.push(format!("Window mode: {value}"), now);
            }
            "VICTORY_VIGNETTE" => {
                victory_gpu::pipeline::set_vignette_enabled(value != "off");
                s.measure.begin("Vignette", now);
                s.toasts.push(format!("Vignette: {value}"), now);
            }
            _ => {
                s.measure.begin(key, now);
                s.toasts.push(format!("{key} = {value}"), now);
            }
        },
        MenuAction::StagedRestart { key, value } => {
            s.toasts
                .push(format!("{key}={value} (applies after restart)"), now);
        }
        MenuAction::OpenFolder => {
            if let Err(err) = open_folder(s.store.folder()) {
                s.toasts.push(format!("Open folder failed: {err}"), now);
            }
        }
        MenuAction::OpenKeybinds => {
            s.keybinds.open = true;
            s.keybinds.listening = false;
            s.keybinds.pending_conflict = None;
        }
        MenuAction::ResetDefaults => {
            s.toasts.push("Settings reset to defaults", now);
        }
        MenuAction::RestartNow => {
            s.toasts.push("Restart requested — close & relaunch to apply", now);
        }
        MenuAction::Opened | MenuAction::Closed | MenuAction::Redraw | MenuAction::None => {}
    }
}

#[cfg(target_os = "linux")]
fn apply_audio_endpoint(value: &str, toasts: &mut ToastQueue, now: Instant) {
    let target = (value != "default" && !value.is_empty()).then_some(value);
    match victory_hle::linux::audio_out::select_output_device(target) {
        Ok(name) => toasts.push(format!("Audio output: {name}"), now),
        Err(err) => toasts.push(format!("Audio switch failed: {err}"), now),
    }
}

#[cfg(not(target_os = "linux"))]
fn apply_audio_endpoint(value: &str, toasts: &mut ToastQueue, now: Instant) {
    toasts.push(format!("Audio output: {value}"), now);
}

/// Builds the frame's [`OverlayDrawList`]. Returns an empty list (Rule 2: zero
/// GPU work) whenever menu, first-run, toasts, sparkline, and warm status are
/// all idle.
fn render_overlay(
    state: &Arc<Mutex<State>>,
    atlas: &GlyphAtlas,
    viewport: (u32, u32),
) -> OverlayDrawList {
    let mut list = OverlayDrawList::new();
    let now = Instant::now();
    let mut s = state.lock();

    // Bottom-right status line from in-process shader warm-up (hidden when idle).
    let warm_line = victory_gpu::pipeline::warm_book::warm_status().format_line();
    if !warm_line.is_empty() {
        list.push_status_line(atlas, viewport, &warm_line);
    }

    if s.first_run.visible {
        s.first_run.render(atlas, viewport, &mut list);
    }

    if s.menu.is_open() {
        if s.keybinds.open {
            s.keybinds.render(atlas, viewport, s.pressed_mask, &mut list);
        } else {
            let snap = s.store.snapshot();
            let rows = s.menu.rows(&snap);
            let overlay_rows: Vec<OverlayRow<'_>> = rows
                .iter()
                .map(|r| OverlayRow {
                    label: &r.label,
                    value: &r.value,
                    selected: r.selected,
                    disabled_reason: r.note.as_deref(),
                    pending_restart: matches!(r.kind, RowKind::Setting { .. }) && r.badge.is_some(),
                })
                .collect();
            let footer = menu_footer_prompts(active_input_device());
            let measure_toast = s.measure.status_line(now);
            let panel_toast = measure_toast.as_deref().or_else(|| s.menu.toast());
            list.push_menu_panel(
                atlas,
                viewport,
                &MenuPanel {
                    title: "BLOODY // SETTINGS",
                    rows: &overlay_rows,
                    footer: &footer,
                    toast: panel_toast,
                },
            );
        }
    }

    s.sparkline.render(atlas, viewport, &mut list);
    s.toasts.render(atlas, viewport, now, &mut list);
    list
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_overlay_returns_empty_draw_list_for_rule_2() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("victory.toml");
        let store = Arc::new(
            SettingsStore::open_with_env(path, Capabilities::default(), Box::new(|_| None))
                .expect("store"),
        );
        let now = Instant::now();
        let state = Arc::new(Mutex::new(State {
            watcher: FileWatcher::new(&store, Duration::from_millis(500)),
            store,
            menu: MenuController::new(None),
            toasts: ToastQueue::default(),
            sparkline: Sparkline::default(),
            measure: SettingMeasure::default(),
            first_run: FirstRunScreen::open(dir.path()),
            keybinds: KeybindsUi::open(dir.path()),
            pressed_mask: 0,
            first_frame_cleared: true,
            last_watch_poll: now,
            prev_keys: HashSet::new(),
            prev_pad_buttons: 0,
            prev_pad_count: 0,
        }));
        let atlas = GlyphAtlas::build_default();
        let list = render_overlay(&state, &atlas, (1920, 1080));
        assert!(list.is_empty(), "hidden overlay must emit zero quads (Rule 2)");
    }

    #[test]
    fn settings_menu_rows_expose_pc_graphics_without_console_profile() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("victory.toml");
        let store = SettingsStore::open_with_env(path, Capabilities::default(), Box::new(|_| None))
            .expect("store");
        let menu = MenuController::new(None);
        let rows = menu.rows(&store.snapshot());
        let labels: Vec<&str> = rows.iter().map(|r| r.label.as_str()).collect();
        assert!(!labels.iter().any(|l| l.contains("Console")));
        for wanted in [
            "Ray Tracing",
            "LOD Quality",
            "Shadow Quality",
            "Reflections",
            "Volumetrics",
            "Vignette",
        ] {
            assert!(labels.contains(&wanted), "missing row {wanted} in {labels:?}");
        }
    }
}
