//! Step 3 UX runtime: wires `victory-settings` (`SettingsStore`, `FileWatcher`,
//! `MenuController`), `victory-vulkan::overlay` (`OverlayProvider`), A5 audio
//! controls (`victory-hle::linux::audio_out`), `WarmStatus` / `note_frame_ms`,
//! and Step 10 polish (`ux_polish`) into `apps/victory/src/windowed.rs`.

use std::collections::HashSet;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_input::bits as pad_bits;
use victory_settings::{
    Capabilities, FileWatcher, MenuAction, MenuController, MenuKey, RowKind, SettingsStore,
    open_folder,
};
use victory_vulkan::overlay::{
    GlyphAtlas, MenuPanel, MenuRowView as OverlayRow, OverlayDrawList, PromptHitRect,
    install_provider,
};
use victory_vulkan::presenter::Presenter;

use crate::audio_ux::{apply_audio_snapshot, refresh_audio_devices};
use crate::keybinds_ui::KeybindsUi;
use crate::ux_context::{GameUiContext, pc_settings_prompt_glyph};
use crate::ux_polish::{
    SettingMeasure, Sparkline, ToastQueue, active_input_device,
    menu_footer_prompts, note_gamepad_activity, note_keyboard_activity, screenshot_output_path,
};

// Virtual-key codes emitted by `victory_window::title::Shared::held_keys`.
const VK_RETURN: u8 = 0x0D;
const VK_ESCAPE: u8 = 0x1B;
const VK_LEFT: u8 = 0x25;
const VK_UP: u8 = 0x26;
const VK_RIGHT: u8 = 0x27;
const VK_DOWN: u8 = 0x28;
const VK_O: u8 = 0x4F;
const VK_F2: u8 = 0x71;
const VK_F12: u8 = 0x7B;

// Gamepad button masks matching `victory_input::pad::bits`.
const PAD_MENU: u32 = pad_bits::START as u32;
const PAD_VIEW: u32 = pad_bits::BACK as u32;
const PAD_LB: u32 = pad_bits::LEFT_BUMPER as u32;
const PAD_RB: u32 = pad_bits::RIGHT_BUMPER as u32;
const PAD_A: u32 = pad_bits::A as u32;
const PAD_B: u32 = pad_bits::B as u32;
const PAD_DPAD_UP: u32 = pad_bits::DPAD_UP as u32;
const PAD_DPAD_DOWN: u32 = pad_bits::DPAD_DOWN as u32;
const PAD_DPAD_LEFT: u32 = pad_bits::DPAD_LEFT as u32;
const PAD_DPAD_RIGHT: u32 = pad_bits::DPAD_RIGHT as u32;

struct State {
    store: Arc<SettingsStore>,
    watcher: FileWatcher,
    menu: MenuController,
    ui_context: GameUiContext,
    prompt_rect: Option<PromptHitRect>,
    cursor_pos: Option<(f32, f32)>,
    toasts: ToastQueue,
    sparkline: Sparkline,
    measure: SettingMeasure,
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
        install_provider(Some(Arc::new(|atlas, viewport| {
            let mut list = OverlayDrawList::new();
            crate::hud::render_status_badge(atlas, viewport, &mut list);
            list
        })));
        return;
    };
    let store = Arc::new(store);
    let snap = store.snapshot();
    apply_snapshot_live_settings(&snap);
    let now = Instant::now();
    let mut toasts = ToastQueue::default();
    if let Some(msg) = snap.startup_toast.as_deref() {
        toasts.push(msg, now);
    }
    let watcher = FileWatcher::new(&store, Duration::from_millis(500));
    let keybinds = KeybindsUi::open(store.folder());
    let menu = MenuController::new(snap.startup_toast.clone());
    let state = Arc::new(Mutex::new(State {
        store,
        watcher,
        menu,
        ui_context: GameUiContext::TitleScreen,
        prompt_rect: None,
        cursor_pos: None,
        toasts,
        sparkline: Sparkline::default(),
        measure: SettingMeasure::default(),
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
/// keyboard/pointer state, and gamepad count/buttons/axes.
#[allow(clippy::too_many_arguments)]
pub fn on_frame(
    presenter: &mut Presenter,
    dt_ms: f64,
    held_keys: &[(u32, u8)],
    cursor_pos: Option<(f32, f32)>,
    left_click: Option<(f32, f32)>,
    pad_count: usize,
    pad_buttons: u32,
    pad_left: (f32, f32),
    pad_right: (f32, f32),
    pad_triggers: (f32, f32),
) {
    // Feed rolling 1s p99 budget for in-process shader warm-up pacing (Step 5).
    victory_gpu::pipeline::async_make::note_frame_ms(dt_ms);

    // Real-time controller <-> keyboard prompt glyph switching (with deadzone).
    if !held_keys.is_empty() || left_click.is_some() {
        note_keyboard_activity();
    }
    note_gamepad_activity(pad_buttons, pad_left, pad_right, pad_triggers.0, pad_triggers.1);

    let Some(rt) = RUNTIME.get() else {
        return;
    };
    let now = Instant::now();
    let mut s = rt.lock();
    s.cursor_pos = cursor_pos;
    s.ui_context.update_world_state(victory_gpu::world_frames_active());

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
            apply_snapshot_live_settings(&reloaded);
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

    let pad_new = pad_buttons & !s.prev_pad_buttons;

    // View + Menu 1s gamepad chord toggles the settings menu.
    if s.menu.update_gamepad_chord(
        pad_buttons & PAD_VIEW != 0,
        pad_buttons & PAD_MENU != 0,
        now,
    ) {
        victory_gpu::SETTINGS_MENU_OPEN.store(s.menu.is_open(), Relaxed);
    }

    let mut logical_keys = Vec::new();
    let lb_rb_now = pad_buttons & (PAD_LB | PAD_RB) == (PAD_LB | PAD_RB);
    let lb_rb_prev = s.prev_pad_buttons & (PAD_LB | PAD_RB) == (PAD_LB | PAD_RB);
    let pad_lb_rb_edge = lb_rb_now && !lb_rb_prev;

    if !s.menu.is_open() {
        if newly_pressed(VK_ESCAPE) || pad_new & PAD_MENU != 0 {
            s.ui_context.toggle_pause();
        }
        if s.ui_context.should_open_pc_settings(
            s.prompt_rect,
            left_click,
            newly_pressed(VK_O),
            pad_lb_rb_edge,
        ) {
            s.keybinds.open = false;
            s.keybinds.listening = false;
            logical_keys.push(MenuKey::ToggleF1);
        }
    } else if s.keybinds.open {
        let mut kb = std::mem::replace(&mut s.keybinds, KeybindsUi::open(store.folder()));
        let mut toasts = std::mem::take(&mut s.toasts);
        kb.handle_inputs(&newly_pressed_vks, pad_new, &mut toasts, now);
        s.keybinds = kb;
        s.toasts = toasts;
    } else {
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
        if newly_pressed(VK_ESCAPE) || newly_pressed(VK_O) || pad_new & (PAD_B | PAD_MENU) != 0 {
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
            "VICTORY_AUDIO_VOLUME" | "VICTORY_AUDIO_MUTE" | "VICTORY_AUDIO_MUTE_UNFOCUSED"
            | "VICTORY_AUDIO_DEVICE" | "VICTORY_AUDIO_LAYOUT" | "VICTORY_AUDIO_LATENCY" => {
                if let Some(msg) = apply_audio_snapshot(&s.store.snapshot()) {
                    s.toasts.push(msg, now);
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
            "VICTORY_DLSS" => {
                victory_gpu::ngx::set_dlss_enabled(value == "1" || value == "on");
                s.measure.begin("DLSS", now);
                s.toasts.push(format!("DLSS: {value}"), now);
            }
            "VICTORY_DLSS_PRESET" => {
                victory_gpu::ngx::set_dlss_preset_name(&value);
                s.measure.begin("DLSS Preset", now);
                s.toasts.push(format!("DLSS Preset: {value}"), now);
            }
            "VICTORY_FRAMEGEN" => {
                victory_gpu::ngx::set_framegen_mode_name(&value);
                s.measure.begin("Frame Generation", now);
                s.toasts.push(format!("Frame Generation: {value}"), now);
            }
            "VICTORY_FRAMEGEN_TARGET" => {
                victory_gpu::ngx::set_dynamic_fg_target_name(&value);
                s.measure.begin("Dynamic FG Target", now);
                s.toasts.push(format!("Dynamic FG Target: {value} FPS"), now);
            }
            "VICTORY_RAY_RECONSTRUCTION" => {
                victory_gpu::ngx::set_ray_reconstruction_enabled(value == "1" || value == "on");
                s.measure.begin("Ray Reconstruction", now);
                s.toasts.push(format!("Ray Reconstruction: {value}"), now);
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
        MenuAction::Opened => refresh_audio_devices(),
        MenuAction::Closed | MenuAction::Redraw | MenuAction::None => {}
    }
}

fn apply_snapshot_live_settings(snap: &victory_settings::Settings) {
    apply_audio_snapshot(snap);
    refresh_audio_devices();
    victory_gpu::pipeline::set_vignette_enabled(snap.value("VICTORY_VIGNETTE") != Some("off"));
    victory_gpu::ngx::set_ray_tracing_enabled(snap.value("VICTORY_RAYTRACING") != Some("off"));
    victory_gpu::ngx::set_dlss_enabled(snap.is_on("VICTORY_DLSS"));
    if let Some(preset) = snap.value("VICTORY_DLSS_PRESET") {
        victory_gpu::ngx::set_dlss_preset_name(preset);
    }
    if let Some(fg) = snap.value("VICTORY_FRAMEGEN") {
        victory_gpu::ngx::set_framegen_mode_name(fg);
    }
    if let Some(target) = snap.value("VICTORY_FRAMEGEN_TARGET") {
        victory_gpu::ngx::set_dynamic_fg_target_name(target);
    }
    victory_gpu::ngx::set_ray_reconstruction_enabled(snap.is_on("VICTORY_RAY_RECONSTRUCTION"));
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
/// GPU work) whenever menu, toasts, sparkline, and warm status are all idle.
fn render_overlay(
    state: &Arc<Mutex<State>>,
    atlas: &GlyphAtlas,
    viewport: (u32, u32),
) -> OverlayDrawList {
    let mut list = OverlayDrawList::new();
    let now = Instant::now();
    let mut s = state.lock();

    // Bottom-right shader precompilation / warm-up status badge (hidden when idle/complete).
    crate::hud::render_status_badge(atlas, viewport, &mut list);

    if s.menu.is_open() {
        s.prompt_rect = None;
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
                    title: "PC SETTINGS",
                    rows: &overlay_rows,
                    footer: &footer,
                    toast: panel_toast,
                },
            );
        }
    } else if s.ui_context.shows_pc_settings_prompt() {
        let glyph = pc_settings_prompt_glyph(active_input_device());
        let hovered = s
            .prompt_rect
            .zip(s.cursor_pos)
            .is_some_and(|(r, (px, py))| r.contains(px, py));
        let rect = list.push_native_settings_prompt(atlas, viewport, glyph, "PC Settings", hovered);
        s.prompt_rect = Some(rect);
    } else {
        s.prompt_rect = None;
    }

    s.sparkline.render(atlas, viewport, &mut list);
    s.toasts.render(atlas, viewport, now, &mut list);
    list
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_in_game_overlay_returns_empty_draw_list_and_title_pause_show_prompt() {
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
            ui_context: GameUiContext::InGame,
            prompt_rect: None,
            cursor_pos: None,
            toasts: ToastQueue::default(),
            sparkline: Sparkline::default(),
            measure: SettingMeasure::default(),
            keybinds: KeybindsUi::open(dir.path()),
            pressed_mask: 0,
            first_frame_cleared: true,
            last_watch_poll: now,
            prev_keys: HashSet::new(),
            prev_pad_buttons: 0,
            prev_pad_count: 0,
        }));
        let atlas = GlyphAtlas::build_default();
        // Rule 2: InGame (pause menu closed) emits ZERO quads and clears prompt hit rect.
        let list = render_overlay(&state, &atlas, (1920, 1080));
        assert!(list.is_empty(), "InGame overlay must emit zero quads (Rule 2)");
        assert!(state.lock().prompt_rect.is_none());

        // TitleScreen and InGamePauseMenu render the native PC Settings prompt with a clickable hit rect.
        for ctx in [GameUiContext::TitleScreen, GameUiContext::InGamePauseMenu] {
            state.lock().ui_context = ctx;
            let list = render_overlay(&state, &atlas, (1920, 1080));
            assert!(!list.is_empty(), "{ctx:?} should render the native PC Settings prompt");
            let rect = state.lock().prompt_rect.expect("clickable prompt rect");
            assert!(rect.w > 40.0 && rect.h > 20.0);
            assert!(rect.contains(rect.x + rect.w * 0.5, rect.y + rect.h * 0.5));
        }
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
            "DLSS Super Resolution",
            "DLSS Quality",
            "DLSS Preset",
            "Frame Generation",
            "Dynamic FG Target",
            "Ray Reconstruction",
        ] {
            assert!(labels.contains(&wanted), "missing row {wanted} in {labels:?}");
        }
    }
}
