//! Step 3 UX runtime: wires `victory-settings` (`SettingsStore`, `FileWatcher`,
//! `MenuController`), `victory-vulkan::overlay` (`OverlayProvider`), A5 audio
//! controls (`victory-hle::linux::audio_out`), `WarmStatus` / `note_frame_ms`,
//! and Step 10 polish (`ux_polish`) into `apps/victory/src/windowed.rs`.
//!
//! The settings menu is the full-screen `settings_screen`; this file owns its
//! open/close, the scripted open (`VICTORY_MENU_OPEN_AT=<secs>:<category>[:rows]`)
//! and the live application of changed settings.

use std::collections::HashSet;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_input::bits as pad_bits;
use victory_settings::{
    Capabilities, Category, FileWatcher, MenuAction, MenuController, MenuKey, SettingsStore,
    open_folder,
};
use victory_vulkan::overlay::{ButtonSlot, ButtonState, GlyphAtlas, OverlayDrawList, PromptHitRect, install_provider};
use victory_vulkan::presenter::Presenter;

use crate::audio_ux::{apply_audio_snapshot, refresh_audio_devices};
use crate::keybinds_ui::KeybindsUi;
use crate::settings_screen::{self, FrameInput, SettingsScreen};
use crate::ux_context::{GameUiContext, video_settings_hint};
use crate::ux_polish::{
    ActiveInputDevice, SettingMeasure, Sparkline, ToastQueue, active_input_device, note_gamepad_activity,
    note_keyboard_activity, screenshot_output_path,
};

// Virtual-key codes emitted by `victory_window::title::Shared::held_keys`.
const VK_ESCAPE: u8 = 0x1B;
const VK_O: u8 = 0x4F;
const VK_F2: u8 = 0x71;
const VK_F12: u8 = 0x7B;

// Gamepad button masks matching `victory_input::pad::bits`.
const PAD_MENU: u32 = pad_bits::START as u32;
const PAD_VIEW: u32 = pad_bits::BACK as u32;
const PAD_LB: u32 = pad_bits::LEFT_BUMPER as u32;
const PAD_RB: u32 = pad_bits::RIGHT_BUMPER as u32;

struct State {
    store: Arc<SettingsStore>,
    watcher: FileWatcher,
    menu: MenuController,
    ui_context: GameUiContext,
    /// Esc / Menu pressed in the 3D world: the stand-in for the title's escape menu until its own
    /// draws are identified (`victory_gpu::screen::PAUSE_PIXEL` is empty).
    esc_pause: bool,
    prompt_rect: Option<PromptHitRect>,
    cursor_pos: Option<(f32, f32)>,
    toasts: ToastQueue,
    sparkline: Sparkline,
    measure: SettingMeasure,
    keybinds: KeybindsUi,
    screen: SettingsScreen,
    /// `VICTORY_MENU_OPEN_AT`: open the screen on a category once this long has passed.
    open_at: Option<(Duration, Category, bool)>,
    started: Instant,
    prev_cursor: Option<(f32, f32)>,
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
        ui_context: GameUiContext::Hidden,
        esc_pause: false,
        prompt_rect: None,
        cursor_pos: None,
        toasts,
        sparkline: Sparkline::default(),
        measure: SettingMeasure::default(),
        keybinds,
        screen: SettingsScreen::default(),
        open_at: menu_open_at_env(),
        started: now,
        prev_cursor: None,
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
pub fn note_connected_pad(pad: Option<(&str, Option<u16>)>) {
    if let Some(rt) = RUNTIME.get() {
        rt.lock().keybinds.note_pad(pad);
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
        if victory_vulkan::presenter::reflex::frame_warp_active() {
            victory_vulkan::frame_warp::push_stick_look(pad_right.0, pad_right.1, dt_ms, presenter.size());
        }
        return;
    };
    let now = Instant::now();
    let mut s = rt.lock();
    if s.menu.is_open() {
        victory_vulkan::frame_warp::clear_pending_delta();
    } else if victory_vulkan::presenter::reflex::frame_warp_active() {
        victory_vulkan::frame_warp::push_stick_look(pad_right.0, pad_right.1, dt_ms, presenter.size());
    }
    s.cursor_pos = cursor_pos;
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
    let world = victory_gpu::world_frames_active();
    if !world {
        s.esc_pause = false;
    } else if !s.menu.is_open() && (newly_pressed(VK_ESCAPE) || pad_new & PAD_MENU != 0) {
        s.esc_pause = !s.esc_pause;
    }
    s.ui_context = match GameUiContext::from_screen(victory_gpu::current_screen()) {
        GameUiContext::Hidden if world && s.esc_pause => GameUiContext::InGamePauseMenu,
        ctx => ctx,
    };


    // View + Menu 1s gamepad chord toggles the settings menu.
    if s.menu.update_gamepad_chord(
        pad_buttons & PAD_VIEW != 0,
        pad_buttons & PAD_MENU != 0,
        now,
    ) {
        if s.menu.is_open() {
            open_screen(&mut s, None);
        }
        victory_gpu::SETTINGS_MENU_OPEN.store(s.menu.is_open(), Relaxed);
    }

    let mut logical_keys = Vec::new();
    let lb_rb_now = pad_buttons & (PAD_LB | PAD_RB) == (PAD_LB | PAD_RB);
    let lb_rb_prev = s.prev_pad_buttons & (PAD_LB | PAD_RB) == (PAD_LB | PAD_RB);
    let pad_lb_rb_edge = lb_rb_now && !lb_rb_prev;
    let frame_input = FrameInput {
        newly_vks: &newly_pressed_vks,
        pad_new,
        cursor: cursor_pos,
        cursor_moved: cursor_pos != s.prev_cursor,
        click: left_click,
        scroll: victory_window::title::shared().take_scroll(),
    };
    s.prev_cursor = cursor_pos;

    // `VICTORY_MENU_OPEN_AT`: scripted open for captures.
    if !s.menu.is_open()
        && let Some((after, cat, rows)) = s.open_at
        && now.saturating_duration_since(s.started) >= after
    {
        s.open_at = None;
        open_screen(&mut s, Some((cat, rows)));
        victory_gpu::SETTINGS_MENU_OPEN.store(true, Relaxed);
    }

    let mut open_on_video = false;
    if !s.menu.is_open() {
        let visible = s.ui_context.shows_video_settings_button();
        // F1 is gated like the button: the settings open from the title's
        // start screen and escape menu only.
        if visible && settings_screen::toggle_requested(&frame_input) {
            logical_keys.push(MenuKey::ToggleF1);
        } else if s.ui_context.should_open_video_settings(
            s.prompt_rect,
            left_click,
            newly_pressed(VK_O),
            pad_lb_rb_edge,
        ) {
            open_on_video = true;
            logical_keys.push(MenuKey::ToggleF1);
        }
    } else {
        let st = &mut *s;
        let actions = settings_screen::handle_open(
            &mut st.screen,
            &mut st.menu,
            &store,
            &mut st.keybinds,
            &mut st.toasts,
            &frame_input,
            now,
        );
        victory_gpu::SETTINGS_MENU_OPEN.store(st.menu.is_open(), Relaxed);
        for action in actions {
            apply_menu_action(&mut s, presenter, action, now);
        }
    }

    for key in logical_keys {
        let action = s.menu.handle_key(key, &store);
        if action == MenuAction::Opened {
            open_screen(&mut s, open_on_video.then_some((Category::Display, false)));
        }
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
            "VICTORY_REFLEX" => {
                victory_gpu::ngx::latewarp::set_reflex_mode_name(&value);
                s.measure.begin("NVIDIA Reflex 2", now);
                s.toasts.push(format!("NVIDIA Reflex 2: {value}"), now);
            }
            "VICTORY_FRAME_WARP" => {
                victory_gpu::ngx::latewarp::set_frame_warp_mode_name(&value);
                s.measure.begin("Frame Warp", now);
                s.toasts.push(format!("Frame Warp: {value}"), now);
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
            s.screen.show(Category::Controls);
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
    if let Some(reflex) = snap.value("VICTORY_REFLEX") {
        victory_gpu::ngx::latewarp::set_reflex_mode_name(reflex);
    }
    if let Some(fw) = snap.value("VICTORY_FRAME_WARP") {
        victory_gpu::ngx::latewarp::set_frame_warp_mode_name(fw);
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
fn apply_audio_endpoint(_value: &str, toasts: &mut ToastQueue, now: Instant) {
    crate::audio_ux::not_wired();
    toasts.push("Audio output follows the system default device on this host".to_owned(), now);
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

    // The settings screen replaces the picture and carries its own prompts, so
    // nothing else (status badge, toasts, sparkline) is drawn over it.
    if s.menu.is_open() {
        let st = &mut *s;
        st.prompt_rect = None;
        let rows = st.menu.rows(&st.store.snapshot());
        let measure_toast = st.measure.status_line(now);
        let toast = measure_toast.as_deref().or_else(|| st.menu.toast());
        let frame = settings_screen::Frame {
            rows: &rows,
            toast,
            keybinds: &st.keybinds,
            pressed_mask: st.pressed_mask,
            device: active_input_device(),
        };
        // `render` records the viewport it was given for hit-testing.
        st.screen.render(atlas, viewport, &frame, &mut list);
        return list;
    }

    // Bottom-right shader precompilation / warm-up status badge (hidden when idle/complete).
    crate::hud::render_status_badge(atlas, viewport, &mut list);

    if s.ui_context.shows_video_settings_button() {
        let hovered = s
            .prompt_rect
            .zip(s.cursor_pos)
            .is_some_and(|(r, (px, py))| r.contains(px, py));
        let state = match (hovered, active_input_device()) {
            (true, _) => ButtonState::Hovered,
            (false, ActiveInputDevice::Gamepad) => ButtonState::Focused,
            _ => ButtonState::Normal,
        };
        // A menu entry's slot on the left edge: the start screen's list sits
        // lower than the escape menu's.
        let top = if s.ui_context == GameUiContext::TitleScreen { 0.62 } else { 0.56 };
        let rect = list.push_menu_button(
            atlas,
            viewport,
            ButtonSlot { top },
            "Video Settings",
            video_settings_hint(active_input_device()),
            state,
        );
        s.prompt_rect = Some(rect);
    } else {
        s.prompt_rect = None;
    }

    s.sparkline.render(atlas, viewport, &mut list);
    s.toasts.render(atlas, viewport, now, &mut list);
    list
}

/// Opens the full-screen settings on `at` (category, focus rows) or, with
/// `None`, wherever it was left, cursor on the category column.
fn open_screen(s: &mut State, at: Option<(Category, bool)>) {
    s.menu.open();
    s.keybinds.listening = false;
    s.keybinds.pending_conflict = None;
    s.keybinds.open = false;
    s.screen.focus = crate::settings_screen::Focus::Tabs;
    s.screen.hover = None;
    if let Some((cat, rows)) = at {
        s.screen.show(cat);
        if rows {
            s.screen.focus = crate::settings_screen::Focus::Rows;
            s.keybinds.open = s.screen.is_remapper();
            if !s.screen.is_remapper() {
                let all = s.menu.rows(&s.store.snapshot());
                if let Some(&g) = s.screen.rows_of(&all).first() {
                    s.menu.select(g);
                }
            }
        }
    }
}

/// `VICTORY_MENU_OPEN_AT=<seconds>:<category>[:rows]`, e.g. `12:audio` or
/// `12:controls:rows` (opens with focus inside the page): lets a soak
/// screenshot every category.
fn menu_open_at_env() -> Option<(Duration, Category, bool)> {
    let raw = std::env::var("VICTORY_MENU_OPEN_AT").ok()?;
    let mut parts = raw.split(':');
    let secs: f64 = parts.next()?.trim().parse().ok()?;
    let cat = Category::parse(parts.next().unwrap_or("display"))?;
    let rows = parts.next().is_some_and(|p| p.trim() == "rows");
    Some((Duration::from_secs_f64(secs.max(0.0)), cat, rows))
}

#[cfg(test)]
mod tests;
