use super::*;

#[test]
fn hidden_overlay_is_empty_and_title_pause_show_video_settings_button() {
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
        ui_context: GameUiContext::Hidden,
        esc_pause: false,
        prompt_rect: None,
        cursor_pos: None,
        toasts: ToastQueue::default(),
        sparkline: Sparkline::default(),
        measure: SettingMeasure::default(),
        keybinds: KeybindsUi::open(dir.path()),
        screen: SettingsScreen::default(),
        open_at: None,
        started: now,
        prev_cursor: None,
        pressed_mask: 0,
        first_frame_cleared: true,
        last_watch_poll: now,
        prev_keys: HashSet::new(),
        prev_pad_buttons: 0,
        prev_pad_count: 0,
    }));
    let atlas = GlyphAtlas::build_default();
    // Hidden (legal / loading / gameplay) emits ZERO quads and clears the hit rect.
    let list = render_overlay(&state, &atlas, (1920, 1080));
    assert!(list.is_empty(), "hidden overlay must emit zero quads (Rule 2)");
    assert!(state.lock().prompt_rect.is_none());

    // The start screen and the escape menu render the Video Settings button with a clickable hit rect.
    for ctx in [GameUiContext::TitleScreen, GameUiContext::InGamePauseMenu] {
        state.lock().ui_context = ctx;
        let list = render_overlay(&state, &atlas, (1920, 1080));
        assert!(!list.is_empty(), "{ctx:?} should render the Video Settings button");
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
