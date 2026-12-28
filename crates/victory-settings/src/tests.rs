use std::collections::HashMap;
use std::time::{Duration, Instant};

use tempfile::tempdir;

use crate::{
    Apply, Capabilities, FileWatcher, MenuAction, MenuController, MenuKey, RowKind,
    START_REVERTED_TOAST, SettingsStore, read_settings_file,
};

type EnvLookup = Box<dyn Fn(&str) -> Option<String> + Send + Sync>;

fn env_from(pairs: &[(&str, &str)]) -> EnvLookup {
    let map: HashMap<String, String> = pairs
        .iter()
        .map(|&(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
    Box::new(move |k| map.get(k).cloned())
}

#[test]
fn precedence_prefers_env_over_file_over_default_and_ignores_empty_env() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("victory.toml");
    std::fs::write(
        &path,
        r#"
[settings]
VICTORY_VSYNC = "on"
VICTORY_RAYTRACING = "off"
"#,
    )
    .unwrap();

    let store = SettingsStore::open_with_env(
        path,
        Capabilities::default(),
        env_from(&[
            ("VICTORY_RAYTRACING", "on"),
            ("VICTORY_VSYNC", ""),
        ]),
    )
    .unwrap();

    let snap = store.snapshot();
    let vsync = snap.get("VICTORY_VSYNC").unwrap();
    assert_eq!(vsync.value, "on", "empty env var must fall back to file");
    assert_eq!(vsync.env_override, None);

    let rt = snap.get("VICTORY_RAYTRACING").unwrap();
    assert_eq!(rt.value, "on", "env must beat file");
    assert_eq!(rt.file_value.as_deref(), Some("off"));
    assert_eq!(rt.env_override.as_deref(), Some("on"));

    let skip = snap.get("VICTORY_SKIP_MOVIE").unwrap();
    assert_eq!(skip.value, "all", "absent key must use registry default");
}

#[test]
fn toml_edit_preserves_comments_other_sections_unknown_keys_and_writes_backup() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("victory.toml");
    let original = "\
# User header comment
[paths]
game_dir = \"/games/title\"

[settings]
# Keep this comment above vsync
VICTORY_VSYNC = \"off\"
future_build_flag = \"ultra\"
";
    std::fs::write(&path, original).unwrap();

    let store = SettingsStore::open_with_env(path.clone(), Capabilities::default(), env_from(&[]))
        .unwrap();
    let apply = store.set_value("VICTORY_VSYNC", "on", false).unwrap();
    assert_eq!(apply, Apply::Live);

    let updated = std::fs::read_to_string(&path).unwrap();
    assert!(updated.contains("# User header comment"));
    assert!(updated.contains("# Keep this comment above vsync"));
    assert!(updated.contains("game_dir = \"/games/title\""));
    assert!(updated.contains("future_build_flag = \"ultra\""));
    assert!(updated.contains("VICTORY_VSYNC = \"on\""));

    let bak = dir.path().join("victory.toml.bak");
    assert_eq!(std::fs::read_to_string(bak).unwrap(), original);
}

#[test]
fn pending_restart_setting_reverts_on_simulated_crash_and_clears_after_first_frame() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("victory.toml");
    std::fs::write(
        &path,
        "[settings]\nVICTORY_RAYTRACING = \"on\"\n",
    )
    .unwrap();

    // Session 1 stages a Restart setting change and "crashes" before `clear_pending`.
    {
        let store =
            SettingsStore::open_with_env(path.clone(), Capabilities::default(), env_from(&[]))
                .unwrap();
        let apply = store.set_value("VICTORY_RAYTRACING", "off", true).unwrap();
        assert_eq!(apply, Apply::Restart);
        assert_eq!(store.snapshot().value("VICTORY_RAYTRACING"), Some("off"));
        let raw = read_settings_file(&path).unwrap();
        assert_eq!(raw.pending.as_deref(), Some("VICTORY_RAYTRACING"));
    }

    // Session 2 boots and detects `pending`, reverts to `on`, and records toast.
    let store2 =
        SettingsStore::open_with_env(path.clone(), Capabilities::default(), env_from(&[]))
            .unwrap();
    let snap2 = store2.snapshot();
    assert_eq!(snap2.value("VICTORY_RAYTRACING"), Some("on"));
    assert!(
        snap2
            .startup_toast
            .as_deref()
            .is_some_and(|t| t.contains(START_REVERTED_TOAST))
    );
    assert_eq!(read_settings_file(&path).unwrap().pending, None);

    // Session 2 now stages another change and calls `clear_pending()` after first frame.
    store2.set_value("VICTORY_RAYTRACING", "off", true).unwrap();
    store2.clear_pending().unwrap();
    assert_eq!(read_settings_file(&path).unwrap().pending, None);

    // Session 3 boots cleanly without reverting `off`.
    let store3 =
        SettingsStore::open_with_env(path, Capabilities::default(), env_from(&[])).unwrap();
    assert_eq!(store3.snapshot().value("VICTORY_RAYTRACING"), Some("off"));
    assert_eq!(store3.snapshot().startup_toast, None);
}

#[test]
fn watcher_ignores_self_saves_and_reloads_external_edits() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("victory.toml");
    std::fs::write(&path, "[settings]\nVICTORY_VSYNC = \"off\"\n").unwrap();

    let store =
        SettingsStore::open_with_env(path.clone(), Capabilities::default(), env_from(&[]))
            .unwrap();
    let mut watcher = FileWatcher::new(&store, Duration::ZERO);
    let t0 = Instant::now();

    // Self-save bumps file contents/mtime, which watcher must ignore.
    store.set_value("VICTORY_VSYNC", "on", false).unwrap();
    assert!(!watcher.poll(&store, t0 + Duration::from_secs(1)).unwrap());

    // External modification with different content triggers reload.
    std::thread::sleep(Duration::from_millis(15));
    std::fs::write(&path, "[settings]\nVICTORY_VSYNC = \"off\"\n").unwrap();
    assert!(watcher.poll(&store, t0 + Duration::from_secs(2)).unwrap());
    assert_eq!(store.snapshot().value("VICTORY_VSYNC"), Some("off"));
}

#[test]
fn menu_controller_handles_chord_navigation_env_lock_disabled_reason_and_actions() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("victory.toml");
    let caps = Capabilities {
        dlss_reason: Some("Requires NVIDIA RTX GPU".to_owned()),
        ..Default::default()
    };
    let store = SettingsStore::open_with_env(
        path,
        caps,
        env_from(&[("VICTORY_WINDOW_MODE", "borderless")]),
    )
    .unwrap();
    let mut menu = MenuController::new(store.snapshot().startup_toast.clone());
    assert!(!menu.is_open());

    // Holding View+Menu < 1s does not toggle; >= 1s toggles once per hold.
    let t0 = Instant::now();
    assert!(!menu.update_gamepad_chord(true, true, t0));
    assert!(!menu.update_gamepad_chord(true, true, t0 + Duration::from_millis(900)));
    assert!(menu.update_gamepad_chord(true, true, t0 + Duration::from_millis(1000)));
    assert!(menu.is_open());
    assert!(!menu.update_gamepad_chord(true, true, t0 + Duration::from_millis(1500)));
    assert!(!menu.update_gamepad_chord(false, true, t0 + Duration::from_millis(1600)));

    // Row 0 is VICTORY_VSYNC (Live).
    assert_eq!(
        menu.handle_key(MenuKey::Right, &store),
        MenuAction::AppliedLive {
            key: "VICTORY_VSYNC",
            value: "on".to_owned(),
        }
    );
    assert!(!menu.restart_required());

    // Row 1 is VICTORY_WINDOW_MODE (locked by env -> blocked, surfaces note).
    assert_eq!(menu.handle_key(MenuKey::Down, &store), MenuAction::Redraw);
    assert_eq!(menu.handle_key(MenuKey::Right, &store), MenuAction::Redraw);
    let rows = menu.rows(&store.snapshot());
    assert!(rows[1].read_only);
    assert_eq!(rows[1].note.as_deref(), Some("set by VICTORY_WINDOW_MODE"));

    // Row 2 is VICTORY_OUTPUT_SIZE (Restart).
    assert_eq!(menu.handle_key(MenuKey::Down, &store), MenuAction::Redraw);
    assert_eq!(
        menu.handle_key(MenuKey::Right, &store),
        MenuAction::StagedRestart {
            key: "VICTORY_OUTPUT_SIZE",
            value: "1080p".to_owned(),
        }
    );
    assert!(menu.restart_required());

    // DLSS row shows honest disabled_reason and stays read-only.
    let dlss_row = rows
        .iter()
        .find(|r| r.kind == RowKind::Setting { key: "VICTORY_DLSS", apply: Apply::Restart })
        .unwrap();
    assert!(dlss_row.read_only);
    assert_eq!(dlss_row.note.as_deref(), Some("Requires NVIDIA RTX GPU"));

    // Navigate up past row 0 wraps to Close Menu action and closes on Confirm.
    menu.handle_key(MenuKey::ToggleF1, &store);
    assert!(!menu.is_open());
    assert_eq!(menu.handle_key(MenuKey::ToggleF1, &store), MenuAction::Opened);
    while menu.selected_index() != 0 {
        menu.handle_key(MenuKey::Up, &store);
    }
    assert_eq!(menu.handle_key(MenuKey::Up, &store), MenuAction::Redraw);
    assert_eq!(menu.handle_key(MenuKey::Confirm, &store), MenuAction::Closed);
    assert!(!menu.is_open());
}

#[test]
fn pc_graphics_settings_replace_console_profile() {
    use crate::registry::{REGISTRY, meta_for};

    assert!(meta_for("VICTORY_CONSOLE").is_none());
    for meta in REGISTRY {
        assert!(!meta.label.contains("Console"));
        assert!(!meta.label.contains("Series"));
        for choice in meta.values {
            assert!(!choice.label.contains("Series X"));
            assert!(!choice.label.contains("Series S"));
        }
    }

    let expected = [
        ("VICTORY_RAYTRACING", "Ray Tracing", "on", &["off", "on"][..]),
        (
            "VICTORY_LOD_QUALITY",
            "LOD Quality",
            "high",
            &["low", "medium", "high", "ultra"][..],
        ),
        (
            "VICTORY_SHADOW_QUALITY",
            "Shadow Quality",
            "high",
            &["low", "medium", "high", "ultra"][..],
        ),
        (
            "VICTORY_REFLECTIONS",
            "Reflections",
            "rt",
            &["low", "high", "rt"][..],
        ),
        (
            "VICTORY_VOLUMETRICS",
            "Volumetrics",
            "high",
            &["low", "medium", "high"][..],
        ),
        ("VICTORY_VIGNETTE", "Vignette", "on", &["on", "off"][..]),
    ];

    for (key, label, default, vals) in expected {
        let meta = meta_for(key).expect(key);
        assert_eq!(meta.label, label);
        assert_eq!(meta.default, default);
        let actual_vals: Vec<&str> = meta.values.iter().map(|c| c.value).collect();
        assert_eq!(actual_vals, vals, "values for {key}");
    }
    let refl = meta_for("VICTORY_REFLECTIONS").unwrap();
    assert_eq!(refl.values[2].label, "RT");
    assert_eq!(meta_for("VICTORY_VIGNETTE").unwrap().apply, Apply::Live);
}

#[test]
fn dlss_mfg_and_ray_reconstruction_registry_and_rt_gating() {
    use crate::registry::meta_for;

    let fg = meta_for("VICTORY_FRAMEGEN").unwrap();
    assert_eq!(fg.apply, Apply::Live);
    let fg_vals: Vec<&str> = fg.values.iter().map(|c| c.value).collect();
    assert_eq!(fg_vals, ["0", "2x", "3x", "4x", "dynamic"]);

    let target = meta_for("VICTORY_FRAMEGEN_TARGET").unwrap();
    assert_eq!(target.apply, Apply::Live);
    let t_vals: Vec<&str> = target.values.iter().map(|c| c.value).collect();
    assert_eq!(t_vals, ["120", "144", "165", "240"]);

    let qual = meta_for("VICTORY_DLSS_QUALITY").unwrap();
    assert_eq!(qual.apply, Apply::Restart);
    let q_vals: Vec<&str> = qual.values.iter().map(|c| c.value).collect();
    assert_eq!(q_vals, ["dlaa", "quality", "balanced", "performance", "ultraperformance"]);

    let preset = meta_for("VICTORY_DLSS_PRESET").unwrap();
    assert_eq!(preset.apply, Apply::Live);
    let p_vals: Vec<&str> = preset.values.iter().map(|c| c.value).collect();
    assert_eq!(p_vals, ["auto", "default", "e", "f", "j", "k", "l", "m"]);

    let rr = meta_for("VICTORY_RAY_RECONSTRUCTION").unwrap();
    assert_eq!(rr.apply, Apply::Live);

    // When VICTORY_RAYTRACING=off, VICTORY_RAY_RECONSTRUCTION automatically gets disabled reason.
    let dir = tempdir().unwrap();
    let path = dir.path().join("victory.toml");
    let store_rt_off = SettingsStore::open_with_env(
        path.clone(),
        Capabilities::default(),
        env_from(&[("VICTORY_RAYTRACING", "off")]),
    )
    .unwrap();
    assert_eq!(
        store_rt_off
            .snapshot()
            .get("VICTORY_RAY_RECONSTRUCTION")
            .unwrap()
            .disabled_reason
            .as_deref(),
        Some("needs Ray Tracing On")
    );

    let store_rt_on = SettingsStore::open_with_env(
        path,
        Capabilities::default(),
        env_from(&[("VICTORY_RAYTRACING", "on")]),
    )
    .unwrap();
    assert_eq!(
        store_rt_on
            .snapshot()
            .get("VICTORY_RAY_RECONSTRUCTION")
            .unwrap()
            .disabled_reason,
        None
    );
}

#[test]
fn audio_rows_are_registered_live_with_todays_defaults() {
    let want = [
        ("VICTORY_AUDIO_VOLUME", "100"),
        ("VICTORY_AUDIO_MUTE", "off"),
        ("VICTORY_AUDIO_MUTE_UNFOCUSED", "off"),
        ("VICTORY_AUDIO_DEVICE", "default"),
        ("VICTORY_AUDIO_LAYOUT", "auto"),
        ("VICTORY_AUDIO_LATENCY", "10"),
    ];
    for (key, default) in want {
        let meta = crate::REGISTRY.iter().find(|m| m.key == key).unwrap_or_else(|| panic!("{key}"));
        assert_eq!(meta.default, default, "{key}");
        assert_eq!(meta.apply, Apply::Live, "{key}");
        assert!(!meta.help.is_empty() && !meta.label.is_empty());
        assert!(meta.values.iter().any(|c| c.value == default), "{key} default is a choice");
        assert_eq!(crate::category(key), "audio");
    }
    assert_eq!(crate::category("VICTORY_AUDIO_ENDPOINT"), "audio");
    assert_eq!(crate::category("VICTORY_VSYNC"), "general");
}

#[test]
fn output_device_row_cycles_through_run_time_devices_and_persists() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("victory.toml");
    let store = SettingsStore::open_with_env(path.clone(), Capabilities::default(), env_from(&[])).unwrap();
    crate::set_dynamic_choices("VICTORY_AUDIO_DEVICE", vec!["USB DAC".to_owned(), "HDMI".to_owned()]);
    let row = crate::REGISTRY.iter().position(|m| m.key == "VICTORY_AUDIO_DEVICE").unwrap();
    let mut menu = MenuController::new(None);
    menu.handle_key(MenuKey::ToggleF1, &store);
    for _ in 0..row {
        menu.handle_key(MenuKey::Down, &store);
    }
    let act = menu.handle_key(MenuKey::Right, &store);
    assert_eq!(
        act,
        MenuAction::AppliedLive { key: "VICTORY_AUDIO_DEVICE", value: "USB DAC".to_owned() }
    );
    assert_eq!(store.snapshot().value("VICTORY_AUDIO_DEVICE"), Some("USB DAC"));
    // Survives a reload from disk, and a vanished device just shows its raw name.
    let reopened = SettingsStore::open_with_env(path, Capabilities::default(), env_from(&[])).unwrap();
    assert_eq!(reopened.snapshot().value("VICTORY_AUDIO_DEVICE"), Some("USB DAC"));
    let act = menu.handle_key(MenuKey::Left, &store);
    assert_eq!(
        act,
        MenuAction::AppliedLive { key: "VICTORY_AUDIO_DEVICE", value: "default".to_owned() }
    );
}

#[test]
fn output_choices_are_sizes_the_switch_accepts() {
    let meta = crate::registry::meta_for(victory_core::output::VAR).expect("listed");
    assert_eq!(victory_core::output::parse_switch(Some(meta.default)), Ok(None));
    for c in meta.values.iter().filter(|c| c.value != meta.default) {
        assert!(matches!(victory_core::output::parse_switch(Some(c.value)), Ok(Some(_))), "{}", c.value);
    }
}
