//! Pure, UI-agnostic overlay menu state machine for `victory-settings`.

use std::time::{Duration, Instant};

use crate::registry::{Apply, REGISTRY, Settings};
use crate::store::SettingsStore;

/// Hold duration for `View + Menu` gamepad chord toggle.
pub const CHORD_HOLD: Duration = Duration::from_secs(1);

/// Logical navigation/action input delivered to [`MenuController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuKey {
    ToggleF1,
    Up,
    Down,
    Left,
    Right,
    Confirm,
    Cancel,
}

/// Outcome returned to the host/overlay layer after handling an input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MenuAction {
    None,
    Opened,
    Closed,
    Redraw,
    AppliedLive { key: &'static str, value: String },
    StagedRestart { key: &'static str, value: String },
    RestartNow,
    OpenFolder,
    OpenKeybinds,
    ResetDefaults,
}

/// Kind of row in the rendered menu list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowKind {
    Setting { key: &'static str, apply: Apply },
    ActionKeybinds,
    ActionRestartNow,
    ActionOpenFolder,
    ActionResetDefaults,
    ActionClose,
}

/// Render-ready row description consumed by the overlay renderer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MenuRowView {
    pub kind: RowKind,
    pub label: String,
    pub value: String,
    pub badge: Option<&'static str>,
    pub note: Option<String>,
    pub help: &'static str,
    pub selected: bool,
    pub read_only: bool,
}

const ACTION_ROWS: &[(RowKind, &str, &str)] = &[
    (
        RowKind::ActionKeybinds,
        "Controller & Keybinds",
        "Inspect live Xbox/PlayStation pad layout and rebind keyboard controls.",
    ),
    (
        RowKind::ActionRestartNow,
        "Restart Now",
        "Save staged changes and relaunch with new settings.",
    ),
    (
        RowKind::ActionOpenFolder,
        "Open Folder",
        "Open the directory containing victory.toml.",
    ),
    (
        RowKind::ActionResetDefaults,
        "Reset to Defaults",
        "Restore all settings in victory.toml to defaults.",
    ),
    (
        RowKind::ActionClose,
        "Close Menu",
        "Return control to the game (F1 or B / Esc).",
    ),
];

/// Pure state machine driving overlay menu navigation and edits.
#[derive(Debug)]
pub struct MenuController {
    open: bool,
    selected: usize,
    restart_required: bool,
    toast: Option<String>,
    chord_since: Option<Instant>,
    chord_fired: bool,
}

impl Default for MenuController {
    fn default() -> Self {
        Self::new(None)
    }
}

impl MenuController {
    /// Creates a new closed controller, surfacing `startup_toast` if any.
    pub fn new(startup_toast: Option<String>) -> Self {
        Self {
            open: false,
            selected: 0,
            restart_required: false,
            toast: startup_toast,
            chord_since: None,
            chord_fired: false,
        }
    }

    pub fn is_open(&self) -> bool {
        self.open
    }

    /// Opens the menu (no-op when already open); returns `true` on a change.
    pub fn open(&mut self) -> bool {
        !std::mem::replace(&mut self.open, true)
    }

    /// Focuses the row at global index `idx` (registry rows, then actions).
    pub fn select(&mut self, idx: usize) {
        self.selected = idx.min(self.row_count().saturating_sub(1));
    }

    pub fn selected_index(&self) -> usize {
        self.selected
    }

    pub fn restart_required(&self) -> bool {
        self.restart_required
    }

    pub fn toast(&self) -> Option<&str> {
        self.toast.as_deref()
    }

    pub fn clear_toast(&mut self) {
        self.toast = None;
    }

    pub fn row_count(&self) -> usize {
        REGISTRY.len() + ACTION_ROWS.len()
    }

    /// Updates the `View + Menu` 1-second hold chord; returns `true` on the
    /// single frame the chord completes and toggles the menu.
    pub fn update_gamepad_chord(&mut self, view_held: bool, menu_held: bool, now: Instant) -> bool {
        if !(view_held && menu_held) {
            self.chord_since = None;
            self.chord_fired = false;
            return false;
        }
        let started = *self.chord_since.get_or_insert(now);
        if !self.chord_fired && now.saturating_duration_since(started) >= CHORD_HOLD {
            self.chord_fired = true;
            self.open = !self.open;
            return true;
        }
        false
    }

    /// Handles a logical menu input against `store`.
    pub fn handle_key(&mut self, key: MenuKey, store: &SettingsStore) -> MenuAction {
        if key == MenuKey::ToggleF1 {
            self.open = !self.open;
            return if self.open {
                MenuAction::Opened
            } else {
                MenuAction::Closed
            };
        }
        if !self.open {
            return MenuAction::None;
        }
        let total = self.row_count();
        match key {
            MenuKey::Cancel => {
                self.open = false;
                MenuAction::Closed
            }
            MenuKey::Up => {
                self.selected = (self.selected + total - 1) % total;
                MenuAction::Redraw
            }
            MenuKey::Down => {
                self.selected = (self.selected + 1) % total;
                MenuAction::Redraw
            }
            MenuKey::Left => self.step_setting(-1, store),
            MenuKey::Right => self.step_setting(1, store),
            MenuKey::Confirm => self.activate_selected(store),
            MenuKey::ToggleF1 => unreachable!(),
        }
    }

    fn step_setting(&mut self, delta: isize, store: &SettingsStore) -> MenuAction {
        let Some(meta) = REGISTRY.get(self.selected) else {
            return MenuAction::None;
        };
        let snap = store.snapshot();
        let Some(row) = snap.get(meta.key) else {
            return MenuAction::None;
        };
        if let Some(env_val) = &row.env_override {
            self.toast = Some(format!("Locked: set by {}={env_val}", meta.key));
            return MenuAction::Redraw;
        }
        if let Some(reason) = &row.disabled_reason {
            self.toast = Some(reason.clone());
            return MenuAction::Redraw;
        }
        let choices = crate::dynamic::candidates(meta);
        if choices.is_empty() {
            return MenuAction::None;
        }
        let cur_idx = choices
            .iter()
            .position(|(v, _)| *v == row.value)
            .unwrap_or(0);
        let len = choices.len() as isize;
        let next_idx = ((cur_idx as isize + delta).rem_euclid(len)) as usize;
        let next_val = choices[next_idx].0.clone();
        if next_val == row.value {
            return MenuAction::None;
        }

        let stage_pending = meta.apply == Apply::Restart;
        match store.set_value(meta.key, &next_val, stage_pending) {
            Ok(Apply::Live) => {
                self.toast = Some(format!("{}: {}", meta.label, choices[next_idx].1));
                MenuAction::AppliedLive {
                    key: meta.key,
                    value: next_val,
                }
            }
            Ok(Apply::Restart) => {
                self.restart_required = true;
                self.toast = Some(format!("{} applies after restart", meta.label));
                MenuAction::StagedRestart {
                    key: meta.key,
                    value: next_val,
                }
            }
            Err(e) => {
                self.toast = Some(format!("Save failed: {e}"));
                MenuAction::Redraw
            }
        }
    }

    fn activate_selected(&mut self, store: &SettingsStore) -> MenuAction {
        if self.selected < REGISTRY.len() {
            return self.step_setting(1, store);
        }
        let action_idx = self.selected - REGISTRY.len();
        match ACTION_ROWS[action_idx].0 {
            RowKind::ActionKeybinds => MenuAction::OpenKeybinds,
            RowKind::ActionRestartNow => MenuAction::RestartNow,
            RowKind::ActionOpenFolder => MenuAction::OpenFolder,
            RowKind::ActionResetDefaults => match store.reset_defaults() {
                Ok(()) => {
                    self.restart_required = true;
                    self.toast = Some("Settings reset to defaults".to_owned());
                    MenuAction::ResetDefaults
                }
                Err(e) => {
                    self.toast = Some(format!("Reset failed: {e}"));
                    MenuAction::Redraw
                }
            },
            RowKind::ActionClose => {
                self.open = false;
                MenuAction::Closed
            }
            RowKind::Setting { .. } => unreachable!(),
        }
    }

    /// Builds a render-ready view of every row against `settings`.
    pub fn rows(&self, settings: &Settings) -> Vec<MenuRowView> {
        let mut out = Vec::with_capacity(self.row_count());
        for (idx, row) in settings.rows.iter().enumerate() {
            let note = if row.env_override.is_some() {
                Some(format!("set by {}", row.meta.key))
            } else {
                row.disabled_reason.clone()
            };
            let badge = match row.meta.apply {
                Apply::Live => Some("Live"),
                Apply::Restart => Some("Applies after restart"),
            };
            out.push(MenuRowView {
                kind: RowKind::Setting {
                    key: row.meta.key,
                    apply: row.meta.apply,
                },
                label: row.meta.label.to_owned(),
                value: row.value_label().to_owned(),
                badge,
                note,
                help: row.meta.help,
                selected: idx == self.selected,
                read_only: row.is_read_only(),
            });
        }
        for (offset, &(kind, label, help)) in ACTION_ROWS.iter().enumerate() {
            let idx = settings.rows.len() + offset;
            let value = if kind == RowKind::ActionRestartNow && self.restart_required {
                "Restart pending".to_owned()
            } else {
                String::new()
            };
            out.push(MenuRowView {
                kind,
                label: label.to_owned(),
                value,
                badge: None,
                note: None,
                help,
                selected: idx == self.selected,
                read_only: false,
            });
        }
        out
    }
}
