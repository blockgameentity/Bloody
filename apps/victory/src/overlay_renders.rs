//! Offscreen renders of the overlay for looking at, not for asserting pixels:
//! every test draws a screen with the same code the window uses, through the
//! CPU reference of the overlay pipeline (`victory_vulkan::overlay::cpu_ref`),
//! into `target/overlay-renders/*.png`, at 1920x1080, 3840x2160 and the
//! Deck's 1280x800. With the title's font and glyph movies in the user's
//! cache they are used (as at runtime); without, the built-in face and the
//! CC0 glyphs are.

use std::path::PathBuf;

use victory_settings::{Capabilities, Category, MenuController, SettingsStore};
use victory_vulkan::overlay::{ButtonSlot, ButtonState, GlyphAtlas, OverlayDrawList, cpu_ref, installed_sheet};

use crate::keybinds_ui::KeybindsUi;
use crate::settings_screen::{Focus, Frame, SettingsScreen};
use crate::ux_polish::ActiveInputDevice;

pub const SIZES: [(u32, u32); 3] = [(1920, 1080), (3840, 2160), (1280, 800)];

/// The atlas and sprite sheet the window would use (title font / glyphs when cached).
pub fn setup() -> GlyphAtlas {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::ui_sprites::install();
    });
    victory_vulkan::overlay::title_font::default_dir()
        .and_then(|d| victory_vulkan::overlay::title_font::load_atlas(&d, victory_vulkan::overlay::DEFAULT_PIXEL_HEIGHT))
        .unwrap_or_else(GlyphAtlas::build_default)
}

/// A background like the title's: its start screen's flat page, or a capture if one is named.
pub fn background(w: u32, h: u32, capture: Option<&str>) -> Vec<u8> {
    capture
        .and_then(|p| cpu_ref::background(std::path::Path::new(p), w, h))
        .unwrap_or_else(|| cpu_ref::flat(w, h, [0x20, 0x20, 0x29, 255]))
}

/// Writes `list` over `bg` to `target/overlay-renders/<name>`.
pub fn save(name: &str, atlas: &GlyphAtlas, list: &OverlayDrawList, w: u32, h: u32, bg: &[u8]) -> PathBuf {
    let sheet = installed_sheet();
    let px = cpu_ref::render(list, atlas, sheet.as_deref(), w, h, bg);
    let path = cpu_ref::render_dir().join(name);
    cpu_ref::write_png(&path, w, h, &px).expect("write render");
    path
}

struct Rig {
    _dir: tempfile::TempDir,
    store: SettingsStore,
    menu: MenuController,
    keybinds: KeybindsUi,
}

impl Rig {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let store =
            SettingsStore::open_with_env(dir.path().join("victory.toml"), Capabilities::default(), Box::new(|_| None))
                .unwrap();
        let mut menu = MenuController::new(None);
        menu.open();
        let keybinds = KeybindsUi::open(dir.path());
        Self { _dir: dir, store, menu, keybinds }
    }

    fn screen(&mut self, name: &str, cat: Category, focus: Focus, row: usize, device: ActiveInputDevice, size: (u32, u32)) {
        let atlas = setup();
        let mut screen = SettingsScreen::default();
        screen.show(cat);
        screen.focus = focus;
        screen.row = row;
        screen.viewport = size;
        let rows = self.menu.rows(&self.store.snapshot());
        self.keybinds.open = focus == Focus::Rows;
        let frame = Frame { rows: &rows, toast: None, keybinds: &self.keybinds, pressed_mask: 0, device };
        let mut list = OverlayDrawList::new();
        screen.render(&atlas, size, &frame, &mut list);
        let bg = background(size.0, size.1, None);
        let p = save(&format!("{name}-{}x{}.png", size.0, size.1), &atlas, &list, size.0, size.1, &bg);
        println!("{}", p.display());
    }
}

#[test]
fn settings_screens_render_at_every_size() {
    let mut rig = Rig::new();
    for size in SIZES {
        rig.screen("settings-display-tabs", Category::Display, Focus::Tabs, 0, ActiveInputDevice::Gamepad, size);
        rig.screen("settings-graphics-rows", Category::Graphics, Focus::Rows, 2, ActiveInputDevice::Keyboard, size);
        rig.screen("settings-controls-pad", Category::Controls, Focus::Rows, 0, ActiveInputDevice::Gamepad, size);
        rig.screen("settings-controls-keys", Category::Controls, Focus::Tabs, 0, ActiveInputDevice::Keyboard, size);
    }
}

#[test]
fn menu_button_renders_in_every_state() {
    let atlas = setup();
    for size in SIZES {
        let bg = background(size.0, size.1, std::env::var("OVERLAY_BG").ok().as_deref());
        for (state, tag) in [(ButtonState::Normal, "normal"), (ButtonState::Focused, "focused"), (ButtonState::Hovered, "hovered")] {
            let mut list = OverlayDrawList::new();
            let hint = crate::ux_context::video_settings_hint(if state == ButtonState::Focused {
                ActiveInputDevice::Gamepad
            } else {
                ActiveInputDevice::Keyboard
            });
            list.push_menu_button(&atlas, size, ButtonSlot { top: 0.62 }, "Video Settings", hint, state);
            let p = save(&format!("menu-button-{tag}-{}x{}.png", size.0, size.1), &atlas, &list, size.0, size.1, &bg);
            println!("{}", p.display());
        }
    }
}
