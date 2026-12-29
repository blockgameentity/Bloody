use std::time::Instant;

use victory_settings::{Capabilities, Category, MenuController, SettingsStore};
use victory_vulkan::overlay::{GlyphAtlas, OverlayDrawList};

use super::render::Frame;
use super::*;
use crate::keybinds_ui::KeybindsUi;
use crate::ux_polish::{ActiveInputDevice, ToastQueue};

struct Rig {
    _dir: tempfile::TempDir,
    store: SettingsStore,
    menu: MenuController,
    keybinds: KeybindsUi,
    screen: SettingsScreen,
}

impl Rig {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let store = SettingsStore::open_with_env(
            dir.path().join("victory.toml"),
            Capabilities::default(),
            Box::new(|_| None),
        )
        .unwrap();
        let mut menu = MenuController::new(None);
        menu.open();
        let keybinds = KeybindsUi::open(dir.path());
        Self { _dir: dir, store, menu, keybinds, screen: SettingsScreen::default() }
    }

    fn nav(&mut self, n: Nav) -> Vec<victory_settings::MenuAction> {
        let mut cx = NavCtx { menu: &mut self.menu, store: &self.store, keybinds: &mut self.keybinds };
        self.screen.nav(n, &mut cx)
    }

    fn rows(&self) -> Vec<victory_settings::MenuRowView> {
        self.menu.rows(&self.store.snapshot())
    }

    fn labels(&self, cat: Category) -> Vec<String> {
        let mut s = SettingsScreen::default();
        s.show(cat);
        let rows = self.rows();
        s.rows_of(&rows).into_iter().map(|i| rows[i].label.clone()).collect()
    }
}

#[test]
fn every_category_but_controls_lists_rows_and_audio_has_its_rows() {
    let rig = Rig::new();
    for cat in [Category::Display, Category::Graphics, Category::Audio, Category::Performance, Category::Advanced] {
        assert!(!rig.labels(cat).is_empty(), "{cat:?} is empty");
    }
    assert!(rig.labels(Category::Audio).iter().any(|l| l == "Audio Output"));
    assert!(rig.labels(Category::Display).iter().any(|l| l == "V-Sync"));
    assert!(rig.labels(Category::Graphics).iter().any(|l| l == "DLSS Super Resolution"));
    assert!(rig.labels(Category::Controls).is_empty(), "Controls is the remapper page");
    // Every registry row and action is on exactly one page (Controls' action is the page itself).
    let total: usize = Category::ALL.iter().map(|c| rig.labels(*c).len()).sum();
    assert_eq!(total + 1, rig.rows().len());
}

#[test]
fn category_switching_by_arrows_bumpers_and_wrapping() {
    let mut rig = Rig::new();
    assert_eq!((rig.screen.cat, rig.screen.focus), (0, Focus::Tabs));
    rig.nav(Nav::Down);
    assert_eq!(rig.screen.category(), Category::Graphics);
    rig.nav(Nav::NextTab);
    assert_eq!(rig.screen.category(), Category::Audio);
    rig.nav(Nav::PrevTab);
    rig.nav(Nav::PrevTab);
    rig.nav(Nav::PrevTab);
    assert_eq!(rig.screen.category(), Category::Advanced, "wraps backwards");
    rig.nav(Nav::Down);
    assert_eq!(rig.screen.category(), Category::Display, "wraps forwards");
}

#[test]
fn rows_step_values_and_back_returns_then_closes() {
    let mut rig = Rig::new();
    rig.nav(Nav::Confirm);
    assert_eq!(rig.screen.focus, Focus::Rows);
    let before = rig.store.snapshot().value("VICTORY_VSYNC").unwrap().to_owned();
    // Row 0 of Display is V-Sync; Right steps it.
    let acts = rig.nav(Nav::Right);
    assert!(matches!(acts.as_slice(), [victory_settings::MenuAction::AppliedLive { key: "VICTORY_VSYNC", .. }]));
    assert_ne!(rig.store.snapshot().value("VICTORY_VSYNC").unwrap(), before);
    rig.nav(Nav::Down);
    assert_eq!(rig.screen.row, 1);
    rig.nav(Nav::Back);
    assert_eq!(rig.screen.focus, Focus::Tabs);
    assert!(rig.menu.is_open());
    rig.nav(Nav::Back);
    assert!(!rig.menu.is_open(), "Back on the category column closes the screen");
}

#[test]
fn remapper_page_is_reachable_and_takes_a_rebind() {
    let mut rig = Rig::new();
    for _ in 0..3 {
        rig.nav(Nav::Down);
    }
    assert!(rig.screen.is_remapper());
    rig.nav(Nav::Confirm);
    assert_eq!(rig.screen.focus, Focus::Rows);
    assert!(rig.keybinds.open);
    let mut toasts = ToastQueue::default();
    let now = Instant::now();
    rig.keybinds.selected_idx = 1;
    rig.screen.remap_input(&[0x0D], 0, &mut rig.keybinds, &mut toasts, now);
    assert!(rig.keybinds.listening);
    rig.screen.remap_input(b"H", 0, &mut rig.keybinds, &mut toasts, now);
    assert!(!rig.keybinds.listening);
    assert_eq!(rig.keybinds.to_diagram_state(0).binding_for(victory_vulkan::overlay::ControlId::LeftTrigger), "H");
    // Esc leaves the page for the tabs, not the whole screen.
    rig.screen.remap_input(&[0x1B], 0, &mut rig.keybinds, &mut toasts, now);
    assert_eq!(rig.screen.focus, Focus::Tabs);
    assert!(rig.menu.is_open());
    // Bumper switches category and drops the page's focus.
    rig.nav(Nav::Confirm);
    rig.nav(Nav::NextTab);
    assert!(!rig.keybinds.open);
}

#[test]
fn mouse_hover_click_and_wheel() {
    let mut rig = Rig::new();
    rig.screen.viewport = (1920, 1080);
    let n = rig.labels(Category::Display).len();
    let lay = rig.screen.layout(n);
    let t = lay.tabs[2];
    rig.nav(Nav::Click(t.x + 10.0, t.y + 10.0));
    assert_eq!(rig.screen.category(), Category::Audio);

    rig.nav(Nav::Click(lay.tabs[0].x + 5.0, lay.tabs[0].y + 5.0));
    let r = lay.rows[0];
    rig.nav(Nav::Hover(r.x + 10.0, r.y + 5.0));
    assert_eq!(rig.screen.focus, Focus::Rows);
    let before = rig.store.snapshot().value("VICTORY_VSYNC").unwrap().to_owned();
    let acts = rig.nav(Nav::Click(r.x + r.w * 0.9, r.y + 5.0));
    assert!(!acts.is_empty());
    assert_ne!(rig.store.snapshot().value("VICTORY_VSYNC").unwrap(), before);

    // Clicking a Controls tab then the page selects a control through its callout.
    let lay = rig.screen.layout(0);
    rig.nav(Nav::Click(lay.tabs[3].x + 5.0, lay.tabs[3].y + 5.0));
    assert!(rig.screen.is_remapper());
    let p = layout_page(&rig);
    rig.nav(Nav::Click(p.0, p.1));
    assert_eq!(rig.screen.focus, Focus::Rows);
    assert!(rig.keybinds.open);

    rig.nav(Nav::Click(lay.tabs[0].x + 5.0, lay.tabs[0].y + 5.0));
    rig.nav(Nav::Scroll(-3));
    assert_eq!(rig.screen.scroll, 0, "short pages do not scroll");
    // Graphics has more rows than fit at 720p: the wheel scrolls and clamps.
    rig.screen.viewport = (1280, 720);
    rig.nav(Nav::Click(lay.tabs[1].x * 0.67 + 5.0, lay.tabs[1].y * 0.67 + 5.0));
    assert_eq!(rig.screen.category(), Category::Graphics);
    let n = rig.labels(Category::Graphics).len();
    let cap = rig.screen.layout(n).capacity;
    assert!(n > cap, "{n} rows should overflow {cap}");
    rig.nav(Nav::Scroll(-50));
    assert_eq!(rig.screen.scroll, n - cap);
    rig.nav(Nav::Scroll(50));
    assert_eq!(rig.screen.scroll, 0);
}

fn layout_page(rig: &Rig) -> (f32, f32) {
    let p = rig.screen.layout(0).page;
    let pill = victory_vulkan::overlay::pill_rect(
        victory_vulkan::overlay::DiagramRect { x: p.x, y: p.y, w: p.w, h: p.h },
        rig.keybinds.effective_style(),
        victory_vulkan::overlay::ControlId::A,
    );
    (pill.x + pill.w * 0.5, pill.y + pill.h * 0.5)
}

#[test]
fn every_category_renders_inside_the_window_at_every_size() {
    let mut rig = Rig::new();
    let atlas = GlyphAtlas::build_default();
    for vp in [(1280u32, 720u32), (1920, 1080), (3840, 2160)] {
        for (i, cat) in Category::ALL.iter().enumerate() {
            for focus in [Focus::Tabs, Focus::Rows] {
                rig.screen.show(*cat);
                rig.screen.focus = focus;
                let rows = rig.rows();
                let frame = Frame {
                    rows: &rows,
                    toast: Some("Applied"),
                    keybinds: &rig.keybinds,
                    pressed_mask: 0,
                    device: ActiveInputDevice::Gamepad,
                };
                let mut list = OverlayDrawList::new();
                rig.screen.render(&atlas, vp, &frame, &mut list);
                assert!(list.quads.len() > 100, "{cat:?} drew {} quads", list.quads.len());
                for q in &list.quads {
                    assert!(q.x >= -1.0 && q.y >= -1.0, "{cat:?} {q:?} at {vp:?} (tab {i})");
                    assert!(q.x + q.w <= vp.0 as f32 + 2.0 && q.y + q.h <= vp.1 as f32 + 2.0, "{cat:?} {q:?} at {vp:?}");
                }
            }
        }
    }
}

#[test]
fn row_text_fits_its_row_with_the_longest_value() {
    let atlas = GlyphAtlas::build_default();
    let rig = Rig::new();
    let rows = rig.rows();
    let lay = Layout::compute((1280, 720), 6, 14, 0);
    let ts = lay.unit;
    let pad = lay.viewport.0 * 0.012;
    for r in &rows {
        let need = atlas.measure_width(&r.label, ts) + atlas.measure_width(&r.value, ts) + pad * 6.0;
        assert!(need < lay.rows[0].w, "{} / {} needs {need} of {}", r.label, r.value, lay.rows[0].w);
    }
}

#[test]
fn reflex2_and_frame_warp_are_live_adjustable_in_graphics_video_settings() {
    let mut rig = Rig::new();
    let labels = rig.labels(Category::Graphics);
    let reflex_idx = labels.iter().position(|l| l == "NVIDIA Reflex 2").expect("Reflex 2 in Graphics");
    let fw_idx = labels.iter().position(|l| l == "Frame Warp").expect("Frame Warp in Graphics");

    rig.screen.show(Category::Graphics);
    rig.nav(Nav::Confirm);
    for _ in 0..reflex_idx {
        rig.nav(Nav::Down);
    }
    let acts = rig.nav(Nav::Right);
    assert!(matches!(
        acts.as_slice(),
        [victory_settings::MenuAction::AppliedLive { key: "VICTORY_REFLEX", .. }]
    ));
    assert_eq!(rig.store.snapshot().value("VICTORY_REFLEX"), Some("on"));

    rig.screen.show(Category::Graphics);
    rig.nav(Nav::Confirm);
    for _ in 0..fw_idx {
        rig.nav(Nav::Down);
    }
    let acts = rig.nav(Nav::Right);
    assert!(matches!(
        acts.as_slice(),
        [victory_settings::MenuAction::AppliedLive { key: "VICTORY_FRAME_WARP", .. }]
    ));
    assert_eq!(rig.store.snapshot().value("VICTORY_FRAME_WARP"), Some("off"));
}
