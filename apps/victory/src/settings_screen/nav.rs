//! Input handling of the settings screen: one [`Nav`] vocabulary for
//! keyboard, pad and mouse, applied to the `MenuController` (which changes the
//! settings) and the remapper page.

use std::time::Instant;

use victory_settings::{Category, MenuAction, MenuController, MenuKey, SettingsStore};
use victory_vulkan::overlay::DiagramRect;

use super::layout::{Hit, scroll_to_show};
use super::{Focus, SettingsScreen};
use crate::keybinds_ui::KeybindsUi;
use crate::ux_polish::ToastQueue;

/// One logical input, whatever device it came from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Nav {
    Up,
    Down,
    Left,
    Right,
    Confirm,
    Back,
    PrevTab,
    NextTab,
    /// Wheel notches, up positive.
    Scroll(i32),
    Hover(f32, f32),
    Click(f32, f32),
}

/// What an input acts on.
pub struct NavCtx<'a> {
    pub menu: &'a mut MenuController,
    pub store: &'a SettingsStore,
    pub keybinds: &'a mut KeybindsUi,
}

impl SettingsScreen {
    /// Applies `nav`; returns the menu actions the host must carry out
    /// (live-applying a setting, closing, ...).
    pub fn nav(&mut self, nav: Nav, cx: &mut NavCtx<'_>) -> Vec<MenuAction> {
        let rows = cx.menu.rows(&cx.store.snapshot());
        let idxs = self.rows_of(&rows);
        let n = idxs.len();
        let remap_rows = self.is_remapper() && self.focus == Focus::Rows;
        let mut out = Vec::new();
        match nav {
            Nav::PrevTab => self.set_cat((self.cat + Category::ALL.len() - 1) % Category::ALL.len(), cx),
            Nav::NextTab => self.set_cat((self.cat + 1) % Category::ALL.len(), cx),
            // The remapper reads its own keys (`remap_input`).
            Nav::Up | Nav::Down | Nav::Left | Nav::Right | Nav::Confirm | Nav::Back if remap_rows => {}
            Nav::Up | Nav::Down if self.focus == Focus::Tabs => {
                let d = if nav == Nav::Up { Category::ALL.len() - 1 } else { 1 };
                self.set_cat((self.cat + d) % Category::ALL.len(), cx);
            }
            Nav::Up | Nav::Down => {
                if n > 0 {
                    let d = if nav == Nav::Up { n - 1 } else { 1 };
                    self.focus_row((self.row + d) % n, &idxs, cx);
                }
            }
            Nav::Right | Nav::Confirm if self.focus == Focus::Tabs => self.enter_rows(&idxs, cx),
            Nav::Left if self.focus == Focus::Tabs => {}
            Nav::Back if self.focus == Focus::Tabs => out.push(cx.menu.handle_key(MenuKey::Cancel, cx.store)),
            Nav::Back => self.leave_rows(cx),
            Nav::Left | Nav::Right | Nav::Confirm => {
                let Some(&g) = idxs.get(self.row) else { return out };
                let key = match nav {
                    Nav::Left => MenuKey::Left,
                    Nav::Right => MenuKey::Right,
                    _ => MenuKey::Confirm,
                };
                if Self::is_setting(&rows[g]) || nav == Nav::Confirm {
                    out.push(self.apply(g, key, cx));
                } else if nav == Nav::Left {
                    self.leave_rows(cx);
                }
            }
            Nav::Scroll(notches) => {
                let cap = self.layout(n).capacity;
                let max = n.saturating_sub(cap);
                self.scroll = (self.scroll as i32 - notches).clamp(0, max as i32) as usize;
            }
            Nav::Hover(x, y) => self.hover_at(x, y, &idxs, cx),
            Nav::Click(x, y) => out.extend(self.click_at(x, y, &rows, &idxs, cx)),
        }
        out
    }

    /// Raw keys for the remapper page while it has focus: arrows pick a
    /// control, Enter listens for its new key, Esc / B goes back to the tabs.
    pub fn remap_input(
        &mut self,
        vks: &[u8],
        pad_new: u32,
        keybinds: &mut KeybindsUi,
        toasts: &mut ToastQueue,
        now: Instant,
    ) {
        if !(self.is_remapper() && self.focus == Focus::Rows) {
            return;
        }
        keybinds.handle_inputs(vks, pad_new, toasts, now);
        if !keybinds.open {
            self.focus = Focus::Tabs;
        }
    }

    fn set_cat(&mut self, cat: usize, cx: &mut NavCtx<'_>) {
        self.cat = cat;
        self.row = 0;
        self.scroll = 0;
        cx.keybinds.listening = false;
        cx.keybinds.pending_conflict = None;
        cx.keybinds.open = self.is_remapper() && self.focus == Focus::Rows;
    }

    fn enter_rows(&mut self, idxs: &[usize], cx: &mut NavCtx<'_>) {
        if self.is_remapper() {
            self.focus = Focus::Rows;
            cx.keybinds.open = true;
            cx.keybinds.listening = false;
        } else if let Some(&g) = idxs.first() {
            self.focus = Focus::Rows;
            self.row = 0;
            self.scroll = 0;
            cx.menu.select(g);
        }
    }

    fn leave_rows(&mut self, cx: &mut NavCtx<'_>) {
        self.focus = Focus::Tabs;
        cx.keybinds.open = false;
        cx.keybinds.listening = false;
    }

    fn focus_row(&mut self, row: usize, idxs: &[usize], cx: &mut NavCtx<'_>) {
        self.row = row;
        let cap = self.layout(idxs.len()).capacity;
        self.scroll = scroll_to_show(self.scroll, row, cap, idxs.len());
        if let Some(&g) = idxs.get(row) {
            cx.menu.select(g);
        }
    }

    fn apply(&mut self, global: usize, key: MenuKey, cx: &mut NavCtx<'_>) -> MenuAction {
        cx.menu.select(global);
        cx.menu.handle_key(key, cx.store)
    }

    fn hover_at(&mut self, x: f32, y: f32, idxs: &[usize], cx: &mut NavCtx<'_>) {
        let layout = self.layout(idxs.len());
        self.hover = layout.hit(x, y);
        let slot = match self.hover {
            Some(Hit::Row(i) | Hit::RowPrev(i) | Hit::RowNext(i)) => Some(i),
            _ => None,
        };
        if let Some(i) = slot {
            let row = self.scroll.min(idxs.len().saturating_sub(layout.capacity)) + i;
            self.focus = Focus::Rows;
            self.focus_row(row, idxs, cx);
        }
    }

    fn click_at(
        &mut self,
        x: f32,
        y: f32,
        rows: &[victory_settings::MenuRowView],
        idxs: &[usize],
        cx: &mut NavCtx<'_>,
    ) -> Vec<MenuAction> {
        let layout = self.layout(idxs.len());
        let first = self.scroll.min(idxs.len().saturating_sub(layout.capacity));
        let mut out = Vec::new();
        match layout.hit(x, y) {
            Some(Hit::Tab(i)) => {
                self.focus = Focus::Tabs;
                self.set_cat(i, cx);
            }
            Some(h @ (Hit::Row(i) | Hit::RowPrev(i) | Hit::RowNext(i))) => {
                let row = first + i;
                let Some(&g) = idxs.get(row) else { return out };
                self.focus = Focus::Rows;
                self.focus_row(row, idxs, cx);
                let key = match h {
                    Hit::RowPrev(_) if Self::is_setting(&rows[g]) => MenuKey::Left,
                    Hit::RowNext(_) if Self::is_setting(&rows[g]) => MenuKey::Right,
                    _ => MenuKey::Confirm,
                };
                out.push(self.apply(g, key, cx));
            }
            Some(Hit::Content) if self.is_remapper() => {
                let p = layout.page;
                let rect = DiagramRect { x: p.x, y: p.y, w: p.w, h: p.h };
                self.focus = Focus::Rows;
                cx.keybinds.open = true;
                cx.keybinds.click_in(rect, x, y);
            }
            _ => {}
        }
        out
    }
}
