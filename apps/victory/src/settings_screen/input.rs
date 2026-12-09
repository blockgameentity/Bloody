//! Turns one frame of raw keyboard / pad / mouse state into [`Nav`]s while the
//! settings screen is open.

use std::time::Instant;

use victory_input::bits as pad_bits;
use victory_settings::{MenuAction, MenuController, MenuKey, SettingsStore};

use super::nav::{Nav, NavCtx};
use super::{Focus, SettingsScreen};
use crate::keybinds_ui::KeybindsUi;
use crate::ux_polish::ToastQueue;

const VK_BACK: u8 = 0x08;
const VK_TAB: u8 = 0x09;
const VK_RETURN: u8 = 0x0D;
const VK_ESCAPE: u8 = 0x1B;
const VK_LEFT: u8 = 0x25;
const VK_UP: u8 = 0x26;
const VK_RIGHT: u8 = 0x27;
const VK_DOWN: u8 = 0x28;
const VK_E: u8 = 0x45;
const VK_O: u8 = 0x4F;
const VK_Q: u8 = 0x51;
const VK_F1: u8 = 0x70;

const PAD_MENU: u32 = pad_bits::START as u32;
const PAD_LB: u32 = pad_bits::LEFT_BUMPER as u32;
const PAD_RB: u32 = pad_bits::RIGHT_BUMPER as u32;
const PAD_A: u32 = pad_bits::A as u32;
const PAD_B: u32 = pad_bits::B as u32;
const PAD_UP: u32 = pad_bits::DPAD_UP as u32;
const PAD_DOWN: u32 = pad_bits::DPAD_DOWN as u32;
const PAD_LEFT: u32 = pad_bits::DPAD_LEFT as u32;
const PAD_RIGHT: u32 = pad_bits::DPAD_RIGHT as u32;

/// Raw input of one frame (edges, not levels).
pub struct FrameInput<'a> {
    pub newly_vks: &'a [u8],
    pub pad_new: u32,
    pub cursor: Option<(f32, f32)>,
    pub cursor_moved: bool,
    pub click: Option<(f32, f32)>,
    pub scroll: i32,
}

/// Whether a key chord asks to open or close the screen from anywhere.
pub fn toggle_requested(f: &FrameInput<'_>) -> bool {
    f.newly_vks.contains(&VK_F1)
}

/// Handles a frame while the screen is open; returns the actions for the host.
pub fn handle_open(
    screen: &mut SettingsScreen,
    menu: &mut MenuController,
    store: &SettingsStore,
    keybinds: &mut KeybindsUi,
    toasts: &mut ToastQueue,
    f: &FrameInput<'_>,
    now: Instant,
) -> Vec<MenuAction> {
    let has = |vk: u8| f.newly_vks.contains(&vk);
    let mut actions = Vec::new();
    let listening = keybinds.listening;

    // Close from anywhere (not while a key is being captured for a binding).
    if !listening && (has(VK_F1) || has(VK_O) || f.pad_new & PAD_MENU != 0) {
        actions.push(menu.handle_key(MenuKey::Cancel, store));
        return actions;
    }

    let mut navs: Vec<Nav> = Vec::new();
    let conflict = keybinds.pending_conflict.is_some();
    if !listening {
        if f.pad_new & PAD_LB != 0 || has(VK_Q) {
            navs.push(Nav::PrevTab);
        }
        if f.pad_new & PAD_RB != 0 || has(VK_E) || (has(VK_TAB) && !conflict) {
            navs.push(Nav::NextTab);
        }
    }
    let remap_rows = screen.is_remapper() && screen.focus == Focus::Rows;
    if remap_rows {
        screen.remap_input(f.newly_vks, f.pad_new, keybinds, toasts, now);
    } else {
        if has(VK_UP) || f.pad_new & PAD_UP != 0 {
            navs.push(Nav::Up);
        }
        if has(VK_DOWN) || f.pad_new & PAD_DOWN != 0 {
            navs.push(Nav::Down);
        }
        if has(VK_LEFT) || f.pad_new & PAD_LEFT != 0 {
            navs.push(Nav::Left);
        }
        if has(VK_RIGHT) || f.pad_new & PAD_RIGHT != 0 {
            navs.push(Nav::Right);
        }
        if has(VK_RETURN) || f.pad_new & PAD_A != 0 {
            navs.push(Nav::Confirm);
        }
        if has(VK_ESCAPE) || has(VK_BACK) || f.pad_new & PAD_B != 0 {
            navs.push(Nav::Back);
        }
    }
    if let (true, Some((x, y))) = (f.cursor_moved, f.cursor) {
        navs.push(Nav::Hover(x, y));
    }
    if let Some((x, y)) = f.click {
        navs.push(Nav::Click(x, y));
    }
    if f.scroll != 0 {
        navs.push(Nav::Scroll(f.scroll));
    }

    for nav in navs {
        let mut cx = NavCtx { menu, store, keybinds };
        actions.extend(screen.nav(nav, &mut cx));
        if !menu.is_open() {
            break;
        }
    }
    actions
}
