//! The full-screen PC settings screen: categories down the left, the selected
//! category's rows across the rest of the screen, a one-line help for the
//! focused row and the title's button prompts bottom right. It replaces the
//! picture the way the title's own settings pages do (no popup, no fade).
//!
//! This module is the model and the input handling; `layout` is the geometry
//! (pure, unit-tested) and `render` draws it. Nothing here runs while closed.

pub mod layout;
mod input;
mod nav;
mod render;

use victory_settings::{Category, MenuRowView, RowKind, category_of_row};

pub use layout::{Hit, Layout};
pub use input::{FrameInput, handle_open, toggle_requested};
#[cfg(test)]
pub use nav::{Nav, NavCtx};
pub use render::Frame;

/// Where the d-pad / arrows act.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Focus {
    /// The category column.
    Tabs,
    /// The rows (or the remapper page) of the open category.
    Rows,
}

/// State of the settings screen. Whether it is open is the
/// `MenuController`'s (shared with the input mask); this holds only where the
/// cursor is.
#[derive(Debug)]
pub struct SettingsScreen {
    pub cat: usize,
    pub focus: Focus,
    /// Index among the open category's rows (see [`SettingsScreen::rows_of`]).
    pub row: usize,
    pub scroll: usize,
    pub hover: Option<Hit>,
    /// Window size of the last drawn frame, for hit-testing input.
    pub viewport: (u32, u32),
}

impl Default for SettingsScreen {
    fn default() -> Self {
        Self { cat: 0, focus: Focus::Tabs, row: 0, scroll: 0, hover: None, viewport: (1920, 1080) }
    }
}

impl SettingsScreen {
    pub fn category(&self) -> Category {
        Category::ALL[self.cat.min(Category::ALL.len() - 1)]
    }

    /// Whether the open category is the remapper / controller layout page.
    pub fn is_remapper(&self) -> bool {
        self.category() == Category::Controls
    }

    /// Opens on `cat` with the cursor on the category column.
    pub fn show(&mut self, cat: Category) {
        self.cat = Category::ALL.iter().position(|c| *c == cat).unwrap_or(0);
        self.focus = Focus::Tabs;
        self.row = 0;
        self.scroll = 0;
        self.hover = None;
    }

    /// Global row indices (into `MenuController::rows`) shown in the open
    /// category. The Controls page has none: it is the remapper.
    pub fn rows_of(&self, rows: &[MenuRowView]) -> Vec<usize> {
        if self.is_remapper() {
            return Vec::new();
        }
        let cat = self.category();
        (0..rows.len()).filter(|&i| category_of_row(&rows[i]) == cat).collect()
    }

    /// Rows of the open category in layout terms: `(label, value, row view)`.
    pub fn layout(&self, n_rows: usize) -> Layout {
        Layout::compute(self.viewport, Category::ALL.len(), n_rows, self.scroll)
    }

    /// Whether row `r` of the category accepts value changes.
    pub fn is_setting(row: &MenuRowView) -> bool {
        matches!(row.kind, RowKind::Setting { .. })
    }
}

#[cfg(test)]
mod tests;
