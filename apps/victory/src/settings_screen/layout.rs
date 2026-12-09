//! Pure geometry of the full-screen settings screen: every size is a fraction
//! of the window height (the title lays out at 4K and scales), so the same
//! code serves 720p to 4K. No atlas, no GPU: tests check fit and hit-testing.

/// Axis-aligned rectangle in window pixels (top-left origin).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px < self.x + self.w && py >= self.y && py < self.y + self.h
    }

    pub fn right(&self) -> f32 {
        self.x + self.w
    }

    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }
}

/// Where the pointer is, as far as the screen's widgets go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    /// Category tab `n` in the left column.
    Tab(usize),
    /// Visible row slot `n` (index into [`Layout::rows`], not the item index).
    Row(usize),
    /// The left half of a row's value (step back).
    RowPrev(usize),
    /// The right half of a row's value (step forward).
    RowNext(usize),
    /// Anywhere else inside the content panel (the remapper page's diagram).
    Content,
}

/// Resolved rectangles for one frame.
#[derive(Clone, Debug)]
pub struct Layout {
    pub viewport: (f32, f32),
    /// Window height / 1080: the unit every size below is a multiple of.
    pub unit: f32,
    pub title: Rect,
    pub tabs: Vec<Rect>,
    /// The selected category's name and underline, above its rows.
    pub heading: Rect,
    pub content: Rect,
    /// Below the heading down to the help line: the rows, or the remapper page.
    pub page: Rect,
    /// Rows currently visible (at most [`Layout::capacity`]).
    pub rows: Vec<Rect>,
    pub capacity: usize,
    pub help: Rect,
    pub footer: Rect,
}

/// Row height as a fraction of window height.
const ROW_H: f32 = 0.058;
/// Tab height as a fraction of window height.
const TAB_H: f32 = 0.0625;

impl Layout {
    /// Geometry for `tabs` categories and `n_rows` rows of the open category,
    /// the first visible being `scroll`.
    pub fn compute(viewport: (u32, u32), tabs: usize, n_rows: usize, scroll: usize) -> Self {
        let (w, h) = (viewport.0 as f32, viewport.1 as f32);
        let unit = (h / 1080.0).max(0.25);
        // Proportions measured off the title's own LEGAL NOTICES screen: list at
        // 1.7 % / heading at 6.7 % / first row at 16 % of the window height.
        let mx = (w * 0.03).round();
        let title = Rect { x: mx, y: (h * 0.06).round(), w: w - mx * 2.0, h: (h * 0.085).round() };
        let top = (h * 0.165).round();
        let footer_h = (h * 0.06).round();
        let footer = Rect { x: mx, y: h - footer_h - (h * 0.035).round(), w: w - mx * 2.0, h: footer_h };
        let help_h = (h * 0.07).round();

        let tab_w = (w * 0.25).round();
        let tab_h = (h * TAB_H).round();
        let tab_rects = (0..tabs)
            .map(|i| Rect { x: mx, y: top + tab_h * i as f32, w: tab_w, h: tab_h })
            .collect();

        let cx = mx + tab_w + (w * 0.045).round();
        let content = Rect { x: cx, y: top, w: (w - mx - cx).max(1.0), h: (footer.y - top).max(1.0) };
        let help = Rect { x: cx, y: footer.y - help_h * 0.9, w: content.w, h: help_h };
        let heading = Rect { x: cx, y: top, w: content.w, h: (h * 0.07).round() };
        let page_top = heading.bottom() + (h * 0.012).round();
        let page = Rect { x: cx, y: page_top, w: content.w, h: (help.y - page_top).max(1.0) };

        let row_h = (h * ROW_H).round();
        let rows_top = heading.bottom() + (h * 0.012).round();
        let capacity = (((help.y - rows_top) / row_h).floor() as usize).max(1);
        let first = scroll.min(n_rows.saturating_sub(capacity));
        let shown = n_rows.saturating_sub(first).min(capacity);
        let rows = (0..shown)
            .map(|i| Rect { x: cx, y: rows_top + row_h * i as f32, w: content.w, h: row_h })
            .collect();
        Self { viewport: (w, h), unit, title, tabs: tab_rects, heading, content, page, rows, capacity, help, footer }
    }

    /// The widget under `(px, py)`.
    pub fn hit(&self, px: f32, py: f32) -> Option<Hit> {
        if let Some(i) = self.tabs.iter().position(|r| r.contains(px, py)) {
            return Some(Hit::Tab(i));
        }
        if let Some(i) = self.rows.iter().position(|r| r.contains(px, py)) {
            let r = self.rows[i];
            // Values sit in the right 45 % of a row; a click there steps them.
            let split = r.x + r.w * 0.725;
            return Some(if px < r.x + r.w * 0.5 {
                Hit::Row(i)
            } else if px < split {
                Hit::RowPrev(i)
            } else {
                Hit::RowNext(i)
            });
        }
        self.content.contains(px, py).then_some(Hit::Content)
    }
}

/// First visible row so that `row` is on screen, moving as little as possible.
pub fn scroll_to_show(scroll: usize, row: usize, capacity: usize, n_rows: usize) -> usize {
    let capacity = capacity.max(1);
    let s = if row < scroll {
        row
    } else if row >= scroll + capacity {
        row + 1 - capacity
    } else {
        scroll
    };
    s.min(n_rows.saturating_sub(capacity))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZES: [(u32, u32); 4] = [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)];

    #[test]
    fn every_widget_fits_in_the_window_at_every_size() {
        for vp in SIZES {
            let l = Layout::compute(vp, 6, 20, 0);
            let (w, h) = (vp.0 as f32, vp.1 as f32);
            let inside = |r: &Rect| r.x >= 0.0 && r.y >= 0.0 && r.right() <= w && r.bottom() <= h;
            assert!(inside(&l.title) && inside(&l.page) && inside(&l.content) && inside(&l.help) && inside(&l.footer));
            assert_eq!(l.tabs.len(), 6);
            for r in l.tabs.iter().chain(&l.rows) {
                assert!(inside(r), "{r:?} outside {vp:?}");
            }
            assert!(l.tabs.last().unwrap().bottom() <= l.footer.y, "tabs overlap footer at {vp:?}");
            assert!(l.rows.last().unwrap().bottom() <= l.help.y + 0.5);
            assert!(l.capacity >= 8, "only {} rows fit at {vp:?}", l.capacity);
        }
    }

    #[test]
    fn hit_testing_finds_tabs_rows_and_value_halves() {
        let l = Layout::compute((1920, 1080), 6, 4, 0);
        let t = l.tabs[3];
        assert_eq!(l.hit(t.x + 5.0, t.y + 5.0), Some(Hit::Tab(3)));
        let r = l.rows[2];
        assert_eq!(l.hit(r.x + 10.0, r.y + 5.0), Some(Hit::Row(2)));
        assert_eq!(l.hit(r.x + r.w * 0.6, r.y + 5.0), Some(Hit::RowPrev(2)));
        assert_eq!(l.hit(r.x + r.w * 0.9, r.y + 5.0), Some(Hit::RowNext(2)));
        assert_eq!(l.hit(1.0, 1.0), None);
        let below = l.rows[3].bottom() + 2.0;
        assert_eq!(l.hit(r.x + 10.0, below), Some(Hit::Content));
    }

    #[test]
    fn scrolling_keeps_the_focused_row_visible_and_clamps() {
        assert_eq!(scroll_to_show(0, 3, 10, 30), 0);
        assert_eq!(scroll_to_show(0, 12, 10, 30), 3);
        assert_eq!(scroll_to_show(8, 2, 10, 30), 2);
        assert_eq!(scroll_to_show(20, 29, 10, 30), 20);
        assert_eq!(scroll_to_show(5, 1, 10, 4), 0);
        let l = Layout::compute((1920, 1080), 6, 40, 100);
        assert_eq!(l.rows.len(), l.capacity);
    }
}
