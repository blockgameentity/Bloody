//! Raw float statistics of an HDR readback, per screen cell (`<pass>.cells.txt`).
//!
//! A pass PNG of a float target is clamped to `[0, 1]` and sRGB encoded, so a pre-exposed
//! lit target (exposure ~0.005) reads as black wherever the value is under ~0.0001 and as flat
//! 255 wherever it is over one: "red-only" or "a 256x256 square" cannot tell dim content from
//! empty or garbage. This keeps the raw numbers: per cell of a 20-column grid (128 px at
//! 2560 wide, the tile-lighting cell) the largest R/G/B and the share of pixels with any
//! channel above zero or at/over 1.0. `VICTORY_FLOAT_CELLS=0` writes nothing.

use std::cell::{Cell, RefCell};
use std::fmt::Write as _;

thread_local! {
    static WANT: Cell<Option<(u32, u32)>> = const { Cell::new(None) };
    static LAST: RefCell<Option<Grid>> = const { RefCell::new(None) };
}

/// Columns of the grid: the tile-lighting cell grid is 20 wide at every resolution.
pub const COLS: u32 = 20;

/// Whether the cell report is on (`VICTORY_FLOAT_CELLS=0` turns it off).
pub fn enabled() -> bool {
    !matches!(std::env::var("VICTORY_FLOAT_CELLS").as_deref(), Ok("0"))
}

/// Asks the next float readback on this thread for a grid over an image of this size.
pub fn request(width: u32, height: u32) {
    WANT.with(|w| w.set(Some((width.max(1), height.max(1)))));
}

/// Whether a float cell grid has been requested on this thread.
#[inline]
pub fn active() -> bool {
    WANT.with(|w| w.get().is_some())
}

/// The grid the last float readback on this thread collected, if it was asked to.
pub fn take() -> Option<Grid> {
    WANT.with(|w| w.set(None));
    LAST.with(|l| l.borrow_mut().take())
}

#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    width: u32,
    height: u32,
    cell: u32,
    cols: u32,
    rows: u32,
    max: Vec<[f32; 3]>,
    any: Vec<u32>,
    hot: Vec<u32>,
    area: Vec<u32>,
    seen: u64,
    max_a: f32,
}

impl Grid {
    pub fn new(width: u32, height: u32) -> Grid {
        let cell = width.div_ceil(COLS).max(1);
        let rows = height.div_ceil(cell);
        let n = (COLS * rows) as usize;
        Grid {
            width,
            height,
            cell,
            cols: COLS,
            rows,
            max: vec![[0.0; 3]; n],
            any: vec![0; n],
            hot: vec![0; n],
            area: vec![0; n],
            seen: 0,
            max_a: 0.0,
        }
    }

    /// Folds the pixel at row-major index `i` in.
    pub fn add(&mut self, i: u64, r: f32, g: f32, b: f32, a: f32) {
        let (x, y) = ((i % u64::from(self.width)) as u32, (i / u64::from(self.width)) as u32);
        if y >= self.height {
            return;
        }
        let c = ((y / self.cell) * self.cols + (x / self.cell).min(self.cols - 1)) as usize;
        self.seen += 1;
        self.area[c] += 1;
        let mut any = false;
        let mut hot = false;
        for (k, v) in [r, g, b].into_iter().enumerate() {
            if v.is_finite() {
                if v > self.max[c][k] {
                    self.max[c][k] = v;
                }
                any |= v > 0.0;
                hot |= v >= 1.0;
            }
        }
        if a.is_finite() && a > self.max_a {
            self.max_a = a;
        }
        self.any[c] += u32::from(any);
        self.hot[c] += u32::from(hot);
    }

    /// Text of the whole grid: totals, then one line per cell row.
    pub fn report(&self) -> String {
        let total_any: u64 = self.any.iter().map(|&n| u64::from(n)).sum();
        let total_hot: u64 = self.hot.iter().map(|&n| u64::from(n)).sum();
        let mut gmax = [0f32; 3];
        for m in &self.max {
            for k in 0..3 {
                gmax[k] = gmax[k].max(m[k]);
            }
        }
        let lit_cells = self.any.iter().filter(|&&n| n > 0).count();
        let mut out = String::new();
        let _ = writeln!(
            out,
            "raw floats {}x{}, cell {} px ({}x{}): raw max R {:.6} G {:.6} B {:.6} A {:.4}; px with any RGB > 0: {} ({:.2}%), RGB >= 1.0: {}; cells with any: {}/{}",
            self.width,
            self.height,
            self.cell,
            self.cols,
            self.rows,
            gmax[0],
            gmax[1],
            gmax[2],
            self.max_a,
            total_any,
            100.0 * total_any as f64 / self.seen.max(1) as f64,
            total_hot,
            lit_cells,
            self.max.len()
        );
        let _ = writeln!(out, "each cell: max R/G/B (percent of its pixels with RGB > 0), '.' = all zero");
        for row in 0..self.rows {
            let mut line = format!("y{:<5}", row * self.cell);
            for col in 0..self.cols {
                let c = (row * self.cols + col) as usize;
                if self.any[c] == 0 {
                    line.push_str(" .");
                } else {
                    let m = self.max[c];
                    let pct = 100 * u64::from(self.any[c]) / u64::from(self.area[c].max(1));
                    let _ = write!(line, " {:.3}/{:.3}/{:.3}({pct})", m[0], m[1], m[2]);
                }
            }
            out.push_str(&line);
            out.push('\n');
        }
        out
    }
}

/// Collector a float decoder feeds one pixel at a time; inert unless a grid was requested.
pub struct Collector(Option<Grid>, u64);

impl Collector {
    pub fn start() -> Collector {
        Collector(WANT.with(Cell::get).map(|(w, h)| Grid::new(w, h)), 0)
    }
    #[inline]
    pub fn add(&mut self, r: f32, g: f32, b: f32, a: f32) {
        if let Some(grid) = self.0.as_mut() {
            grid.add(self.1, r, g, b, a);
        }
        self.1 += 1;
    }
    pub fn finish(self) {
        if let Some(g) = self.0 {
            LAST.with(|l| *l.borrow_mut() = Some(g));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dim_cell_and_a_hot_cell_are_told_apart() {
        let (w, h) = (40, 20);
        request(w, h);
        let mut c = Collector::start();
        for y in 0..h {
            for x in 0..w {
                // cell is 2 px: the top-left cell is hot red, the next one dim, the rest zero
                let (r, g, b) = match (x / 2, y / 2) {
                    (0, 0) => (2.0, 0.0, 0.0),
                    (1, 0) => (0.001, 0.0005, 0.0),
                    _ => (0.0, 0.0, 0.0),
                };
                c.add(r, g, b, 1.0);
            }
        }
        c.finish();
        let g = take().expect("grid");
        assert_eq!(g.cell, 2);
        assert_eq!(g.any[0], 4);
        assert_eq!(g.hot[0], 4);
        assert_eq!(g.any[1], 4);
        assert_eq!(g.hot[1], 0);
        assert_eq!(g.any[2], 0);
        let text = g.report();
        assert!(text.contains("2.000/0.000/0.000(100)"), "{text}");
        assert!(text.contains("0.001/0.001/0.000(100)"), "{text}");
        assert!(take().is_none(), "taken once");
    }

    #[test]
    fn nothing_is_collected_without_a_request() {
        let _ = take();
        let mut c = Collector::start();
        c.add(1.0, 1.0, 1.0, 1.0);
        c.finish();
        assert!(take().is_none());
    }
}
