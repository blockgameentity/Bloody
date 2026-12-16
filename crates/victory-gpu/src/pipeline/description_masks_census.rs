//! Where `CB_TARGET_MASK` sits in a description's state block, found on a
//! run ([`super`] has the why).
//!
//! Every native pixel program carries the `CB_SHADER_MASK` the hardware runs
//! it with (`StageIo::Ps::cb_shader_mask`, header `0x13c`: one `0xf` nibble per
//! CB slot it exports to, `0x00ff_ffff` for the six-target G-buffer programs).
//! A pipeline's `CB_TARGET_MASK` is its `RenderTargetWriteMask`s: in nearly
//! every pipeline the same value (all channels of the targets the program
//! writes), sometimes less (an overlay that keeps RT0's alpha: `...fff7`) or
//! more (a bound target the program leaves alone). So for each state-block
//! word position (counted back from `tail_end`, per layout: vertex blocks end
//! at `0x11c`, mesh blocks at `0x170`) the census counts over distinct
//! (block, pixel program) pairs:
//!
//! - `eq`: the word equals the program's shader mask;
//! - `cons`: the word enables (a non-zero nibble) every target the program
//!   writes.
//!
//! [`Layout::decide`] takes a position only when the evidence is a write
//! mask's and nothing else's: at least [`MIN_BLOCKS`] pairs of which
//! [`MIN_MULTI`] write two targets or more (a single-target `0xf` is too common
//! a word to prove anything); `cons` in 95 % of all and of the multi-target
//! ones; `eq` in half of both (a format word such as `SPI_SHADER_COL_FORMAT`
//! enables the same targets but never equals `0xf` nibbles). Positions that
//! equal the shader mask in every pair (a copy of `CB_SHADER_MASK`) lose to one
//! that sometimes differs; two that differ and disagree are ambiguous and
//! nothing is applied.

use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};

use super::super::{Block, state_words};
use crate::pipeline::Shader;

/// Pairs a layout needs before it is decided.
pub(crate) const MIN_BLOCKS: u32 = 64;
/// Of which this many write two targets or more.
pub(crate) const MIN_MULTI: u32 = 16;
/// Distinct (block, pixel program) pairs the census looks at, at most: the
/// cost (one pixel program unpacked per container) stays at boot.
const MOST: usize = 2048;
/// Values listed per position at most.
const MOST_VALUES: usize = 12;

/// The `CB_SHADER_MASK` of a native pixel program: its header's own word, or,
/// where that is 0, one `0xf` nibble per export patch. `None` for a container
/// that is not a native pixel program or exports no colour.
pub(crate) fn shader_mask(container: &[u8]) -> Option<u32> {
    let parsed = victory_shader::Container::parse(container).ok()?;
    let part = parsed.part(victory_shader::FourCC::DXIL)?;
    let programs = victory_shader::native::native_programs(part.data).ok()?;
    programs.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Ps { patches, cb_shader_mask, .. } => {
            let mask = match *cb_shader_mask {
                0 => patches.iter().filter(|e| e.mrt < 8).fold(0u32, |m, e| m | 0xf << (4 * u32::from(e.mrt))),
                mask => mask,
            };
            (mask != 0).then_some(mask)
        }
        _ => None,
    })
}

/// Whether `word` enables every target `mask` writes.
fn enables(word: u32, mask: u32) -> bool {
    (0..8).all(|t| mask >> (4 * t) & 0xf == 0 || word >> (4 * t) & 0xf != 0)
}

fn targets(mask: u32) -> usize {
    (0..8).filter(|t| mask >> (4 * t) & 0xf != 0).count()
}

#[derive(Default)]
struct Position {
    cons: u32,
    cons_multi: u32,
    eq: u32,
    eq_multi: u32,
    /// A hash of the word in every pair, in order: two positions with the
    /// same chain held the same value everywhere.
    chain: u64,
    values: FxHashMap<u32, u32>,
}

/// What [`Layout::decide`] concluded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Not enough pairs yet.
    Wait,
    /// `CB_TARGET_MASK` is `at` bytes before `tail_end`; `always_equal`: it
    /// equalled the shader mask in every pair (indistinguishable from a copy).
    Proven { at: usize, always_equal: bool },
    /// Several positions qualify and disagree.
    Ambiguous(Vec<usize>),
    /// No position qualifies.
    Unproven,
}

/// The census of one block layout (blocks ending their fixed section at `tail_end`).
pub(crate) struct Layout {
    pub(crate) tail_end: usize,
    pub(crate) counted: u32,
    pub(crate) multi: u32,
    positions: Vec<Position>,
    pub(crate) verdict: Option<Verdict>,
}

impl Layout {
    pub(crate) fn new(tail_end: usize) -> Self {
        Layout { tail_end, counted: 0, multi: 0, positions: Vec::new(), verdict: None }
    }

    /// Counts one block (its words) with its pixel program's shader mask.
    pub(crate) fn add(&mut self, words: &[u32], mask: u32) {
        let multi = targets(mask) >= 2;
        self.counted += 1;
        self.multi += u32::from(multi);
        if self.positions.len() < words.len() {
            self.positions.resize_with(words.len(), Position::default);
        }
        for (p, &w) in self.positions.iter_mut().zip(words) {
            let (cons, eq) = (enables(w, mask), w == mask);
            p.cons += u32::from(cons);
            p.eq += u32::from(eq);
            p.cons_multi += u32::from(cons && multi);
            p.eq_multi += u32::from(eq && multi);
            p.chain = (p.chain ^ u64::from(w)).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(7);
            if p.values.len() < MOST_VALUES || p.values.contains_key(&w) {
                *p.values.entry(w).or_default() += 1;
            }
        }
    }

    fn at(&self, index: usize) -> usize {
        self.tail_end - 4 * index
    }

    fn qualifies(&self, p: &Position) -> bool {
        let (n, m) = (self.counted, self.multi);
        p.cons * 100 >= n * 95 && p.cons_multi * 100 >= m * 95 && p.eq * 2 >= n && p.eq_multi * 2 >= m
    }

    /// Where the mask is, from the pairs so far (see the module notes);
    /// `last`: no more pairs will come, so "not enough" is final.
    pub(crate) fn decide(&self, last: bool) -> Verdict {
        let not_yet = if last { Verdict::Unproven } else { Verdict::Wait };
        if self.counted < MIN_BLOCKS || self.multi < MIN_MULTI {
            return not_yet;
        }
        // Inside the fixed section only: the variable part past `tail_end`
        // moves with each block's own lists.
        let fixed = (self.tail_end / 4).min(self.positions.len());
        let passing: Vec<usize> = (1..fixed).filter(|&i| self.qualifies(&self.positions[i])).collect();
        let differing: Vec<usize> = passing.iter().copied().filter(|&i| self.positions[i].eq < self.counted).collect();
        let chains: FxHashSet<u64> = differing.iter().map(|&i| self.positions[i].chain).collect();
        match (chains.len(), passing.last()) {
            (1, _) => Verdict::Proven { at: self.at(differing[0]), always_equal: false },
            (0, Some(&i)) => Verdict::Proven { at: self.at(i), always_equal: true },
            (0, None) => not_yet,
            _ => Verdict::Ambiguous(differing.iter().map(|&i| self.at(i)).collect()),
        }
    }

    fn values_at(&self, at: usize) -> String {
        let Some(p) = self.tail_end.checked_sub(at).and_then(|b| self.positions.get(b / 4)) else {
            return String::new();
        };
        let mut list: Vec<_> = p.values.iter().collect();
        list.sort_by(|a, b| b.1.cmp(a.1));
        list.iter().take(8).map(|(v, n)| format!("{v:#x}x{n}")).collect::<Vec<_>>().join(" ")
    }

    /// The census of this layout as log lines: the positions that look most
    /// like a write mask, with their rates and values.
    pub(crate) fn summary(&self) -> Vec<String> {
        let fixed = (self.tail_end / 4).min(self.positions.len());
        let mut best: Vec<usize> = (1..fixed).filter(|&i| self.positions[i].eq > 0).collect();
        best.sort_by_key(|&i| std::cmp::Reverse((self.positions[i].eq, self.positions[i].cons)));
        let pct = |k: u32, n: u32| if n == 0 { 0 } else { k * 100 / n };
        let mut lines = vec![format!(
            "layout tail_end={:#x}: {} pairs ({} multi-target); verdict {:?}",
            self.tail_end,
            self.counted,
            self.multi,
            self.decide(false)
        )];
        for &i in best.iter().take(4) {
            let p = &self.positions[i];
            lines.push(format!(
                "  tail_end - {}: equals CB_SHADER_MASK {}% (multi {}%), enables its targets {}% (multi {}%); values {}",
                self.at(i),
                pct(p.eq, self.counted),
                pct(p.eq_multi, self.multi),
                pct(p.cons, self.counted),
                pct(p.cons_multi, self.multi),
                self.values_at(self.at(i))
            ));
        }
        lines
    }
}

#[derive(Default)]
pub(crate) struct Census {
    seen: FxHashSet<u64>,
    /// Shader masks by container address (a container is unpacked once).
    masks: FxHashMap<usize, Option<u32>>,
    pub(crate) layouts: Vec<Layout>,
    /// Raw blocks logged so far (G-buffer-shaped ones).
    shown: u32,
    /// Distinct pairs taken per layout (`tail_end`): each layout has its own budget of [`MOST`].
    taken: FxHashMap<usize, usize>,
}

impl Census {
    /// Counts one block and says what to log: summary lines when its layout
    /// reached a power of two, and each layout's verdict the first time it is
    /// final (a proof, or anything once `last`: no pair comes after this one).
    pub(crate) fn add(&mut self, words: &[u32], tail_end: usize, mask: u32, last: bool) -> (Vec<String>, Vec<(usize, Verdict)>) {
        let at = match self.layouts.iter().position(|l| l.tail_end == tail_end) {
            Some(at) => at,
            None => {
                self.layouts.push(Layout::new(tail_end));
                self.layouts.len() - 1
            }
        };
        self.layouts[at].add(words, mask);
        let (mut lines, mut verdicts) = (Vec::new(), Vec::new());
        for (i, layout) in self.layouts.iter_mut().enumerate() {
            let n = layout.counted;
            let due = last || i == at && n >= MIN_BLOCKS && n.is_power_of_two();
            if !due || layout.verdict.is_some() {
                continue;
            }
            let verdict = layout.decide(last);
            lines.extend(layout.summary());
            if matches!(verdict, Verdict::Proven { .. }) || last {
                layout.verdict = Some(verdict.clone());
                verdicts.push((layout.tail_end, verdict));
            }
        }
        (lines, verdicts)
    }
}

impl Census {
    /// Whether the layout ending at `tail_end` is settled or has used its budget of [`MOST`] pairs.
    pub(crate) fn layout_done(&self, tail_end: usize) -> bool {
        self.taken.get(&tail_end).copied().unwrap_or(0) >= MOST
            || self.layouts.iter().any(|l| l.tail_end == tail_end && l.verdict.is_some())
    }

    /// This layout will get no more pairs: its verdict is final (a proof, or `Unproven`), the others wait on.
    pub(crate) fn finish_layout(&mut self, tail_end: usize) -> (Vec<String>, Vec<(usize, Verdict)>) {
        let Some(layout) = self.layouts.iter_mut().find(|l| l.tail_end == tail_end && l.verdict.is_none()) else {
            return (Vec::new(), Vec::new());
        };
        let verdict = layout.decide(true);
        let lines = layout.summary();
        layout.verdict = Some(verdict.clone());
        (lines, vec![(tail_end, verdict)])
    }
}

static CENSUS: parking_lot::Mutex<Option<Census>> = parking_lot::Mutex::new(None);

/// Each block layout has its own budget of [`MOST`] pairs (default). The old single budget of 2048 was
/// used up at boot by 2044 vertex-layout UI pairs (b21: all before 09:12:37.38, 0 multi-target), so the
/// mesh layout (`0x170`, every G-buffer pipeline of the title) was never looked at and kept every channel.
/// `VICTORY_CENSUS_PER_LAYOUT=0` = the old shared budget.
fn per_layout_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_CENSUS_PER_LAYOUT").map_or(true, |v| v != "0"))
}

/// Pairs over all layouts at most (bounds the boot cost whatever the layouts).
const TOTAL: usize = 8192;

/// Whether the census looks at a layout: those of unknown mask place; `VICTORY_WRITE_MASK_CENSUS=1` all, `=0` none.
fn census_on(tail_end: usize) -> bool {
    static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    ON.get_or_init(|| std::env::var("VICTORY_WRITE_MASK_CENSUS").ok().map(|v| v != "0")).unwrap_or(super::known(tail_end).is_none())
}

/// `VICTORY_DESCRIPTION_LOG`: shader hashes whose descriptions are logged whole.
fn logged_hashes() -> &'static [String] {
    static HASHES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    HASHES.get_or_init(|| {
        std::env::var("VICTORY_DESCRIPTION_LOG")
            .map(|v| v.split(',').map(|h| h.trim().to_lowercase()).filter(|h| !h.is_empty()).collect())
            .unwrap_or_default()
    })
}

fn hex(words: &[u32]) -> String {
    words.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" ")
}

/// Looks at one archive-built description with `shaders` (see the module notes).
pub(crate) fn census(blocks: &[Block], read: &dyn Fn(usize, &mut [u8]) -> bool, shaders: &[Arc<Shader>]) {
    let named = logged_hashes();
    let Some(pixel) = shaders.iter().find(|s| s.stage == "pixel") else { return };
    let Some((words, tail_end)) = state_words(blocks, read) else { return };
    let stages = || shaders.iter().map(|s| format!("{}:{}", s.stage, s.hash())).collect::<Vec<_>>().join(",");
    if !named.is_empty() && shaders.iter().any(|s| named.iter().any(|h| s.hash().starts_with(h.as_str()))) {
        tracing::info!(shaders = %stages(), tail_end, words = %hex(&words), "a logged description's state block (VICTORY_DESCRIPTION_LOG)");
    }
    if !census_on(tail_end) {
        return;
    }
    let mut key = xxhash_rust::xxh3::Xxh3::new();
    for w in &words {
        key.update(&w.to_le_bytes());
    }
    let ptr = pixel.container().as_ptr() as usize;
    key.update(&ptr.to_le_bytes());
    let key = key.digest();
    let known = {
        let mut guard = CENSUS.lock();
        let census = guard.get_or_insert_with(Census::default);
        if per_layout_on() {
            if census.seen.len() >= TOTAL || census.layout_done(tail_end) || !census.seen.insert(key) {
                return;
            }
            *census.taken.entry(tail_end).or_default() += 1;
        } else if census.seen.len() >= MOST || !census.seen.insert(key) {
            return;
        }
        census.masks.get(&ptr).copied()
    };
    // A pixel program is unpacked outside the lock: other threads describing
    // pipelines at the same time do not wait for it.
    let mask = known.unwrap_or_else(|| shader_mask(pixel.container()));
    let mut guard = CENSUS.lock();
    let census = guard.get_or_insert_with(Census::default);
    census.masks.insert(ptr, mask);
    let Some(mask) = mask else { return };
    let per_layout = per_layout_on();
    let last = !per_layout && census.seen.len() >= MOST;
    let (mut lines, mut verdicts) = census.add(&words, tail_end, mask, last);
    if per_layout && census.taken.get(&tail_end).copied().unwrap_or(0) >= MOST {
        let (more_lines, more_verdicts) = census.finish_layout(tail_end);
        lines.extend(more_lines);
        verdicts.extend(more_verdicts);
    }
    // A few G-buffer-shaped blocks whole (four targets or more): what a reader
    // checks the census against.
    if targets(mask) >= 4 && census.shown < 6 {
        census.shown += 1;
        tracing::info!(shaders = %stages(), tail_end, shader_mask = format_args!("{mask:#x}"), words = %hex(&words), "a multi-target description's state block");
    }
    drop(guard);
    for line in lines {
        tracing::info!("write-mask census: {line}");
    }
    for (tail_end, verdict) in verdicts {
        settle(tail_end, verdict);
    }
}

/// Acts on a final verdict: a proof becomes the layout's position under
/// `VICTORY_TARGET_MASK=auto`; anything else is said once.
fn settle(tail_end: usize, verdict: Verdict) {
    match verdict {
        Verdict::Proven { at, always_equal } => {
            let auto = super::mode() == super::Mode::Auto;
            if auto {
                super::decide(tail_end, Some(at));
            }
            tracing::info!(
                tail_end,
                at,
                always_equal,
                applied = auto,
                "write-mask census: CB_TARGET_MASK found at tail_end - {at} for blocks ending at {tail_end:#x}{}",
                if auto { "; archive-built pipelines of this layout now take it (VICTORY_TARGET_MASK=0 = every channel)" } else { "" }
            );
        }
        other => {
            if super::mode() == super::Mode::Auto {
                super::decide(tail_end, None);
            }
            tracing::warn!(tail_end, verdict = ?other, "write-mask census: CB_TARGET_MASK not located for blocks ending at {tail_end:#x}; they keep every channel")
        }
    }
}

#[cfg(test)]
#[path = "description_masks_census_tests.rs"]
mod tests;
