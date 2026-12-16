//! The colour write mask of a pipeline the title described natively
//! (device methods 0x1c8/0x218, [`super::archived`]).
//!
//! A D3D12 stream names each target's `RenderTargetWriteMask` in its blend
//! subobject (`stream_state`); the console's own description carries the same
//! thing as `CB_TARGET_MASK` (GFX10 `0x28238`: four bits per target, bit 0 red
//! .. bit 3 alpha, target n in bits `4n..4n+3`) somewhere in its graphics-state
//! block (`0x4005d8xx`, [`super::state_words`]). Before this module every
//! archive-built pipeline wrote every channel of every target: the G-buffer's
//! blended overlays (`PS_DeferredTextured_*` over mesh `e78e530c`, `cfc2858c`,
//! `1205574c`) then overwrite RT0 alpha, which `CS_GenerateMaterialMasks`
//! reads as the material id (`gb0.w & 31`).
//!
//! **Where in the block the mask sits is not known offline** (no description
//! dump survives; the state blocks are made at run time, not found in
//! `shaders.rpf`, its unpacked containers or the exe), so a run finds it
//! ([`census`]): every description is compared with the `CB_SHADER_MASK` its
//! own pixel program carries (native header `0x13c`), and the word of the
//! block that behaves like a write mask over those programs is taken
//! (`census::Layout::decide`, one decision per block layout). Until a layout
//! is decided its pipelines keep their block ([`Pending`]) and write every
//! channel; the first bind after the decision reads the mask from it.
//!
//! `VICTORY_TARGET_MASK`: unset or `auto` = the census decides (default; a
//! layout it cannot prove keeps every channel); `0` / `off` = every channel,
//! the old behaviour; `<n>` = read the word `n` bytes before `tail_end` (the
//! numbering of the depth word at 100 and the blend words at 76..48), no
//! census needed. `VICTORY_NATIVE_WRITE_MASK=<n>` is the old name of `<n>`.
//!
//! Target n of the mask is colour attachment n of the pass: the pass's
//! attachments are the title's `OMSetRenderTargets` slots, and the emitter
//! sends `exp mrt<k>` to the `SV_Target` (CB slot) the hardware routes it to
//! (`victory_shader::io::targets`), so no renumbering sits between them. The
//! masks are dynamic state (`vkCmdSetColorWriteMaskEXT` per attachment,
//! `pipeline::dynamic`): no Vulkan pipeline key and no translation changes.

use std::sync::{Arc, OnceLock};

use super::{Block, state_words};
use crate::pipeline::Shader;

#[path = "description_masks_census.rs"]
mod census_impl;
pub(crate) use census_impl::census;
pub(crate) use census_impl::shader_mask;

/// The raw `CB_TARGET_MASK` word where the census has proven (or `VICTORY_TARGET_MASK=<N>` names) its place.
pub(crate) fn decided_word(words: &[u32], tail_end: usize) -> Option<u32> {
    let at = match mode() {
        Mode::At(at) => Some(at),
        _ => decided(tail_end),
    }?;
    word_at(words, tail_end, at)
}

/// `CB_TARGET_MASK` as eight per-target masks (`RenderTargetWriteMask` bits:
/// 1 red, 2 green, 4 blue, 8 alpha).
pub(crate) fn split(word: u32) -> [u8; 8] {
    std::array::from_fn(|target| (word >> (4 * target) & 0xf) as u8)
}

/// What `VICTORY_TARGET_MASK` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Every channel of every target (the old behaviour).
    Off,
    /// The census decides where the mask is, per block layout.
    Auto,
    /// The word this many bytes before `tail_end`.
    At(usize),
}

/// A byte count before `tail_end`: word-aligned and not zero.
fn parse_from_end(value: &str) -> Option<usize> {
    let value = value.trim();
    let n: usize = value.strip_prefix("0x").map_or_else(|| value.parse().ok(), |h| usize::from_str_radix(h, 16).ok())?;
    (n != 0 && n % 4 == 0).then_some(n)
}

/// The mode of `target` (`VICTORY_TARGET_MASK`) and `legacy`
/// (`VICTORY_NATIVE_WRITE_MASK`, a position only). Text that is neither a
/// mode nor a usable position turns the masks off: a typo must not make
/// pipelines read a word nobody chose.
pub(crate) fn parse_mode(target: Option<&str>, legacy: Option<&str>) -> Mode {
    match target.map(str::trim) {
        Some("0" | "off") => Mode::Off,
        Some("auto" | "") => Mode::Auto,
        Some(other) => parse_from_end(other).map_or(Mode::Off, Mode::At),
        None => match legacy.map(str::trim) {
            None | Some("" | "0" | "off") => Mode::Auto,
            Some(other) => parse_from_end(other).map_or(Mode::Off, Mode::At),
        },
    }
}

/// The mode of this process, read once.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(
            std::env::var("VICTORY_TARGET_MASK").ok().as_deref(),
            std::env::var("VICTORY_NATIVE_WRITE_MASK").ok().as_deref(),
        );
        tracing::info!(?mode, "archive-built pipelines' colour write masks (VICTORY_TARGET_MASK: auto, 0 = every channel, <bytes before tail_end>)");
        mode
    })
}

/// The masks of `words` (a state block) with `CB_TARGET_MASK` `at` bytes
/// before `tail_end`; `None` when that is outside the block.
#[cfg(test)]
pub(crate) fn masks_at(words: &[u32], tail_end: usize, at: usize) -> Option<[u8; 8]> {
    word_at(words, tail_end, at).map(split)
}

fn word_at(words: &[u32], tail_end: usize, at: usize) -> Option<u32> {
    let byte = tail_end.checked_sub(at)?;
    (byte % 4 == 0).then_some(())?;
    words.get(byte / 4).copied()
}

/// Where the census put `CB_TARGET_MASK`, per layout: `(tail_end, at)`; `at`
/// `None` = the census gave up on that layout (every channel, nothing kept).
static DECIDED: parking_lot::RwLock<Vec<(usize, Option<usize>)>> = parking_lot::RwLock::new(Vec::new());

/// Records the census's answer for the layout ending at `tail_end`.
pub(crate) fn decide(tail_end: usize, at: Option<usize>) {
    let mut decided = DECIDED.write();
    if !decided.iter().any(|&(end, _)| end == tail_end) {
        decided.push((tail_end, at));
    }
}

/// Where the mask is in the title's two layouts, as every run's census found it since 2026-12-12:
/// proven for mesh blocks (`0x170`); in vertex blocks (`0x11c`) the same word equalled the program's
/// mask in 2044 of 2044 boot pairs, all single-target, so the census alone never settled it.
fn known(tail_end: usize) -> Option<usize> {
    matches!(tail_end, 0x11c | 0x170).then_some(164)
}

/// The known place for the layout ending at `tail_end`, else the census's answer if it has one.
pub(crate) fn verdict(tail_end: usize) -> Option<Option<usize>> {
    if let Some(at) = known(tail_end) {
        return Some(Some(at));
    }
    DECIDED.read().iter().find(|&&(end, _)| end == tail_end).map(|&(_, at)| at)
}

/// Where `CB_TARGET_MASK` is in the layout ending at `tail_end`, once proven.
pub(crate) fn decided(tail_end: usize) -> Option<usize> {
    verdict(tail_end).flatten()
}

/// A pipeline's state block, kept until the census decides its layout.
pub(crate) struct Pending {
    words: Box<[u32]>,
    tail_end: usize,
    pixel: Option<Arc<Shader>>,
    resolved: OnceLock<[u8; 8]>,
}

impl Pending {
    /// The masks once the layout is decided (cached from then on); `None`
    /// before.
    fn resolve(&self) -> Option<[u8; 8]> {
        if let Some(&masks) = self.resolved.get() {
            return Some(masks);
        }
        let word = word_at(&self.words, self.tail_end, decided(self.tail_end)?)?;
        Some(*self.resolved.get_or_init(|| {
            report::note(word, self.pixel.as_deref());
            split(word)
        }))
    }
}

/// What a pipeline writes: the masks known at creation, and the block they
/// may still come from.
pub(crate) struct Writes {
    pub(crate) now: [u8; 8],
    pub(crate) pending: Option<Box<Pending>>,
}

impl From<[u8; 8]> for Writes {
    fn from(now: [u8; 8]) -> Self {
        Writes { now, pending: None }
    }
}

impl Writes {
    /// The masks a bind uses now.
    pub(crate) fn current(&self) -> [u8; 8] {
        self.pending.as_ref().and_then(|p| p.resolve()).unwrap_or(self.now)
    }
}

/// Bytes before `tail_end` of the channels the pipeline's render-target formats have, four bits per
/// target like the mask (`0x3ffff` for the G-buffer, `0` for a pipeline made without colour targets).
const FORMAT_CHANNELS: usize = 80;

/// `mask` without the targets the pipeline was made without: D3D12 drops writes to a bound target past
/// `NumRenderTargets`. The occlusion-query boxes (`sga_dr_ps`) keep `RenderTargetWriteMask` 0xf and have
/// no colour target, and painted black boxes over the lit scene (c3 and c4, 2026-12-16).
fn made_targets(mut mask: u32, words: &[u32], tail_end: usize) -> u32 {
    if known(tail_end).is_some() && let Some(channels) = word_at(words, tail_end, FORMAT_CHANNELS) {
        for nibble in (0..8).map(|t| 0xf << (4 * t)).filter(|n| channels & n == 0) {
            mask &= !nibble;
        }
    }
    mask
}

/// Every target's write mask of a native description under [`mode`].
pub(crate) fn write_masks(blocks: &[Block], read: &dyn Fn(usize, &mut [u8]) -> bool, shaders: &[Arc<Shader>]) -> Writes {
    let mode = mode();
    if mode == Mode::Off {
        return [0xf; 8].into();
    }
    let Some((words, tail_end)) = state_words(blocks, read) else {
        return [0xf; 8].into();
    };
    let pixel = shaders.iter().find(|s| s.stage == "pixel");
    let at = match mode {
        Mode::At(at) => Some(Some(at)),
        _ => verdict(tail_end),
    };
    match at {
        Some(None) => [0xf; 8].into(),
        Some(Some(at)) => match word_at(&words, tail_end, at) {
            Some(word) => {
                let word = made_targets(word, &words, tail_end);
                report::note(word, pixel.map(|p| &**p));
                split(word).into()
            }
            None => [0xf; 8].into(),
        },
        // A pipeline with no pixel program writes no colour: nothing to keep.
        None if pixel.is_some() => Writes {
            now: [0xf; 8],
            pending: Some(Box::new(Pending { words: words.into(), tail_end, pixel: pixel.cloned(), resolved: OnceLock::new() })),
        },
        None => [0xf; 8].into(),
    }
}

/// What the masks did to multi-target (G-buffer-shaped) pipelines: the
/// answer to "does an overlay keep RT0's alpha", in the log.
pub(crate) mod report {
    use rustc_hash::{FxHashMap, FxHashSet};

    use crate::pipeline::Shader;

    /// Targets a mask must write to count as G-buffer-shaped.
    const GBUFFER_TARGETS: usize = 4;
    /// Distinct pipelines listed by name at most.
    const LISTED: usize = 48;

    #[derive(Default)]
    pub(crate) struct Report {
        pub(crate) masks: u32,
        pub(crate) gbuffer: u32,
        /// RT0's nibble over the G-buffer-shaped masks.
        pub(crate) rt0: FxHashMap<u8, u32>,
        pub(crate) words: FxHashMap<u32, u32>,
        listed: FxHashSet<(String, u32)>,
    }

    impl Report {
        /// Counts one applied mask; `Some(line)` when it is a G-buffer-shaped
        /// mask that keeps RT0 channels and was not listed before.
        pub(crate) fn add(&mut self, word: u32, pixel: Option<&str>) -> Option<String> {
            self.masks += 1;
            *self.words.entry(word).or_default() += 1;
            let targets = super::split(word).iter().filter(|&&m| m != 0).count();
            if targets < GBUFFER_TARGETS {
                return None;
            }
            self.gbuffer += 1;
            let rt0 = (word & 0xf) as u8;
            *self.rt0.entry(rt0).or_default() += 1;
            let pixel = pixel.unwrap_or("-").to_owned();
            if rt0 == 0xf || self.listed.len() >= LISTED || !self.listed.insert((pixel.clone(), word)) {
                return None;
            }
            Some(format!("pixel {pixel} mask {word:#010x}: RT0 writes {rt0:#x}"))
        }

        /// The tallies as one line.
        pub(crate) fn summary(&self) -> String {
            let mut rt0: Vec<_> = self.rt0.iter().collect();
            rt0.sort_by(|a, b| b.1.cmp(a.1));
            let mut words: Vec<_> = self.words.iter().collect();
            words.sort_by(|a, b| b.1.cmp(a.1));
            let rt0: Vec<String> = rt0.iter().map(|(m, n)| format!("{m:#x}x{n}")).collect();
            let words: Vec<String> = words.iter().take(10).map(|(w, n)| format!("{w:#x}x{n}")).collect();
            format!(
                "{} masks applied; {} G-buffer-shaped (>= {GBUFFER_TARGETS} targets), RT0 [{}]; most common [{}]",
                self.masks,
                self.gbuffer,
                rt0.join(" "),
                words.join(" ")
            )
        }
    }

    static REPORT: parking_lot::Mutex<Option<Report>> = parking_lot::Mutex::new(None);

    /// Counts one mask a pipeline was given, and logs what is worth a line.
    pub(crate) fn note(word: u32, pixel: Option<&Shader>) {
        let label = pixel.map(|p| victory_shaders::names::label(p.hash()));
        let mut guard = REPORT.lock();
        let report = guard.get_or_insert_with(Report::default);
        if let Some(line) = report.add(word, label.as_deref()) {
            tracing::info!("write mask: a multi-target pipeline keeps RT0 channels: {line}");
        }
        let n = report.masks;
        if n >= 16 && n.is_power_of_two() {
            tracing::info!("write masks: {}", report.summary());
        }
    }
}

#[cfg(test)]
#[path = "description_masks_tests.rs"]
mod tests;
