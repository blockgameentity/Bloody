//! The colour write mask of a pipeline the title described natively
//! (device methods 0x1c8/0x218, [`super::archived`]).
//!
//! A D3D12 stream names each target's `RenderTargetWriteMask` in its blend
//! subobject (`stream_state`); the console's own description carries the same
//! thing as `CB_TARGET_MASK` (GFX10 `0x28238`: four bits per target, bit 0 red
//! .. bit 3 alpha, target n in bits `4n..4n+3`) somewhere in its graphics-state
//! block (`0x4005d8xx`, [`super::state_words`]). Until this module, every
//! archive-built pipeline wrote every channel of every target: the G-buffer's
//! blended overlays (`PS_DeferredTextured_*` over mesh `e78e530c`, `cfc2858c`,
//! `1205574c`) then overwrite RT0 alpha, which `CS_GenerateMaterialMasks`
//! reads as the material id.
//!
//! **Where in the block the mask sits is not measured yet** (no description
//! dump survives; the title's PSO cache is in an encrypted archive), so
//! [`write_masks`] reads it only at the byte offset `VICTORY_NATIVE_WRITE_MASK`
//! names (bytes before `tail_end`, like the depth word at 100 and the blend
//! words at 76..48); unset or `0`, every channel is written, as before. The
//! offset comes out of [`census`]: on every run it compares the block's words
//! with the `CB_SHADER_MASK` the pixel program's own exports imply (one `0xf`
//! nibble per exported target, `0x00ff_ffff` for the six-target G-buffer
//! programs) and logs, once enough descriptions were seen, where that value
//! sits and what the neighbouring words hold (`CB_TARGET_MASK` is the register
//! before `CB_SHADER_MASK`). `VICTORY_DESCRIPTION_LOG=<hash,...>` logs the whole
//! block of every description using one of those shaders.

use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};

use super::{Block, state_words};
use crate::pipeline::Shader;

/// `CB_TARGET_MASK` as eight per-target masks (`RenderTargetWriteMask` bits:
/// 1 red, 2 green, 4 blue, 8 alpha).
pub(crate) fn split(word: u32) -> [u8; 8] {
    std::array::from_fn(|target| (word >> (4 * target) & 0xf) as u8)
}

/// Bytes before `tail_end` the mask is read at, from `value` (the switch's
/// text): `None` = not read. A position must be word-aligned and inside the
/// block's fixed section (`4..=tail_end`).
fn parse_from_end(value: Option<&str>) -> Option<usize> {
    let value = value?.trim();
    let n: usize = value.strip_prefix("0x").map_or_else(|| value.parse().ok(), |h| usize::from_str_radix(h, 16).ok())?;
    (n != 0 && n % 4 == 0).then_some(n)
}

/// The position [`parse_from_end`] makes of `VICTORY_NATIVE_WRITE_MASK`, read once.
fn from_end() -> Option<usize> {
    static AT: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *AT.get_or_init(|| {
        let at = parse_from_end(std::env::var("VICTORY_NATIVE_WRITE_MASK").ok().as_deref());
        if let Some(at) = at {
            tracing::info!(at, "archive-built pipelines read CB_TARGET_MASK at tail_end - at (VICTORY_NATIVE_WRITE_MASK)");
        }
        at
    })
}

/// The masks of `words` (a state block) with `CB_TARGET_MASK` `at` bytes
/// before `tail_end`; `None` when that is outside the block.
pub(crate) fn masks_at(words: &[u32], tail_end: usize, at: usize) -> Option<[u8; 8]> {
    let byte = tail_end.checked_sub(at)?;
    (byte % 4 == 0).then_some(())?;
    words.get(byte / 4).map(|&w| split(w))
}

/// Every target's write mask of a native description, where the switch says
/// where it is; `None` keeps the old answer (all channels).
pub(crate) fn write_masks(blocks: &[Block], read: &dyn Fn(usize, &mut [u8]) -> bool) -> Option<[u8; 8]> {
    let at = from_end()?;
    let (words, tail_end) = state_words(blocks, read)?;
    masks_at(&words, tail_end, at)
}

/// The `CB_SHADER_MASK` a pixel program's exports imply: `0xf` for every
/// render target it has an export for. `None` for a container that is not a
/// native pixel program or exports no colour.
pub(crate) fn shader_mask(container: &[u8]) -> Option<u32> {
    let parsed = victory_shader::Container::parse(container).ok()?;
    let part = parsed.part(victory_shader::FourCC::DXIL)?;
    let programs = victory_shader::native::native_programs(part.data).ok()?;
    programs.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Ps { patches, .. } => {
            let mask = patches.iter().filter(|e| e.mrt < 8).fold(0u32, |m, e| m | 0xf << (4 * u32::from(e.mrt)));
            (mask != 0).then_some(mask)
        }
        _ => None,
    })
}

/// Distinct (block, pixel program) pairs the census looks at, at most: the
/// cost (one pixel program unpacked per pair) stays at boot.
const MOST: usize = 1024;

/// Values listed per offset at most.
const MOST_VALUES: usize = 12;

#[derive(Default)]
pub(crate) struct Census {
    seen: FxHashSet<u64>,
    /// Shader masks by container address (a container is unpacked once).
    masks: FxHashMap<usize, Option<u32>>,
    /// Blocks with a pixel program that exports colour.
    counted: u32,
    /// `tail_end - offset` (bytes; negative = past `tail_end`) where a word
    /// equals the pixel program's shader mask, and how often.
    hits: FxHashMap<i64, u32>,
    /// The values each offset (same numbering) held, with counts.
    values: FxHashMap<i64, FxHashMap<u32, u32>>,
    /// Raw blocks logged so far (G-buffer-shaped ones).
    shown: u32,
}

impl Census {
    /// Counts one block with its pixel program's shader mask `mask`.
    pub(crate) fn add(&mut self, words: &[u32], tail_end: usize, mask: u32) {
        self.counted += 1;
        for (i, &w) in words.iter().enumerate() {
            let at = tail_end as i64 - (i as i64 * 4);
            if w == mask {
                *self.hits.entry(at).or_default() += 1;
            }
            let values = self.values.entry(at).or_default();
            if values.len() < MOST_VALUES || values.contains_key(&w) {
                *values.entry(w).or_default() += 1;
            }
        }
    }

    /// Offsets where the shader mask was found, most often first.
    pub(crate) fn best(&self) -> Vec<(i64, u32)> {
        let mut best: Vec<_> = self.hits.iter().map(|(&at, &n)| (at, n)).collect();
        best.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        best
    }

    /// The census as log lines: the shader mask's best offsets and, for each
    /// of the three best, the values of the words around it.
    pub(crate) fn summary(&self) -> Vec<String> {
        let mut lines = Vec::new();
        let best = self.best();
        let top: Vec<String> = best.iter().take(6).map(|(at, n)| format!("{at}:{n}/{}", self.counted)).collect();
        lines.push(format!("CB_SHADER_MASK found at tail_end - [{}]", top.join(" ")));
        for &(at, _) in best.iter().take(3) {
            for near in [at + 8, at + 4, at - 4, at - 8] {
                let Some(values) = self.values.get(&near) else { continue };
                let mut list: Vec<_> = values.iter().collect();
                list.sort_by(|a, b| b.1.cmp(a.1));
                let shown: Vec<String> = list.iter().take(8).map(|(v, n)| format!("{v:#x}x{n}")).collect();
                lines.push(format!("  next to {at}: tail_end - {near} holds {}", shown.join(" ")));
            }
        }
        lines
    }
}

static CENSUS: parking_lot::Mutex<Option<Census>> = parking_lot::Mutex::new(None);

/// Whether the census runs (`VICTORY_WRITE_MASK_CENSUS=0` turns it off).
fn census_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_WRITE_MASK_CENSUS").map_or(true, |v| v != "0"))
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
    if !census_on() && named.is_empty() {
        return;
    }
    let Some(pixel) = shaders.iter().find(|s| s.stage == "pixel") else { return };
    let Some((words, tail_end)) = state_words(blocks, read) else { return };
    let stages = || shaders.iter().map(|s| format!("{}:{}", s.stage, s.hash())).collect::<Vec<_>>().join(",");
    if !named.is_empty() && shaders.iter().any(|s| named.iter().any(|h| s.hash().starts_with(h.as_str()))) {
        tracing::info!(shaders = %stages(), tail_end, words = %hex(&words), "a logged description's state block (VICTORY_DESCRIPTION_LOG)");
    }
    if !census_on() {
        return;
    }
    let mut key = xxhash_rust::xxh3::Xxh3::new();
    for w in &words {
        key.update(&w.to_le_bytes());
    }
    key.update(&(pixel.container().as_ptr() as usize).to_le_bytes());
    let key = key.digest();
    let ptr = pixel.container().as_ptr() as usize;
    let known = {
        let mut guard = CENSUS.lock();
        let census = guard.get_or_insert_with(Census::default);
        if census.seen.len() >= MOST || !census.seen.insert(key) {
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
    census.add(&words, tail_end, mask);
    // A few G-buffer-shaped blocks whole (four targets or more): what a reader
    // checks the census against.
    if mask.count_ones() >= 16 && census.shown < 6 {
        census.shown += 1;
        tracing::info!(shaders = %stages(), tail_end, shader_mask = format_args!("{mask:#x}"), words = %hex(&words), "a multi-target description's state block");
    }
    let n = census.counted;
    if n >= 16 && (n.is_power_of_two() || n as usize == MOST) {
        for line in census.summary() {
            tracing::info!(blocks = n, "write-mask census: {line}");
        }
    }
}

#[cfg(test)]
#[path = "description_masks_tests.rs"]
mod tests;
