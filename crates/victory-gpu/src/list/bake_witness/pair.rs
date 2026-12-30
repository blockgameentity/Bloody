//! Is a flat compressed texture a lost bake? (`VICTORY_TEX_PREP_SMOOTH=1`, off.)
//!
//! `bake_witness.flat` counts every copy of one colour, and most maps of one colour are meant so: in r200-base their
//! targets held the same magenta, black or green. The witness's own `target` line cannot settle it, as it samples the
//! whole level and the copy only its middle. So the target is read once more, in the middle the copy is read in, and
//! the two are judged together:
//!
//! - `bake_witness.flat_source`: the copy is flat and so is what it was made from. Right as it is;
//! - `bake_witness.lost`: the target holds a picture there and the copy nothing: the compressor or the copy. The fault.
//! - `bake_witness.paired`: copies compared. Not compared: a copy into a part of a level, a list with no target of
//!   the texture's size or with two.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::{Held, Read, Shown};

/// `what` of the target's second read; it has no line or count of its own.
pub(super) const BESIDE: &str = "beside";
/// A half whose other was never made (no room in the ring) stays: forget them now and then.
const HALVES: usize = 1024;

static PAIRED: AtomicU64 = AtomicU64::new(0);
static FLAT_SOURCE: AtomicU64 = AtomicU64::new(0);
static LOST: AtomicU64 = AtomicU64::new(0);

pub(super) fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [("paired", &PAIRED), ("flat_source", &FLAT_SOURCE), ("lost", &LOST)] {
        out.push((format!("bake_witness.{name}"), v.load(Relaxed)));
    }
}

pub(super) fn next() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Relaxed)
}

/// The unique targets, and their matching mip levels, that a whole-mip copy into `level`
/// of a texture of `size` may have been made from (capped at 4).
pub(super) fn sources(
    level: u32,
    rect: (u32, u32, u32, u32),
    size: (u32, u32),
    targets: impl Iterator<Item = (usize, Shown)>,
) -> Vec<(usize, Shown, u32)> {
    let mip_size = ((size.0 >> level).max(1), (size.1 >> level).max(1));
    if (rect.0, rect.1) != (0, 0) || rect.2 < mip_size.0 || rect.3 < mip_size.1 {
        return Vec::new();
    }
    let mut out: Vec<(usize, Shown, u32)> = Vec::new();
    for (key, t) in targets {
        let Some(at) = (0..t.mips).find(|&l| ((t.size.0 >> l).max(1), (t.size.1 >> l).max(1)) == mip_size) else {
            continue;
        };
        if !out.iter().any(|(prev, _, _)| *prev == key) {
            out.push((key, t, at));
            if out.len() >= 4 {
                break;
            }
        }
    }
    out
}

/// The one target, and its level, that a whole-mip copy into `level` of a texture of `size`
/// was made from. Duplicate entries for the same target key count as one target.
#[cfg(test)]
pub(super) fn source(
    level: u32,
    rect: (u32, u32, u32, u32),
    size: (u32, u32),
    targets: impl Iterator<Item = (usize, Shown)>,
) -> Option<(usize, Shown, u32)> {
    source_of(level, rect, size, targets)
}

#[cfg(test)]
fn source_of(
    level: u32,
    rect: (u32, u32, u32, u32),
    size: (u32, u32),
    targets: impl Iterator<Item = (usize, Shown)>,
) -> Option<(usize, Shown, u32)> {
    let mut all = sources(level, rect, size, targets);
    (all.len() == 1).then(|| all.pop().unwrap())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    Picture,
    FlatSource,
    Lost,
    AmbiguousLost,
    Unknown,
}

#[cfg(test)]
fn verdict(copy: Held, target: Held) -> Verdict {
    verdict_group(copy, &[target])
}

fn verdict_group(copy: Held, targets: &[Held]) -> Verdict {
    if copy == Held::Unread || targets.iter().any(|&t| t == Held::Unread) {
        Verdict::Unknown
    } else if copy == Held::Picture {
        Verdict::Picture
    } else if !targets.is_empty() && targets.iter().all(|&t| matches!(t, Held::Zero | Held::Flat)) {
        Verdict::FlatSource
    } else if targets.len() == 1 {
        Verdict::Lost
    } else {
        Verdict::AmbiguousLost
    }
}

/// The BC family name substring (`"BC1"`..=`"BC7"`) used by `CS_CompressBC*` shader names.
pub(super) fn bc_family(format: i32) -> Option<&'static str> {
    use ash::vk::Format as F;
    match F::from_raw(format) {
        F::BC1_RGB_UNORM_BLOCK
        | F::BC1_RGB_SRGB_BLOCK
        | F::BC1_RGBA_UNORM_BLOCK
        | F::BC1_RGBA_SRGB_BLOCK => Some("BC1"),
        F::BC2_UNORM_BLOCK | F::BC2_SRGB_BLOCK => Some("BC2"),
        F::BC3_UNORM_BLOCK | F::BC3_SRGB_BLOCK => Some("BC3"),
        F::BC4_UNORM_BLOCK | F::BC4_SNORM_BLOCK => Some("BC4"),
        F::BC5_UNORM_BLOCK | F::BC5_SNORM_BLOCK => Some("BC5"),
        F::BC6H_UFLOAT_BLOCK | F::BC6H_SFLOAT_BLOCK => Some("BC6"),
        F::BC7_UNORM_BLOCK | F::BC7_SRGB_BLOCK => Some("BC7"),
        _ => None,
    }
}

/// Whether `program` is a `CS_Compress*` shader matching `dst_format`'s BC family.
/// Rejects cross-family fallbacks (e.g. `CS_CompressBC7Mip0` attributed to a `BC3_UNORM` copy).
pub(super) fn program_matches_format(program: &str, dst_format: i32) -> bool {
    bc_family(dst_format).is_some_and(|tag| program.contains("CS_Compress") && program.contains(tag))
}

/// Honest static attribution label when no matching `CS_CompressBC*` work was on the list.
pub(super) fn unmatched_label(dst_format: i32) -> &'static str {
    match bc_family(dst_format) {
        Some("BC1") => "a copy of a baked texture (unmatched BC1)",
        Some("BC2") => "a copy of a baked texture (unmatched BC2)",
        Some("BC3") => "a copy of a baked texture (unmatched BC3)",
        Some("BC4") => "a copy of a baked texture (unmatched BC4)",
        Some("BC5") => "a copy of a baked texture (unmatched BC5)",
        Some("BC6") => "a copy of a baked texture (unmatched BC6)",
        Some("BC7") => "a copy of a baked texture (unmatched BC7)",
        _ => "a copy of a baked texture (unmatched)",
    }
}

/// Whether `format` is an sRGB colour format.
pub(super) fn is_srgb(format: i32) -> bool {
    use ash::vk::Format as F;
    matches!(
        F::from_raw(format),
        F::R8_SRGB
            | F::R8G8_SRGB
            | F::R8G8B8_SRGB
            | F::B8G8R8_SRGB
            | F::R8G8B8A8_SRGB
            | F::B8G8R8A8_SRGB
            | F::A8B8G8R8_SRGB_PACK32
            | F::BC1_RGB_SRGB_BLOCK
            | F::BC1_RGBA_SRGB_BLOCK
            | F::BC2_SRGB_BLOCK
            | F::BC3_SRGB_BLOCK
            | F::BC7_SRGB_BLOCK
    )
}

/// Whether a compressed destination texture and a candidate source render target share
/// compatible colorspace encoding (preventing `BC3_UNORM`/`BC1_UNORM` normal/mask maps
/// from being paired with `R8G8B8A8_SRGB` albedo targets, and vice versa).
pub(super) fn colorspace_matches(dst_format: i32, target_format: i32) -> bool {
    if matches!(bc_family(dst_format), Some("BC4" | "BC5" | "BC6")) {
        !is_srgb(target_format)
    } else {
        is_srgb(dst_format) == is_srgb(target_format)
    }
}

/// Resolves the attribution label and colorspace-filtered target list for a copied
/// baked texture of format `dst_format`. Drops unrelated targets whenever the matched
/// `CS_Compress*` program belongs to a different BC family.
pub(super) fn resolve_attribution(
    dst_format: i32,
    matched_program: Option<&'static str>,
    last_program: Option<&'static str>,
    is_tracked_copy: bool,
    targets: Vec<usize>,
    mut look_shown: impl FnMut(usize) -> Option<Shown>,
) -> Option<(&'static str, Vec<(usize, Shown)>)> {
    match matched_program {
        Some(p) if program_matches_format(p, dst_format) => {
            let filtered = targets
                .into_iter()
                .filter_map(|t| look_shown(t).filter(|ts| colorspace_matches(dst_format, ts.format)).map(|ts| (t, ts)))
                .collect();
            Some((p, filtered))
        }
        Some(_) => Some((unmatched_label(dst_format), Vec::new())),
        None => match last_program {
            Some(p) if !p.contains("CS_Compress") => Some((p, Vec::new())),
            Some(_) => Some((unmatched_label(dst_format), Vec::new())),
            None if is_tracked_copy => Some(("a copy of a baked texture", Vec::new())),
            None => None,
        },
    }
}

/// One side of an in-flight copy/target comparison pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Half {
    pub(super) held: Held,
    pub(super) key: usize,
    pub(super) level: u32,
    pub(super) format: i32,
    pub(super) size: (u32, u32),
}

impl Half {
    fn of(r: &Read, held: Held) -> Self {
        Self { held, key: r.key, level: r.level, format: r.shown.format, size: r.shown.size }
    }
}

/// Combines the two halves into `(copy, target)` regardless of which arrived last.
#[cfg(test)]
pub(super) fn order_pair(last_what: &str, last: Half, other: Half) -> (Half, Half) {
    if last_what == BESIDE { (other, last) } else { (last, other) }
}

/// Completed copy read together with the resolved group verdict against its `BESIDE` targets.
pub(super) struct Resolved {
    pub(super) read: Read,
    pub(super) held: Held,
    pub(super) common: Vec<u8>,
    pub(super) hash: u64,
    pub(super) verdict: Verdict,
}

struct PendingGroup {
    expected: usize,
    copy: Option<(Read, Held, Vec<u8>, u64)>,
    targets: Vec<Half>,
}

/// Buffers a `copy` or `BESIDE` read until all reads in `r.pair` have arrived, then returns
/// the completed copy read with its resolved [`Verdict`].
pub(super) fn submit(r: Read, held: Held, common: Vec<u8>, hash: u64) -> Option<Resolved> {
    static GROUPS: Mutex<Option<FxHashMap<u64, PendingGroup>>> = Mutex::new(None);
    let pair_id = r.pair;
    let expected = (r.pair_total as usize).max(1);
    let completed = {
        let mut groups = GROUPS.lock();
        let groups = groups.get_or_insert_default();
        if !groups.contains_key(&pair_id) && groups.len() >= HALVES {
            groups.clear();
        }
        let g = groups.entry(pair_id).or_insert_with(|| PendingGroup {
            expected,
            copy: None,
            targets: Vec::with_capacity(expected),
        });
        if r.what == BESIDE {
            g.targets.push(Half::of(&r, held));
        } else {
            g.copy = Some((r, held, common, hash));
        }
        if g.copy.is_some() && g.targets.len() >= g.expected {
            groups.remove(&pair_id)
        } else {
            None
        }
    }?;
    let (read, copy_held, common, hash) = completed.copy?;
    let target_held: Vec<Held> = completed.targets.iter().map(|t| t.held).collect();
    let v = verdict_group(copy_held, &target_held);
    if completed.targets.len() == 1 {
        PAIRED.fetch_add(1, Relaxed);
    }
    match v {
        Verdict::FlatSource => {
            FLAT_SOURCE.fetch_add(1, Relaxed);
        }
        Verdict::Lost => {
            let target = completed.targets[0];
            if LOST.fetch_add(1, Relaxed) < super::LINES {
                tracing::warn!(
                    copy_key = format_args!("{:#x}", read.key),
                    copy_level = read.level,
                    copy_format = read.shown.format,
                    copy_size = ?read.shown.size,
                    target_key = format_args!("{:#x}", target.key),
                    target_level = target.level,
                    target_format = target.format,
                    target_size = ?target.size,
                    frame = read.frame,
                    program = read.program,
                    copy = ?copy_held,
                    "a copy holds none of its target's picture"
                );
            }
        }
        Verdict::AmbiguousLost | Verdict::Picture | Verdict::Unknown => {}
    }
    Some(Resolved { read, held: copy_held, common, hash, verdict: v })
}

static FLAT_LEVEL0: Mutex<Option<FxHashMap<(usize, u64), Held>>> = Mutex::new(None);

/// Records that level 0 of `(key, image)` was proven `FlatSource` with `held` (`Zero` or `Flat`).
pub(super) fn note_flat_level0(key: usize, image: u64, held: Held) {
    if !matches!(held, Held::Zero | Held::Flat) {
        return;
    }
    let mut map = FLAT_LEVEL0.lock();
    let map = map.get_or_insert_default();
    if map.len() >= 4096 {
        map.clear();
    }
    map.insert((key, image), held);
}

/// Whether `(key, image)` had a proven `FlatSource` level 0 with the exact same `Held` kind.
pub(super) fn is_flat_level0(key: usize, image: u64, held: Held) -> bool {
    matches!(held, Held::Zero | Held::Flat)
        && FLAT_LEVEL0.lock().as_ref().and_then(|m| m.get(&(key, image)).copied()) == Some(held)
}

/// Outcome of inspecting a completed `copy` or `target` read before emitting warnings/counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReadAction {
    /// Proceed with standard fault warning/counter handling.
    Report,
    /// Copy is flat/zero matching its paired target(s) (`Verdict::FlatSource`).
    SkipFlatSource,
    /// Lower mip matches a proven `FlatSource` level 0 of the same `(key, image)` and `Held`.
    SkipFlatMip,
    /// Sub-16-block `Zero` copy tail (matches `lower_empty` and `Held::Flat` block threshold).
    SkipTailZero,
    /// Whole-level `target` read is flat/zero (informational only; `BESIDE` checks lost copies).
    InfoTargetFlat,
}

/// Pure classification deciding whether a `Zero`/`Flat` read is a real fault or an expected
/// flat/tail/target observation.
pub(super) fn classify_non_picture(
    what: &str,
    held: Held,
    level: u32,
    blocks: usize,
    verdict: Option<Verdict>,
    matches_flat_level0: bool,
) -> ReadAction {
    if what == "copy" {
        if verdict == Some(Verdict::FlatSource) {
            ReadAction::SkipFlatSource
        } else if verdict.is_none() && level > 0 && matches_flat_level0 {
            ReadAction::SkipFlatMip
        } else if held == Held::Zero && blocks < 16 {
            ReadAction::SkipTailZero
        } else {
            ReadAction::Report
        }
    } else if what == "target" && matches!(held, Held::Zero | Held::Flat) {
        ReadAction::InfoTargetFlat
    } else {
        ReadAction::Report
    }
}

/// Evaluates a completed `copy` or `target` read before emitting warnings/counters; returns
/// `true` when handled (skip standard fault warning/tally), `false` when it should report.
pub(super) fn suppress_non_picture(
    r: &Read,
    held: Held,
    common: &[u8],
    verdict: Option<Verdict>,
) -> bool {
    let flat0 = r.what == "copy" && verdict.is_none() && r.level > 0 && is_flat_level0(r.key, r.shown.image, held);
    let blocks = r.len / r.block.max(1);
    match classify_non_picture(r.what, held, r.level, blocks, verdict, flat0) {
        ReadAction::SkipFlatSource => {
            if r.level == 0 {
                note_flat_level0(r.key, r.shown.image, held);
            }
            tracing::debug!(key = format_args!("{:#x}", r.key), level = r.level, ?held, frame = r.frame, program = r.program, "a baked texture is flat like its target");
            true
        }
        ReadAction::SkipFlatMip => {
            tracing::debug!(key = format_args!("{:#x}", r.key), level = r.level, ?held, frame = r.frame, program = r.program, "a baked texture mip matches its flat level 0");
            true
        }
        ReadAction::SkipTailZero => {
            tracing::debug!(key = format_args!("{:#x}", r.key), level = r.level, blocks, frame = r.frame, program = r.program, "a baked texture tail block is zero");
            true
        }
        ReadAction::InfoTargetFlat => {
            tracing::info!(?held, key = format_args!("{:#x}", r.key), level = r.level, frame = r.frame, program = r.program, image = ?r.shown, common = format_args!("{common:02x?}"), "a bake's target is flat");
            true
        }
        ReadAction::Report => false,
    }
}

/// Drops released resource entries not currently kept alive by in-flight reads.
pub(super) fn retain_flat_level0(key: usize, in_flight: &rustc_hash::FxHashSet<u64>) {
    if let Some(map) = FLAT_LEVEL0.lock().as_mut() {
        map.retain(|&(k, img), _| k != key || in_flight.contains(&img));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_copy_is_a_fault_only_beside_a_picture() {
        for flat in [Held::Flat, Held::Zero] {
            assert_eq!(verdict(flat, Held::Picture), Verdict::Lost);
            // Opaque black is all zeros as BC1 and `000000ff` in the target.
            assert_eq!(verdict(flat, Held::Flat), Verdict::FlatSource);
            assert_eq!(verdict(flat, Held::Zero), Verdict::FlatSource);
            assert_eq!(verdict(Held::Picture, flat), Verdict::Picture);
            assert_eq!(verdict(Held::Unread, flat), Verdict::Unknown);
        }
        assert_eq!(verdict(Held::Flat, Held::Unread), Verdict::Unknown);
    }

    #[test]
    fn a_copy_is_compared_with_the_only_level_of_its_size() {
        let of = |size, mips| Shown { image: 1, format: 0, size, mips, from_memory: false, slots: 0 };
        let (big, small) = (of((2048, 2048), 12), of((64, 64), 7));
        let whole = (0, 0, 256, 256);
        let at = |level, rect, targets: &[(usize, Shown)]| {
            source_of(level, rect, (256, 256), targets.iter().copied()).map(|(key, _, l)| (key, l))
        };
        assert_eq!(at(0, whole, &[(5, big), (6, small)]), Some((5, 3)));
        assert_eq!(at(0, whole, &[(5, big), (5, big)]), Some((5, 3)), "duplicate target keys count once");
        assert_eq!(at(0, whole, &[(5, big), (7, big)]), None, "either may be it");
        assert_eq!(at(0, whole, &[(6, small)]), None);
        assert_eq!(at(1, (0, 0, 128, 128), &[(5, big), (6, small)]), Some((5, 4)), "full mip-1 copy pairs with matching target mip");
        assert_eq!(at(1, whole, &[(5, big)]), Some((5, 4)));
        assert_eq!(at(1, (0, 0, 64, 128), &[(5, big)]), None, "partial mip-1 copy is skipped");
        assert_eq!(at(0, (128, 0, 128, 256), &[(5, big)]), None, "a cell of an atlas");
    }
}
