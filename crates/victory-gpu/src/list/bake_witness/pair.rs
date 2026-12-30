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

/// The one target, and its level, that a whole-mip copy into `level` of a texture of `size`
/// was made from. Duplicate entries for the same target key count as one target.
pub(super) fn source(
    level: u32,
    rect: (u32, u32, u32, u32),
    size: (u32, u32),
    targets: impl Iterator<Item = (usize, Shown)>,
) -> Option<(usize, Shown, u32)> {
    source_of(level, rect, size, targets)
}

fn source_of(
    level: u32,
    rect: (u32, u32, u32, u32),
    size: (u32, u32),
    targets: impl Iterator<Item = (usize, Shown)>,
) -> Option<(usize, Shown, u32)> {
    let mip_size = ((size.0 >> level).max(1), (size.1 >> level).max(1));
    if (rect.0, rect.1) != (0, 0) || rect.2 < mip_size.0 || rect.3 < mip_size.1 {
        return None;
    }
    let mut one: Option<(usize, Shown, u32)> = None;
    for (key, t) in targets {
        let Some(at) = (0..t.mips).find(|&l| ((t.size.0 >> l).max(1), (t.size.1 >> l).max(1)) == mip_size) else {
            continue;
        };
        match one {
            None => one = Some((key, t, at)),
            Some((prev, _, _)) if prev == key => {}
            Some(_) => return None,
        }
    }
    one
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    Picture,
    FlatSource,
    Lost,
    Unknown,
}

fn verdict(copy: Held, target: Held) -> Verdict {
    match (copy, target) {
        (Held::Unread, _) | (_, Held::Unread) => Verdict::Unknown,
        (Held::Picture, _) => Verdict::Picture,
        (_, Held::Picture) => Verdict::Lost,
        _ => Verdict::FlatSource,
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
pub(super) fn order_pair(last_what: &str, last: Half, other: Half) -> (Half, Half) {
    if last_what == BESIDE { (other, last) } else { (last, other) }
}

/// One half was read; with the other known, the pair is judged.
pub(super) fn judged(r: &Read, held: Held) {
    static HALF: Mutex<Option<FxHashMap<u64, Half>>> = Mutex::new(None);
    let mut half = HALF.lock();
    let half = half.get_or_insert_default();
    let this = Half::of(r, held);
    let Some(other) = half.remove(&r.pair) else {
        if half.len() >= HALVES {
            half.clear();
        }
        half.insert(r.pair, this);
        return;
    };
    let (copy, target) = order_pair(r.what, this, other);
    PAIRED.fetch_add(1, Relaxed);
    match verdict(copy.held, target.held) {
        Verdict::FlatSource => _ = FLAT_SOURCE.fetch_add(1, Relaxed),
        Verdict::Lost => {
            if LOST.fetch_add(1, Relaxed) < super::LINES {
                tracing::warn!(
                    last = r.what,
                    copy_key = format_args!("{:#x}", copy.key),
                    copy_level = copy.level,
                    copy_format = copy.format,
                    copy_size = ?copy.size,
                    target_key = format_args!("{:#x}", target.key),
                    target_level = target.level,
                    target_format = target.format,
                    target_size = ?target.size,
                    frame = r.frame,
                    program = r.program,
                    copy = ?copy.held,
                    "a copy holds none of its target's picture"
                );
            }
        }
        Verdict::Picture | Verdict::Unknown => {}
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
