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

/// One half was read; with the other known, the pair is judged.
pub(super) fn judged(r: &Read, held: Held) {
    static HALF: Mutex<Option<FxHashMap<u64, Held>>> = Mutex::new(None);
    let mut half = HALF.lock();
    let half = half.get_or_insert_default();
    let Some(other) = half.remove(&r.pair) else {
        if half.len() >= HALVES {
            half.clear();
        }
        half.insert(r.pair, held);
        return;
    };
    let (copy, target) = if r.what == BESIDE { (other, held) } else { (held, other) };
    PAIRED.fetch_add(1, Relaxed);
    match verdict(copy, target) {
        Verdict::FlatSource => _ = FLAT_SOURCE.fetch_add(1, Relaxed),
        Verdict::Lost => {
            if LOST.fetch_add(1, Relaxed) < super::LINES {
                tracing::warn!(
                    last = r.what, key = format_args!("{:#x}", r.key), level = r.level, frame = r.frame, program = r.program, image = ?r.shown, ?copy,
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
