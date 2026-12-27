//! Blood AVX2 acceleration for [`crate::sanitize::ImportTable`].
//!
//! Default ON when the CPU supports AVX2 + BMI1; set `VICTORY_BLOOD_VK_SANITIZE=0`
//! to force the original Rust paths.

use std::cell::RefCell;
use std::sync::OnceLock;

use victory_blood::vk_sanitize;
use victory_shader::guard_dir;

use crate::sanitize::{HOT_ENTRIES, MAX_ENTRIES, Range, TABLE_WORDS};

const _: () = assert!(MAX_ENTRIES == vk_sanitize::MAX_ENTRIES);
const _: () = assert!(TABLE_WORDS == vk_sanitize::TABLE_WORDS);
const _: () = assert!(guard_dir::BUCKETS == vk_sanitize::BUCKETS);

/// Whether the Blood `vk_sanitize` kernels are enabled (`VICTORY_BLOOD_VK_SANITIZE=0` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_BLOOD_VK_SANITIZE").is_none_or(|v| v != "0")
            && vk_sanitize::supported()
    })
}

thread_local! {
    static SOA_SCRATCH: RefCell<(Vec<u64>, Vec<u64>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

fn with_bases_spans<R>(ranges: &[Range], f: impl FnOnce(&[u64], &[u64]) -> R) -> R {
    SOA_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (bases, spans) = &mut *guard;
        bases.clear();
        spans.clear();
        bases.reserve(ranges.len());
        spans.reserve(ranges.len());
        for r in ranges {
            bases.push(r.base());
            spans.push(r.span());
        }
        f(bases, spans)
    })
}

fn with_bases_ends<R>(ranges: &[Range], f: impl FnOnce(&[u64], &[u64]) -> R) -> R {
    SOA_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (bases, ends) = &mut *guard;
        bases.clear();
        ends.clear();
        bases.reserve(ranges.len());
        ends.reserve(ranges.len());
        for r in ranges {
            bases.push(r.base());
            ends.push(r.end());
        }
        f(bases, ends)
    })
}

/// Finds up to [`HOT_ENTRIES`] widest ranges via Blood AVX2 `u64x4` fast-skip.
/// Returns `None` when disabled or unsupported.
pub(crate) fn hot_ranges(ranges: &[Range]) -> Option<[Option<Range>; HOT_ENTRIES]> {
    if !enabled() {
        return None;
    }
    with_bases_spans(ranges, |bases, spans| {
        let (h0, h1) = vk_sanitize::hot2(bases, spans);
        Some([
            h0.and_then(|(b, e)| Range::new(b, e - b)),
            h1.and_then(|(b, e)| Range::new(b, e - b)),
        ])
    })
}

/// Encodes `ranges` into `out` (`TABLE_WORDS` `u32` words) via Blood in one pass.
/// Returns `false` when disabled, unsupported, or arguments are invalid.
pub(crate) fn encode_words(ranges: &[Range], out: &mut [u32]) -> bool {
    if !enabled() || ranges.len() > MAX_ENTRIES || out.len() < TABLE_WORDS {
        return false;
    }
    with_bases_spans(ranges, |bases, spans| vk_sanitize::encode_words(bases, spans, out))
}

/// Batch containment check matching [`crate::sanitize::ImportTable::contains`].
/// Uses Blood's 4-way branchless binary search (`dir = None`) or 8192-bucket directory lookup.
pub(crate) fn contains_batch(
    ranges: &[Range],
    dir: Option<&[u32]>,
    addrs: &[u64],
    spans: &[u64],
    out: &mut [u8],
) -> bool {
    if !enabled() || spans.len() < addrs.len() || out.len() < addrs.len() {
        return false;
    }
    with_bases_ends(ranges, |bases, ends| match dir {
        Some(d) if d.len() >= guard_dir::BUCKETS => {
            vk_sanitize::contains_dir(bases, ends, d, addrs, spans, out)
        }
        _ => vk_sanitize::contains_bsearch(bases, ends, addrs, spans, out),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sanitize::ImportTable;

    #[test]
    fn blood_encode_hot_and_contains_match_rust_reference() {
        if !enabled() {
            return;
        }
        let raw = [
            (0u64, 0x1000u64),
            (0x0400_0000, 4u64 << 30),
            (0x1_8000_0000, 2u64 << 30),
            (0x2_4000_0000, 0x10000),
            (0x2_4000_0000 + 0x20000, 0x10100),
            (0x7000_0000_0000, 0x20000),
            (u64::MAX - 0xfff, 0xff),
        ];
        let table = ImportTable::of(raw);
        let mut blood_words = vec![0u32; TABLE_WORDS];
        assert!(encode_words(table.ranges(), &mut blood_words));
        let mut rust_words = vec![0u32; TABLE_WORDS];
        for (i, r) in table.ranges().iter().enumerate() {
            let at = i * 4;
            rust_words[at] = r.base() as u32;
            rust_words[at + 1] = (r.base() >> 32) as u32;
            rust_words[at + 2] = r.span() as u32;
            rust_words[at + 3] = (r.span() >> 32) as u32;
        }
        rust_words[crate::sanitize::COUNT_AT / 4] = table.len() as u32;
        let mut hot: [Option<Range>; HOT_ENTRIES] = [None; HOT_ENTRIES];
        for &r in table.ranges() {
            let better = |c: Range, cur: Range| {
                c.span() > cur.span() || (c.span() == cur.span() && c.base() < cur.base())
            };
            if hot[0].is_none_or(|cur| better(r, cur)) {
                hot[1] = hot[0];
                hot[0] = Some(r);
            } else if hot[1].is_none_or(|cur| better(r, cur)) {
                hot[1] = Some(r);
            }
        }
        for (i, r) in hot.into_iter().enumerate() {
            if let Some(r) = r {
                let at = crate::sanitize::HOT_AT / 4 + i * 4;
                let end = r.end();
                rust_words[at] = r.base() as u32;
                rust_words[at + 1] = (r.base() >> 32) as u32;
                rust_words[at + 2] = end as u32;
                rust_words[at + 3] = (end >> 32) as u32;
            }
        }
        let (dir, cells) = rust_words[guard_dir::DIR_AT / 4..].split_at_mut(guard_dir::BUCKETS);
        guard_dir::write(table.ranges().iter().map(|r| r.base()), dir);
        guard_dir::write_cells(table.ranges().iter().map(|r| (r.base(), r.span())), cells);
        assert_eq!(blood_words, rust_words);
        assert_eq!(hot_ranges(table.ranges()), Some(hot));

        let addrs = [0u64, 0xfff, 0x1000, 0x0400_0000, 0x2_4000_0000, 0x2_4003_0000, u64::MAX - 0xfff, u64::MAX];
        let spans = [8u64, 2, 1, 16, 0, 0x100, 0xff, 1];
        let mut out_bs = vec![2u8; addrs.len()];
        let mut out_dir = vec![2u8; addrs.len()];
        assert!(contains_batch(table.ranges(), None, &addrs, &spans, &mut out_bs));
        assert!(contains_batch(table.ranges(), Some(&rust_words[guard_dir::DIR_AT / 4..]), &addrs, &spans, &mut out_dir));
        let want: Vec<u8> = addrs.iter().zip(spans).map(|(&a, s)| u8::from(table.contains(a, s))).collect();
        assert_eq!(out_bs, want);
        assert_eq!(out_dir, want);
    }
}
