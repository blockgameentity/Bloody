//! Why a view of the title's pool is on the host (`placement.pool.*`, census frames only).
//!
//! [`crate::placement`] counts such a view as `host.pool` without asking why, and one total cannot say which ranges make the traffic
//! (w433: 174 MB a census frame of writes, averaged over the run). Each one is now counted by what kept both VRAM paths off it (the shadow's
//! answer, then the tile registry's) and the ranges with the most bytes are named. Both questions only read: nothing is touched, promoted or
//! leased, and no view's address changes.
//!
//! Counters: `placement.pool.why.<read|write>.<shadow>.<tile>_{bytes,views}`, the [`TOP`] ranges of each direction as
//! `placement.pool.range.<read|write>.<address>+<len>.<shadow>.<tile>_bytes`, and `placement.pool.ranges_overflow`.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::placement::Access;

/// Distinct `(range, direction)` kept by name; a later one is still counted by its reason.
const MAX_RANGES: usize = 1024;
/// Ranges of each direction in the counters.
const TOP: usize = 12;
const DIRECTIONS: [&str; 2] = ["read", "write"];

#[derive(Clone, Copy)]
struct Range {
    bytes: u64,
    /// The latest answer: it changes as shadows are made.
    why: (&'static str, &'static str),
}

/// `(direction, shadow's answer, tile registry's answer)`.
type Key = (usize, &'static str, &'static str);

#[derive(Default)]
struct Book {
    /// `(bytes, views)` by reason.
    why: BTreeMap<Key, (u64, u64)>,
    /// By `(address, len, direction)`.
    ranges: FxHashMap<(u64, u64, usize), Range>,
    overflow: u64,
}

impl Book {
    fn note(&mut self, address: u64, len: u64, direction: usize, weight: u64, why: (&'static str, &'static str)) {
        let bytes = len.saturating_mul(weight);
        let total = self.why.entry((direction, why.0, why.1)).or_default();
        total.0 = total.0.saturating_add(bytes);
        total.1 = total.1.saturating_add(weight);
        let key = (address, len, direction);
        if let Some(r) = self.ranges.get_mut(&key) {
            r.bytes = r.bytes.saturating_add(bytes);
            r.why = why;
        } else if self.ranges.len() < MAX_RANGES {
            self.ranges.insert(key, Range { bytes, why });
        } else {
            self.overflow = self.overflow.saturating_add(weight);
        }
    }

    fn fields(&self, out: &mut Vec<(String, u64)>) {
        for (&(d, shadow, tile), &(bytes, views)) in &self.why {
            let name = format!("placement.pool.why.{}.{shadow}.{tile}", DIRECTIONS[d]);
            out.push((format!("{name}_bytes"), bytes));
            out.push((format!("{name}_views"), views));
        }
        for (d, direction) in DIRECTIONS.iter().enumerate() {
            let mut top: Vec<(&(u64, u64, usize), &Range)> = self.ranges.iter().filter(|(k, _)| k.2 == d).collect();
            top.sort_unstable_by(|a, b| b.1.bytes.cmp(&a.1.bytes).then(a.0.cmp(b.0)));
            for (&(address, len, _), r) in top.into_iter().take(TOP) {
                let (shadow, tile) = r.why;
                out.push((format!("placement.pool.range.{direction}.{address:#x}+{len}.{shadow}.{tile}_bytes"), r.bytes));
            }
        }
        if self.overflow != 0 {
            out.push(("placement.pool.ranges_overflow".into(), self.overflow));
        }
    }
}

static BOOK: LazyLock<Mutex<Book>> = LazyLock::new(Default::default);

/// A `host.pool` view of `len` bytes, counted `weight` times.
pub(crate) fn note(address: u64, len: u64, access: Access, weight: u64) {
    // Asked before `BOOK` is taken: both take their registry's lock.
    let shadow = crate::phys::vram_shadow::why_not_serving(address, len);
    let tile = crate::phys::vram_tiles::uncovered_reason(address, len);
    BOOK.lock().note(address, len, access as usize, weight, (shadow, tile));
}

pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    BOOK.lock().fields(out);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(out: &[(String, u64)], name: &str) -> Option<u64> {
        out.iter().find(|(n, _)| n == name).map(|(_, v)| *v)
    }

    #[test]
    fn a_view_is_counted_by_reason_and_by_range_with_its_latest_answer() {
        let mut book = Book::default();
        book.note(0x10000, 100, 1, 2, ("no_shadow", "cooling"));
        book.note(0x10000, 100, 1, 1, ("straddles", "none"));
        book.note(0x20000, 1000, 0, 1, ("banned", "va_excluded"));
        let mut out = Vec::new();
        book.fields(&mut out);
        assert_eq!(of(&out, "placement.pool.why.write.no_shadow.cooling_bytes"), Some(200));
        assert_eq!(of(&out, "placement.pool.why.write.no_shadow.cooling_views"), Some(2));
        assert_eq!(of(&out, "placement.pool.why.write.straddles.none_bytes"), Some(100));
        assert_eq!(of(&out, "placement.pool.range.write.0x10000+100.straddles.none_bytes"), Some(300));
        assert_eq!(of(&out, "placement.pool.range.read.0x20000+1000.banned.va_excluded_bytes"), Some(1000));
        assert_eq!(of(&out, "placement.pool.ranges_overflow"), None);
    }

    #[test]
    fn the_named_ranges_are_the_largest_and_the_book_stays_bounded() {
        let mut book = Book::default();
        for i in 0..MAX_RANGES as u64 + 5 {
            book.note(i << 16, i + 1, 1, 1, ("no_shadow", "cooling"));
        }
        assert_eq!(book.ranges.len(), MAX_RANGES);
        let mut out = Vec::new();
        book.fields(&mut out);
        let named: Vec<u64> = out.iter().filter(|(n, _)| n.starts_with("placement.pool.range.write.")).map(|(_, v)| *v).collect();
        assert_eq!(named, (0..TOP as u64).map(|i| MAX_RANGES as u64 - i).collect::<Vec<_>>());
        assert_eq!(of(&out, "placement.pool.ranges_overflow"), Some(5));
        let views = of(&out, "placement.pool.why.write.no_shadow.cooling_views");
        assert_eq!(views, Some(MAX_RANGES as u64 + 5), "a range past the bound is still counted by its reason");
    }
}
