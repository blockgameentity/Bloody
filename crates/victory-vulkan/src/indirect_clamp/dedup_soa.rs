//! Compact flat SoA backing for `dedup::Cache`, accelerated by Blood AVX2 kernels.

use ash::vk;
use ash::vk::Handle as _;
use victory_blood::indirect_plan as bp;

use super::dedup::Hit;
use super::precise::Range;
use super::{Group, Kind, blood};

const MAX_ENTRIES: usize = bp::D_CAP;

#[inline]
fn kind_code(kind: Kind) -> u32 {
    match kind {
        Kind::Mesh => 0,
        Kind::Dispatch => 1,
        Kind::Draw => 2,
    }
}

/// Flat SoA cache of up to 128 clamped indirect groups (single heap allocation per stream).
pub(super) struct SoaCache {
    u64s: [u64; bp::D_U64_LEN],
    u32s: [u32; bp::D_U32_LEN],
    abs_count_dsts: [u64; MAX_ENTRIES],
    flags: [u8; MAX_ENTRIES],
    len: usize,
}

impl SoaCache {
    pub(super) fn new_boxed() -> Box<Self> {
        Box::new(Self {
            u64s: [0; bp::D_U64_LEN],
            u32s: [0; bp::D_U32_LEN],
            abs_count_dsts: [0; MAX_ENTRIES],
            flags: [0; MAX_ENTRIES],
            len: 0,
        })
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    fn copy_slot(&mut self, dst: usize, src: usize) {
        if dst == src {
            return;
        }
        self.u64s[dst] = self.u64s[src];
        self.u64s[bp::D_OFF + dst] = self.u64s[bp::D_OFF + src];
        self.u64s[bp::D_CB + dst] = self.u64s[bp::D_CB + src];
        self.u64s[bp::D_CO + dst] = self.u64s[bp::D_CO + src];
        self.u64s[bp::D_DST + dst] = self.u64s[bp::D_DST + src];
        self.u64s[bp::D_EPOCH + dst] = self.u64s[bp::D_EPOCH + src];
        self.u64s[bp::D_RS + dst] = self.u64s[bp::D_RS + src];
        self.u64s[bp::D_RE + dst] = self.u64s[bp::D_RE + src];
        self.u32s[dst] = self.u32s[src];
        self.u32s[bp::D_KW + dst] = self.u32s[bp::D_KW + src];
        self.abs_count_dsts[dst] = self.abs_count_dsts[src];
        self.flags[dst] = self.flags[src];
    }

    pub(super) fn remove_at(&mut self, idx: usize) {
        if idx >= self.len {
            return;
        }
        let end = self.len - 1;
        for i in idx..end {
            self.copy_slot(i, i + 1);
        }
        self.len = end;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lookup(
        &self,
        kind: Kind,
        group: &Group,
        cur_off: u64,
        cur_epoch: u64,
        ring_bytes: u64,
        reserve: u64,
        margin: u64,
    ) -> Option<Hit> {
        if self.len == 0 {
            return None;
        }
        let has_count = group.count.is_some();
        let (cb, co) = group.count.map_or((0, 0), |(b, o)| (b.as_raw(), o));
        let rec_bytes = u64::from(group.words) * 4;
        let q_end = group.src_offset.saturating_add(u64::from(group.records).saturating_mul(rec_bytes));
        let q: [u64; 14] = [
            group.src.as_raw(),
            group.src_offset,
            u64::from(group.records),
            u64::from(bp::pack_kw(kind_code(kind), has_count, group.words)),
            u64::from(has_count),
            cb,
            co,
            cur_off,
            cur_epoch,
            ring_bytes,
            reserve,
            margin,
            rec_bytes,
            q_end,
        ];
        let idx = bp::dedup_lookup(&self.u64s, &self.u32s, self.len, &q)?;
        let base_dst = self.u64s[bp::D_DST + idx];
        let epoch = self.u64s[bp::D_EPOCH + idx];
        if has_count {
            Some(Hit {
                abs_dst: base_dst,
                abs_count_dst: ((self.flags[idx] & 4) != 0).then_some(self.abs_count_dsts[idx]),
                epoch,
            })
        } else {
            let delta = group.src_offset - self.u64s[bp::D_OFF + idx];
            Some(Hit {
                abs_dst: base_dst + delta,
                abs_count_dst: None,
                epoch,
            })
        }
    }

    pub(super) fn insert(
        &mut self,
        kind: Kind,
        group: &Group,
        abs_dst: u64,
        abs_count_dst: Option<u64>,
        epoch: u64,
    ) {
        let src = group.src.as_raw();
        let has_count = group.count.is_some();
        let (cb, co) = group.count.map_or((0, 0), |(b, o)| (b.as_raw(), o));
        let kw = bp::pack_kw(kind_code(kind), has_count, group.words);
        // Remove any duplicate entry with identical key while preserving recency order.
        let mut w = 0usize;
        for r in 0..self.len {
            let dup = self.u64s[r] == src
                && self.u64s[bp::D_OFF + r] == group.src_offset
                && self.u32s[r] == group.records
                && self.u32s[bp::D_KW + r] == kw
                && (!has_count || (self.u64s[bp::D_CB + r] == cb && self.u64s[bp::D_CO + r] == co));
            if !dup {
                self.copy_slot(w, r);
                w += 1;
            }
        }
        self.len = w;
        if self.len >= MAX_ENTRIES {
            self.remove_at(0);
        }
        let i = self.len;
        let rec = if has_count { None } else { group.record };
        let (rs, re, mut fl) = match rec {
            Some(r) => (
                r.at.0,
                r.at.0.saturating_add(r.at.1),
                1u8 | if r.in_uav { 2u8 } else { 0u8 },
            ),
            None => (0, 0, 0u8),
        };
        if abs_count_dst.is_some() {
            fl |= 4u8;
        }
        self.u64s[i] = src;
        self.u64s[bp::D_OFF + i] = group.src_offset;
        self.u64s[bp::D_CB + i] = cb;
        self.u64s[bp::D_CO + i] = co;
        self.u64s[bp::D_DST + i] = abs_dst;
        self.u64s[bp::D_EPOCH + i] = epoch;
        self.u64s[bp::D_RS + i] = rs;
        self.u64s[bp::D_RE + i] = re;
        self.u32s[i] = group.records;
        self.u32s[bp::D_KW + i] = kw;
        self.abs_count_dsts[i] = abs_count_dst.unwrap_or(0);
        self.flags[i] = fl;
        self.len = i + 1;
    }

    pub(super) fn invalidate(&mut self, ranges: &[Range], is_heap: bool) {
        if self.len == 0 {
            return;
        }
        let mut keep = [0u64; 2];
        let kept = blood::with_pairs(ranges, |w_pairs| {
            bp::dedup_invalidate(
                &self.u64s,
                &self.flags,
                self.len,
                w_pairs,
                ranges.len(),
                is_heap,
                &mut keep,
            )
        });
        if kept == self.len {
            return;
        }
        if kept == 0 {
            self.len = 0;
            return;
        }
        let mut w = 0usize;
        for (wi, &word) in keep.iter().enumerate() {
            let mut m = word;
            let base = wi * 64;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let r = base + bit;
                if r < self.len {
                    self.copy_slot(w, r);
                    w += 1;
                }
            }
        }
        self.len = w;
    }

    /// Unused helper retained only to prevent `vk::Buffer` import churn on cfg variations.
    #[allow(dead_code)]
    pub(super) fn _check_buf(b: vk::Buffer) -> u64 {
        b.as_raw()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::indirect_clamp::dedup::RingCursor;
    use crate::indirect_clamp::precise::Record;

    #[test]
    fn blood_soa_dedup_lookup_evict_and_invalidate_match_contract() {
        if !blood::enabled() {
            return;
        }
        let mut s = SoaCache::new_boxed();
        let cur = RingCursor { offset: 4096, epoch: 0 };
        for i in 0..140u64 {
            let g = Group {
                src: vk::Buffer::from_raw(10 + (i % 8)),
                src_offset: i * 64,
                records: 4,
                words: 3,
                count: None,
                dst: 0,
                count_dst: 0,
                record: Some(Record { at: (0x7000_0000 + i * 0x1000, 0x100), in_uav: (i & 1) == 0 }),
            };
            s.insert(Kind::Dispatch, &g, i * 128, None, 0);
        }
        assert_eq!(s.len, 128, "evicts oldest past MAX_ENTRIES");
        // Slot 0..12 were evicted.
        let evicted = Group {
            src: vk::Buffer::from_raw(10),
            src_offset: 0,
            records: 4,
            words: 3,
            count: None,
            dst: 0,
            count_dst: 0,
            record: None,
        };
        assert_eq!(s.lookup(Kind::Dispatch, &evicted, cur.offset, cur.epoch, 1 << 24, 64, 1024), None);
        // Subrange lookup on entry 100 (src=10+4=14, off=6400).
        let sub = Group {
            src: vk::Buffer::from_raw(14),
            src_offset: 6412,
            records: 1,
            words: 3,
            count: None,
            dst: 0,
            count_dst: 0,
            record: None,
        };
        let hit = s.lookup(Kind::Dispatch, &sub, cur.offset, cur.epoch, 1 << 24, 64, 1024).unwrap();
        assert_eq!(hit.abs_dst, 100 * 128 + 12);
        assert_eq!(hit.abs_count_dst, None);
        // Known write overlapping entry 100 drops only entry 100.
        s.invalidate(&[(0x7000_0000 + 100 * 0x1000 + 0x20, 16)], false);
        assert_eq!(s.len, 127);
        assert_eq!(s.lookup(Kind::Dispatch, &sub, cur.offset, cur.epoch, 1 << 24, 64, 1024), None);
        // Heap write drops all in_uav entries (odd indices among 12..140 except 100).
        s.invalidate(&[], true);
        assert!(s.len < 127 && s.len > 0);
        // Counted entry round-trip.
        let counted = Group {
            src: vk::Buffer::from_raw(99),
            src_offset: 128,
            records: 8,
            words: 4,
            count: Some((vk::Buffer::from_raw(77), 32)),
            dst: 0,
            count_dst: 0,
            record: None,
        };
        s.insert(Kind::Draw, &counted, 8192, Some(8320), 0);
        let chit = s.lookup(Kind::Draw, &counted, cur.offset, cur.epoch, 1 << 24, 64, 1024).unwrap();
        assert_eq!((chit.abs_dst, chit.abs_count_dst), (8192, Some(8320)));
    }
}
