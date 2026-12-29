//! The hit path of `victory_gpu::taint::extra_memo`, three ways, for a standalone comparison. Nothing calls this live.
//!
//! A dispatch hook asks, for each root table with more than 16 slots, whether the tail still reads as it did when its UAV
//! ranges were learned: a linear pass over 32-byte slots, then the free count of each table entry the records name.
//!
//! * [`LiveTail`]: the renderer's own code and layout (three vectors, an iterator chain a record at a time).
//! * [`FlatTail::verify_rust`]: one allocation, 16-byte compares, four records a step.
//! * [`FlatTail::verify_blood`]: the same algorithm on the same bytes, `blood/kernels/taint_tail.blood`.
//!
//! The first two tell a better algorithm from a better language; only the last two compare languages.

/// First word of a stamped descriptor record.
pub const VIEW_TAG: u32 = 0x4549_5676;
/// Free counts in the renderer's table.
pub const FREES_LEN: usize = 1 << 18;
/// Bytes of a table slot; a record is the first 12.
pub const SLOT: usize = 32;
/// The most slots or records the kernels take (a live tail has at most 240).
pub const MAX_SLOTS: usize = 1 << 16;

/// What a remembered tail is worth now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// The records and free counts are the learned ones: the ranges hold.
    Hit,
    /// A record differs, or there are more or fewer of them.
    Differs,
    /// The same records, but an entry they name was freed.
    Stale,
}

unsafe extern "C" {
    /// `blood/kernels/taint_tail.blood`. Slices are a pointer and a length.
    fn victory_blood_taint_tail_verify(
        table: *const u8,
        table_len: usize,
        kept: *const u8,
        kept_len: usize,
        n_words: u64,
        frees: *const u32,
        frees_len: usize,
        frees_table: *const u32,
        frees_table_len: usize,
    ) -> u32;
}

/// The records of `table`: zero slots are passed over, anything else that is no record ends it
/// (`extra_memo::records`, on a slice).
fn records(table: &[u8]) -> impl Iterator<Item = [u32; 3]> + '_ {
    (0..table.len() / SLOT)
        // SAFETY: slot `i` lies in `table`; a record is 12 of its 32 bytes.
        .map(move |i| unsafe { table.as_ptr().add(i * SLOT).cast::<[u32; 3]>().read_unaligned() })
        .take_while(|w| w[0] == VIEW_TAG || *w == [0; 3])
        .filter(|w| w[0] == VIEW_TAG)
}

/// The records of `table` and the free count of each entry a kind-0 record names, as the renderer learns them.
pub fn learn(table: &[u8], frees_table: &[u32; FREES_LEN]) -> (Vec<[u32; 3]>, Vec<(u32, u32)>) {
    let words: Vec<_> = records(table).collect();
    let mut frees: Vec<_> = words
        .iter()
        .filter(|w| w[2] >> 30 == 0)
        .map(|w| (w[1], frees_table[w[1] as usize & (FREES_LEN - 1)]))
        .collect();
    frees.sort_unstable();
    frees.dedup();
    (words, frees)
}

/// A remembered tail as `extra_memo::Tail` keeps it.
#[derive(Default)]
pub struct LiveTail {
    words: Vec<[u32; 3]>,
    frees: Vec<(u32, u32)>,
    ranges: Vec<(u64, u64)>,
}

impl LiveTail {
    /// Keeps an answer, in the capacity of the last one.
    pub fn fill(&mut self, words: &[[u32; 3]], frees: &[(u32, u32)], ranges: &[(u64, u64)]) {
        self.words.clear();
        self.words.extend_from_slice(words);
        self.frees.clear();
        self.frees.extend_from_slice(frees);
        self.ranges.clear();
        self.ranges.extend_from_slice(ranges);
    }

    /// The renderer's check, with its two failures told apart.
    #[inline]
    pub fn verify(&self, table: &[u8], frees_table: &[u32; FREES_LEN]) -> Verdict {
        if !records(table).eq(self.words.iter().copied()) {
            Verdict::Differs
        } else if self.frees.iter().all(|&(i, f)| frees_table[i as usize & (FREES_LEN - 1)] == f) {
            Verdict::Hit
        } else {
            Verdict::Stale
        }
    }

    /// Adds the remembered ranges to `out`.
    #[inline]
    pub fn append(&self, out: &mut Vec<(u64, u64)>) {
        out.extend_from_slice(&self.ranges);
    }

    /// Bytes held on the heap.
    pub fn heap_bytes(&self) -> usize {
        self.words.capacity() * size_of::<[u32; 3]>()
            + self.frees.capacity() * size_of::<(u32, u32)>()
            + self.ranges.capacity() * size_of::<(u64, u64)>()
    }
}

/// A remembered tail in one allocation: the ranges, the free counts, the packed records, and 4 bytes of padding, for the
/// 16-byte load of the last record.
#[derive(Default)]
pub struct FlatTail {
    /// `n_ranges` ranges, `n_frees` pairs of `u32`, `n_words` records, padding.
    block: Vec<u64>,
    n_ranges: u32,
    n_frees: u32,
    n_words: u32,
}

impl FlatTail {
    /// Keeps an answer, in the capacity of the last one.
    ///
    /// # Panics
    /// When there are more than [`MAX_SLOTS`] records, pairs or ranges.
    pub fn fill(&mut self, words: &[[u32; 3]], frees: &[(u32, u32)], ranges: &[(u64, u64)]) {
        assert!(words.len() <= MAX_SLOTS && frees.len() <= MAX_SLOTS && ranges.len() <= MAX_SLOTS);
        self.n_ranges = ranges.len() as u32;
        self.n_frees = frees.len() as u32;
        self.n_words = words.len() as u32;
        self.block.clear();
        self.block.reserve_exact(ranges.len() * 2 + frees.len() + (words.len() * 12 + 4).div_ceil(8));
        self.block.extend(ranges.iter().flat_map(|&(start, len)| [start, len]));
        self.block.extend(frees.iter().map(|&(i, f)| pair([i, f])));
        // The records as one run of `u32`s and at least one zero, two to a word.
        let mut run = words.iter().flatten().copied().chain([0]);
        while let Some(a) = run.next() {
            self.block.push(pair([a, run.next().unwrap_or(0)]));
        }
    }

    fn frees(&self) -> &[u32] {
        let at = self.n_ranges as usize * 2;
        let words = &self.block[at..at + self.n_frees as usize];
        // SAFETY: a `u64` is two `u32`s, less aligned.
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 2) }
    }

    /// The packed records and the padding.
    fn kept(&self) -> &[u8] {
        let words = &self.block[self.n_ranges as usize * 2 + self.n_frees as usize..];
        // SAFETY: a `u64` is eight bytes.
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 8) }
    }

    /// The check in Rust, the algorithm of the Blood kernel.
    #[inline]
    pub fn verify_rust(&self, table: &[u8], frees_table: &[u32; FREES_LEN]) -> Verdict {
        let kept = self.kept();
        let n_words = self.n_words as usize;
        // An empty default holds no padding; every other block does.
        if kept.len() < n_words * 12 + 4 {
            return Verdict::Differs;
        }
        let n_slots = table.len() / SLOT;
        let (mut i, mut k) = (0, 0);
        while i < n_slots {
            // SAFETY: slots below `n_slots` lie in `table`; records below `n_words` lie in `kept` with 4 bytes after them.
            let same = |i: usize, k: usize| unsafe {
                record_mask(table.as_ptr().add(i * SLOT), kept.as_ptr().add(k * 12))
            };
            if (n_words - k).min(n_slots - i) >= 4
                && same(i, k) & same(i + 1, k + 1) & same(i + 2, k + 2) & same(i + 3, k + 3) & 0xfff == 0xfff
            {
                i += 4;
                k += 4;
                continue;
            }
            if k < n_words && same(i, k) & 0xfff == 0xfff {
                i += 1;
                k += 1;
                continue;
            }
            // SAFETY: slot `i` lies in `table`.
            let w = unsafe { table.as_ptr().add(i * SLOT).cast::<[u32; 3]>().read_unaligned() };
            if w[0] == VIEW_TAG {
                return Verdict::Differs;
            }
            if w != [0; 3] {
                break;
            }
            i += 1;
        }
        if k != n_words {
            return Verdict::Differs;
        }
        let holds = |p: &[u32; 2]| frees_table[p[0] as usize & (FREES_LEN - 1)] == p[1];
        if self.frees().as_chunks::<2>().0.iter().all(holds) { Verdict::Hit } else { Verdict::Stale }
    }

    /// The check in Blood. `None`: the kernel refused the lengths (more than [`MAX_SLOTS`] slots, or a tail never filled).
    #[inline]
    pub fn verify_blood(&self, table: &[u8], frees_table: &[u32; FREES_LEN]) -> Option<Verdict> {
        let (kept, frees) = (self.kept(), self.frees());
        // SAFETY: every pointer is a live slice with its own length; the kernel only reads, and checks the lengths first.
        let verdict = unsafe {
            victory_blood_taint_tail_verify(
                table.as_ptr(),
                table.len(),
                kept.as_ptr(),
                kept.len(),
                u64::from(self.n_words),
                frees.as_ptr(),
                frees.len(),
                frees_table.as_ptr(),
                frees_table.len(),
            )
        };
        match verdict {
            0 => Some(Verdict::Hit),
            1 => Some(Verdict::Differs),
            2 => Some(Verdict::Stale),
            _ => None,
        }
    }

    /// Adds the remembered ranges to `out`.
    #[inline]
    pub fn append(&self, out: &mut Vec<(u64, u64)>) {
        out.extend(self.block[..self.n_ranges as usize * 2].as_chunks::<2>().0.iter().map(|&r| (r[0], r[1])));
    }

    /// Bytes held on the heap.
    pub fn heap_bytes(&self) -> usize {
        self.block.capacity() * size_of::<u64>()
    }

    /// Test helper: decrements the first stored `(entry, free_count)` expected count to simulate a free.
    #[doc(hidden)]
    pub fn bump_first_free_for_test(&mut self) -> bool {
        if self.n_frees == 0 {
            return false;
        }
        let at = self.n_ranges as usize * 2;
        let bytes = self.block[at].to_ne_bytes();
        let idx = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let cnt = u32::from_ne_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        self.block[at] = pair([idx, cnt.wrapping_sub(1)]);
        true
    }
}

/// Two `u32`s as they lie in memory.
fn pair([a, b]: [u32; 2]) -> u64 {
    let ([a0, a1, a2, a3], [b0, b1, b2, b3]) = (a.to_ne_bytes(), b.to_ne_bytes());
    u64::from_ne_bytes([a0, a1, a2, a3, b0, b1, b2, b3])
}

/// Bit `n` set where byte `n` of the 16 at `a` and `b` is equal.
///
/// # Safety
/// 16 bytes are readable at both.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn record_mask(a: *const u8, b: *const u8) -> i32 {
    use std::arch::x86_64::{_mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8};
    // SAFETY: the caller's; SSE2 is part of x86-64.
    unsafe { _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(a.cast()), _mm_loadu_si128(b.cast()))) }
}

/// `0xfff` when the 12 bytes at `a` and `b` are equal, else 0.
///
/// # Safety
/// 12 bytes are readable at both.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
unsafe fn record_mask(a: *const u8, b: *const u8) -> i32 {
    // SAFETY: the caller's.
    let same = unsafe { a.cast::<[u32; 3]>().read_unaligned() == b.cast::<[u32; 3]>().read_unaligned() };
    if same { 0xfff } else { 0 }
}

#[cfg(test)]
#[path = "taint_tail_tests.rs"]
mod tests;
#[cfg(test)]
#[path = "taint_tail_bench.rs"]
mod bench;
