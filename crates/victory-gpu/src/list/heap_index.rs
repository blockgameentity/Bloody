//! `block[TABLE_INDEX_BASE + root slot]`: where a root descriptor table sits in
//! the descriptor heap, in descriptors (`docs/design/descheap.md`).
//!
//! A heap shader reads `heap[block[32 + slot] + k]`; it never subtracts device
//! addresses (imports are not linear). The host states the index once per
//! publish, and states [`NO_INDEX`] when the table is not inside the title's
//! heap or its reach passes the cap. A pipeline made for the heap form must not
//! run then: [`Verdict::Legacy`] says the guarded variant has to be bound.
//! Off unless `VICTORY_DESC_HEAP` asks for it.

use smallvec::SmallVec;

use victory_shader::emit::{HEAP_USER_SLOTS, TABLE_INDEX_BASE};

use std::sync::atomic::{AtomicU32, Ordering};

use super::roots::Root;

/// Per root slot: the widest reach (descriptors) any heap-form pipeline made so
/// far reads from the table there. Raised when such a pipeline is created.
static SPANS: [AtomicU32; MAX_SLOT + 1] = [const { AtomicU32::new(0) }; MAX_SLOT + 1];

/// Records that a heap-form pipeline reads `span` descriptors of the table in
/// root `slot` (an unknown reach is `HEAP_USER_SLOTS`).
pub(crate) fn note_span(slot: usize, span: u32) {
    if let Some(cell) = SPANS.get(slot) {
        cell.fetch_max(span, Ordering::Relaxed);
    }
}

/// [`words`] for the heap of the run, or nothing when the form is off or no
/// heap is bound. Counts a fallback in `heapform.legacy`.
pub(crate) fn for_publish(roots: &[Root]) -> SmallVec<[(u32, u64); 8]> {
    if !victory_vulkan::desc_heap::asked_once() {
        return SmallVec::new();
    }
    let Some((start, count, step)) = super::heap_roots::geometry() else {
        return SmallVec::new();
    };
    let spans: [u32; MAX_SLOT + 1] = std::array::from_fn(|i| SPANS[i].load(Ordering::Relaxed));
    let (out, verdict) = words(roots, start, step, count, &spans);
    if verdict == Verdict::Legacy {
        LEGACY.fetch_add(1, Ordering::Relaxed);
    }
    out
}

/// Publishes that had to ask for the guarded variant.
pub(crate) static LEGACY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The highest root slot that gets an index word (`MAX_TABLE_SLOT` of the
/// emitter).
pub(crate) const MAX_SLOT: usize = 20;

/// Stated when the table has no usable index: far past any heap.
pub(crate) const NO_INDEX: u64 = u64::MAX;

/// What a publish decided for the heap form of the pipelines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Every table in use is inside the heap and every reach fits.
    Heap,
    /// A table is outside the heap, misaligned, or reaches past the cap: bind
    /// the guarded variant of the pipeline for this slice.
    Legacy,
}

/// The index of `table` in a heap at `start` with `step`-byte descriptors, and
/// `None` when it is not on a descriptor boundary inside `count` descriptors.
#[inline]
pub(crate) fn index_of(table: u64, start: u64, step: u64, count: u32) -> Option<u32> {
    let rel = table.checked_sub(start)?;
    let step = step.max(1);
    let q = if step.is_power_of_two() {
        if rel & (step - 1) != 0 {
            return None;
        }
        rel >> step.trailing_zeros()
    } else {
        if rel % step != 0 {
            return None;
        }
        rel / step
    };
    let index = u32::try_from(q).ok()?;
    (index < count).then_some(index)
}

/// Whether `index + span` descriptors lie inside the heap we can hold.
pub(crate) fn fits(index: u32, span: u32) -> bool {
    u64::from(index) + u64::from(span) <= u64::from(HEAP_USER_SLOTS)
}

/// The words to publish (`(block slot, value)`) for `roots`, and the verdict.
///
/// `spans[slot]` is the largest descriptor offset the pipeline reads from the
/// table in `slot` plus one (0 = unused); an unknown reach is `HEAP_USER_SLOTS`
/// and so only fits a table at index 0.
pub(crate) fn words(
    roots: &[Root],
    start: u64,
    step: u64,
    count: u32,
    spans: &[u32],
) -> (SmallVec<[(u32, u64); 8]>, Verdict) {
    let mut out = SmallVec::new();
    let mut verdict = Verdict::Heap;
    // Root slots 32 and up share the block with the index words: such a
    // signature keeps the guarded pipelines and publishes no index.
    if roots.iter().skip(TABLE_INDEX_BASE as usize).any(|r| *r != Root::None) {
        return (out, Verdict::Legacy);
    }
    for (slot, root) in roots.iter().take(MAX_SLOT + 1).enumerate() {
        let Root::Address(table) = root else {
            continue;
        };
        let span = spans.get(slot).copied().unwrap_or(0);
        let word = match index_of(*table, start, step, count) {
            Some(index) if fits(index, span) => u64::from(index),
            _ => {
                if span != 0 {
                    verdict = Verdict::Legacy;
                }
                NO_INDEX
            }
        };
        out.push((TABLE_INDEX_BASE + slot as u32, word));
    }
    (out, verdict)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_is_the_descriptor_number() {
        let _serial = crate::test_serial::lock();
        assert_eq!(index_of(0x1000 + 96, 0x1000, 32, 1000), Some(3));
        assert_eq!(index_of(0x1000 + 100, 0x1000, 32, 1000), None);
        assert_eq!(index_of(0x0fff, 0x1000, 32, 1000), None);
        assert_eq!(index_of(0x1000 + 32 * 1000, 0x1000, 32, 1000), None);
    }

    #[test]
    fn reach_past_the_cap_falls_back() {
        let _serial = crate::test_serial::lock();
        assert!(fits(341_410, 4096));
        assert!(fits(HEAP_USER_SLOTS - 4, 4));
        assert!(!fits(HEAP_USER_SLOTS - 3, 4));
        let mut roots = [Root::None; 4];
        roots[1] = Root::Address(0x1000 + 32 * u64::from(HEAP_USER_SLOTS - 2));
        let (w, v) = words(&roots, 0x1000, 32, 1_245_184, &[0, 8, 0, 0]);
        assert_eq!(v, Verdict::Legacy);
        assert_eq!(w.as_slice(), &[(TABLE_INDEX_BASE + 1, NO_INDEX)]);
        let (w, v) = words(&roots, 0x1000, 32, 1_245_184, &[0, 2, 0, 0]);
        assert_eq!(v, Verdict::Heap);
        assert_eq!(w.as_slice(), &[(TABLE_INDEX_BASE + 1, u64::from(HEAP_USER_SLOTS - 2))]);
    }

    #[test]
    fn a_signature_past_32_parameters_stays_legacy() {
        let _serial = crate::test_serial::lock();
        let mut roots = [Root::None; 40];
        roots[0] = Root::Address(0x1000);
        roots[35] = Root::Constants;
        let (w, v) = words(&roots, 0x1000, 32, 100, &[1; 21]);
        assert_eq!(v, Verdict::Legacy);
        assert!(w.is_empty());
    }

    #[test]
    fn a_table_outside_the_heap_is_legacy_only_when_used() {
        let _serial = crate::test_serial::lock();
        let mut roots = [Root::None; 3];
        roots[0] = Root::Address(0x10);
        let (_, v) = words(&roots, 0x1000, 32, 100, &[0, 0, 0]);
        assert_eq!(v, Verdict::Heap);
        let (_, v) = words(&roots, 0x1000, 32, 100, &[1, 0, 0]);
        assert_eq!(v, Verdict::Legacy);
    }
}
