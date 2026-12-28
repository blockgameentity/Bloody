//! Deferred retirement of evicted GPL library part slots.

use std::sync::Arc;

use super::{FRAGMENT, PRE, Parts, Slot, evict};

/// Deferred destructor wrapper sent to [`crate::remap::retire`].
/// Measures glibc host memory released when the driver finally executes
/// `vkDestroyPipeline` after the timeline-safe retire margin.
pub(super) struct RetiredPart {
    pub(super) kind: usize,
    pub(super) slot: Option<Slot>,
}

impl Drop for RetiredPart {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            let around = crate::counters::driver_mem::Around::begin();
            drop(slot);
            let (freed, grew) = around.end();
            evict::note_part_drop_mem(self.kind, freed, grew);
        }
    }
}

/// Removes a finished, unreferenced part from `map` and queues it for
/// timeline-safe deferred destruction via `retire`.
pub(super) fn drop_part_from_with(
    kind: usize,
    map: &Parts,
    key: &str,
    retire: impl FnOnce(RetiredPart),
) -> bool {
    let removed = {
        let mut map = map.lock();
        let can_drop = map.get(key).is_some_and(|slot| {
            Arc::strong_count(slot) == 1
                && matches!(slot.get(), Some(Some(part)) if Arc::strong_count(part) == 1)
        });
        if can_drop { map.remove(key) } else { None }
    };
    let Some(slot) = removed else {
        return false;
    };
    retire(RetiredPart { kind, slot: Some(slot) });
    true
}

/// Removes a finished, unreferenced part from `map`, retiring it through
/// [`crate::remap::retire`] after releasing the map lock so `vkDestroyPipeline`
/// never runs synchronously under an active link or in-flight command buffer.
#[cfg(test)]
pub(super) fn drop_part_from(map: &Parts, key: &str) -> bool {
    drop_part_from_with(0, map, key, |retired| {
        crate::remap::retire(Box::new(retired));
    })
}

/// Removes a finished, unreferenced part from its map (`evict`): `kind` 0
/// pre-rasterization, 1 fragment. Parts still being made or referenced by a
/// live `Linked` / `prelink::Ready` / concurrent `gather` stay.
pub(super) fn drop_part(kind: usize, key: &str) -> bool {
    let Some(map) = [&PRE, &FRAGMENT][kind].get() else { return false };
    drop_part_from_with(kind, map, key, |retired| {
        crate::remap::retire(Box::new(retired));
    })
}
