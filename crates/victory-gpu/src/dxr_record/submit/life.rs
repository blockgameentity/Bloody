//! When a structure generation may be freed, apart from the device so that it
//! is tested: an object is shared (`Arc`) by the map, by the submissions that
//! recorded it and by every top level that references it, and its Vulkan handle
//! and storage go when the last of them does.
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

/// Applies a submitted batch's `changes` to `objects`. Every generation that
/// leaves the map goes to `keep`, the batch's flight: earlier commands, and
/// earlier submissions still on the card, read it through its cell.
pub(super) fn replace<T>(objects: &mut BTreeMap<u64, Arc<T>>, changes: BTreeMap<u64, Option<Arc<T>>>, keep: &mut Vec<Arc<T>>) {
    for (key, next) in changes {
        let old = match next {
            Some(next) => objects.insert(key, next),
            None => objects.remove(&key),
        };
        keep.extend(old);
    }
}

/// The flights of submissions the card has passed (`done` is its timeline).
pub(super) fn due<F>(flights: &mut VecDeque<(u64, F)>, done: u64) -> Vec<F> {
    let mut gone = Vec::new();
    while flights.front().is_some_and(|(value, _)| *value <= done) {
        gone.extend(flights.pop_front().map(|(_, flight)| flight));
    }
    gone
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Built at value 3, replaced at 5, destroyed at 7: each generation lives
    /// until the card passed the submission that took it out of the map.
    #[test]
    fn a_replaced_structure_outlives_every_submission_that_could_read_it() {
        let (mut objects, mut flights) = (BTreeMap::new(), VecDeque::new());
        let submit = |objects: &mut BTreeMap<u64, Arc<u32>>, flights: &mut VecDeque<(u64, Vec<Arc<u32>>)>, value, next: Option<Arc<u32>>| {
            let mut keep = Vec::new();
            keep.extend(next.clone());
            replace(objects, BTreeMap::from([(1u64, next)]), &mut keep);
            flights.push_back((value, keep));
        };
        let (first, second) = (Arc::new(1u32), Arc::new(2u32));
        let (old, new) = (Arc::downgrade(&first), Arc::downgrade(&second));
        submit(&mut objects, &mut flights, 3, Some(first));
        submit(&mut objects, &mut flights, 5, Some(second));
        // The submission of 4, between them, may still be reading the first.
        drop(due(&mut flights, 4));
        assert!(old.upgrade().is_some(), "freed under a submission that reads it");
        drop(due(&mut flights, 5));
        assert!(old.upgrade().is_none(), "kept for ever");
        submit(&mut objects, &mut flights, 7, None);
        drop(due(&mut flights, 6));
        assert!(new.upgrade().is_some(), "a destroy freed it under its readers");
        drop(due(&mut flights, 7));
        assert!(new.upgrade().is_none());
    }

    /// A top level holds its bottom levels: they stay while it does.
    #[test]
    fn a_bottom_level_lives_as_long_as_a_top_level_that_references_it() {
        struct Object(Vec<Arc<Object>>);
        let bottom = Arc::new(Object(Vec::new()));
        let weak = Arc::downgrade(&bottom);
        let mut objects = BTreeMap::from([(1u64, bottom.clone()), (2, Arc::new(Object(vec![bottom])))]);
        let mut keep = Vec::new();
        replace(&mut objects, BTreeMap::from([(1, None)]), &mut keep);
        drop(keep);
        assert!(weak.upgrade().is_some());
        assert_eq!(objects[&2].0.len(), 1);
        objects.clear();
        assert!(weak.upgrade().is_none());
    }
}
