//! When a structure generation may be freed, apart from the device so that it
//! is tested: an object is shared (`Arc`) by the map, by the submissions that
//! recorded it and by every top level that references it, and its Vulkan handle
//! and storage go when the last of them does.
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// One cell write of a submission: the key, what it names, and whether the
/// command was recorded.
pub(super) struct Publication<T> {
    key: u64,
    object: Option<Arc<T>>,
    state: AtomicU8,
}

const NOT_WRITTEN: u8 = 0;
const WROTE_OBJECT: u8 = 1;
const WROTE_NULL: u8 = 2;

impl<T> Publication<T> {
    pub fn new(key: u64, object: Option<Arc<T>>) -> Self {
        Self { key, object, state: AtomicU8::new(NOT_WRITTEN) }
    }

    /// The write was recorded: of the object if `made`, else of 0.
    pub fn written(&self, made: bool) {
        self.state.store(if made { WROTE_OBJECT } else { WROTE_NULL }, Ordering::Relaxed);
    }

    pub fn was_written(&self) -> bool {
        self.state.load(Ordering::Relaxed) != NOT_WRITTEN
    }
}

/// Applies a submitted batch's recorded cell writes, in issue order, to what
/// the cells name. Only a recorded write releases the generation a cell named.
pub(super) fn rename<T>(named: &mut BTreeMap<u64, Arc<T>>, publications: &[Arc<Publication<T>>], keep: &mut Vec<Arc<T>>) {
    for p in publications {
        let next = match p.state.load(Ordering::Relaxed) {
            WROTE_OBJECT => p.object.clone(),
            WROTE_NULL => None,
            _ => continue,
        };
        let old = match next {
            Some(next) => named.insert(p.key, next),
            None => named.remove(&p.key),
        };
        keep.extend(old);
    }
}

/// A generation no command built leaves its key empty.
pub(super) fn drop_unbuilt<T>(changes: &mut BTreeMap<u64, Option<Arc<T>>>, built: impl Fn(&T) -> bool) {
    for next in changes.values_mut() {
        if next.as_deref().is_some_and(|o| !built(o)) {
            *next = None;
        }
    }
}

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
pub(in crate::dxr_record) fn due<F>(flights: &mut VecDeque<(u64, F)>, done: u64) -> Vec<F> {
    let mut gone = Vec::new();
    while flights.front().is_some_and(|(value, _)| *value <= done) {
        gone.extend(flights.pop_front().map(|(_, flight)| flight));
    }
    gone
}

/// Summary of host structures detached from the live map by a release call.
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct Released {
    pub count: usize,
    pub bytes: u64,
    pub top_keys: Vec<u64>,
}

/// Removes structures in `start..end`, keeping their `Arc`s in `keep` until a
/// subsequent submission retires and returning top-level keys whose GPU cells
/// must be zeroed before `named` can drop them.
pub(super) fn release_range<T>(
    objects: &mut BTreeMap<u64, Arc<T>>,
    start: u64,
    end: u64,
    keep: &mut Vec<Arc<T>>,
    is_top: impl Fn(&T) -> bool,
    bytes_of: impl Fn(&T) -> u64,
) -> Released {
    if start >= end {
        return Released::default();
    }
    let keys: Vec<u64> = objects.range(start..end).map(|(&k, _)| k).collect();
    detach_keys(objects, &keys, keep, is_top, bytes_of)
}

/// Removes structures matching `drop_key`, keeping their `Arc`s in `keep` until
/// a subsequent submission retires.
pub(super) fn release_where<T>(
    objects: &mut BTreeMap<u64, Arc<T>>,
    mut drop_key: impl FnMut(u64, &T) -> bool,
    keep: &mut Vec<Arc<T>>,
    is_top: impl Fn(&T) -> bool,
    bytes_of: impl Fn(&T) -> u64,
) -> Released {
    let keys: Vec<u64> = objects
        .iter()
        .filter(|&(&k, o)| drop_key(k, o))
        .map(|(&k, _)| k)
        .collect();
    detach_keys(objects, &keys, keep, is_top, bytes_of)
}

fn detach_keys<T>(
    objects: &mut BTreeMap<u64, Arc<T>>,
    keys: &[u64],
    keep: &mut Vec<Arc<T>>,
    is_top: impl Fn(&T) -> bool,
    bytes_of: impl Fn(&T) -> u64,
) -> Released {
    let mut out = Released::default();
    for &key in keys {
        if let Some(obj) = objects.remove(&key) {
            out.count += 1;
            out.bytes = out.bytes.saturating_add(bytes_of(&obj));
            if is_top(&obj) {
                out.top_keys.push(key);
            }
            keep.push(obj);
        }
    }
    out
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

    /// The cell of key 1 and what it names, over one submission of `writes`
    /// (each an object and whether its write was recorded, as made or not).
    fn submit_writes(named: &mut BTreeMap<u64, Arc<u32>>, writes: &[(Option<&Arc<u32>>, Option<bool>)]) {
        let publications: Vec<_> = writes
            .iter()
            .map(|&(object, record)| {
                let p = Arc::new(Publication::new(1, object.cloned()));
                if let Some(made) = record {
                    p.written(made);
                }
                p
            })
            .collect();
        let mut keep = Vec::new();
        rename(named, &publications, &mut keep);
    }

    /// A pass left open, a dropped command or an unrecorded stream writes no
    /// cell: the generation it names must stay.
    #[test]
    fn an_unrecorded_cell_write_keeps_the_named_structure() {
        let first = Arc::new(1u32);
        let weak = Arc::downgrade(&first);
        let mut named = BTreeMap::from([(1u64, first)]);
        submit_writes(&mut named, &[(None, None)]);
        submit_writes(&mut named, &[(Some(&Arc::new(2)), None)]);
        assert!(weak.upgrade().is_some(), "freed while its cell names it");
        submit_writes(&mut named, &[(None, Some(true))]);
        assert!(weak.upgrade().is_none() && named.is_empty());
    }

    /// Two writes of one key in a submission: the last recorded one is what
    /// the cell holds, and a lost second one keeps the first.
    #[test]
    fn a_cell_names_the_last_recorded_write() {
        let (a, b) = (Arc::new(1u32), Arc::new(2u32));
        let mut named = BTreeMap::new();
        submit_writes(&mut named, &[(Some(&a), Some(true)), (Some(&b), None)]);
        assert!(Arc::ptr_eq(&named[&1], &a));
        submit_writes(&mut named, &[(Some(&a), Some(true)), (Some(&b), Some(true))]);
        assert!(Arc::ptr_eq(&named[&1], &b));
        // A build that was not made writes 0.
        submit_writes(&mut named, &[(Some(&a), Some(false))]);
        assert!(named.is_empty());
    }

    #[test]
    fn a_generation_no_command_built_is_not_there() {
        let mut changes = BTreeMap::from([(1u64, Some(Arc::new(1u32))), (2, Some(Arc::new(2))), (3, None)]);
        drop_unbuilt(&mut changes, |&o| o == 2);
        assert_eq!(changes.values().map(|o| o.as_deref().copied()).collect::<Vec<_>>(), [None, Some(2), None]);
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

    #[test]
    fn releasing_a_range_defers_drop_and_keeps_named_top_levels_until_cleared() {
        struct Obj {
            top: bool,
            bytes: u64,
        }
        let blas = Arc::new(Obj { top: false, bytes: 1024 });
        let tlas = Arc::new(Obj { top: true, bytes: 2048 });
        let neighbor = Arc::new(Obj { top: false, bytes: 512 });
        let (w_blas, w_tlas, w_neighbor) = (
            Arc::downgrade(&blas),
            Arc::downgrade(&tlas),
            Arc::downgrade(&neighbor),
        );
        let mut objects = BTreeMap::from([
            (0x1000u64, blas),
            (0x2000u64, tlas.clone()),
            (0x4000u64, neighbor),
        ]);
        let mut named = BTreeMap::from([(0x2000u64, tlas)]);
        let mut keep = Vec::new();

        // Empty/inverted range is a no-op.
        assert_eq!(
            release_range(&mut objects, 0x3000, 0x3000, &mut keep, |o| o.top, |o| o.bytes),
            Released::default()
        );
        let rel = release_range(&mut objects, 0x1000, 0x3000, &mut keep, |o| o.top, |o| o.bytes);
        assert_eq!(rel, Released { count: 2, bytes: 3072, top_keys: vec![0x2000] });
        assert_eq!(objects.keys().copied().collect::<Vec<_>>(), [0x4000]);
        assert!(w_blas.upgrade().is_some() && w_tlas.upgrade().is_some());

        // Dropping the pending-release flight frees the BLAS, while the TLAS stays
        // alive until its GPU cell clear is recorded.
        keep.clear();
        assert!(w_blas.upgrade().is_none());
        assert!(w_tlas.upgrade().is_some());
        assert!(w_neighbor.upgrade().is_some());

        let clear = Arc::new(Publication::new(0x2000, None));
        clear.written(false);
        rename(&mut named, &[clear], &mut keep);
        keep.clear();
        assert!(w_tlas.upgrade().is_none() && named.is_empty());
    }

    #[test]
    fn release_where_detaches_only_matching_entries() {
        let mut objects = BTreeMap::from([
            (0x100u64, Arc::new((false, 256u64))),
            (0x200u64, Arc::new((true, 512u64))),
        ]);
        let mut keep = Vec::new();
        let rel = release_where(
            &mut objects,
            |k, _| k == 0x100,
            &mut keep,
            |o| o.0,
            |o| o.1,
        );
        assert_eq!(rel, Released { count: 1, bytes: 256, top_keys: Vec::new() });
        assert_eq!(objects.keys().copied().collect::<Vec<_>>(), [0x200]);
    }
}
