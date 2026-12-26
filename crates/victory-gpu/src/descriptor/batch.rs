//! Records resolved in a batch: what the dispatch hooks need from a descriptor table, without a
//! shared lock and a `View` clone per slot.
//!
//! `taint::roots_of` (up to 16 slots a root table) and `taint::extra_compute_uavs` (up to 256) ask
//! `descriptor::view` for each slot, and every ask took a read of the global [`VIEWS`] lock (one
//! atomic read-modify-write on a line the five Subrender job threads share, twice: lock and
//! unlock) and cloned the view (a placed view is 120 bytes). A dispatch walks the same tables a
//! few times, so the five threads spent ~5 ms/frame each there (w148 profile). Here one batch
//! reads the table once and keeps only what the walkers use ([`Slim`]).
//!
//! `VICTORY_VIEW_BATCH=0` resolves each record alone through [`view_of_record`], as before; the
//! answers are the same (`tests::a_batch_answers_what_each_record_alone_does`).

use super::*;

/// The part of a [`View`] a table walk uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Slim {
    /// `View::Unordered(resource, counter, _)`.
    Unordered(usize, usize),
    /// `View::Shader(resource, _)`.
    Shader(usize),
    /// `View::Constant(address, size)`.
    Constant(u64, u32),
    /// `View::Placed(true, ..)`: `Some((base, bytes))` when it is a buffer (`res[0] == 1`) at a
    /// real address; `None` otherwise (a texture, or an address under 64 KiB).
    PlacedUav(Option<(u64, u64)>),
    /// Any other view: it exists, no walker uses it.
    Other,
}

/// [`Slim`] of `view`.
pub(crate) fn slim_of(view: &View) -> Slim {
    match view {
        View::Unordered(res, counter, _) => Slim::Unordered(*res, *counter),
        View::Shader(res, _) => Slim::Shader(*res),
        View::Constant(buf, size) => Slim::Constant(*buf, *size),
        View::Placed(true, res, d) => {
            let base = u64::from(d[10]) | u64::from(d[11]) << 32;
            Slim::PlacedUav((res[0] == 1 && base >= 0x10000).then(|| (base, (u64::from(res[4]) | u64::from(res[5]) << 32).max(1))))
        }
        _ => Slim::Other,
    }
}

#[inline]
fn slim_constant(i: u32, generation: u32) -> Slim {
    match constant_of(i, generation) {
        View::Constant(buf, size) => Slim::Constant(buf, size),
        _ => Slim::Other,
    }
}

impl Views {
    /// [`slim_of`] of the view [`view_at`] would answer, without cloning it.
    pub(super) fn slim_at(&self, i: u32, generation: u32) -> Option<Slim> {
        match generation >> KIND_SHIFT {
            0 => {
                let (view, current) = self.list.get(i as usize)?;
                (*current == generation).then(|| slim_of(view))
            }
            CONSTANT => Some(slim_constant(i, generation)),
            PLACED => {
                let payload = payload(i, generation);
                let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
                let &(unordered, resource, _) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
                Some(if unordered {
                    Slim::PlacedUav(
                        (resource[0] == 1 && address >= 0x10000)
                            .then(|| (address, (u64::from(resource[4]) | u64::from(resource[5]) << 32).max(1))),
                    )
                } else {
                    Slim::Other
                })
            }
            _ => None,
        }
    }
}

/// Whether tables are walked in batches (default on, `VICTORY_VIEW_BATCH=0` = a lookup per slot).
#[inline]
pub(crate) fn enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match STATE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&STATE),
    }
}

#[cold]
fn init_enabled(state: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_VIEW_BATCH").is_none_or(|v| v != "0");
    state.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Records, resolved at most this many at a time (a table walk stops and asks again past it).
pub(crate) const CHUNK: usize = 32;

/// The shared lock of [`VIEWS`].
pub(super) type Held = parking_lot::MappedRwLockReadGuard<'static, Views>;

/// [`Slim`] of the view each record names, `None` for a record that names none, in order. With `batch`, the resources
/// the answers name cannot be freed while the returned lock is held (`live`); without, nothing holds them.
#[must_use]
pub(super) fn slim_records_with(batch: bool, words: &[[u32; 3]], out: &mut smallvec::SmallVec<[Option<Slim>; CHUNK]>) -> Option<Held> {
    out.clear();
    if words.is_empty() {
        return None;
    }
    if !batch {
        out.extend(words.iter().map(|&w| view_of_record(w).as_ref().map(slim_of)));
        return None;
    }
    // The lock is taken on the first record that needs the table and held to the end: nothing
    // in the loop takes another lock.
    let mut views: Option<Held> = None;
    for w in words {
        out.push(if w[0] != VIEW_TAG {
            None
        } else {
            let kind = w[2] >> KIND_SHIFT;
            if kind == CONSTANT {
                Some(slim_constant(w[1], w[2]))
            } else if kind > PLACED {
                None
            } else {
                views.get_or_insert_with(views_read).slim_at(w[1], w[2])
            }
        });
    }
    views
}

#[cfg(test)]
mod tests {
    use super::*;
    use smallvec::SmallVec;

    /// Eight tables' worth of every kind, plus the records that name nothing.
    #[test]
    fn a_batch_answers_what_each_record_alone_does() {
        let _serial = crate::test_serial::lock();
        let mut mem = vec![0u8; 32 * 40];
        let base = (mem.as_mut_ptr() as u64 + 31) & !31;
        let mut placed = [0u32; 16];
        placed[10] = 0x4000_0000;
        let mut buf_shape = [0u32; 14];
        buf_shape[0] = 1;
        buf_shape[4] = 0x1000;
        let (r1, r2) = (crate::resource::test_buffer(0x100) as usize, crate::resource::test_buffer(0x200) as usize);
        let views = [
            View::Unordered(r1, r2, None),
            View::Shader(0x3000, None),
            View::Constant(0x5000_0000, 256),
            View::Placed(true, buf_shape, placed),
            View::Placed(true, [0; 14], placed),
            View::Placed(false, buf_shape, placed),
            View::Sampler([7; 13]),
            View::Constant(0xdead_0000, 17),
        ];
        let mut words = Vec::new();
        for (k, v) in views.iter().enumerate() {
            let at = base + k as u64 * 32;
            test_record(at, v.clone());
            words.push(record_at(at).expect("a record"));
        }
        // A record of a freed entry, a record with another tag, a zero record.
        words.push([VIEW_TAG, 0x7f_ffff, 1]);
        words.push([0x1234, 1, 1]);
        words.push([0; 3]);
        words.push([VIEW_TAG, 5, 3 << KIND_SHIFT | 1]);
        let mut a: SmallVec<[Option<Slim>; CHUNK]> = SmallVec::new();
        let mut b: SmallVec<[Option<Slim>; CHUNK]> = SmallVec::new();
        drop(slim_records_with(true, &words, &mut a));
        drop(slim_records_with(false, &words, &mut b));
        assert_eq!(a, b);
        assert_eq!(a[0], Some(Slim::Unordered(r1, r2)));
        assert_eq!(a[1], Some(Slim::Shader(0x3000)));
        assert_eq!(a[2], Some(Slim::Constant(0x5000_0000, 256)));
        assert!(matches!(a[3], Some(Slim::PlacedUav(Some((0x4000_0000, 0x1000))))));
        assert_eq!(a[4], Some(Slim::PlacedUav(None)));
        assert_eq!(a[5], Some(Slim::Other));
        assert_eq!(a[6], Some(Slim::Other));
        assert!(a[8..].iter().all(Option::is_none));
        // And `slim_of` is the same function of the view `view_of_record` answers.
        for (w, got) in words.iter().zip(&a) {
            assert_eq!(*got, view_of_record(*w).as_ref().map(slim_of));
        }
    }
}
