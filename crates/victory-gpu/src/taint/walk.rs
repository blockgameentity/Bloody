//! The descriptor-table walks of a dispatch hook, batched (`VICTORY_VIEW_BATCH=0` = a lookup per
//! slot, and `on_dispatch` walks again for every question), and the per-dispatch cache.
//!
//! Same answers as `roots_of_each` / `extra_compute_uavs_each` (tests: `walk_tests`).

use smallvec::SmallVec;

use super::{RAW_SPAN, Roots, buffer_of};
use crate::descriptor::batch::{CHUNK, Slim, enabled};
use crate::descriptor::batch_memo::{Bufs, resolve_records};

/// What `buffer_of` says of the resources a slim view names (kept by the view memo).
fn bufs_of(s: &Slim) -> Bufs {
    match *s {
        Slim::Unordered(res, counter) => [buffer_of(res), buffer_of(counter)],
        Slim::Shader(res) => [buffer_of(res), None],
        _ => [None, None],
    }
}

/// [`super::roots_of_each`], with the views of a root table's slots read in one go.
pub(super) fn roots_of(list: usize, compute: bool) -> Roots {
    let mut out = Roots::default();
    let mut slim: SmallVec<[Option<(Slim, Bufs)>; CHUNK]> = SmallVec::new();
    for (slot, addr) in crate::list::roots::parameters_in(list as crate::object::This, compute) {
        if addr < 0x10000 {
            continue;
        }
        let Some(end) = crate::resource::readable_end(addr) else { continue };
        let mut words: SmallVec<[[u32; 3]; 16]> = SmallVec::new();
        for i in 0..(end.saturating_sub(addr) / 32).min(16) {
            words.extend(crate::descriptor::record_at(addr + i * 32));
        }
        // A table whose records were walked before (`VICTORY_TABLE_WALK_MEMO`) adds what it added then.
        let learn = match super::walk_memo::apply(&words, &mut out) {
            super::walk_memo::Walked::Hit => continue,
            super::walk_memo::Walked::Learn(h) => Some(h),
            super::walk_memo::Walked::Skip => None,
        };
        let frees = learn.map(|_| super::walk_memo::frees_of(&words));
        let marks = super::walk_memo::Marks::of(&out);
        resolve_records(&words, &mut slim, bufs_of);
        let mut any_view = false;
        for (view, bufs) in slim.iter().flatten() {
            any_view = true;
            match *view {
                Slim::Unordered(res, counter) => {
                    for (r, buf) in [res, counter].into_iter().zip(*bufs) {
                        if let Some(b) = buf {
                            out.uav.push(b);
                            out.tables.push(b);
                        } else if r != 0 {
                            out.uav_other += 1;
                        }
                    }
                }
                Slim::Shader(_) => out.tables.extend(bufs[0]),
                Slim::Constant(buf, size) if buf >= 0x10000 => out.tables.push((buf, u64::from(size))),
                Slim::PlacedUav(Some(range)) => out.uav_placed.push(range),
                Slim::PlacedUav(None) => out.uav_other += 1,
                _ => {}
            }
        }
        if any_view {
            if let (Some(h), Some(frees)) = (learn, frees) {
                super::walk_memo::store(&words, h, frees, &out, marks, &slim);
            }
        } else if let Some((_, _, room)) = crate::resource::device_span(addr) {
            let span = (addr, room.min(RAW_SPAN));
            if super::raw_all() || crate::list::root_kinds::is_uav(compute, slot) {
                out.raw.push(span);
                out.raw_full.push((addr, room));
            } else {
                out.raw_inputs.push(span);
            }
        }
    }
    out
}

/// [`super::extra_compute_uavs_each`], resolving the records of a table `CHUNK` at a time.
pub(super) fn extra_compute_uavs(list: usize) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut slim: SmallVec<[Option<(Slim, Bufs)>; CHUNK]> = SmallVec::new();
    for (_, addr) in crate::list::roots::parameters_in(list as crate::object::This, true) {
        if addr < 0x10000 {
            continue;
        }
        let Some(end) = crate::resource::readable_end(addr) else { continue };
        let mut max_slots = (end.saturating_sub(addr) / 32).min(256);
        if let Some(n) = crate::list::count_at(addr) {
            max_slots = max_slots.min(n);
        }
        if max_slots <= 16 {
            continue;
        }
        // Only walk past slot 16 if the head looks like a descriptor table.
        let is_table = (0..4).any(|i| crate::descriptor::record_at(addr + i * 32).is_some());
        if !is_table {
            continue;
        }
        let mut i = 16;
        let mut stop = false;
        while i < max_slots && !stop {
            let mut words: SmallVec<[[u32; 3]; CHUNK]> = SmallVec::new();
            while i < max_slots && words.len() < CHUNK {
                let slot_addr = addr + i * 32;
                i += 1;
                // SAFETY: `slot_addr..slot_addr + 32` is readable (`readable_end`).
                let w = unsafe { (slot_addr as *const [u32; 3]).read_unaligned() };
                if w[0] != 0x4549_5676 {
                    if w == [0; 3] {
                        continue;
                    }
                    stop = true;
                    break;
                }
                words.push(w);
            }
            resolve_records(&words, &mut slim, bufs_of);
            for (view, bufs) in slim.iter().flatten() {
                match *view {
                    Slim::Unordered(..) => out.extend(bufs.iter().flatten()),
                    Slim::PlacedUav(Some(range)) => out.push(range),
                    _ => {}
                }
            }
        }
    }
    out
}

/// What one dispatch hook asked of its list's tables, kept for the hook's later questions
/// (`VICTORY_VIEW_BATCH=0`: each question walks again, as before).
pub(super) struct Cache {
    list: usize,
    keep: bool,
    roots: Option<Roots>,
    extra: Option<Vec<(u64, u64)>>,
}

impl Cache {
    pub(super) fn new(list: usize) -> Self {
        Self { list, keep: enabled(), roots: None, extra: None }
    }

    pub(super) fn roots(&mut self) -> &Roots {
        if !self.keep || self.roots.is_none() {
            self.roots = Some(super::roots(self.list));
        }
        self.roots.as_ref().expect("just made")
    }

    pub(super) fn both(&mut self) -> (&Roots, &[(u64, u64)]) {
        self.roots();
        self.extra();
        (self.roots.as_ref().expect("made"), self.extra.as_deref().expect("made"))
    }

    pub(super) fn extra(&mut self) -> &[(u64, u64)] {
        if !self.keep || self.extra.is_none() {
            self.extra = Some(super::extra_compute_uavs(self.list));
        }
        self.extra.as_deref().expect("just made")
    }

    /// The tables may read differently now (tiles were demoted: the readable ends moved).
    pub(super) fn forget(&mut self) {
        self.roots = None;
        self.extra = None;
    }
}

/// `VICTORY_WALK_HANDOFF` (default on, `=0` = `dispatch_writes` walks the tables again): the walk of
/// `on_dispatch` is given to the hint of the same dispatch, which asks the same question one call later.
pub(super) fn handoff_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WALK_HANDOFF").is_none_or(|v| v != "0"))
}

thread_local! {
    /// The roots `on_dispatch` of this thread last walked, and the list they are of.
    static HANDOFF: std::cell::RefCell<Option<(usize, Roots)>> = const { std::cell::RefCell::new(None) };
}

/// Keeps the roots `tables` walked for the hint of this dispatch. A cache that was forgotten (the tiles
/// were demoted and the tables may read differently) or never asked hands over nothing, and a handoff the
/// hint did not take is replaced by the next dispatch's.
pub(super) fn hand_off(list: usize, tables: Cache) {
    if !tables.keep || !handoff_enabled() {
        return;
    }
    let roots = tables.roots.map(|r| (list, r));
    HANDOFF.with(|h| *h.borrow_mut() = roots);
}

/// The roots of the dispatch `on_dispatch` just walked for `list`, once; `None` for any other call.
pub(super) fn take_handoff(list: usize) -> Option<Roots> {
    HANDOFF.with(|h| {
        let mut h = h.borrow_mut();
        match h.take() {
            Some((l, roots)) if l == list => Some(roots),
            other => {
                *h = other;
                None
            }
        }
    })
}

/// Runs `f` on the roots `on_dispatch` of this thread just walked for `list`, leaving them for the hint
/// (`None` for any other list or when nothing was handed over): the placement census asks the same question.
pub(super) fn peek_handoff<R>(list: usize, f: impl FnOnce(&Roots) -> R) -> Option<R> {
    HANDOFF.with(|h| match &*h.borrow() {
        Some((l, roots)) if *l == list => Some(f(roots)),
        _ => None,
    })
}
