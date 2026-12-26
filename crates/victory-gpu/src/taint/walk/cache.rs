//! One dispatch's walked tables, and their hand-off to the next hook.

use super::*;

/// What one dispatch hook asked of its list's tables, kept for the hook's later questions
/// (`VICTORY_VIEW_BATCH=0`: each question walks again, as before).
pub(in crate::taint) struct Cache {
    pub(super) list: usize,
    pub(super) keep: bool,
    pub(super) roots: Option<Box<Roots>>,
    pub(super) extra: Option<Vec<(u64, u64)>>,
    /// The list's compute root addresses, read once for both walks (`VICTORY_CH_PARAMS_ONCE`).
    pub(super) params: SmallVec<[(u32, u64); 16]>,
    pub(super) params_loaded: bool,
}

impl Cache {
    pub(in crate::taint) fn new(list: usize) -> Self {
        Self { list, keep: enabled(), roots: None, extra: None, params: SmallVec::new(), params_loaded: false }
    }

    pub(in crate::taint) fn roots(&mut self) -> &Roots {
        if !self.keep || self.roots.is_none() {
            let r = if self.once() {
                self.ensure_params();
                roots_of_params_box(&self.params, true)
            } else {
                Box::new(super::super::roots(self.list))
            };
            if let Some(old) = self.roots.replace(r) {
                pool_give_box(old);
            }
            crate::compute_phase::mark(crate::compute_phase::Phase::WalkRoots);
        }
        self.roots.as_deref().expect("just made")
    }

    pub(in crate::taint) fn both(&mut self) -> (&Roots, &[(u64, u64)]) {
        if self.keep && self.roots.is_none() && self.extra.is_none() && self.once() {
            self.ensure_params();
            let mut r = pool_take_box();
            let mut e = extra_pool_take();
            walk_params_into(&self.params, true, &mut r, Some(&mut e));
            self.roots = Some(r);
            self.extra = Some(e);
            crate::compute_phase::mark(crate::compute_phase::Phase::WalkRoots);
            crate::compute_phase::mark(crate::compute_phase::Phase::WalkExtra);
            return (self.roots.as_deref().expect("made"), self.extra.as_deref().expect("made"));
        }
        self.roots();
        self.extra();
        (self.roots.as_deref().expect("made"), self.extra.as_deref().expect("made"))
    }

    pub(in crate::taint) fn extra(&mut self) -> &[(u64, u64)] {
        if !self.keep || self.extra.is_none() {
            let e = if self.once() {
                self.ensure_params();
                let mut e = extra_pool_take();
                extra_compute_uavs_into(&self.params, &mut e);
                e
            } else {
                super::super::extra_compute_uavs(self.list)
            };
            if let Some(old) = self.extra.replace(e) {
                extra_pool_give(old);
            }
            crate::compute_phase::mark(crate::compute_phase::Phase::WalkExtra);
        }
        self.extra.as_deref().expect("just made")
    }

    #[inline]
    pub(super) fn once(&self) -> bool {
        self.keep && enabled() && crate::compute_hooks::PARAMS_ONCE.on()
    }

    #[inline]
    pub(super) fn ensure_params(&mut self) {
        if !self.params_loaded {
            crate::list::roots::parameters_into(self.list as crate::object::This, true, &mut self.params);
            self.params_loaded = true;
            crate::reuse_census::walk(self.list, &self.params);
        }
    }

    /// The tables may read differently now (tiles were demoted: the readable ends moved).
    pub(in crate::taint) fn forget(&mut self) {
        if let Some(r) = self.roots.take() {
            pool_give_box(r);
        }
        if let Some(e) = self.extra.take() {
            extra_pool_give(e);
        }
        self.params.clear();
        self.params_loaded = false;
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        if let Some(r) = self.roots.take() {
            pool_give_box(r);
        }
        if let Some(e) = self.extra.take() {
            extra_pool_give(e);
        }
    }
}

/// `VICTORY_WALK_HANDOFF` (default on, `=0` = `dispatch_writes` walks the tables again): the walk of
/// `on_dispatch` is given to the hint of the same dispatch, which asks the same question one call later.
#[inline]
pub(in crate::taint) fn handoff_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_WALK_HANDOFF").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

thread_local! {
    /// The roots `on_dispatch` of this thread last walked, and the list they are of.
    static HANDOFF: std::cell::RefCell<Option<(usize, Box<Roots>)>> = const { std::cell::RefCell::new(None) };
}

/// Keeps the roots `tables` walked for the hint of this dispatch. A cache that was forgotten (the tiles
/// were demoted and the tables may read differently) or never asked hands over nothing, and a handoff the
/// hint did not take is replaced by the next dispatch's.
pub(in crate::taint) fn hand_off(list: usize, mut tables: Cache) {
    if !tables.keep || !handoff_enabled() {
        return;
    }
    let roots = tables.roots.take().map(|r| (list, r));
    if let Some((_, old)) = HANDOFF.with(|h| std::mem::replace(&mut *h.borrow_mut(), roots)) {
        pool_give_box(old);
    }
}

/// The boxed roots of the dispatch `on_dispatch` just walked for `list`, once; `None` for any other call.
pub(in crate::taint) fn take_handoff_box(list: usize) -> Option<Box<Roots>> {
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

/// The roots of the dispatch `on_dispatch` just walked for `list`, once; `None` for any other call.
#[cfg(test)]
pub(in crate::taint) fn take_handoff(list: usize) -> Option<Roots> {
    take_handoff_box(list).map(|r| *r)
}

/// Runs `f` on the roots `on_dispatch` of this thread just walked for `list`, leaving them for the hint
/// (`None` for any other list or when nothing was handed over): the placement census asks the same question.
pub(in crate::taint) fn peek_handoff<R>(list: usize, f: impl FnOnce(&Roots) -> R) -> Option<R> {
    HANDOFF.with(|h| match &*h.borrow() {
        Some((l, roots)) if *l == list => Some(f(roots)),
        _ => None,
    })
}
