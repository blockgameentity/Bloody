//! The descriptor-table walks of a dispatch hook, batched (`VICTORY_VIEW_BATCH=0` = a lookup per
//! slot, and `on_dispatch` walks again for every question), and the per-dispatch cache.
//!
//! Same answers as `roots_of_each` / `extra_compute_uavs_each` (tests: `walk_tests`).

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use smallvec::SmallVec;

use super::{RAW_SPAN, Roots, buffer_of};
use crate::descriptor::batch::{CHUNK, Slim, enabled};
use crate::descriptor::batch_memo::resolve_records_each;

pub(crate) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// What `buffer_of` says of the resources a slim view names (kept by the view memo).
pub(super) fn bufs_of(s: &Slim) -> crate::descriptor::batch_memo::Bufs {
    match *s {
        Slim::Unordered(res, counter) => [buffer_of(res), buffer_of(counter)],
        Slim::Shader(res) => [buffer_of(res), None],
        _ => [None, None],
    }
}

/// [`super::roots_of_each`], with the views of a root table's slots read in one go.
pub(super) fn roots_of(list: usize, compute: bool) -> Roots {
    let mut params = SmallVec::new();
    crate::list::roots::parameters_into(list as crate::object::This, compute, &mut params);
    roots_of_params(&params, compute)
}

/// [`roots_of`] over the root addresses `params` the caller already has (`parameters_into` of the list).
pub(super) fn roots_of_params(params: &[(u32, u64)], compute: bool) -> Roots {
    *roots_of_params_box(params, compute)
}

fn roots_of_params_box(params: &[(u32, u64)], compute: bool) -> Box<Roots> {
    let mut out = pool_take_box();
    walk_params_into(params, compute, &mut out, None);
    out
}

/// Walks `params` into `out`, and when `extra_out` is `Some`, also scans slots `16..256` of each
/// table in the same pass reusing the single `readable_end(addr)` probe and head-table check.
fn walk_params_into(
    params: &[(u32, u64)],
    compute: bool,
    out: &mut Roots,
    mut extra_out: Option<&mut Vec<(u64, u64)>>,
) {
    let use_blood = enabled()
        && crate::descriptor::batch_memo::enabled()
        && crate::descriptor::batch_memo_blood::enabled();
    let walk_memo_on = super::walk_memo::enabled();
    for &(slot, addr) in params {
        if addr < 0x10000 {
            continue;
        }
        let Some(end) = crate::resource::readable_end(addr) else { continue };
        let avail_slots = end.saturating_sub(addr) / 32;
        let max_slots = avail_slots.min(16);
        let mut head_is_table: Option<bool> = None;

        'roots: {
            if !walk_memo_on && use_blood && (addr & 3) == 0 {
                // SAFETY: `addr..addr + max_slots * 32` is readable (`readable_end`) and 4-byte aligned.
                if let Some(any_view) = unsafe {
                    crate::descriptor::batch_memo_blood::taint_walk_table(
                        addr as *const u32,
                        max_slots as usize,
                        &mut out.uav,
                        &mut out.tables,
                        &mut out.uav_placed,
                        &mut out.uav_other,
                    )
                } {
                    if !any_view
                        && let Some((_, _, room)) = crate::resource::device_span(addr)
                    {
                        let span = (addr, room.min(RAW_SPAN));
                        if super::raw_all() || crate::list::root_kinds::is_uav(compute, slot) {
                            out.raw.push(span);
                            out.raw_full.push((addr, room));
                        } else {
                            out.raw_inputs.push(span);
                        }
                    }
                    break 'roots;
                }
            }
            let mut words_buf = [[0u32; 3]; 16];
            let mut n_words = 0usize;
            let mut is_head = false;
            if max_slots != 0 {
                crate::counters::memory::read_sampled(
                    crate::counters::memory::Reader::Descriptor,
                    addr,
                    max_slots * 12,
                );
                for i in 0..max_slots {
                    // SAFETY: `addr >= 0x10000` and `addr..addr + max_slots * 32` is readable (`readable_end`).
                    let w = unsafe { ((addr + i * 32) as *const [u32; 3]).read_unaligned() };
                    if w[0] == VIEW_TAG {
                        if i < 4 {
                            is_head = true;
                        }
                        words_buf[n_words] = w;
                        n_words += 1;
                    }
                }
            }
            let words = &words_buf[..n_words];
            head_is_table = Some(is_head);
            if words.is_empty() {
                if let Some((_, _, room)) = crate::resource::device_span(addr) {
                    let span = (addr, room.min(RAW_SPAN));
                    if super::raw_all() || crate::list::root_kinds::is_uav(compute, slot) {
                        out.raw.push(span);
                        out.raw_full.push((addr, room));
                    } else {
                        out.raw_inputs.push(span);
                    }
                }
                break 'roots;
            }
            // A table whose records were walked before (`VICTORY_TABLE_WALK_MEMO`, backed by L0 + Blood
            // `walk_memo.blood`) adds what it added then in one probe.
            let learn = match super::walk_memo::apply_at(addr, words, out) {
                super::walk_memo::Walked::Hit => break 'roots,
                super::walk_memo::Walked::Learn(h) => Some(h),
                super::walk_memo::Walked::Skip => {
                    if use_blood && (addr & 3) == 0 {
                        // Transient 1-shot table: resolve directly in one Blood call.
                        // SAFETY: `addr..addr + max_slots * 32` is readable and 4-byte aligned.
                        if let Some(any_view) = unsafe {
                            crate::descriptor::batch_memo_blood::taint_walk_table(
                                addr as *const u32,
                                max_slots as usize,
                                &mut out.uav,
                                &mut out.tables,
                                &mut out.uav_placed,
                                &mut out.uav_other,
                            )
                        } {
                            if !any_view
                                && let Some((_, _, room)) = crate::resource::device_span(addr)
                            {
                                let span = (addr, room.min(RAW_SPAN));
                                if super::raw_all() || crate::list::root_kinds::is_uav(compute, slot) {
                                    out.raw.push(span);
                                    out.raw_full.push((addr, room));
                                } else {
                                    out.raw_inputs.push(span);
                                }
                            }
                            break 'roots;
                        }
                    }
                    None
                }
            };
            let frees = learn.map(|_| super::walk_memo::frees_of(words));
            let marks = super::walk_memo::Marks::of(out);
            let mut any_view = false;
            let mut all_valid = true;
            resolve_records_each(words, bufs_of, |item| {
                let Some((view, bufs)) = item else {
                    all_valid = false;
                    return;
                };
                any_view = true;
                match view {
                    Slim::Unordered(res, counter) => {
                        for (r, buf) in [res, counter].into_iter().zip(bufs) {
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
            });
            if any_view {
                if let (Some(h), Some(frees)) = (learn, frees) {
                    super::walk_memo::store_if_valid_at(addr, words, h, frees, out, marks, all_valid);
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

        if let Some(extra) = extra_out.as_deref_mut() {
            let mut max_extra = avail_slots.min(256);
            if max_extra <= 16 {
                continue;
            }
            if let Some(n) = crate::list::count_at(addr) {
                max_extra = max_extra.min(n);
            }
            if max_extra <= 16 {
                continue;
            }
            // Only walk past slot 16 if the head looks like a descriptor table.
            let is_table = head_is_table.unwrap_or_else(|| {
                (0..4).any(|i| {
                    // SAFETY: `addr >= 0x10000` and `max_extra > 16` from `readable_end`.
                    unsafe { ((addr + i * 32) as *const u32).read_unaligned() == VIEW_TAG }
                })
            });
            if is_table {
                walk_extra_tail(addr, max_extra, use_blood, extra);
            }
        }
    }
}

/// Scans descriptor slots `16..max_slots` of a verified-readable table for UAVs.
#[inline]
fn walk_extra_tail(addr: u64, max_slots: u64, use_blood: bool, out: &mut Vec<(u64, u64)>) {
    // Skip leading zero slots without entering TLS or calling Blood; empty/terminated tails return immediately.
    let mut i = 16;
    let first_tag = loop {
        if i >= max_slots {
            return;
        }
        // SAFETY: `addr + i*32 .. addr + i*32 + 12` is readable (`readable_end`).
        let w = unsafe { ((addr + i * 32) as *const [u32; 3]).read_unaligned() };
        if w[0] == VIEW_TAG {
            break i;
        }
        if w != [0; 3] {
            return;
        }
        i += 1;
    };
    // SAFETY: `addr + first_tag*32 .. addr + max_slots*32` is readable (`readable_end`).
    if super::extra_memo::enabled() && unsafe { super::extra_memo::walk(addr, first_tag, max_slots, out) } {
        return;
    }
    let memo_on = super::walk_memo::enabled() && !super::extra_memo::enabled();
    let mut extra_buf = [[0u32; 3]; super::walk_memo::EXTRA_MEMO_MAX_WORDS];
    let mut n_extra = 0usize;
    let mut scan_end = first_tag;
    let mut overflow = false;
    if memo_on {
        let mut j = first_tag;
        while j < max_slots {
            // SAFETY: `addr + j*32 .. addr + j*32 + 12` is readable (`readable_end`).
            let w = unsafe { ((addr + j * 32) as *const [u32; 3]).read_unaligned() };
            if w[0] != VIEW_TAG {
                if w == [0; 3] {
                    j += 1;
                    continue;
                }
                break;
            }
            if n_extra == super::walk_memo::EXTRA_MEMO_MAX_WORDS {
                overflow = true;
                break;
            }
            extra_buf[n_extra] = w;
            n_extra += 1;
            j += 1;
            scan_end = j;
        }
        if !overflow {
            let extra_words = &extra_buf[..n_extra];
            if super::walk_memo::extra_memo_apply(addr, extra_words, out) {
                return;
            }
            let frees = super::walk_memo::frees_of(extra_words);
            let before = out.len();
            if use_blood && (addr & 3) == 0 {
                let base_ptr = (addr + first_tag * 32) as *const u32;
                // SAFETY: `addr + first_tag*32 .. addr + scan_end*32` is readable and 4-byte aligned.
                if unsafe { crate::descriptor::batch_memo_blood::extra_uavs_walk(base_ptr, (scan_end - first_tag) as usize, out) } {
                    super::walk_memo::extra_memo_store(addr, extra_words, &frees, &out[before..]);
                    return;
                }
            }
            let mut all_valid = true;
            resolve_records_each(extra_words, bufs_of, |item| {
                let Some((view, bufs)) = item else {
                    all_valid = false;
                    return;
                };
                match view {
                    Slim::Unordered(..) => out.extend(bufs.into_iter().flatten()),
                    Slim::PlacedUav(Some(range)) => out.push(range),
                    _ => {}
                }
            });
            if all_valid {
                super::walk_memo::extra_memo_store(addr, extra_words, &frees, &out[before..]);
            }
            return;
        }
    }
    if use_blood && (addr & 3) == 0 {
        let base_ptr = (addr + first_tag * 32) as *const u32;
        // SAFETY: `addr + first_tag*32 .. addr + max_slots*32` is readable (`readable_end`) and 4-byte aligned.
        if unsafe { crate::descriptor::batch_memo_blood::extra_uavs_walk(base_ptr, (max_slots - first_tag) as usize, out) } {
            return;
        }
    }
    let mut k = first_tag;
    let mut stop = false;
    while k < max_slots && !stop {
        let mut words: SmallVec<[[u32; 3]; CHUNK]> = SmallVec::new();
        while k < max_slots && words.len() < CHUNK {
            let slot_addr = addr + k * 32;
            k += 1;
            // SAFETY: `slot_addr..slot_addr + 32` is readable (`readable_end`).
            let w = unsafe { (slot_addr as *const [u32; 3]).read_unaligned() };
            if w[0] != VIEW_TAG {
                if w == [0; 3] {
                    continue;
                }
                stop = true;
                break;
            }
            words.push(w);
        }
        resolve_records_each(&words, bufs_of, |item| {
            if let Some((view, bufs)) = item {
                match view {
                    Slim::Unordered(..) => out.extend(bufs.into_iter().flatten()),
                    Slim::PlacedUav(Some(range)) => out.push(range),
                    _ => {}
                }
            }
        });
    }
}

/// [`super::extra_compute_uavs_each`], resolving the records of a table `CHUNK` at a time.
pub(super) fn extra_compute_uavs(list: usize) -> Vec<(u64, u64)> {
    let mut params = SmallVec::new();
    crate::list::roots::parameters_into(list as crate::object::This, true, &mut params);
    extra_compute_uavs_params(&params)
}

/// [`extra_compute_uavs`] over the root addresses `params` the caller already has.
#[allow(dead_code)]
pub(super) fn extra_compute_uavs_params(params: &[(u32, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    extra_compute_uavs_into(params, &mut out);
    out
}

fn extra_compute_uavs_into(params: &[(u32, u64)], out: &mut Vec<(u64, u64)>) {
    let count_first = crate::compute_hooks::EXTRA_COUNT_FIRST.on();
    let use_blood = enabled()
        && crate::descriptor::batch_memo::enabled()
        && crate::descriptor::batch_memo_blood::enabled();
    for &(_, addr) in params {
        if addr < 0x10000 {
            continue;
        }
        // A table the title said holds 16 slots or fewer has nothing past slot 16 (`VICTORY_CH_EXTRA_COUNT_FIRST`: no readable-end probe for it).
        let count = crate::list::count_at(addr);
        if count_first && count.is_some_and(|n| n <= 16) {
            continue;
        }
        let Some(end) = crate::resource::readable_end(addr) else { continue };
        let mut max_slots = (end.saturating_sub(addr) / 32).min(256);
        if let Some(n) = count {
            max_slots = max_slots.min(n);
        }
        if max_slots <= 16 {
            continue;
        }
        // Only walk past slot 16 if the head looks like a descriptor table.
        let is_table = (0..4).any(|i| {
            // SAFETY: `addr >= 0x10000` and `max_slots > 16` from `readable_end`.
            unsafe { ((addr + i * 32) as *const u32).read_unaligned() == VIEW_TAG }
        });
        if !is_table {
            continue;
        }
        walk_extra_tail(addr, max_slots, use_blood, out);
    }
}

/// Most walk results a thread keeps.
const POOL_MAX: usize = 4;

struct RootsPool {
    items: [Option<Box<Roots>>; POOL_MAX],
    len: usize,
}

impl RootsPool {
    const fn new() -> Self {
        Self { items: [const { None }; POOL_MAX], len: 0 }
    }

    #[inline]
    fn pop(&mut self) -> Option<Box<Roots>> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        self.items[self.len].take()
    }

    #[inline]
    fn push(&mut self, r: Box<Roots>) {
        if self.len < POOL_MAX {
            self.items[self.len] = Some(r);
            self.len += 1;
        }
    }
}

struct ExtraPool {
    items: [Option<Vec<(u64, u64)>>; POOL_MAX],
    len: usize,
}

impl ExtraPool {
    const fn new() -> Self {
        Self { items: [const { None }; POOL_MAX], len: 0 }
    }

    #[inline]
    fn pop(&mut self) -> Option<Vec<(u64, u64)>> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        self.items[self.len].take()
    }

    #[inline]
    fn push(&mut self, v: Vec<(u64, u64)>) {
        if self.len < POOL_MAX {
            self.items[self.len] = Some(v);
            self.len += 1;
        }
    }
}

thread_local! {
    /// Walk results this thread is done with, their vectors kept (`VICTORY_CH_ROOTS_POOL`).
    static POOL: std::cell::RefCell<RootsPool> = const { std::cell::RefCell::new(RootsPool::new()) };
    /// Extra-UAV buffers this thread is done with, kept alongside `POOL` (`VICTORY_CH_ROOTS_POOL`).
    static EXTRA_POOL: std::cell::RefCell<ExtraPool> = const { std::cell::RefCell::new(ExtraPool::new()) };
}

/// An empty boxed [`Roots`], with the capacity of an earlier one when the pool has it.
fn pool_take_box() -> Box<Roots> {
    if crate::compute_hooks::ROOTS_POOL.on() {
        if let Some(r) = POOL.with(|p| p.borrow_mut().pop()) {
            return r;
        }
    }
    Box::new(Roots::default())
}

/// Gives `r` back: cleared, its vectors and box kept.
pub(super) fn pool_give_box(mut r: Box<Roots>) {
    if !crate::compute_hooks::ROOTS_POOL.on() {
        return;
    }
    r.clear();
    POOL.with(|p| p.borrow_mut().push(r));
}

#[cfg(test)]
pub(super) fn pool_top_uav_cap() -> Option<usize> {
    POOL.with(|p| {
        let p = p.borrow();
        p.len.checked_sub(1).and_then(|i| p.items[i].as_ref()).map(|r| r.uav.capacity())
    })
}

/// Gives `r` back: cleared, its vectors kept.
pub(super) fn pool_give(mut r: Roots) {
    if !crate::compute_hooks::ROOTS_POOL.on() {
        return;
    }
    r.clear();
    POOL.with(|p| {
        let mut p = p.borrow_mut();
        if p.len < POOL_MAX {
            p.push(Box::new(r));
        }
    });
}

fn extra_pool_take() -> Vec<(u64, u64)> {
    if crate::compute_hooks::ROOTS_POOL.on() {
        if let Some(v) = EXTRA_POOL.with(|p| p.borrow_mut().pop()) {
            return v;
        }
    }
    Vec::new()
}

fn extra_pool_give(mut v: Vec<(u64, u64)>) {
    if !crate::compute_hooks::ROOTS_POOL.on() {
        return;
    }
    v.clear();
    EXTRA_POOL.with(|p| p.borrow_mut().push(v));
}

/// What one dispatch hook asked of its list's tables, kept for the hook's later questions
/// (`VICTORY_VIEW_BATCH=0`: each question walks again, as before).
pub(super) struct Cache {
    list: usize,
    keep: bool,
    roots: Option<Box<Roots>>,
    extra: Option<Vec<(u64, u64)>>,
    /// The list's compute root addresses, read once for both walks (`VICTORY_CH_PARAMS_ONCE`).
    params: SmallVec<[(u32, u64); 16]>,
    params_loaded: bool,
}

impl Cache {
    pub(super) fn new(list: usize) -> Self {
        Self { list, keep: enabled(), roots: None, extra: None, params: SmallVec::new(), params_loaded: false }
    }

    pub(super) fn roots(&mut self) -> &Roots {
        if !self.keep || self.roots.is_none() {
            let r = if self.once() {
                self.ensure_params();
                roots_of_params_box(&self.params, true)
            } else {
                Box::new(super::roots(self.list))
            };
            if let Some(old) = self.roots.replace(r) {
                pool_give_box(old);
            }
            crate::compute_phase::mark(crate::compute_phase::Phase::WalkRoots);
        }
        self.roots.as_deref().expect("just made")
    }

    pub(super) fn both(&mut self) -> (&Roots, &[(u64, u64)]) {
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

    pub(super) fn extra(&mut self) -> &[(u64, u64)] {
        if !self.keep || self.extra.is_none() {
            let e = if self.once() {
                self.ensure_params();
                let mut e = extra_pool_take();
                extra_compute_uavs_into(&self.params, &mut e);
                e
            } else {
                super::extra_compute_uavs(self.list)
            };
            if let Some(old) = self.extra.replace(e) {
                extra_pool_give(old);
            }
            crate::compute_phase::mark(crate::compute_phase::Phase::WalkExtra);
        }
        self.extra.as_deref().expect("just made")
    }

    #[inline]
    fn once(&self) -> bool {
        self.keep && enabled() && crate::compute_hooks::PARAMS_ONCE.on()
    }

    #[inline]
    fn ensure_params(&mut self) {
        if !self.params_loaded {
            crate::list::roots::parameters_into(self.list as crate::object::This, true, &mut self.params);
            self.params_loaded = true;
            crate::reuse_census::walk(self.list, &self.params);
        }
    }

    /// The tables may read differently now (tiles were demoted: the readable ends moved).
    pub(super) fn forget(&mut self) {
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
pub(super) fn handoff_enabled() -> bool {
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
pub(super) fn hand_off(list: usize, mut tables: Cache) {
    if !tables.keep || !handoff_enabled() {
        return;
    }
    let roots = tables.roots.take().map(|r| (list, r));
    if let Some((_, old)) = HANDOFF.with(|h| std::mem::replace(&mut *h.borrow_mut(), roots)) {
        pool_give_box(old);
    }
}

/// The boxed roots of the dispatch `on_dispatch` just walked for `list`, once; `None` for any other call.
pub(super) fn take_handoff_box(list: usize) -> Option<Box<Roots>> {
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
pub(super) fn take_handoff(list: usize) -> Option<Roots> {
    take_handoff_box(list).map(|r| *r)
}

/// Runs `f` on the roots `on_dispatch` of this thread just walked for `list`, leaving them for the hint
/// (`None` for any other list or when nothing was handed over): the placement census asks the same question.
pub(super) fn peek_handoff<R>(list: usize, f: impl FnOnce(&Roots) -> R) -> Option<R> {
    HANDOFF.with(|h| match &*h.borrow() {
        Some((l, roots)) if *l == list => Some(f(roots)),
        _ => None,
    })
}
