//! Which thread has an image or owner key pending in an un-submitted GPU detile batch, and the
//! waits of other threads on it.
//!
//! A `tex-make` thread marks the textures it queued in its thread-local batch; a thread that
//! needs one of them (`heap-publish`, a guest thread binding the slot) sleeps until the owner's
//! batch is submitted. That sleep used to last the owner's whole batch (up to 16 textures plus
//! their imports: p50 25 ms and p99 670 ms on `heap-publish`, 20 s of the w103 run). Now the
//! sleeper asks the owner to flush ([`take_flush_request`], `VICTORY_PENDING_ASK=0` = the old
//! sleep), which the owner answers after the texture it is making.

use std::cell::Cell;
use std::collections::hash_map::Entry;
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use rustc_hash::{FxHashMap, FxHashSet};

const BUCKETS: usize = 2048;
const MAX_OWNER_SLOTS: usize = 32;
const NO_SLOT: usize = 63;
const ID_MASK: u64 = (1u64 << 58) - 1;
const SLOT_SHIFT: u32 = 58;

#[inline]
fn bucket_of(v: u64) -> usize {
    (v.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 53) as usize & (BUCKETS - 1)
}

/// Exact lock-free per-bucket entry counts matching `by_key` / `by_image` 1:1.
/// Updated under `PENDING.lock()` with `Release`; read with `Acquire` by waiters
/// so misses skip `PENDING.lock()` completely with zero false negatives.
/// Widened to 2048 buckets so 80 concurrent pending items collide <4% (down from ~47% at 128).
static KEY_BUCKETS: [AtomicU32; BUCKETS] = [const { AtomicU32::new(0) }; BUCKETS];
static IMG_BUCKETS: [AtomicU32; BUCKETS] = [const { AtomicU32::new(0) }; BUCKETS];

/// Cache-line-isolated per-owner state so `tex-make-0..4` never false-share flush flags
/// or wake unrelated waiters via a global condvar.
#[repr(align(64))]
struct OwnerSlot {
    /// Non-zero monotonic owner ID currently holding this slot (`0` = free).
    owner_id: AtomicU64,
    /// Lock-free flush request flag checked by `take_flush_request()` after every texture.
    ask: AtomicBool,
    /// Number of waiters currently sleeping on `cv`.
    waiters: AtomicU32,
    cv: Condvar,
}

impl OwnerSlot {
    const fn new() -> Self {
        Self {
            owner_id: AtomicU64::new(0),
            ask: AtomicBool::new(false),
            waiters: AtomicU32::new(0),
            cv: Condvar::new(),
        }
    }
}

static OWNER_SLOTS: [OwnerSlot; MAX_OWNER_SLOTS] = [const { OwnerSlot::new() }; MAX_OWNER_SLOTS];
static NEXT_OWNER_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// Low 58 bits: monotonic non-zero owner ID (`0` = not yet assigned).
    /// High 6 bits: cached `OWNER_SLOTS` index (`0..32`, or `NO_SLOT`).
    /// 8 bytes total (replaces `Cell<Option<ThreadId>>`, zero new `thread_local!`).
    static MY_OWNER: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn pack_owner(id: u64, slot: usize) -> u64 {
    (id & ID_MASK) | ((slot as u64) << SLOT_SHIFT)
}

#[inline]
fn unpack_owner(packed: u64) -> (u64, usize) {
    (packed & ID_MASK, (packed >> SLOT_SHIFT) as usize)
}

#[inline]
fn my_owner_peek() -> (u64, usize) {
    unpack_owner(MY_OWNER.with(Cell::get))
}

#[inline]
fn my_owner() -> (u64, usize) {
    MY_OWNER.with(|c| {
        let p = c.get();
        let id = p & ID_MASK;
        if id != 0 {
            return (id, (p >> SLOT_SHIFT) as usize);
        }
        let next = NEXT_OWNER_ID.fetch_add(1, Relaxed) & ID_MASK;
        let id = if next == 0 {
            NEXT_OWNER_ID.fetch_add(1, Relaxed) & ID_MASK
        } else {
            next
        };
        c.set(pack_owner(id, NO_SLOT));
        (id, NO_SLOT)
    })
}

#[inline]
fn my_tid() -> u64 {
    my_owner().0
}

#[inline]
fn set_my_slot(id: u64, slot: usize) {
    MY_OWNER.with(|c| c.set(pack_owner(id, slot)));
}

#[derive(Default)]
struct OwnedList {
    keys: Vec<usize>,
    images: Vec<u64>,
    count: usize,
    slot: usize,
}

impl OwnedList {
    const fn new() -> Self {
        Self {
            keys: Vec::new(),
            images: Vec::new(),
            count: 0,
            slot: NO_SLOT,
        }
    }
}

struct PendingState {
    by_key: Option<FxHashMap<usize, u64>>,
    by_image: Option<FxHashMap<u64, u64>>,
    /// Per-slot owned item lists (no HashMap lookup or allocation on steady-state `tex-make-0..4`).
    slot_owned: Option<Box<[OwnedList; MAX_OWNER_SLOTS]>>,
    /// Overflow owners when more than `MAX_OWNER_SLOTS` threads batch simultaneously.
    overflow_owned: Option<FxHashMap<u64, OwnedList>>,
    /// Map from owner ID to slot index for active slot owners (only <= MAX_OWNER_SLOTS entries).
    active_slots: [u64; MAX_OWNER_SLOTS],
    /// Threads another thread sleeps on (`VICTORY_PENDING_ASK`): flush the batch now.
    asked: Option<FxHashSet<u64>>,
    /// Threads currently waiting on the global fallback `PENDING_CV`.
    global_waiters: usize,
}

static PENDING_COUNT: AtomicUsize = AtomicUsize::new(0);
static PENDING: Mutex<PendingState> = Mutex::new(PendingState {
    by_key: None,
    by_image: None,
    slot_owned: None,
    overflow_owned: None,
    active_slots: [0; MAX_OWNER_SLOTS],
    asked: None,
    global_waiters: 0,
});
/// Threads in `PendingState::asked`, read without the lock when `VICTORY_PENDING_FAST=0`
/// or for overflow threads.
static ASKED_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Sleeps on another thread's batch (`dur.pending_wait.*`) and the asks that cut them short.
static PENDING_WAIT: victory_vulkan::waitstat::Stat = victory_vulkan::waitstat::Stat::dur_named("pending_wait");
static ASKS: AtomicU64 = AtomicU64::new(0);
static ASKS_ANSWERED: AtomicU64 = AtomicU64::new(0);
static PENDING_CV: Condvar = Condvar::new();

#[cfg(test)]
thread_local! {
    static TEST_FAST: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cold]
fn init_pending_fast(slot: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_PENDING_FAST").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether lock-free per-owner ask flags, targeted per-owner condvars, and
/// `O(own_items)` batch clears are active (default ON; `VICTORY_PENDING_FAST=0` reverts).
#[inline]
fn pending_fast() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FAST.with(Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_pending_fast(&ON),
    }
}

#[inline]
fn find_owner_slot(g: &PendingState, id: u64) -> Option<usize> {
    g.active_slots.iter().position(|&x| x == id)
}

#[inline]
fn owner_list_mut<'a>(g: &'a mut PendingState, id: u64, hint_slot: usize) -> &'a mut OwnedList {
    let slot_idx = if hint_slot < MAX_OWNER_SLOTS && g.active_slots[hint_slot] == id {
        Some(hint_slot)
    } else if let Some(s) = find_owner_slot(g, id) {
        Some(s)
    } else {
        g.active_slots.iter().position(|&x| x == 0).map(|s| {
            g.active_slots[s] = id;
            OWNER_SLOTS[s].ask.store(false, Relaxed);
            OWNER_SLOTS[s].owner_id.store(id, Release);
            s
        })
    };
    if let Some(s) = slot_idx {
        let slots = g
            .slot_owned
            .get_or_insert_with(|| Box::new([const { OwnedList::new() }; MAX_OWNER_SLOTS]));
        let list = &mut slots[s];
        list.slot = s;
        return list;
    }
    g.overflow_owned.get_or_insert_with(FxHashMap::default).entry(id).or_default()
}

#[inline]
fn owner_count(g: &PendingState, id: u64) -> usize {
    if let Some(s) = find_owner_slot(g, id) {
        return g.slot_owned.as_ref().map_or(0, |arr| arr[s].count);
    }
    g.overflow_owned
        .as_ref()
        .and_then(|m| m.get(&id))
        .map_or(0, |l| l.count)
}

#[inline]
fn notify_owner(g: &PendingState, slot_hint: Option<usize>) {
    if let Some(s) = slot_hint
        && s < MAX_OWNER_SLOTS
        && OWNER_SLOTS[s].waiters.load(Relaxed) > 0
    {
        OWNER_SLOTS[s].cv.notify_all();
    }
    if g.global_waiters > 0 {
        PENDING_CV.notify_all();
    }
}

/// Decrements `old_id`'s pending count after ownership transferred to another thread.
/// Releases its slot when it drops to zero and wakes any waiters sleeping on `old_id`
/// so they re-probe and target the new owner instead.
#[inline]
fn dec_other_owner(g: &mut PendingState, old_id: u64) {
    if let Some(s) = find_owner_slot(g, old_id) {
        let empty = if let Some(arr) = g.slot_owned.as_mut() {
            let l = &mut arr[s];
            l.count = l.count.saturating_sub(1);
            if l.count == 0 {
                l.keys.clear();
                l.images.clear();
                true
            } else {
                false
            }
        } else {
            true
        };
        if empty {
            g.active_slots[s] = 0;
            OWNER_SLOTS[s].ask.store(false, Release);
            OWNER_SLOTS[s].owner_id.store(0, Release);
        }
        notify_owner(g, Some(s));
        return;
    }
    if let Some(m) = g.overflow_owned.as_mut()
        && let Entry::Occupied(mut e) = m.entry(old_id)
    {
        let l = e.get_mut();
        l.count = l.count.saturating_sub(1);
        if l.count == 0 {
            e.remove();
        }
    }
    if g.global_waiters > 0 {
        PENDING_CV.notify_all();
    }
}

#[inline]
fn release_owner_slot_if_empty(g: &mut PendingState, id: u64, slot_hint: Option<usize>) {
    if let Some(s) = slot_hint {
        if s < MAX_OWNER_SLOTS && g.active_slots[s] == id {
            let empty = g.slot_owned.as_ref().is_none_or(|arr| arr[s].count == 0);
            if empty {
                if let Some(arr) = g.slot_owned.as_mut() {
                    arr[s].keys.clear();
                    arr[s].images.clear();
                }
                g.active_slots[s] = 0;
                OWNER_SLOTS[s].ask.store(false, Release);
                OWNER_SLOTS[s].owner_id.store(0, Release);
            }
        }
    } else if let Some(m) = g.overflow_owned.as_mut()
        && let Entry::Occupied(e) = m.entry(id)
        && e.get().count == 0
    {
        e.remove();
    }
}

pub(crate) fn in_batch() -> bool {
    super::enabled() && victory_vulkan::detile::in_batch()
}

pub(crate) fn mark_pending_owner(key: usize, image_raw: u64) {
    let (id, hint_slot) = my_owner();
    let mut g = PENDING.lock();
    let prev_k = g.by_key.get_or_insert_with(FxHashMap::default).insert(key, id);
    let prev_i = if image_raw != 0 {
        g.by_image.get_or_insert_with(FxHashMap::default).insert(image_raw, id)
    } else {
        None
    };

    let mut transfer_old_k = None;
    let mut transfer_old_i = None;
    let assigned_slot = {
        let list = owner_list_mut(&mut g, id, hint_slot);
        match prev_k {
            None => {
                KEY_BUCKETS[bucket_of(key as u64)].fetch_add(1, Release);
                list.keys.push(key);
                list.count += 1;
            }
            Some(old_id) if old_id != id => {
                list.keys.push(key);
                list.count += 1;
                transfer_old_k = Some(old_id);
            }
            Some(_) => {}
        }
        if image_raw != 0 {
            match prev_i {
                None => {
                    IMG_BUCKETS[bucket_of(image_raw)].fetch_add(1, Release);
                    list.images.push(image_raw);
                    list.count += 1;
                }
                Some(old_id) if old_id != id => {
                    list.images.push(image_raw);
                    list.count += 1;
                    transfer_old_i = Some(old_id);
                }
                Some(_) => {}
            }
        }
        list.slot
    };
    if assigned_slot != hint_slot {
        set_my_slot(id, assigned_slot);
    }
    if let Some(old_id) = transfer_old_k {
        dec_other_owner(&mut g, old_id);
    }
    if let Some(old_id) = transfer_old_i {
        dec_other_owner(&mut g, old_id);
    }
    let len = g.by_key.as_ref().map_or(0, FxHashMap::len) + g.by_image.as_ref().map_or(0, FxHashMap::len);
    PENDING_COUNT.store(len, Release);
}

pub(crate) fn unmark_pending_owner(key: usize, image_raw: u64) {
    if PENDING_COUNT.load(Acquire) == 0 {
        return;
    }
    let (id, hint_slot) = my_owner_peek();
    if id == 0 {
        return;
    }
    let mut g = PENDING.lock();
    let mut removed_k = false;
    if g.by_key.as_mut().is_some_and(|m| {
        if let Entry::Occupied(e) = m.entry(key)
            && *e.get() == id
        {
            e.remove();
            KEY_BUCKETS[bucket_of(key as u64)].fetch_sub(1, Release);
            true
        } else {
            false
        }
    }) {
        removed_k = true;
    }
    let mut removed_i = false;
    if image_raw != 0
        && g.by_image.as_mut().is_some_and(|m| {
            if let Entry::Occupied(e) = m.entry(image_raw)
                && *e.get() == id
            {
                e.remove();
                IMG_BUCKETS[bucket_of(image_raw)].fetch_sub(1, Release);
                true
            } else {
                false
            }
        })
    {
        removed_i = true;
    }
    if removed_k || removed_i {
        let dec = usize::from(removed_k) + usize::from(removed_i);
        let slot_opt = if hint_slot < MAX_OWNER_SLOTS && g.active_slots[hint_slot] == id {
            Some(hint_slot)
        } else {
            find_owner_slot(&g, id)
        };
        if let Some(s) = slot_opt {
            if let Some(arr) = g.slot_owned.as_mut() {
                arr[s].count = arr[s].count.saturating_sub(dec);
            }
        } else if let Some(m) = g.overflow_owned.as_mut()
            && let Some(l) = m.get_mut(&id)
        {
            l.count = l.count.saturating_sub(dec);
        }
        release_owner_slot_if_empty(&mut g, id, slot_opt);
        let len = g.by_key.as_ref().map_or(0, FxHashMap::len) + g.by_image.as_ref().map_or(0, FxHashMap::len);
        PENDING_COUNT.store(len, Release);
        prune_asked(&mut g);
        notify_owner(&g, slot_opt);
    }
}

/// Forgets asks of threads that no longer hold anything pending (their batch ended on its own).
fn prune_asked(g: &mut PendingState) {
    let Some(asked_len) = g.asked.as_ref().map(FxHashSet::len) else {
        return;
    };
    if asked_len == 0 {
        ASKED_COUNT.store(0, Release);
        return;
    }
    let mut to_clear = smallvec::SmallVec::<[u64; 8]>::new();
    if let Some(asked) = g.asked.as_ref() {
        for &t in asked.iter() {
            if owner_count(g, t) == 0 {
                to_clear.push(t);
            }
        }
    }
    for t in to_clear {
        if let Some(asked) = g.asked.as_mut() {
            asked.remove(&t);
        }
        if let Some(s) = find_owner_slot(g, t) {
            OWNER_SLOTS[s].ask.store(false, Release);
        }
    }
    ASKED_COUNT.store(g.asked.as_ref().map_or(0, FxHashSet::len), Release);
}

fn clear_thread_pending(me: u64) -> Vec<usize> {
    if PENDING_COUNT.load(Acquire) == 0 || me == 0 {
        return Vec::new();
    }
    let mut removed = Vec::new();
    let mut g = PENDING.lock();
    let slot_opt = find_owner_slot(&g, me);
    if pending_fast() {
        // O(own_items): only remove the keys and images this owner actually marked.
        if let Some(s) = slot_opt {
            let (keys, images) = if let Some(arr) = g.slot_owned.as_mut() {
                let l = &mut arr[s];
                l.count = 0;
                (std::mem::take(&mut l.keys), std::mem::take(&mut l.images))
            } else {
                (Vec::new(), Vec::new())
            };
            if let Some(m) = g.by_key.as_mut() {
                for &k in &keys {
                    if let Entry::Occupied(e) = m.entry(k)
                        && *e.get() == me
                    {
                        e.remove();
                        removed.push(k);
                        KEY_BUCKETS[bucket_of(k as u64)].fetch_sub(1, Release);
                    }
                }
            }
            if let Some(m) = g.by_image.as_mut() {
                for &img in &images {
                    if let Entry::Occupied(e) = m.entry(img)
                        && *e.get() == me
                    {
                        e.remove();
                        IMG_BUCKETS[bucket_of(img)].fetch_sub(1, Release);
                    }
                }
            }
            let mut keys = keys;
            let mut images = images;
            keys.clear();
            images.clear();
            if let Some(arr) = g.slot_owned.as_mut() {
                arr[s].keys = keys;
                arr[s].images = images;
            }
            g.active_slots[s] = 0;
            OWNER_SLOTS[s].ask.store(false, Release);
            OWNER_SLOTS[s].owner_id.store(0, Release);
        } else if let Some(mut list) = g.overflow_owned.as_mut().and_then(|m| m.remove(&me)) {
            if let Some(m) = g.by_key.as_mut() {
                for k in list.keys.drain(..) {
                    if let Entry::Occupied(e) = m.entry(k)
                        && *e.get() == me
                    {
                        e.remove();
                        removed.push(k);
                        KEY_BUCKETS[bucket_of(k as u64)].fetch_sub(1, Release);
                    }
                }
            }
            if let Some(m) = g.by_image.as_mut() {
                for img in list.images.drain(..) {
                    if let Entry::Occupied(e) = m.entry(img)
                        && *e.get() == me
                    {
                        e.remove();
                        IMG_BUCKETS[bucket_of(img)].fetch_sub(1, Release);
                    }
                }
            }
        }
    } else {
        // Legacy `VICTORY_PENDING_FAST=0` path: full map `retain()`.
        if let Some(m) = g.by_key.as_mut() {
            m.retain(|&k, &mut tid| {
                if tid == me {
                    removed.push(k);
                    KEY_BUCKETS[bucket_of(k as u64)].fetch_sub(1, Release);
                    false
                } else {
                    true
                }
            });
        }
        if let Some(m) = g.by_image.as_mut() {
            m.retain(|&img, &mut tid| {
                if tid == me {
                    IMG_BUCKETS[bucket_of(img)].fetch_sub(1, Release);
                    false
                } else {
                    true
                }
            });
        }
        if let Some(s) = slot_opt {
            if let Some(arr) = g.slot_owned.as_mut() {
                arr[s].keys.clear();
                arr[s].images.clear();
                arr[s].count = 0;
            }
            g.active_slots[s] = 0;
            OWNER_SLOTS[s].ask.store(false, Release);
            OWNER_SLOTS[s].owner_id.store(0, Release);
        } else if let Some(m) = g.overflow_owned.as_mut() {
            m.remove(&me);
        }
    }
    let len = g.by_key.as_ref().map_or(0, FxHashMap::len) + g.by_image.as_ref().map_or(0, FxHashMap::len);
    PENDING_COUNT.store(len, Release);
    prune_asked(&mut g);
    notify_owner(&g, slot_opt);
    removed
}

pub(crate) fn flush_batch_and_clear(device: &victory_vulkan::device::Device) -> Result<(), Vec<usize>> {
    let res = victory_vulkan::detile::flush_batch(device);
    let cleared = clear_thread_pending(my_tid());
    if res.is_ok() { Ok(()) } else { Err(cleared) }
}

#[inline]
fn thread_has_pending(g: &PendingState, me: u64) -> bool {
    owner_count(g, me) > 0
}

fn flush_self_pending(me: u64) {
    if let Some(r) = crate::record::shared() {
        let _ = flush_batch_and_clear(r.device());
    } else {
        victory_vulkan::detile::abort_batch();
        clear_thread_pending(me);
    }
}

fn wait_pending(find: impl Fn(&PendingState) -> Option<u64>) {
    wait_pending_for(find, None);
}

/// [`wait_pending`] that gives up at `bound`: false when the key is still pending then (the
/// owner was asked to flush all the same, and keeps the mark until it has).
fn wait_pending_for(find: impl Fn(&PendingState) -> Option<u64>, bound: Option<Duration>) -> bool {
    if PENDING_COUNT.load(Acquire) == 0 {
        return true;
    }
    let deadline = bound.map(|b| Instant::now() + b);
    let me = my_tid();
    let fast = pending_fast();
    let mut g = PENDING.lock();
    while let Some(tid) = find(&g) {
        // Flush our own pending batch before sleeping on another thread's batch
        // so two `tex-make` workers cannot form an AB-BA wait cycle across
        // `placed_slots` or `phys_cache`.
        if tid == me || thread_has_pending(&g, me) {
            drop(g);
            flush_self_pending(me);
            g = PENDING.lock();
            continue;
        }
        // The owner keeps the mark until its whole batch (up to 16 textures, imports included)
        // is submitted: ask it to submit what it has now instead of sleeping through the rest.
        static REGISTER: std::sync::Once = std::sync::Once::new();
        REGISTER.call_once(|| crate::counters::register_provider(pending_fields));
        let owner_slot = find_owner_slot(&g, tid);
        if ask_enabled() && g.asked.get_or_insert_with(Default::default).insert(tid) {
            if let Some(s) = owner_slot {
                OWNER_SLOTS[s].ask.store(true, Release);
            }
            ASKED_COUNT.store(g.asked.as_ref().map_or(0, FxHashSet::len), Release);
            ASKS.fetch_add(1, Relaxed);
        }
        let slept = PENDING_WAIT.time();
        let _crit = crate::critspan::WAIT_PENDING_BATCH.span();
        let lows_v4 = super::lows_v4::enabled();
        let slice_deadline = if deadline.is_none() && lows_v4 {
            Some(Instant::now() + super::lows_v4::PENDING_WAIT_SLICE)
        } else {
            deadline
        };
        let wait_began = lows_v4.then(Instant::now);
        let timed_out = if fast
            && let Some(s) = owner_slot
        {
            let slot = &OWNER_SLOTS[s];
            slot.waiters.fetch_add(1, Relaxed);
            let to = match slice_deadline {
                Some(d) => slot.cv.wait_until(&mut g, d).timed_out(),
                None => {
                    slot.cv.wait(&mut g);
                    false
                }
            };
            slot.waiters.fetch_sub(1, Relaxed);
            to
        } else {
            g.global_waiters += 1;
            let to = match slice_deadline {
                Some(d) => PENDING_CV.wait_until(&mut g, d).timed_out(),
                None => {
                    PENDING_CV.wait(&mut g);
                    false
                }
            };
            g.global_waiters -= 1;
            to
        };
        drop(slept);
        if let Some(t) = wait_began {
            super::lows_v4::note_pending_wait_us(t.elapsed().as_micros() as u64);
        }
        if timed_out && deadline.is_none() && lows_v4 {
            super::lows_v4::note_pending_reprobe();
            continue;
        }
        if timed_out && find(&g).is_some() {
            return false;
        }
    }
    true
}

#[cold]
fn init_job_wait_us(slot: &AtomicU64) -> u64 {
    let us = std::env::var("VICTORY_PENDING_JOB_WAIT_US")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1500);
    slot.store(us, Relaxed);
    us
}

/// How long a job thread (a stamp on a command list's recording) sleeps on another thread's
/// pending detile batch before it takes the texture as owed instead (`VICTORY_PENDING_JOB_WAIT_US`,
/// default 1500; `0` = sleep until the owner's batch is submitted, the old way).
pub(crate) fn job_wait_bound() -> Option<Duration> {
    static US: AtomicU64 = AtomicU64::new(u64::MAX);
    let us = match US.load(Relaxed) {
        u64::MAX => init_job_wait_us(&US),
        v => v,
    };
    (us != 0).then(|| Duration::from_micros(us))
}

static JOB_WAITS: AtomicU64 = AtomicU64::new(0);
static JOB_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// `wait_if_pending_owner` for a thread that must not sleep on a texture maker: true when
/// `key` is not pending (any more), false when it still is after the bound. The caller then
/// treats the texture as not made yet (owed to a worker) rather than binding a view of an
/// image whose upload is not submitted.
pub(crate) fn wait_if_pending_owner_job(key: usize) -> bool {
    if KEY_BUCKETS[bucket_of(key as u64)].load(Acquire) == 0 {
        return true;
    }
    let Some(bound) = job_wait_bound() else {
        wait_if_pending_owner(key);
        return true;
    };
    JOB_WAITS.fetch_add(1, Relaxed);
    let ok = wait_pending_for(|g| g.by_key.as_ref().and_then(|m| m.get(&key).copied()), Some(bound));
    if !ok {
        JOB_FALLBACKS.fetch_add(1, Relaxed);
    }
    ok
}

#[cold]
fn init_ask_enabled(slot: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_PENDING_ASK").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether a thread that finds a texture pending on another's batch asks that thread to flush
/// it (default; `VICTORY_PENDING_ASK=0` = sleep until the owner's batch ends, the old way).
fn ask_enabled() -> bool {
    // 0 = uninitialized, 1 = disabled, 2 = enabled.
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_ask_enabled(&ON),
    }
}

/// Whether another thread waits on this thread's pending batch: the caller flushes it now
/// (`flush_batch_and_clear`) and goes on. Called after every texture of a batch:
/// lock-free single cache-line load on this thread's dedicated `OwnerSlot` when unasked
/// (even while other threads are being asked).
pub(crate) fn take_flush_request() -> bool {
    let (me, slot_idx) = my_owner_peek();
    if me == 0 {
        return false;
    }
    if pending_fast() && slot_idx < MAX_OWNER_SLOTS {
        let slot = &OWNER_SLOTS[slot_idx];
        if slot.owner_id.load(Acquire) != me || !slot.ask.load(Acquire) {
            return false;
        }
        let mut g = PENDING.lock();
        if slot.owner_id.load(Relaxed) != me || !slot.ask.swap(false, AcqRel) {
            return false;
        }
        let took = g.asked.as_mut().is_some_and(|a| a.remove(&me)) && thread_has_pending(&g, me);
        prune_asked(&mut g);
        if took {
            ASKS_ANSWERED.fetch_add(1, Relaxed);
        }
        return took;
    }
    if ASKED_COUNT.load(Acquire) == 0 {
        return false;
    }
    let mut g = PENDING.lock();
    let took = g.asked.as_mut().is_some_and(|a| a.remove(&me)) && thread_has_pending(&g, me);
    if let Some(s) = find_owner_slot(&g, me) {
        OWNER_SLOTS[s].ask.store(false, Release);
    }
    prune_asked(&mut g);
    if took {
        ASKS_ANSWERED.fetch_add(1, Relaxed);
    }
    took
}

pub(crate) fn pending_fields(out: &mut Vec<(String, u64)>) {
    out.push(("pending.asks".into(), ASKS.load(Relaxed)));
    out.push(("pending.asks_answered".into(), ASKS_ANSWERED.load(Relaxed)));
    out.push(("pending.job_waits".into(), JOB_WAITS.load(Relaxed)));
    out.push(("pending.job_fallbacks".into(), JOB_FALLBACKS.load(Relaxed)));
}

#[inline]
pub(crate) fn wait_if_pending_owner(key: usize) {
    if KEY_BUCKETS[bucket_of(key as u64)].load(Acquire) == 0 {
        return;
    }
    wait_pending(|g| g.by_key.as_ref().and_then(|m| m.get(&key).copied()));
}

#[inline]
pub(crate) fn wait_if_pending_image(image_raw: u64) {
    if image_raw != 0 && IMG_BUCKETS[bucket_of(image_raw)].load(Acquire) != 0 {
        wait_pending(|g| g.by_image.as_ref().and_then(|m| m.get(&image_raw).copied()));
    }
}

pub(crate) struct BatchScope(bool);

impl BatchScope {
    pub(crate) fn begin() -> Self { victory_vulkan::detile::begin_batch(); Self(true) }
    pub(crate) fn finish(mut self, device: Option<&victory_vulkan::device::Device>) -> Result<(), Vec<usize>> {
        self.0 = false;
        let res = match device {
            Some(dev) => victory_vulkan::detile::end_batch(dev),
            None => { victory_vulkan::detile::abort_batch(); Ok(()) }
        };
        let cleared = clear_thread_pending(my_tid());
        if res.is_ok() { Ok(()) } else { Err(cleared) }
    }
}

impl Drop for BatchScope {
    fn drop(&mut self) {
        if self.0 { victory_vulkan::detile::abort_batch(); clear_thread_pending(my_tid()); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn wait_pending_breaks_cross_thread_ab_ba_cycle() {
        let _serial = crate::test_serial::lock();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let barrier = Arc::new(Barrier::new(2));

        let b1 = Arc::clone(&barrier);
        let tx1 = done_tx.clone();
        let t1 = std::thread::spawn(move || {
            mark_pending_owner(0xA000, 0x1001);
            b1.wait();
            // Wait on thread 2's key while holding key 0xA000 / image 0x1001 pending.
            wait_if_pending_owner(0xB000);
            unmark_pending_owner(0xA000, 0x1001);
            let _ = tx1.send(1);
        });

        let b2 = Arc::clone(&barrier);
        let tx2 = done_tx;
        let t2 = std::thread::spawn(move || {
            mark_pending_owner(0xB000, 0x2002);
            b2.wait();
            // Wait on thread 1's image while holding key 0xB000 / image 0x2002 pending.
            wait_if_pending_image(0x1001);
            unmark_pending_owner(0xB000, 0x2002);
            let _ = tx2.send(2);
        });

        for _ in 0..2 {
            done_rx
                .recv_timeout(Duration::from_secs(10))
                .expect("cross-thread wait_pending deadlocked in AB-BA cycle");
        }
        t1.join().expect("thread 1 panicked");
        t2.join().expect("thread 2 panicked");
        assert_eq!(PENDING_COUNT.load(Acquire), 0);
    }

    /// A thread that needs a pending texture asks its owner to flush; the owner, mid-batch,
    /// sees the request after its next texture, submits (`clear_thread_pending`) and the waiter
    /// goes on, long before the owner's batch would have ended. Without a request nothing flushes.
    #[test]
    fn a_waiter_asks_the_owner_to_flush_and_the_owner_answers_after_its_next_texture() {
        let _serial = crate::test_serial::lock();
        assert!(ask_enabled(), "VICTORY_PENDING_ASK is on unless set to 0");
        let (owner_ready_tx, owner_ready_rx) = std::sync::mpsc::channel::<()>();
        let (asked_tx, asked_rx) = std::sync::mpsc::channel::<()>();
        let (woke_tx, woke_rx) = std::sync::mpsc::channel::<()>();
        let owner = std::thread::spawn(move || {
            mark_pending_owner(0xC000, 0x3003);
            assert!(!take_flush_request(), "nobody asked yet");
            owner_ready_tx.send(()).unwrap();
            let began = std::time::Instant::now();
            while !take_flush_request() {
                assert!(began.elapsed() < Duration::from_secs(10), "the waiter never asked");
                std::thread::sleep(Duration::from_millis(1));
            }
            asked_tx.send(()).unwrap();
            clear_thread_pending(my_tid());
        });
        owner_ready_rx.recv().unwrap();
        let waiter = std::thread::spawn(move || {
            wait_if_pending_owner(0xC000);
            woke_tx.send(()).unwrap();
        });
        asked_rx.recv_timeout(Duration::from_secs(10)).expect("the owner saw no request");
        woke_rx.recv_timeout(Duration::from_secs(10)).expect("the waiter slept on after the flush");
        owner.join().unwrap();
        waiter.join().unwrap();
        assert_eq!(PENDING_COUNT.load(Acquire), 0);
        assert_eq!(ASKED_COUNT.load(Acquire), 0, "a served ask is forgotten");
        assert!(!take_flush_request());
    }

    #[test]
    fn a_job_wait_gives_up_at_its_bound_and_goes_on_when_the_owner_clears() {
        let _serial = crate::test_serial::lock();
        assert!(job_wait_bound().is_some(), "VICTORY_PENDING_JOB_WAIT_US is on unless set to 0");
        assert!(wait_if_pending_owner_job(0xE111), "nothing pending: no wait");
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let owner = std::thread::spawn(move || {
            mark_pending_owner(0xE000, 0x5005);
            ready_tx.send(()).unwrap();
            go_rx.recv().unwrap();
            clear_thread_pending(my_tid());
        });
        ready_rx.recv().unwrap();
        let began = Instant::now();
        let ok = wait_if_pending_owner_job(0xE000);
        let took = began.elapsed();
        assert!(!ok, "the owner still holds the mark");
        assert!(took >= job_wait_bound().unwrap() && took < Duration::from_secs(5), "waited {took:?}");
        assert!(JOB_FALLBACKS.load(Relaxed) >= 1);
        go_tx.send(()).unwrap();
        owner.join().unwrap();
        assert!(wait_if_pending_owner_job(0xE000), "the owner cleared: answered at once");
        assert_eq!(PENDING_COUNT.load(Acquire), 0);
        assert_eq!(ASKED_COUNT.load(Acquire), 0, "the unanswered ask goes with the batch");
    }

    #[test]
    fn a_job_wait_ends_early_when_the_owner_flushes_inside_the_bound() {
        let _serial = crate::test_serial::lock();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
        let owner = std::thread::spawn(move || {
            mark_pending_owner(0xE200, 0x5205);
            ready_tx.send(()).unwrap();
            let began = Instant::now();
            while !take_flush_request() {
                assert!(began.elapsed() < Duration::from_secs(10));
                std::thread::sleep(Duration::from_micros(100));
            }
            clear_thread_pending(my_tid());
        });
        ready_rx.recv().unwrap();
        let ok = wait_if_pending_owner_job(0xE200);
        owner.join().unwrap();
        assert!(ok || JOB_FALLBACKS.load(Relaxed) >= 1);
        assert_eq!(PENDING_COUNT.load(Acquire), 0);
    }

    #[test]
    fn an_ask_of_an_owner_that_ended_its_batch_alone_is_forgotten() {
        let _serial = crate::test_serial::lock();
        mark_pending_owner(0xD000, 0x4004);
        {
            let (id, s) = my_owner();
            let mut g = PENDING.lock();
            g.asked.get_or_insert_with(Default::default).insert(id);
            if s < MAX_OWNER_SLOTS && g.active_slots[s] == id {
                OWNER_SLOTS[s].ask.store(true, Release);
            }
            ASKED_COUNT.store(1, Release);
        }
        unmark_pending_owner(0xD000, 0x4004);
        assert_eq!(ASKED_COUNT.load(Acquire), 0);
        assert!(!take_flush_request());
        mark_pending_owner(0xD000, 0x4004);
        assert!(!take_flush_request(), "the stale ask must not flush the next batch");
        unmark_pending_owner(0xD000, 0x4004);
    }

    #[test]
    fn bucket_counters_stay_exact_across_mark_remark_unmark_and_clear() {
        let _serial = crate::test_serial::lock();
        let k1 = 0xF1000usize;
        let i1 = 0xF1001u64;
        assert_eq!(KEY_BUCKETS[bucket_of(k1 as u64)].load(Acquire), 0);
        assert_eq!(IMG_BUCKETS[bucket_of(i1)].load(Acquire), 0);

        mark_pending_owner(k1, i1);
        mark_pending_owner(k1, i1);
        assert_eq!(KEY_BUCKETS[bucket_of(k1 as u64)].load(Acquire), 1);
        assert_eq!(IMG_BUCKETS[bucket_of(i1)].load(Acquire), 1);

        std::thread::spawn(move || {
            mark_pending_owner(k1, i1);
        })
        .join()
        .unwrap();
        assert_eq!(KEY_BUCKETS[bucket_of(k1 as u64)].load(Acquire), 1);
        assert_eq!(IMG_BUCKETS[bucket_of(i1)].load(Acquire), 1);
        assert!(!thread_has_pending(&PENDING.lock(), my_tid()));

        let cleared = clear_thread_pending(my_tid());
        assert!(cleared.is_empty());
        assert_eq!(KEY_BUCKETS[bucket_of(k1 as u64)].load(Acquire), 1);

        unmark_pending_owner(k1, i1);
        assert_eq!(KEY_BUCKETS[bucket_of(k1 as u64)].load(Acquire), 1);

        mark_pending_owner(k1, i1);
        unmark_pending_owner(k1, i1);
        assert_eq!(KEY_BUCKETS[bucket_of(k1 as u64)].load(Acquire), 0);
        assert_eq!(IMG_BUCKETS[bucket_of(i1)].load(Acquire), 0);
        assert_eq!(PENDING_COUNT.load(Acquire), 0);
    }

    #[test]
    fn asking_one_owner_does_not_flush_another_and_ownership_transfer_wakes_waiter() {
        let _serial = crate::test_serial::lock();
        let (tx_ready, rx_ready) = std::sync::mpsc::channel::<()>();
        let (tx_go, rx_go) = std::sync::mpsc::channel::<()>();
        let other = std::thread::spawn(move || {
            mark_pending_owner(0xF5000, 0xF5001);
            tx_ready.send(()).unwrap();
            rx_go.recv().unwrap();
            assert!(!take_flush_request(), "unasked owner must not see another owner's ask");
            clear_thread_pending(my_tid());
        });
        rx_ready.recv().unwrap();

        let (tx_a_ready, rx_a_ready) = std::sync::mpsc::channel::<()>();
        let (tx_a_asked, rx_a_asked) = std::sync::mpsc::channel::<()>();
        let owner_a = std::thread::spawn(move || {
            mark_pending_owner(0xF6000, 0xF6001);
            tx_a_ready.send(()).unwrap();
            let began = Instant::now();
            while !take_flush_request() {
                assert!(began.elapsed() < Duration::from_secs(10));
                std::thread::sleep(Duration::from_micros(200));
            }
            tx_a_asked.send(()).unwrap();
            // Transfer ownership to a brand-new thread before finishing: waiter must still wake and complete.
            let t = std::thread::spawn(move || {
                mark_pending_owner(0xF6000, 0xF6001);
                std::thread::sleep(Duration::from_millis(2));
                clear_thread_pending(my_tid());
            });
            clear_thread_pending(my_tid());
            t.join().unwrap();
        });
        rx_a_ready.recv().unwrap();
        let waiter = std::thread::spawn(move || {
            wait_if_pending_owner(0xF6000);
        });
        rx_a_asked.recv_timeout(Duration::from_secs(10)).unwrap();
        tx_go.send(()).unwrap();
        other.join().unwrap();
        owner_a.join().unwrap();
        waiter.join().unwrap();
        assert_eq!(PENDING_COUNT.load(Acquire), 0);
        assert_eq!(ASKED_COUNT.load(Acquire), 0);
    }

    #[test]
    fn pending_fast_zero_mode_preserves_ask_and_clear_semantics() {
        let _serial = crate::test_serial::lock();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
        let owner = std::thread::spawn(move || {
            TEST_FAST.with(|c| c.set(Some(false)));
            mark_pending_owner(0xF7000, 0xF7001);
            ready_tx.send(()).unwrap();
            let began = Instant::now();
            while !take_flush_request() {
                assert!(began.elapsed() < Duration::from_secs(10));
                std::thread::sleep(Duration::from_micros(200));
            }
            clear_thread_pending(my_tid());
            TEST_FAST.with(|c| c.set(None));
        });
        ready_rx.recv().unwrap();
        let waiter = std::thread::spawn(move || {
            TEST_FAST.with(|c| c.set(Some(false)));
            wait_if_pending_owner(0xF7000);
            TEST_FAST.with(|c| c.set(None));
        });
        owner.join().unwrap();
        waiter.join().unwrap();
        assert_eq!(PENDING_COUNT.load(Acquire), 0);
    }

    #[test]
    fn lows_v4_unbounded_wait_reprobes_on_slice_and_wakes_on_clear() {
        let _serial = crate::test_serial::lock();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
        let owner = std::thread::spawn(move || {
            mark_pending_owner(0xF8000, 0xF8001);
            ready_tx.send(()).unwrap();
            // Hold past at least two wake slices even under Windows's 15.6 ms timer tick.
            std::thread::sleep(Duration::from_millis(40));
            clear_thread_pending(my_tid());
        });
        ready_rx.recv().unwrap();
        let mut before = Vec::new();
        super::super::lows_v4::export_counters(&mut before);
        let reprobes_before = before
            .iter()
            .find(|(k, _)| k == "lows_v4.pending_ask_reprobes")
            .unwrap()
            .1;
        super::super::lows_v4::TEST_ON.with(|c| c.set(Some(true)));
        wait_if_pending_owner(0xF8000);
        super::super::lows_v4::TEST_ON.with(|c| c.set(None));
        owner.join().unwrap();
        let mut after = Vec::new();
        super::super::lows_v4::export_counters(&mut after);
        let reprobes_after = after
            .iter()
            .find(|(k, _)| k == "lows_v4.pending_ask_reprobes")
            .unwrap()
            .1;
        assert!(
            reprobes_after > reprobes_before,
            "expected at least one bounded wake/re-probe slice ({reprobes_before} -> {reprobes_after})"
        );
        assert_eq!(PENDING_COUNT.load(Acquire), 0);
    }

    #[test]
    #[ignore = "timing: pending mark/clear/take_flush_request/wait-miss contention across 5 workers"]
    fn bench_pending_contention() {
        let _serial = crate::test_serial::lock();
        const WORKERS: usize = 5;
        const BATCHES: usize = 2_000;
        const ITEMS: usize = 16;

        for (label, fast) in [("legacy (fast=0)", false), ("new (fast=1)", true)] {
            let barrier = Arc::new(Barrier::new(WORKERS + 1));
            let done = Arc::new(AtomicBool::new(false));
            let ask_tid = std::thread::spawn({
                let barrier = Arc::clone(&barrier);
                let done = Arc::clone(&done);
                move || {
                    TEST_FAST.with(|c| c.set(Some(fast)));
                    mark_pending_owner(0xBEEF_0000, 0xBEEF_0001);
                    let id = my_tid();
                    {
                        let mut g = PENDING.lock();
                        g.asked.get_or_insert_with(Default::default).insert(id);
                        if let Some(s) = find_owner_slot(&g, id) {
                            OWNER_SLOTS[s].ask.store(true, Release);
                        }
                        ASKED_COUNT.store(1, Release);
                    }
                    barrier.wait();
                    while !done.load(Relaxed) {
                        std::thread::yield_now();
                    }
                    clear_thread_pending(id);
                    TEST_FAST.with(|c| c.set(None));
                }
            });
            let t0 = Instant::now();
            std::thread::scope(|s| {
                let mut hs = Vec::with_capacity(WORKERS);
                for w in 0..WORKERS {
                    let barrier = Arc::clone(&barrier);
                    hs.push(s.spawn(move || {
                        TEST_FAST.with(|c| c.set(Some(fast)));
                        barrier.wait();
                        let base = (w + 1) * 0x10_0000;
                        let mut flushes = 0u64;
                        for b in 0..BATCHES {
                            for i in 0..ITEMS {
                                let key = base + ((b * ITEMS + i) << 5);
                                let img = (key as u64) | 1;
                                mark_pending_owner(key, img);
                                // Probe a non-pending key (simulates placed.rs hot hit check).
                                wait_if_pending_owner(key + 0x80_0000);
                                if take_flush_request() {
                                    flushes += 1;
                                }
                            }
                            clear_thread_pending(my_tid());
                        }
                        TEST_FAST.with(|c| c.set(None));
                        flushes
                    }));
                }
                for h in hs {
                    let _ = h.join().unwrap();
                }
                done.store(true, Relaxed);
            });
            let el = t0.elapsed();
            ask_tid.join().unwrap();
            let total_ops = (WORKERS * BATCHES * ITEMS) as f64;
            println!(
                "pending 5-worker (1 external ask active) {label}: {:.1} ns/tex ({:.2} ms total)",
                el.as_nanos() as f64 / total_ops,
                el.as_secs_f64() * 1000.0
            );
        }
    }
}
