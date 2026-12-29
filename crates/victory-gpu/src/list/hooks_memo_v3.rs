//! `VICTORY_HOOKS_MEMO_V3=1` (`1|on|true`, trimmed ASCII case-insensitive, default OFF):
//! per-command-list monotonic `(meta_id, pipeline_ver, root_ver)` memoization for
//! `compute_hooks::run` and `dispatch_hint::hint_v2` / `hint_run_v2`.
//!
//! No shader cache key or translation output changes. When disabled (`=0` / unset),
//! all callers follow their exact legacy paths with zero extra locks or allocations.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Once};

use victory_vulkan::barrier_ranges::Access;
use victory_vulkan::indirect_clamp::precise::WriteSet;

use super::roots::store::ListMeta;
use super::{table_cache, write_gen};
use crate::sharded::Sharded;

const MAX_TABLES: usize = 8;
const TABLE_SPAN_BYTES: u64 = 256 * 32;

static STATE: AtomicU8 = AtomicU8::new(0);
static POLICY_FREE: AtomicU8 = AtomicU8::new(0);
/// Frame in which a non-ready (Pending, or Policy when `VICTORY_TAINT_POLICY=taint`) compute
/// pipeline was last bound. `u64::MAX` means none yet.
static PENDING_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static COUNTERS_ONCE: Once = Once::new();

static HITS: Sharded = Sharded::new();
static MISS_VER: Sharded = Sharded::new();
static MISS_EPOCH: Sharded = Sharded::new();
static HINT_HITS: Sharded = Sharded::new();
static SAVED_WALKS: Sharded = Sharded::new();

#[cfg(test)]
pub(crate) static TEST_FORCE: AtomicU8 = AtomicU8::new(0);

/// Parses a `VICTORY_HOOKS_MEMO_V3` env value (default OFF; accepts `1|on|true`,
/// trimmed ASCII case-insensitive).
#[inline]
pub(crate) fn parse_flag(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    )
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, c) in [
        ("hooks_memo_v3.hit", &HITS),
        ("hooks_memo_v3.miss_ver", &MISS_VER),
        ("hooks_memo_v3.miss_epoch", &MISS_EPOCH),
        ("hooks_memo_v3.hint_hit", &HINT_HITS),
        ("hooks_memo_v3.saved_walks", &SAVED_WALKS),
    ] {
        out.push((name.to_owned(), c.get()));
    }
}

#[cold]
fn init() -> bool {
    COUNTERS_ONCE.call_once(|| crate::counters::register_provider(fields));
    let on = parse_flag(std::env::var("VICTORY_HOOKS_MEMO_V3").ok().as_deref());
    STATE.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_HOOKS_MEMO_V3=1` is active (default OFF).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    match TEST_FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    match STATE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// Mirrors `taint::policy_free()` without touching `taint/*` (cached `AtomicU8`).
#[inline]
pub(crate) fn policy_free() -> bool {
    match POLICY_FREE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let free = std::env::var("VICTORY_TAINT_POLICY").ok().as_deref() != Some("taint");
            POLICY_FREE.store(if free { 2 } else { 1 }, Relaxed);
            free
        }
    }
}

/// Marks `frame` as potentially tainted because a pending (or tainting-policy) compute pipeline bound.
#[inline]
pub(crate) fn note_pending_frame(frame: u64) {
    PENDING_FRAME.store(frame, Release);
}

/// Zero-lock snapshot of global epochs that invalidate memoized dispatch hooks and hints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GlobalEpochs {
    pub tiles_gen: u64,
    pub shadow_seq: u64,
    pub frame: u64,
    pub meaning_gen: u64,
    pub mirrors_gen: u64,
    pub imports_gen: u64,
}

impl GlobalEpochs {
    /// Captures the current global epochs, returning `None` if a tile or shadow snapshot
    /// publish is mid-flight.
    #[inline]
    pub(crate) fn now() -> Option<Self> {
        let tiles_gen = crate::phys::vram_tiles::generation();
        if tiles_gen & 1 != 0 {
            return None;
        }
        let shadow_seq = crate::phys::vram_shadow::pub_seq();
        if shadow_seq != crate::phys::vram_shadow::pub_done_seq() {
            return None;
        }
        let (mirrors_gen, imports_gen) = crate::resource::tables_generation();
        Some(Self {
            tiles_gen,
            shadow_seq,
            frame: crate::frame::current(),
            meaning_gen: table_cache::meaning_generation(),
            mirrors_gen,
            imports_gen,
        })
    }

    /// Like [`now`], also returning `None` if a pending compute pipeline bound in the current frame.
    #[inline]
    pub(crate) fn now_for_hooks() -> Option<Self> {
        let ep = Self::now()?;
        if PENDING_FRAME.load(Acquire) == ep.frame {
            return None;
        }
        Some(ep)
    }
}

/// Per-list monotonic token tied to a unique `ListMeta` instance (never ABA-recycled).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MemoToken {
    pub meta_id: u64,
    pub pipeline_ver: u64,
    pub root_ver: u64,
    pub compute_ready: bool,
}

#[derive(Clone, Copy, Default)]
struct TableSnap {
    addr: u64,
    write_gen: u32,
}

#[derive(Clone, Copy, Default)]
struct TableSet {
    items: [TableSnap; MAX_TABLES],
    len: u8,
}

impl TableSet {
    #[inline]
    fn unchanged(&self) -> bool {
        let n = usize::from(self.len);
        for t in &self.items[..n] {
            if write_gen::write_gen_for(t.addr, TABLE_SPAN_BYTES) != t.write_gen {
                return false;
            }
        }
        true
    }
}

/// Captures `list`'s bound compute root tables and their current `write_gen` digests.
/// Returns `None` if the list has more than [`MAX_TABLES`] descriptor tables.
#[inline]
fn capture_tables(list: usize) -> Option<(Arc<ListMeta>, MemoToken, TableSet)> {
    super::roots::capture_compute_memo_state(list, |addrs| {
        if addrs.len() > MAX_TABLES {
            return None;
        }
        let mut set = TableSet::default();
        for (i, &addr) in addrs.iter().enumerate() {
            set.items[i] = TableSnap {
                addr,
                write_gen: write_gen::write_gen_for(addr, TABLE_SPAN_BYTES),
            };
        }
        set.len = addrs.len() as u8;
        Some(set)
    })
}

struct HooksEntry {
    list: usize,
    meta: Arc<ListMeta>,
    token: MemoToken,
    epochs: GlobalEpochs,
    tables: TableSet,
}

struct HintEntry {
    list: usize,
    meta: Arc<ListMeta>,
    token: MemoToken,
    bound_ver: u64,
    mode: u8,
    epochs: GlobalEpochs,
    tables: TableSet,
    access: Option<Access>,
    /// Populated only when `HINT_ENABLED` full write-set memoization is active.
    writes: Option<(WriteSet, HintStat)>,
}

/// Counter kind to replay on a full `HINT_ENABLED` memo hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HintStat {
    None,
    Known,
    HeapBounded,
    HeapUnknown,
    UnresolvedBounded,
    UnresolvedUnknown,
}

thread_local! {
    static HOOKS_MEMO: RefCell<Option<HooksEntry>> = const { RefCell::new(None) };
    static HINT_MEMO: RefCell<Option<HintEntry>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HookProbe {
    Hit,
    MissVer,
    MissEpoch,
}

/// Attempts a zero-lock memo hit for `compute_hooks::run(list, _)`.
/// Caller must verify no audit/placement/skin/devmem/ledger/shadow-audit hook is active.
#[inline]
pub(crate) fn probe_hooks(list: usize) -> Option<(GlobalEpochs, HookProbe)> {
    let Some(epochs) = GlobalEpochs::now_for_hooks() else {
        MISS_EPOCH.add(1);
        return None;
    };
    let probe = HOOKS_MEMO.with_borrow(|slot| {
        let Some(e) = slot.as_ref() else {
            return HookProbe::MissEpoch;
        };
        if e.list != list || e.epochs != epochs {
            return HookProbe::MissEpoch;
        }
        let cur = e.meta.memo_token();
        if cur != e.token || !cur.compute_ready {
            return HookProbe::MissVer;
        }
        if !e.tables.unchanged() {
            return HookProbe::MissEpoch;
        }
        HookProbe::Hit
    });
    match probe {
        HookProbe::Hit => {
            HITS.add(1);
            SAVED_WALKS.add(1);
        }
        HookProbe::MissVer => MISS_VER.add(1),
        HookProbe::MissEpoch => MISS_EPOCH.add(1),
    }
    Some((epochs, probe))
}

/// Opaque snapshot captured before running `taint::on_dispatch` on a hooks memo miss.
pub(crate) struct HooksMiss(Arc<ListMeta>, MemoToken, TableSet);

/// Opaque snapshot captured before resolving a `dispatch_hint` miss.
pub(crate) struct HintMiss(GlobalEpochs, Arc<ListMeta>, MemoToken, TableSet);

/// Captures `(meta, token, tables)` right BEFORE running `taint::on_dispatch(list)` on a miss.
#[inline]
pub(crate) fn begin_hooks_miss(list: usize) -> Option<HooksMiss> {
    let (meta, token, tables) = capture_tables(list)?;
    token.compute_ready.then_some(HooksMiss(meta, token, tables))
}

/// Commits the miss snapshot if neither `token`, `epochs`, nor table `write_gen` moved during
/// `taint::on_dispatch(list)` (e.g. a tile demotion calling `refresh_compute_roots` rejects it).
#[inline]
pub(crate) fn finish_hooks_miss(list: usize, epochs: GlobalEpochs, before: Option<HooksMiss>) {
    let Some(HooksMiss(meta, token, tables)) = before else {
        return;
    };
    if GlobalEpochs::now_for_hooks() != Some(epochs) {
        return;
    }
    if meta.memo_token() != token || !tables.unchanged() {
        return;
    }
    HOOKS_MEMO.with_borrow_mut(|slot| {
        *slot = Some(HooksEntry { list, meta, token, epochs, tables });
    });
}

/// Looks up a memoized lean `Option<Access>` for `dispatch_hint::hint_v2` / `hint_run_v2`.
#[inline]
pub(crate) fn probe_hint_access(
    list: usize,
    bound_ver: u64,
    mode: u8,
) -> Option<Option<Access>> {
    let epochs = GlobalEpochs::now()?;
    let hit = HINT_MEMO.with_borrow(|slot| {
        let e = slot.as_ref()?;
        if e.list != list
            || e.bound_ver != bound_ver
            || e.mode != mode
            || e.epochs != epochs
            || e.meta.memo_token() != e.token
            || !e.tables.unchanged()
        {
            return None;
        }
        Some(e.access.clone())
    })?;
    HINT_HITS.add(1);
    Some(hit)
}

/// Looks up a memoized full `(WriteSet, HintStat, Option<Access>)` for `dispatch_hint::hint`.
#[inline]
pub(crate) fn probe_hint_full(
    list: usize,
    bound_ver: u64,
    mode: u8,
) -> Option<(WriteSet, HintStat, Option<Access>)> {
    let epochs = GlobalEpochs::now()?;
    let hit = HINT_MEMO.with_borrow(|slot| {
        let e = slot.as_ref()?;
        if e.list != list
            || e.bound_ver != bound_ver
            || e.mode != mode
            || e.epochs != epochs
            || e.meta.memo_token() != e.token
            || !e.tables.unchanged()
        {
            return None;
        }
        let (ws, stat) = e.writes.as_ref()?;
        Some((ws.clone(), *stat, e.access.clone()))
    })?;
    HINT_HITS.add(1);
    Some(hit)
}

/// Captures `(meta, token, tables, epochs)` before resolving a `dispatch_hint` miss.
#[inline]
pub(crate) fn begin_hint_miss(list: usize) -> Option<HintMiss> {
    let epochs = GlobalEpochs::now()?;
    let (meta, token, tables) = capture_tables(list)?;
    Some(HintMiss(epochs, meta, token, tables))
}

/// Stores a resolved lean `Option<Access>` in `HINT_MEMO` if nothing invalidated mid-resolve.
#[inline]
pub(crate) fn store_hint_access(
    list: usize,
    bound_ver: u64,
    bound_ver_after: u64,
    mode: u8,
    before: Option<HintMiss>,
    access: &Option<Access>,
) {
    if bound_ver != bound_ver_after {
        return;
    }
    let Some(HintMiss(epochs, meta, token, tables)) = before else {
        return;
    };
    if GlobalEpochs::now() != Some(epochs) || meta.memo_token() != token || !tables.unchanged() {
        return;
    }
    HINT_MEMO.with_borrow_mut(|slot| {
        *slot = Some(HintEntry {
            list,
            meta,
            token,
            bound_ver,
            mode,
            epochs,
            tables,
            access: access.clone(),
            writes: None,
        });
    });
}

/// Stores a resolved full `(WriteSet, HintStat, Option<Access>)` in `HINT_MEMO`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn store_hint_full(
    list: usize,
    bound_ver: u64,
    bound_ver_after: u64,
    mode: u8,
    before: Option<HintMiss>,
    writes: &WriteSet,
    stat: HintStat,
    access: &Option<Access>,
) {
    if bound_ver != bound_ver_after {
        return;
    }
    let Some(HintMiss(epochs, meta, token, tables)) = before else {
        return;
    };
    if GlobalEpochs::now() != Some(epochs) || meta.memo_token() != token || !tables.unchanged() {
        return;
    }
    HINT_MEMO.with_borrow_mut(|slot| {
        *slot = Some(HintEntry {
            list,
            meta,
            token,
            bound_ver,
            mode,
            epochs,
            tables,
            access: access.clone(),
            writes: Some((writes.clone(), stat)),
        });
    });
}

/// Clears TLS memo slots (tests and benches).
#[cfg(test)]
pub(crate) fn clear_caches_for_test() {
    HOOKS_MEMO.with_borrow_mut(|s| *s = None);
    HINT_MEMO.with_borrow_mut(|s| *s = None);
}

/// Resets `PENDING_FRAME` so isolated unit tests can start clean.
#[cfg(test)]
pub(crate) fn clear_pending_frame_for_test() {
    PENDING_FRAME.store(u64::MAX, Release);
}

/// Test/bench counter snapshot: `(hit, miss_ver, miss_epoch, hint_hit, saved_walks)`.
#[cfg(test)]
pub(crate) fn counters_for_test() -> (u64, u64, u64, u64, u64) {
    (
        HITS.get(),
        MISS_VER.get(),
        MISS_EPOCH.get(),
        HINT_HITS.get(),
        SAVED_WALKS.get(),
    )
}

/// Test/bench override: `Some(true)` = ON, `Some(false)` = OFF, `None` = env.
#[cfg(test)]
pub(crate) fn force_for_test(on: Option<bool>) {
    COUNTERS_ONCE.call_once(|| crate::counters::register_provider(fields));
    TEST_FORCE.store(
        match on {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        },
        Relaxed,
    );
}

#[cfg(test)]
#[path = "hooks_memo_v3_tests.rs"]
mod tests;
