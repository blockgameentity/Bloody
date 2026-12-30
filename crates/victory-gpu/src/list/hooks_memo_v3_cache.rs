//! 16-entry LRU TLS caches and fine-grained counters for `hooks_memo_v3`.
//!
//! Interleaving between command lists or shader binds thrashed the legacy 1-entry
//! TLS slot (`r200-w11-rt-warm`: `hit = 168,452`, `miss_ver = 763,587`, `miss_epoch = 67,590`).
//! This module keeps up to [`CACHE_ENTRIES`] live entries per thread (one slot per
//! command list in `HooksCache`, and per `(list, mode)` in `HintCache`), checks the MRU
//! slot first for single-branch consecutive hits, and scopes `meaning_gen` bumps via
//! `table_cache::meaning_untouched` so unrelated import/heap churn does not evict entries.

use std::sync::Arc;

use victory_vulkan::barrier_ranges::Access;
use victory_vulkan::indirect_clamp::precise::WriteSet;

use super::super::roots::store::ListMeta;
use super::super::{table_cache, write_gen};
use super::{GlobalEpochs, HintStat, HookProbe, MAX_TABLES, MemoToken, TABLE_SPAN_BYTES};
use crate::sharded::Sharded;

pub(super) const CACHE_ENTRIES: usize = 16;

pub(super) static HITS: Sharded = Sharded::new();
pub(super) static MISS_VER: Sharded = Sharded::new();
pub(super) static MISS_EPOCH: Sharded = Sharded::new();
pub(super) static HINT_HITS: Sharded = Sharded::new();
pub(super) static SAVED_WALKS: Sharded = Sharded::new();

// Breakdown counters (zero cost on hits; diagnose remaining misses on live runs).
pub(super) static MISS_LIST: Sharded = Sharded::new();
pub(super) static MISS_VER_PVER: Sharded = Sharded::new();
pub(super) static MISS_VER_RVER: Sharded = Sharded::new();
pub(super) static MISS_VER_READY: Sharded = Sharded::new();
pub(super) static MISS_EPOCH_TILES: Sharded = Sharded::new();
pub(super) static MISS_EPOCH_SHADOW: Sharded = Sharded::new();
pub(super) static MISS_EPOCH_FRAME: Sharded = Sharded::new();
pub(super) static MISS_EPOCH_MEANING: Sharded = Sharded::new();
pub(super) static MISS_EPOCH_TABLES: Sharded = Sharded::new();
pub(super) static MISS_EPOCH_IMPORTS: Sharded = Sharded::new();
pub(super) static SAVED_MEANING_SCOPE: Sharded = Sharded::new();
pub(super) static SAVED_MULTI_SLOT: Sharded = Sharded::new();
pub(super) static HINT_MISSES: Sharded = Sharded::new();
pub(super) static HINT_SAVED_MULTI_SLOT: Sharded = Sharded::new();
pub(super) static HINT_SAVED_MEANING_SCOPE: Sharded = Sharded::new();
pub(super) static HINT_MISS_LIST: Sharded = Sharded::new();
pub(super) static HINT_MISS_BOUND: Sharded = Sharded::new();
pub(super) static HINT_MISS_PVER: Sharded = Sharded::new();
pub(super) static HINT_MISS_RVER: Sharded = Sharded::new();
pub(super) static HINT_MISS_READY: Sharded = Sharded::new();
pub(super) static HINT_MISS_TABLES: Sharded = Sharded::new();
pub(super) static HINT_MISS_MEANING: Sharded = Sharded::new();
pub(super) static HINT_MISS_EPOCH_OTHER: Sharded = Sharded::new();
pub(super) static HINT_MISS_FLIGHT: Sharded = Sharded::new();
pub(super) static STORE_SKIP_MAX_TABLES: Sharded = Sharded::new();

pub(super) fn push_fields(out: &mut Vec<(String, u64)>) {
    for (name, c) in [
        ("hooks_memo_v3.hit", &HITS),
        ("hooks_memo_v3.miss_ver", &MISS_VER),
        ("hooks_memo_v3.miss_epoch", &MISS_EPOCH),
        ("hooks_memo_v3.hint_hit", &HINT_HITS),
        ("hooks_memo_v3.saved_walks", &SAVED_WALKS),
        ("hooks_memo_v3.miss_list", &MISS_LIST),
        ("hooks_memo_v3.miss_ver_pver", &MISS_VER_PVER),
        ("hooks_memo_v3.miss_ver_rver", &MISS_VER_RVER),
        ("hooks_memo_v3.miss_ver_ready", &MISS_VER_READY),
        ("hooks_memo_v3.miss_epoch_tiles", &MISS_EPOCH_TILES),
        ("hooks_memo_v3.miss_epoch_shadow", &MISS_EPOCH_SHADOW),
        ("hooks_memo_v3.miss_epoch_frame", &MISS_EPOCH_FRAME),
        ("hooks_memo_v3.miss_epoch_meaning", &MISS_EPOCH_MEANING),
        ("hooks_memo_v3.miss_epoch_tables", &MISS_EPOCH_TABLES),
        ("hooks_memo_v3.miss_epoch_imports", &MISS_EPOCH_IMPORTS),
        ("hooks_memo_v3.saved_by_meaning_scope", &SAVED_MEANING_SCOPE),
        ("hooks_memo_v3.saved_by_multi_slot", &SAVED_MULTI_SLOT),
        ("hooks_memo_v3.hint_miss", &HINT_MISSES),
        ("hooks_memo_v3.hint_saved_by_multi_slot", &HINT_SAVED_MULTI_SLOT),
        ("hooks_memo_v3.hint_saved_by_meaning_scope", &HINT_SAVED_MEANING_SCOPE),
        ("hooks_memo_v3.hint_miss_list", &HINT_MISS_LIST),
        ("hooks_memo_v3.hint_miss_bound", &HINT_MISS_BOUND),
        ("hooks_memo_v3.hint_miss_pver", &HINT_MISS_PVER),
        ("hooks_memo_v3.hint_miss_rver", &HINT_MISS_RVER),
        ("hooks_memo_v3.hint_miss_ready", &HINT_MISS_READY),
        ("hooks_memo_v3.hint_miss_tables", &HINT_MISS_TABLES),
        ("hooks_memo_v3.hint_miss_meaning", &HINT_MISS_MEANING),
        ("hooks_memo_v3.hint_miss_epoch_other", &HINT_MISS_EPOCH_OTHER),
        ("hooks_memo_v3.hint_miss_flight", &HINT_MISS_FLIGHT),
        ("hooks_memo_v3.store_skip_max_tables", &STORE_SKIP_MAX_TABLES),
    ] {
        out.push((name.to_owned(), c.get()));
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct TableSnap {
    pub(super) addr: u64,
    pub(super) write_gen: u32,
}

#[derive(Clone, Copy, Default)]
pub(super) struct TableSet {
    pub(super) items: [TableSnap; MAX_TABLES],
    pub(super) len: u8,
}

impl TableSet {
    #[inline]
    pub(super) fn unchanged(&self) -> bool {
        let n = usize::from(self.len);
        for t in &self.items[..n] {
            if write_gen::write_gen_for(t.addr, TABLE_SPAN_BYTES) != t.write_gen {
                return false;
            }
        }
        true
    }

    /// Returns `true` iff no `MEANING_LOG` event since `since` overlaps any bound table
    /// (for zero-table dispatches, only a global `(0, u64::MAX)` invalidation or log wrap fails).
    #[inline]
    pub(super) fn meaning_untouched(&self, since: u64) -> bool {
        let n = usize::from(self.len);
        if n == 0 {
            return table_cache::meaning_untouched(0, 1, since);
        }
        for t in &self.items[..n] {
            if !table_cache::meaning_untouched(t.addr, TABLE_SPAN_BYTES, since) {
                return false;
            }
        }
        true
    }
}

/// Checks global non-`meaning_gen` epochs against `cached`.
/// Returns `Ok(())` when all match, or `Err(counter)` naming the first mismatch.
#[inline]
fn check_fixed_epochs(cached: &GlobalEpochs, now: &GlobalEpochs) -> Result<(), &'static Sharded> {
    if cached.frame != now.frame {
        return Err(&MISS_EPOCH_FRAME);
    }
    if cached.tiles_gen != now.tiles_gen {
        return Err(&MISS_EPOCH_TILES);
    }
    if cached.shadow_seq != now.shadow_seq {
        return Err(&MISS_EPOCH_SHADOW);
    }
    if cached.mirrors_gen != now.mirrors_gen || cached.imports_gen != now.imports_gen {
        return Err(&MISS_EPOCH_IMPORTS);
    }
    Ok(())
}

/// Checks `meaning_gen`, advancing `cached.meaning_gen` in-place when address-scoped proof holds.
#[inline]
fn check_meaning_scoped(
    cached: &mut GlobalEpochs,
    now_meaning: u64,
    tables: &TableSet,
    saved_counter: &Sharded,
) -> bool {
    if cached.meaning_gen == now_meaning {
        return true;
    }
    if tables.meaning_untouched(cached.meaning_gen) {
        cached.meaning_gen = now_meaning;
        saved_counter.add(1);
        return true;
    }
    false
}

pub(super) struct HooksEntry {
    pub(super) stamp: u64,
    pub(super) list: usize,
    pub(super) meta: Arc<ListMeta>,
    pub(super) token: MemoToken,
    pub(super) epochs: GlobalEpochs,
    pub(super) tables: TableSet,
}

pub(super) struct HooksCache {
    entries: [Option<HooksEntry>; CACHE_ENTRIES],
    clock: u64,
    mru: u8,
}

impl HooksCache {
    pub(super) fn new() -> Self {
        Self { entries: [const { None }; CACHE_ENTRIES], clock: 0, mru: 0 }
    }

    #[inline]
    fn find_slot(&self, list: usize) -> Option<usize> {
        let mru = usize::from(self.mru);
        if let Some(e) = self.entries[mru].as_ref()
            && e.list == list
        {
            return Some(mru);
        }
        for (i, slot) in self.entries.iter().enumerate() {
            if i == mru {
                continue;
            }
            if let Some(e) = slot.as_ref()
                && e.list == list
            {
                return Some(i);
            }
        }
        None
    }

    #[inline]
    pub(super) fn probe(&mut self, list: usize, epochs: GlobalEpochs) -> HookProbe {
        let Some(idx) = self.find_slot(list) else {
            MISS_LIST.add(1);
            return HookProbe::MissEpoch;
        };
        let e = self.entries[idx].as_mut().expect("found slot");
        if let Err(reason) = check_fixed_epochs(&e.epochs, &epochs) {
            reason.add(1);
            return HookProbe::MissEpoch;
        }
        let cur = e.meta.memo_token();
        if !cur.compute_ready {
            MISS_VER_READY.add(1);
            return HookProbe::MissVer;
        }
        if cur != e.token {
            if cur.pipeline_ver != e.token.pipeline_ver {
                MISS_VER_PVER.add(1);
            } else {
                MISS_VER_RVER.add(1);
            }
            return HookProbe::MissVer;
        }
        if !e.tables.unchanged() {
            MISS_EPOCH_TABLES.add(1);
            return HookProbe::MissEpoch;
        }
        if !check_meaning_scoped(&mut e.epochs, epochs.meaning_gen, &e.tables, &SAVED_MEANING_SCOPE) {
            MISS_EPOCH_MEANING.add(1);
            return HookProbe::MissEpoch;
        }
        self.clock = self.clock.wrapping_add(1);
        e.stamp = self.clock;
        if idx != usize::from(self.mru) {
            SAVED_MULTI_SLOT.add(1);
            self.mru = idx as u8;
        }
        HookProbe::Hit
    }

    #[inline]
    pub(super) fn insert(&mut self, mut entry: HooksEntry) {
        self.clock = self.clock.wrapping_add(1);
        entry.stamp = self.clock;
        let idx = if let Some(existing) = self.find_slot(entry.list) {
            existing
        } else if let Some(empty) = self.entries.iter().position(Option::is_none) {
            empty
        } else {
            self.entries
                .iter()
                .enumerate()
                .min_by_key(|(_, slot)| slot.as_ref().map_or(0, |e| e.stamp))
                .map_or(0, |(i, _)| i)
        };
        self.entries[idx] = Some(entry);
        self.mru = idx as u8;
    }
}

pub(super) struct HintEntry {
    pub(super) stamp: u64,
    pub(super) list: usize,
    pub(super) mode: u8,
    pub(super) meta: Arc<ListMeta>,
    pub(super) token: MemoToken,
    pub(super) bound_ver: u64,
    pub(super) epochs: GlobalEpochs,
    pub(super) tables: TableSet,
    pub(super) access: Option<Access>,
    /// Populated only when `HINT_ENABLED` full write-set memoization is active.
    pub(super) writes: Option<(WriteSet, HintStat)>,
}

pub(super) struct HintCache {
    entries: [Option<HintEntry>; CACHE_ENTRIES],
    clock: u64,
    mru: u8,
}

impl HintCache {
    pub(super) fn new() -> Self {
        Self { entries: [const { None }; CACHE_ENTRIES], clock: 0, mru: 0 }
    }

    #[inline]
    fn find_slot(&self, list: usize, mode: u8) -> Option<usize> {
        let mru = usize::from(self.mru);
        if let Some(e) = self.entries[mru].as_ref()
            && e.list == list
            && e.mode == mode
        {
            return Some(mru);
        }
        for (i, slot) in self.entries.iter().enumerate() {
            if i == mru {
                continue;
            }
            if let Some(e) = slot.as_ref()
                && e.list == list
                && e.mode == mode
            {
                return Some(i);
            }
        }
        None
    }

    #[inline]
    fn probe_entry(
        &mut self,
        list: usize,
        bound_ver: u64,
        mode: u8,
        epochs: GlobalEpochs,
    ) -> Option<&HintEntry> {
        let Some(idx) = self.find_slot(list, mode) else {
            HINT_MISS_LIST.add(1);
            return None;
        };
        let e = self.entries[idx].as_mut()?;
        if e.bound_ver != bound_ver {
            HINT_MISS_BOUND.add(1);
            return None;
        }
        if check_fixed_epochs(&e.epochs, &epochs).is_err() {
            HINT_MISS_EPOCH_OTHER.add(1);
            return None;
        }
        let cur = e.meta.memo_token();
        if cur != e.token {
            if cur.compute_ready != e.token.compute_ready {
                HINT_MISS_READY.add(1);
            } else if cur.pipeline_ver != e.token.pipeline_ver {
                HINT_MISS_PVER.add(1);
            } else {
                HINT_MISS_RVER.add(1);
            }
            return None;
        }
        if !e.tables.unchanged() {
            HINT_MISS_TABLES.add(1);
            return None;
        }
        if !check_meaning_scoped(&mut e.epochs, epochs.meaning_gen, &e.tables, &HINT_SAVED_MEANING_SCOPE) {
            HINT_MISS_MEANING.add(1);
            return None;
        }
        self.clock = self.clock.wrapping_add(1);
        e.stamp = self.clock;
        if idx != usize::from(self.mru) {
            HINT_SAVED_MULTI_SLOT.add(1);
            self.mru = idx as u8;
        }
        self.entries[idx].as_ref()
    }

    #[inline]
    pub(super) fn probe_access(
        &mut self,
        list: usize,
        bound_ver: u64,
        mode: u8,
        epochs: GlobalEpochs,
    ) -> Option<Option<Access>> {
        self.probe_entry(list, bound_ver, mode, epochs).map(|e| e.access.clone())
    }

    #[inline]
    pub(super) fn probe_full(
        &mut self,
        list: usize,
        bound_ver: u64,
        mode: u8,
        epochs: GlobalEpochs,
    ) -> Option<(WriteSet, HintStat, Option<Access>)> {
        let e = self.probe_entry(list, bound_ver, mode, epochs)?;
        let (ws, stat) = e.writes.as_ref()?;
        Some((ws.clone(), *stat, e.access.clone()))
    }

    #[inline]
    pub(super) fn insert(&mut self, mut entry: HintEntry) {
        self.clock = self.clock.wrapping_add(1);
        entry.stamp = self.clock;
        let idx = if let Some(existing) = self.find_slot(entry.list, entry.mode) {
            existing
        } else if let Some(empty) = self.entries.iter().position(Option::is_none) {
            empty
        } else {
            self.entries
                .iter()
                .enumerate()
                .min_by_key(|(_, slot)| slot.as_ref().map_or(0, |e| e.stamp))
                .map_or(0, |(i, _)| i)
        };
        self.entries[idx] = Some(entry);
        self.mru = idx as u8;
    }
}