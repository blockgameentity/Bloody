//! The "last constants set anywhere" view, without the one process-wide mutex
//! (`VICTORY_LAST_CONSTANTS_SHARDED`, default on, `=0` = `store::LAST_CONSTANTS`).
//!
//! Every `Set*Root32BitConstants` of the five Subrender job threads upserted its slot into one
//! `Mutex<[ConstantList; 2]>`: 44 ns a call on one thread, 822 ns with five (`bench_root_constants_threads`),
//! while the only readers are the submission's `publish` (~31 a frame). Here each thread writes its own table
//! (an uncontended lock) and stamps the write with a number from one counter; a reader merges the
//! tables: per slot the value with the highest stamp (the one the shared table held, last writer wins), in the
//! order the slots were first set anywhere (the lowest first stamp), which is the order they pack in a slice.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use smallvec::SmallVec;

use super::store::{ConstantList, ConstantSlot, ConstantSnapshot, snapshot_constants, Root, SLOTS};

/// Whether the sharded view is on (`VICTORY_LAST_CONSTANTS_SHARDED=0` is the old shared table).
#[inline]
pub(super) fn enabled() -> bool {
    use std::sync::atomic::AtomicU8;
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_LAST_CONSTANTS_SHARDED").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

struct Entry {
    slot: u8,
    /// The stamp of this table's first write of the slot.
    first: u64,
    /// The stamp of its latest one.
    at: u64,
    value: ConstantSlot,
}

/// One thread's writes: `[graphics, compute]`.
pub(super) struct Table(Mutex<Inner>);

struct Inner {
    lists: [SmallVec<[Entry; 8]>; 2],
    /// The latest stamp this table gave.
    last: u64,
}

#[derive(Default)]
pub(super) struct Registry {
    stamp: AtomicU64,
    tables: Mutex<Vec<Arc<Table>>>,
}

impl Registry {
    /// A number that grows with time across threads: the cycle counter where there is one (an
    /// invariant TSC is the same clock on every core), else one shared counter. Writers of one slot
    /// within a few cycles of each other have no true order either: the shared table's was the lock race.
    fn next_stamp(&self) -> u64 {
        #[cfg(target_arch = "x86_64")]
        {
            let _ = &self.stamp;
            // SAFETY: reads the time-stamp counter; no memory is touched.
            unsafe { core::arch::x86_64::_rdtsc() }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            self.stamp.fetch_add(1, Relaxed)
        }
    }

    pub(super) fn new_table(&self) -> Arc<Table> {
        let t = Arc::new(Table(Mutex::new(Inner { lists: [SmallVec::new(), SmallVec::new()], last: 0 })));
        self.tables.lock().push(t.clone());
        t
    }

    /// Upserts `slot`'s constants at `w` in `table` (the calling thread's), copying only active
    /// words and skipping the write when the value is unchanged.
    pub(super) fn set_slice(&self, table: &Table, w: usize, slot: u8, words: &[u32]) {
        let len = words.len().min(super::store::MAX_CONSTANTS);
        let len_u8 = len as u8;
        let mut t = table.0.lock();
        // Never behind this table's own latest stamp, so one thread's sequence reads back exactly.
        let at = self.next_stamp().max(t.last + 1);
        t.last = at;
        let list = &mut t.lists[w];
        match list.iter_mut().find(|e| e.slot == slot) {
            Some(e) => {
                e.at = at;
                let old_len = usize::from(e.value.1).min(super::store::MAX_CONSTANTS);
                if old_len == len && e.value.0[..len] == words[..len] {
                    return;
                }
                e.value.0[..len].copy_from_slice(&words[..len]);
                if len < old_len {
                    e.value.0[len..old_len].fill(0);
                }
                e.value.1 = len_u8;
            }
            None => {
                let mut value = ([0u32; super::store::MAX_CONSTANTS], len_u8);
                value.0[..len].copy_from_slice(&words[..len]);
                list.push(Entry { slot, first: at, at, value });
            }
        }
    }

    /// Upserts `slot`'s constants at `w` in `table` (the calling thread's).
    pub(super) fn set(&self, table: &Table, w: usize, slot: u8, value: &ConstantSlot) {
        let len = usize::from(value.1).min(super::store::MAX_CONSTANTS);
        self.set_slice(table, w, slot, &value.0[..len]);
    }

    /// The last-set constants at `w` that `roots` still names as constants (see `store::last_constants`).
    pub(super) fn snapshot(&self, w: usize, roots: &[Root; SLOTS]) -> ConstantSnapshot {
        // Per slot: (first stamp anywhere, latest stamp, its value).
        let mut merged: SmallVec<[(u64, u64, u8, ConstantSlot); 8]> = SmallVec::new();
        for table in self.tables.lock().iter() {
            for e in table.0.lock().lists[w].iter() {
                match merged.iter_mut().find(|m| m.2 == e.slot) {
                    Some(m) => {
                        m.0 = m.0.min(e.first);
                        if e.at > m.1 {
                            (m.1, m.3) = (e.at, e.value);
                        }
                    }
                    None => merged.push((e.first, e.at, e.slot, e.value)),
                }
            }
        }
        merged.sort_unstable_by_key(|m| m.0);
        let mut out = ConstantSnapshot::new();
        for &(_, _, slot, ref slot_buf) in &merged {
            let len = usize::from(slot_buf.1).min(super::store::MAX_CONSTANTS);
            if roots[usize::from(slot)] == Root::Constants && len > 0 {
                out.push(u32::from(slot), &slot_buf.0[..len]);
            }
        }
        out
    }
}

pub(super) static REGISTRY: std::sync::LazyLock<Registry> = std::sync::LazyLock::new(Registry::default);

thread_local! {
    static MINE: Arc<Table> = REGISTRY.new_table();
}

pub(super) fn set_slice(w: usize, slot: u8, words: &[u32]) {
    MINE.with(|t| REGISTRY.set_slice(t, w, slot, words));
}

#[allow(dead_code)]
pub(super) fn set(w: usize, slot: u8, value: &ConstantSlot) {
    MINE.with(|t| REGISTRY.set(t, w, slot, value));
}

pub(super) fn snapshot_last(w: usize, roots: &[Root; SLOTS]) -> ConstantSnapshot {
    REGISTRY.snapshot(w, roots)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::list::roots::store::MAX_CONSTANTS;

    /// The old shared table, as `store::set_last_constants` kept it.
    #[derive(Default)]
    struct Shared([ConstantList; 2]);
    impl Shared {
        fn set(&mut self, w: usize, slot: u8, value: ConstantSlot) {
            match self.0[w].iter_mut().find(|(s, _)| *s == slot) {
                Some((_, v)) => *v = value,
                None => self.0[w].push((slot, value)),
            }
        }
    }

    fn rng(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// Writes from five emulated threads in one interleaving give the shared table's answer: same
    /// values, same first-set order, for random root signatures.
    #[test]
    fn the_merged_tables_answer_like_the_shared_one() {
        for seed in [3u64, 11, 5150, 987_654_321] {
            let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let reg = Registry::default();
            let tables: Vec<_> = (0..5).map(|_| reg.new_table()).collect();
            let mut old = Shared::default();
            for step in 0..4000u32 {
                let (t, w, slot) = (rng(&mut s) as usize % 5, rng(&mut s) as usize % 2, (rng(&mut s) % 12) as u8);
                let mut value = ([0u32; MAX_CONSTANTS], (1 + rng(&mut s) % 8) as u8);
                for v in &mut value.0[..8] {
                    *v = (rng(&mut s) % 4) as u32;
                }
                reg.set(&tables[t], w, slot, &value);
                old.set(w, slot, value);
                if step % 7 == 0 {
                    let mut roots = [Root::None; SLOTS];
                    for r in roots.iter_mut().take(12) {
                        *r = if rng(&mut s) % 4 == 0 { Root::None } else { Root::Constants };
                    }
                    for w in 0..2 {
                        assert_eq!(
                            reg.snapshot(w, &roots),
                            snapshot_constants(&old.0[w], &roots),
                            "seed {seed} step {step} w {w}"
                        );
                    }
                }
            }
        }
    }
}
