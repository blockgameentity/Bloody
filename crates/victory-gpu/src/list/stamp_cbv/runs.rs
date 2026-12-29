//! The keys of a scan, the run cache and its tallies.

use super::*;

/// What a run's answers hold under: all of it unchanged since the run was found.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Keys {
    /// Mirror table generation plus the import retire generation (`stamp_memo::gens_now`).
    pub(super) gens: u64,
    pub(super) imports: u64,
    pub(super) tiles_gen: u64,
    /// Bit 0: `tiles_on`, bit 1: `live`.
    pub(super) flags: u8,
}

impl Keys {
    #[inline]
    pub(super) fn tiles_on(self) -> bool {
        self.flags & KEY_TILES_ON != 0
    }

    /// `None` while a tile map is being published or a coherence observer wants every stamp (the old path).
    #[inline]
    pub(super) fn now() -> Option<Keys> {
        if crate::phys::vram_tiles::coherent::observing() {
            return None;
        }
        let tiles_on = crate::phys::vram_tiles::enabled();
        let tiles_gen = if tiles_on { crate::phys::vram_tiles::generation() } else { 0 };
        if tiles_gen & 1 != 0 {
            return None;
        }
        let (_, imports) = crate::resource::tables_generation();
        let mut flags = 0;
        if tiles_on {
            flags |= KEY_TILES_ON;
            if crate::phys::vram_tiles::live() {
                flags |= KEY_LIVE;
            }
        }
        Some(Keys { gens: stamp_memo::gens_now(), imports, tiles_gen, flags })
    }
}

pub(super) const SCAN_OUTSIDE: u8 = 0;
pub(super) const SCAN_EMPTY: u8 = 1;
pub(super) const SCAN_VALID: u8 = 2;

const EMPTY_KEYS: Keys = Keys { gens: 0, imports: 0, tiles_gen: 0, flags: 0 };

pub(super) struct ScanCache {
    pub(super) state: Cell<u8>,
    pub(super) since: Cell<u64>,
    pub(super) keys: Cell<Keys>,
}

impl ScanCache {
    pub(super) const fn new() -> Self {
        Self { state: Cell::new(SCAN_OUTSIDE), since: Cell::new(0), keys: Cell::new(EMPTY_KEYS) }
    }
}

thread_local! {
    pub(super) static SCAN_CACHE: ScanCache = const { ScanCache::new() };
}

/// Scopes a cached `(since, Keys)` snapshot for the duration of a single root-table scan.
/// Avoids copying 48-byte `Keys` on enter/drop in the common non-nested case.
pub(in crate::list) struct ScanGuard {
    pub(super) prev_state: u8,
    pub(super) prev_since: u64,
    pub(super) prev_keys: Keys,
}

impl ScanGuard {
    #[inline]
    pub(in crate::list) fn enter() -> Self {
        SCAN_CACHE.with(|c| {
            let prev_state = c.state.get();
            c.state.set(SCAN_EMPTY);
            if prev_state == SCAN_VALID {
                Self { prev_state, prev_since: c.since.get(), prev_keys: c.keys.get() }
            } else {
                Self { prev_state, prev_since: 0, prev_keys: EMPTY_KEYS }
            }
        })
    }
}

impl Drop for ScanGuard {
    #[inline]
    fn drop(&mut self) {
        let prev_state = self.prev_state;
        let prev_since = self.prev_since;
        let prev_keys = self.prev_keys;
        SCAN_CACHE.with(|c| {
            if prev_state == SCAN_VALID {
                c.since.set(prev_since);
                c.keys.set(prev_keys);
            }
            c.state.set(prev_state);
        });
    }
}

/// Invalidates the cached table-scan `(since, Keys)` after a slow path that may mutate imports,
/// mirrors, or tile state.
#[inline]
pub(in crate::list) fn invalidate_scan_keys() {
    SCAN_CACHE.with(|c| {
        if c.state.get() == SCAN_VALID {
            c.state.set(SCAN_EMPTY);
        }
    });
}

#[inline]
pub(super) fn scan_keys_and_epoch() -> Option<(Keys, u64)> {
    SCAN_CACHE.with(|c| match c.state.get() {
        SCAN_VALID => Some((c.keys.get(), c.since.get())),
        SCAN_EMPTY => {
            let since = super::super::stamp_index::epoch();
            let k = Keys::now()?;
            c.keys.set(k);
            c.since.set(since);
            c.state.set(SCAN_VALID);
            Some((k, since))
        }
        _ => {
            let since = super::super::stamp_index::epoch();
            let k = Keys::now()?;
            Some((k, since))
        }
    })
}

/// Title addresses `lo..hi` map to `device + (address - lo)` and have `hi - address` bytes of room, under `keys`.
/// When `pub_lo < pub_hi` and `win_gen == title_stamp::windows_gen()`, granules `pub_lo..pub_hi` are already
/// published into `title_pages` and free of device-local windows.
#[derive(Clone, Copy)]
pub(in crate::list) struct KeysOut(pub(super) Keys);

#[derive(Clone, Copy)]
pub(super) struct Run {
    pub(super) lo: u64,
    pub(super) hi: u64,
    pub(super) device: u64,
    pub(super) pub_lo: u64,
    pub(super) pub_hi: u64,
    pub(super) win_gen: u64,
    pub(super) keys: Keys,
}

const EMPTY_RUN: Run = Run {
    lo: 0,
    hi: 0,
    device: 0,
    pub_lo: 0,
    pub_hi: 0,
    win_gen: 0,
    keys: Keys { gens: 0, imports: 0, tiles_gen: 0, flags: 0 },
};
pub(super) const RUNS: usize = 8;
pub(super) const TALLIES: usize = 13;
pub(super) const FLUSH_AT: u32 = 512;

pub(super) struct RunCache {
    pub(super) runs: [Run; RUNS],
    pub(super) lo: [u64; RUNS],
    pub(super) hi: [u64; RUNS],
    pub(super) pub_lo: [u64; RUNS],
    pub(super) pub_hi: [u64; RUNS],
    pub(super) len: usize,
}

impl RunCache {
    pub(super) const fn new() -> Self {
        Self {
            runs: [EMPTY_RUN; RUNS],
            lo: [0; RUNS],
            hi: [0; RUNS],
            pub_lo: [0; RUNS],
            pub_hi: [0; RUNS],
            len: 0,
        }
    }

    #[inline]
    pub(super) fn set(&mut self, i: usize, r: Run) {
        self.runs[i] = r;
        self.lo[i] = r.lo;
        self.hi[i] = r.hi;
        self.pub_lo[i] = r.pub_lo;
        self.pub_hi[i] = r.pub_hi;
    }

    #[inline]
    pub(super) fn swap(&mut self, a: usize, b: usize) {
        self.runs.swap(a, b);
        self.lo.swap(a, b);
        self.hi.swap(a, b);
        self.pub_lo.swap(a, b);
        self.pub_hi.swap(a, b);
    }

    #[inline]
    pub(super) fn rotate_head(&mut self, victim: usize) {
        self.runs[..=victim].rotate_right(1);
        self.lo[..=victim].rotate_right(1);
        self.hi[..=victim].rotate_right(1);
        self.pub_lo[..=victim].rotate_right(1);
        self.pub_hi[..=victim].rotate_right(1);
    }

    #[inline]
    pub(super) fn sync_pub(&mut self, i: usize) {
        self.pub_lo[i] = self.runs[i].pub_lo;
        self.pub_hi[i] = self.runs[i].pub_hi;
    }
}

pub(super) struct Tally {
    pub(super) counts: [Cell<u32>; TALLIES],
}

impl Tally {
    pub(super) const fn new() -> Self {
        Self { counts: [const { Cell::new(0) }; TALLIES] }
    }

    #[cfg(test)]
    pub(super) fn flush_to(&mut self, totals: &[crate::sharded::Sharded; TALLIES]) {
        for (i, c) in self.counts.iter().enumerate() {
            let n = c.get();
            if n != 0 {
                totals[i].add(u64::from(n));
                c.set(0);
            }
        }
    }
}

impl Drop for Tally {
    fn drop(&mut self) {
        let mut any = false;
        for (i, c) in self.counts.iter().enumerate() {
            let n = c.get();
            if n != 0 {
                if !any {
                    register_counters();
                    any = true;
                }
                TOTALS[i].add(u64::from(n));
                c.set(0);
            }
        }
    }
}

thread_local! {
    pub(super) static RUNS_HERE: RefCell<RunCache> = const { RefCell::new(RunCache::new()) };
    pub(super) static TALLY: Tally = const { Tally::new() };
}

/// Forgets this thread's runs (tests).
#[cfg(test)]
pub(in crate::list) fn clear() {
    RUNS_HERE.with(|r| *r.borrow_mut() = RunCache::new());
}

pub(super) static TOTALS: [crate::sharded::Sharded; TALLIES] = [const { crate::sharded::Sharded::new() }; TALLIES];
const NAMES: [&str; TALLIES] = [
    "run_hit",
    "run_built",
    "whole",
    "declined",
    "memo_hit",
    "placed_run_hit",
    "placed_run_built",
    "placed_whole",
    "placed_declined",
    "placed_memo_hit",
    "whole_placed_srv_buffer",
    "whole_placed_uav_buffer",
    "whole_placed_texture",
];
pub(super) const RUN_HIT: usize = 0;
pub(super) const RUN_BUILT: usize = 1;
pub(super) const WHOLE: usize = 2;
pub(super) const DECLINED: usize = 3;
const MEMO_HIT: usize = 4;
/// A placed buffer view's twin of each of those: `PLACED + counter`.
pub(super) const PLACED: usize = 5;
const WHOLE_PLACED: usize = 10;

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in NAMES.iter().zip(&TOTALS) {
        out.push((format!("cbv_fast.{name}"), v.get()));
    }
}

#[cold]
fn register_counters() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

#[cold]
fn flush_tally(i: usize, n: u32) {
    register_counters();
    TOTALS[i].add(u64::from(n));
}

/// Counted in this thread and flushed into the sharded counter every `FLUSH_AT` or on thread exit.
#[inline]
pub(super) fn count(i: usize) {
    let _ = TALLY.try_with(|t| {
        let n = t.counts[i].get() + 1;
        if n < FLUSH_AT {
            t.counts[i].set(n);
            return;
        }
        t.counts[i].set(0);
        flush_tally(i, n);
    });
}

/// A memo hit of a constant view or a placed view (`stamp_slot_inner`; `kind` = `words[2] >> 30`): how often the
/// records the lean stamp fills are asked again.
pub(in crate::list) fn memo_hit(kind: u32) {
    count(if kind == 2 { PLACED + MEMO_HIT } else { MEMO_HIT });
}

/// A placed view that goes the whole way: of which kind (what the lean stamp does not take).
pub(in crate::list) fn note_whole_placed(view: &crate::descriptor::View) {
    if let crate::descriptor::View::Placed(unordered, res, _) = view {
        count(WHOLE_PLACED + if res[0] != 1 { 2 } else { usize::from(*unordered) });
    }
}

/// The counters so far, this thread's unflushed counts included (tests, bench).
#[cfg(test)]
pub(in crate::list) fn totals() -> [u64; TALLIES] {
    TALLY.with(|t| std::array::from_fn(|i| TOTALS[i].get() + u64::from(t.counts[i].get())))
}

/// The device address of `buf` when a run of this thread holds `buf..buf + size` under `keys`.
#[inline]
pub(super) fn lookup(keys: &Keys, buf: u64, size: u32) -> Option<u64> {
    lookup_tagged(keys, buf, size, 0, false).map(|(dev, _)| dev)
}
