//! Title memory that is born in VRAM (`VICTORY_VRAM_POOL`): the pure half.
//!
//! The title declares its alias pool GPU-only (`crate::title`: reservation `0x2404/0x23`, no CPU
//! read or write, no initial data). On a discrete GPU its physical pages are therefore served from
//! device-local memory *in place of* the host import, keyed by the physical page (backing, offset)
//! exactly like `victory-gpu::phys` keys its host chunks: every alias of a page resolves to the
//! one VRAM copy, and a remap costs a table lookup, never a copy. The host pages are never
//! imported, so the driver never faults them in (`phys.chunk_forced_commit_bytes`: 5.2 of 7.5 GB
//! pinned in `dl1` were committed by the import alone): no byte is held twice.
//!
//! Safety net: every view of a VRAM page is `PROT_NONE`. A CPU touch (the title, or one of our own
//! readers) is parked by the SIGSEGV trap and the chunk is **demoted**: its windows leave the import
//! table, the GPU is waited for, the VRAM bytes are written back into the backing (zero blocks over
//! holes are skipped: a hole reads zero already), the views are unprotected and the chunk stays on
//! the host for the rest of the run. Too many CPU demotions trip a breaker (no new VRAM chunks).
//! Under driver memory pressure the least recently placed chunk is demoted the same way.
//!
//! This module decides and keeps the books; `victory-gpu::phys::vram` does the Vulkan and the
//! mprotect behind [`Mover`]. Tests: `vram_tests.rs`.

use std::collections::{BTreeMap, BTreeSet};

use crate::GRANULE;

/// Share of the largest device-local heap the pool may take by default.
pub const DEFAULT_SHARE_PCT: u64 = 25;
/// The default budget is never below this.
pub const MIN_BUDGET: u64 = 256 << 20;
/// CPU-touch demotions before no new chunk goes to VRAM.
pub const DEFAULT_MAX_DEMOTIONS: u32 = 8;
/// Pressure: the driver's usage within this share of its budget demotes one chunk per tick.
pub const DEFAULT_PRESSURE_MARGIN_PCT: u64 = 5;

/// `VICTORY_VRAM_POOL`: unset/`auto`/`1` = on where it helps (discrete GPU), `0`/`off` = never.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Switch {
    Auto,
    Off,
}

/// Off by default since 2026-12-13: the title scatters a big GPU buffer's pages over several pool
/// chunks / backing offsets, so a view reaches only its first device-contiguous run and the rest
/// reads 0 / drops stores (`stamp_room.clamped_short` 17-42k per load; b38d vs b39d: screen-probe ray
/// list 15 %, ray directions 26 %, ray radiance 88 % reachable, radiance all zero, lit 0-8 %; pool
/// off: full views, radiance real, lit 27 % balanced). b37's pool-off side was also the fastest on
/// the GPU (470 vs 616 ms/frame). `VICTORY_VRAM_POOL=1` (or `auto`) turns it back on.
pub fn parse_switch(v: Option<&str>) -> Switch {
    match v.map(str::trim) {
        Some("1" | "on" | "true" | "yes" | "auto") => Switch::Auto,
        _ => Switch::Off,
    }
}

/// Why the pool stays on the host for the whole run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Off {
    /// `VICTORY_VRAM_POOL=0`.
    Switch,
    /// No Vulkan device (yet): nothing to place into.
    NoDevice,
    /// Unified memory (APU, Steam Deck): host memory *is* the GPU's; zero-copy is right.
    Uma,
    /// `VICTORY_PHYS_IMPORT` off or `check`: no chunk keyed by physical page to replace.
    NoPhysImport,
    /// `VICTORY_CAPTURE`: a frame capture reads title memory by address.
    Capture,
    /// `VICTORY_SPARSE_WINDOW` without `VICTORY_VRAM_SPARSE`: shaders get window addresses; VRAM chunks are not bound there.
    SparseWindow,
    /// `VICTORY_DEVMEM_POOL=1` with the executor on: it promotes the pool itself.
    ExecutorOwnsPool,
}

impl Off {
    pub fn code(self) -> u64 {
        self as u64 + 1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Bytes of VRAM the pool may hold.
    pub budget: u64,
    pub max_demotions: u32,
    pub pressure_margin_pct: u64,
}

fn on(get: &dyn Fn(&str) -> Option<String>, key: &str) -> bool {
    get(key).is_some_and(|v| !matches!(v.trim(), "" | "0" | "off" | "false" | "no"))
}

/// The run's configuration, or why the pool stays on the host. `uma`: `None` = no device;
/// `device_local`: the largest DEVICE_LOCAL heap in bytes.
pub fn configure(get: &dyn Fn(&str) -> Option<String>, uma: Option<bool>, device_local: u64) -> Result<Config, Off> {
    let tiles_on = on(get, "VICTORY_VRAM_TILES")
        || on(get, "VICTORY_VRAM_TILES_FAST")
        || on(get, "VICTORY_SPARSE_DIRECT");
    if parse_switch(get("VICTORY_VRAM_POOL").as_deref()) == Switch::Off && !tiles_on {
        return Err(Off::Switch);
    }
    match uma {
        None => return Err(Off::NoDevice),
        Some(true) => return Err(Off::Uma),
        Some(false) => {}
    }
    if matches!(get("VICTORY_PHYS_IMPORT").as_deref().map(str::trim), Some("0" | "off" | "check")) {
        return Err(Off::NoPhysImport);
    }
    if on(get, "VICTORY_CAPTURE") {
        return Err(Off::Capture);
    }
    // `VICTORY_VRAM_SPARSE` / `VICTORY_VRAM_TILES`: bound into the window at their title address, so they compose.
    if on(get, "VICTORY_SPARSE_WINDOW") && !on(get, "VICTORY_VRAM_SPARSE") && !tiles_on {
        return Err(Off::SparseWindow);
    }
    if get("VICTORY_DEVMEM_POOL").as_deref() == Some("1") && get("VICTORY_DEVMEM_EXEC").as_deref() == Some("1") && on(get, "VICTORY_DEVMEM") {
        return Err(Off::ExecutorOwnsPool);
    }
    let num = |k: &str| get(k).and_then(|v| v.trim().parse::<u64>().ok());
    let budget = num("VICTORY_VRAM_POOL_MAX_MIB").map_or_else(|| (device_local.saturating_mul(DEFAULT_SHARE_PCT) / 100).max(MIN_BUDGET), |m| m << 20);
    Ok(Config {
        budget,
        max_demotions: num("VICTORY_VRAM_POOL_DEMOTIONS").map_or(DEFAULT_MAX_DEMOTIONS, |n| n.min(u32::MAX as u64) as u32),
        pressure_margin_pct: num("VICTORY_VRAM_POOL_MARGIN_PCT").unwrap_or(DEFAULT_PRESSURE_MARGIN_PCT).min(50),
    })
}

/// Why one chunk stays on the host (the next chunk is asked again).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refuse {
    /// A page of the chunk is shown outside every GPU-only reservation (the CPU may reach it).
    SharedView,
    /// Over `Config::budget`.
    Budget,
    /// The driver's budget (`VK_EXT_memory_budget`) has no room.
    DriverBudget,
    /// `max_demotions` CPU demotions happened: the declaration is not trusted any more.
    Breaker,
    /// A host import of these pages exists: the GPU may already have written them there.
    HostFirst,
    /// Demoted before, or refused for good: host for the rest of the run.
    Demoted,
}

impl Refuse {
    /// A refusal that holds for the rest of the run (the chunk is not asked again).
    pub fn lasting(self) -> bool {
        !matches!(self, Refuse::Budget | Refuse::DriverBudget)
    }
}

/// What [`decide`] needs to know about one chunk.
#[derive(Clone, Copy)]
pub struct Ask {
    pub len: u64,
    pub host_chunk: bool,
    pub driver_fits: bool,
}

/// Whether the chunk goes to VRAM; on yes, the title ranges that show its pages now (to protect).
/// `views` is asked last (it walks the title's books); `gpu_only(va, len)`: the range lies in a
/// GPU-only reservation.
pub fn decide<C>(
    cfg: &Config,
    book: &Book<C>,
    backing: u64,
    start: u64,
    ask: &Ask,
    views: &dyn Fn() -> Vec<(u64, u64)>,
    gpu_only: &dyn Fn(u64, u64) -> bool,
) -> Result<Vec<(u64, u64)>, Refuse> {
    if book.is_host(backing, start, ask.len) {
        return Err(Refuse::Demoted);
    }
    if book.cpu_demotions >= cfg.max_demotions {
        return Err(Refuse::Breaker);
    }
    if ask.host_chunk {
        return Err(Refuse::HostFirst);
    }
    if book.placed_bytes.saturating_add(ask.len) > cfg.budget {
        return Err(Refuse::Budget);
    }
    if !ask.driver_fits {
        return Err(Refuse::DriverBudget);
    }
    let v = views();
    if !v.iter().all(|&(va, len)| gpu_only(va, len)) {
        return Err(Refuse::SharedView);
    }
    Ok(v)
}

/// A chunk is named by its backing and its first byte in it.
pub type Key = (u64, u64);

pub struct Entry<C> {
    pub chunk: C,
    pub len: u64,
    /// Title granules (64 KiB, by address) showing the chunk's pages, protected.
    pub granules: BTreeSet<u64>,
    /// [`Book::tick`] value of the last placement through this chunk.
    pub last_use: u64,
}

/// The live VRAM chunks, who shows them, and what is host for good.
pub struct Book<C> {
    chunks: BTreeMap<Key, Entry<C>>,
    owner: BTreeMap<u64, Key>,
    /// Backing ranges that stay on the host for the run: `(backing, start) -> len`.
    host: BTreeMap<Key, u64>,
    /// Granules a demotion unprotected (a second thread parked on one retries; cleared on remap).
    freed: BTreeSet<u64>,
    /// Granules whose VRAM copy could not be read back: they stay `PROT_NONE` (never zeros).
    lost: BTreeSet<u64>,
    /// Backing offset of each protected granule entered with one ([`Book::add_views_at`]).
    at: BTreeMap<u64, u64>,
    /// Granules readable (`PROT_READ`) for now, holding a snapshot of their VRAM bytes (`vram_snap`).
    snaps: BTreeSet<u64>,
    pub placed_bytes: u64,
    pub cpu_demotions: u32,
    pub tick: u64,
}

impl<C> Default for Book<C> {
    fn default() -> Self {
        Book {
            chunks: BTreeMap::new(),
            owner: BTreeMap::new(),
            host: BTreeMap::new(),
            freed: BTreeSet::new(),
            lost: BTreeSet::new(),
            at: BTreeMap::new(),
            snaps: BTreeSet::new(),
            placed_bytes: 0,
            cpu_demotions: 0,
            tick: 0,
        }
    }
}

fn granules(ranges: &[(u64, u64)]) -> impl Iterator<Item = u64> + '_ {
    ranges.iter().flat_map(|&(va, len)| (va / GRANULE..(va + len).div_ceil(GRANULE)).map(|g| g * GRANULE))
}

/// Coalesces granule addresses (sorted) into ranges.
pub fn ranges_of(granules: impl IntoIterator<Item = u64>) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for g in granules {
        match out.last_mut() {
            Some((s, l)) if *s + *l == g => *l += GRANULE,
            _ => out.push((g, GRANULE)),
        }
    }
    out
}

impl<C> Book<C> {
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// The live chunk holding byte `offset` of `backing`.
    pub fn chunk_for(&self, backing: u64, offset: u64) -> Option<Key> {
        let (&k, e) = self.chunks.range((backing, 0)..=(backing, offset)).next_back()?;
        (offset < k.1 + e.len).then_some(k)
    }

    pub fn get(&self, key: Key) -> Option<&Entry<C>> {
        self.chunks.get(&key)
    }

    /// Whether any byte of `start..start+len` of `backing` stays on the host for the run.
    pub fn is_host(&self, backing: u64, start: u64, len: u64) -> bool {
        let end = start.saturating_add(len);
        self.host.range((backing, 0)..(backing, end)).any(|(&(_, s), &l)| s + l > start)
    }

    /// The chunk goes to the host for the rest of the run (a refusal that must not be asked again).
    pub fn mark_host(&mut self, backing: u64, start: u64, len: u64) {
        self.host.insert((backing, start), len);
    }

    pub fn insert(&mut self, key: Key, chunk: C, len: u64) {
        self.placed_bytes += len;
        self.chunks.insert(key, Entry { chunk, len, granules: BTreeSet::new(), last_use: self.tick });
    }

    pub fn touch(&mut self, key: Key) {
        let t = self.tick;
        if let Some(e) = self.chunks.get_mut(&key) {
            e.last_use = t;
        }
    }

    /// `ranges` show pages of `key`: answers the granule ranges not protected yet (the caller
    /// protects exactly those), now owned by `key`.
    pub fn add_views(&mut self, key: Key, ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
        let Some(e) = self.chunks.get_mut(&key) else { return Vec::new() };
        let mut new = Vec::new();
        for g in granules(ranges) {
            if !self.owner.contains_key(&g) && e.granules.insert(g) {
                self.owner.insert(g, key);
                self.freed.remove(&g);
                new.push(g);
            }
        }
        new.sort_unstable();
        ranges_of(new)
    }

    /// The title mapped something else over `start..end`: the protections there are gone with the
    /// old mapping. Answers the granules no longer owned (the trap's counts go down by these).
    pub fn drop_views_in(&mut self, start: u64, end: u64) -> Vec<u64> {
        let gone: Vec<u64> = self.owner.range(start / GRANULE * GRANULE..end).map(|(&g, _)| g).collect();
        for g in &gone {
            self.at.remove(g);
            self.snaps.remove(g);
            if let Some(k) = self.owner.remove(g)
                && let Some(e) = self.chunks.get_mut(&k)
            {
                e.granules.remove(g);
            }
        }
        let freed: Vec<u64> = self.freed.range(start / GRANULE * GRANULE..end).copied().collect();
        for g in freed {
            self.freed.remove(&g);
        }
        gone
    }

    pub fn owner(&self, va: u64) -> Option<Key> {
        self.owner.get(&(va / GRANULE * GRANULE)).copied()
    }

    /// Where a host read or import of `[va, end)` must stop: a protected view's bytes are in VRAM.
    /// From a protected granule: the end of its protected stretch (reading it demotes the chunk,
    /// and no span may reach past it into other memory). From anywhere else: the first protected
    /// granule after `va`.
    pub fn readable_end(&self, va: u64, end: u64) -> u64 {
        let g0 = va / GRANULE * GRANULE;
        if self.owner.contains_key(&g0) {
            let mut at = g0;
            for (&g, _) in self.owner.range(g0..end) {
                if g != at {
                    break;
                }
                at = g + GRANULE;
            }
            return at.min(end);
        }
        self.owner.range(g0..end).next().map_or(end, |(&g, _)| g.max(va))
    }

    /// A demotion already brought this granule home (the access may be retried).
    pub fn was_freed(&self, va: u64) -> bool {
        self.freed.contains(&(va / GRANULE * GRANULE))
    }

    pub fn is_lost(&self, va: u64) -> bool {
        self.lost.contains(&(va / GRANULE * GRANULE))
    }

    pub fn protected_granules(&self) -> usize {
        self.owner.len()
    }

    /// The least recently placed chunk (the pressure victim).
    pub fn coldest(&self) -> Option<Key> {
        self.chunks.iter().min_by_key(|(k, e)| (e.last_use, **k)).map(|(k, _)| *k)
    }

    /// Every key whose chunk `dead` says is gone (its backing was freed by the title).
    pub fn dead(&self, dead: &dyn Fn(&C) -> bool) -> Vec<Key> {
        self.chunks.iter().filter(|(_, e)| dead(&e.chunk)).map(|(k, _)| *k).collect()
    }

    fn take(&mut self, key: Key) -> Option<Entry<C>> {
        let e = self.chunks.remove(&key)?;
        for g in &e.granules {
            self.owner.remove(g);
            self.at.remove(g);
            self.snaps.remove(g);
        }
        self.placed_bytes = self.placed_bytes.saturating_sub(e.len);
        self.host.insert(key, e.len);
        Some(e)
    }
}

/// What a demotion does on the host, in this order (see [`demote`]).
pub trait Mover<C> {
    /// The chunk's windows leave the import table (new binds import host pages). `held`: the
    /// faulting thread holds that table's lock, so the change may be deferred, never waited for.
    fn retract(&self, chunk: &C, held: bool);
    /// Waits for every submission issued so far (the GPU's last writes to the chunk).
    fn wait_gpu(&self);
    /// VRAM -> the backing bytes `start..start+len` (through a mapping of ours, never a title
    /// address). Answers the bytes written.
    fn readback(&self, chunk: &C, backing: u64, start: u64, len: u64) -> Result<u64, String>;
    fn unprotect(&self, ranges: &[(u64, u64)]);
    /// The ranges are no longer this chunk's views and must not be touched (the title freed the
    /// backing; the addresses may show other memory by now): drop the trap's counts only.
    fn forget(&self, ranges: &[(u64, u64)]);
    /// Frees the chunk once the GPU is past every submission that may name it.
    fn retire(&self, chunk: C);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// A CPU touch (counts toward the breaker).
    Cpu,
    /// Driver memory pressure.
    Pressure,
    /// The title freed the backing: no bytes to keep.
    Dead,
    /// The chunk was never used (its making failed half way): the views go back, the backing's
    /// bytes are the truth (no wait, no readback).
    Abort,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Moved { written: u64 },
    /// The VRAM copy could not be read: the views stay `PROT_NONE` (never zeros).
    Lost,
    Missing,
}

/// Brings `key` home: out of the book (host for the run), out of the import table, GPU waited,
/// bytes written back, views unprotected, chunk retired.
pub fn demote<C, M: Mover<C>>(book: &mut Book<C>, key: Key, cause: Cause, held: bool, m: &M) -> Outcome {
    let Some(e) = book.take(key) else { return Outcome::Missing };
    if cause == Cause::Cpu {
        book.cpu_demotions += 1;
    }
    m.retract(&e.chunk, held);
    let views = ranges_of(e.granules.iter().copied());
    let written = if matches!(cause, Cause::Dead | Cause::Abort) {
        0
    } else {
        m.wait_gpu();
        match m.readback(&e.chunk, key.0, key.1, e.len) {
            Ok(n) => n,
            Err(_) => {
                book.lost.extend(e.granules.iter().copied());
                m.retire(e.chunk);
                return Outcome::Lost;
            }
        }
    };
    if cause == Cause::Dead {
        m.forget(&views);
    } else {
        m.unprotect(&views);
        book.freed.extend(e.granules.iter().copied());
    }
    m.retire(e.chunk);
    Outcome::Moved { written }
}

/// Whether the driver says the device is within `margin_pct` of its budget.
pub fn under_pressure(budget: u64, usage: u64, margin_pct: u64) -> bool {
    budget > 0 && usage.saturating_mul(100) >= budget.saturating_mul(100 - margin_pct.min(100))
}

/// The blocks of a chunk's readback to write into the backing: a block is skipped only when its
/// VRAM bytes are all zero *and* the backing holds a hole there (a hole reads zero already, and
/// writing would commit host pages for nothing). `hole(offset, len)` is relative to the chunk.
pub fn blocks_to_write(vram: &[u8], base: u64, block: usize, hole: &dyn Fn(u64, u64) -> bool) -> Vec<(usize, usize)> {
    let blk = block.max(1);
    if vram.is_empty() {
        return Vec::new();
    }
    if victory_blood::devmem_ops::enabled() {
        let n_blocks = vram.len().div_ceil(blk);
        let mut flags = vec![0u8; n_blocks];
        if victory_blood::devmem_ops::zero_blocks(vram, blk, &mut flags).is_some() {
            let mut out: Vec<(usize, usize)> = Vec::new();
            for (i, &is_zero) in flags.iter().enumerate() {
                let at = i * blk;
                let len = (vram.len() - at).min(blk);
                if is_zero != 0 && hole(base + at as u64, len as u64) {
                    continue;
                }
                match out.last_mut() {
                    Some((s, l)) if *s + *l == at => *l += len,
                    _ => out.push((at, len)),
                }
            }
            return out;
        }
    }
    blocks_to_write_rust(vram, base, blk, hole)
}

/// Scalar Rust reference for [`blocks_to_write`] (`VICTORY_BLOOD_DEVMEM_OPS=0`).
pub fn blocks_to_write_rust(vram: &[u8], base: u64, block: usize, hole: &dyn Fn(u64, u64) -> bool) -> Vec<(usize, usize)> {
    let block = block.max(1);
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (i, b) in vram.chunks(block).enumerate() {
        let at = i * block;
        if b.iter().all(|&x| x == 0) && hole(base + at as u64, b.len() as u64) {
            continue;
        }
        match out.last_mut() {
            Some((s, l)) if *s + *l == at => *l += b.len(),
            _ => out.push((at, b.len())),
        }
    }
    out
}

/// The data ranges (backing offsets, from `SEEK_DATA`/`SEEK_HOLE`) clipped to the chunk
/// `start..start+len`, as chunk-relative `(offset, len)`, coalesced and sorted.
pub fn upload_segments(data: &[(u64, u64)], start: u64, len: u64) -> Vec<(u64, u64)> {
    if data.is_empty() {
        return Vec::new();
    }
    if victory_blood::devmem_ops::enabled() {
        let mut out = vec![(0u64, 0u64); data.len()];
        if let victory_blood::devmem_ops::UploadSegsResult::Ok(n) =
            victory_blood::devmem_ops::upload_segments(data, start, len, &mut out)
        {
            out.truncate(n);
            return out;
        }
    }
    upload_segments_rust(data, start, len)
}

/// Scalar Rust reference for [`upload_segments`] (`VICTORY_BLOOD_DEVMEM_OPS=0`).
pub fn upload_segments_rust(data: &[(u64, u64)], start: u64, len: u64) -> Vec<(u64, u64)> {
    let end = start + len;
    let mut v: Vec<(u64, u64)> = data
        .iter()
        .filter_map(|&(s, l)| {
            let (a, b) = (s.max(start), (s + l).min(end));
            (a < b).then(|| (a - start, b - a))
        })
        .collect();
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (s, l) in v {
        match out.last_mut() {
            Some((ps, pl)) if *ps + *pl >= s => *pl = (*pl).max(s + l - *ps),
            _ => out.push((s, l)),
        }
    }
    out
}

#[path = "vram_snap.rs"]
mod snap;
pub use snap::{Answer, Snap, TitleReads, answer, parse_title_reads};

#[cfg(test)]
#[path = "vram_tests.rs"]
mod tests;

/// [`Book::readable_end`] over `ranges` (the book's protected granules coalesced and sorted, from
/// [`Book::owner_ranges`]): the same answer without the book.
pub fn readable_end_in(ranges: &[(u64, u64)], va: u64, end: u64) -> u64 {
    let g0 = va / GRANULE * GRANULE;
    let i = ranges.partition_point(|&(s, l)| s + l <= g0);
    match ranges.get(i) {
        Some(&(s, l)) if s <= g0 => (s + l).min(end),
        Some(&(s, _)) if s < end => s.max(va),
        _ => end,
    }
}
