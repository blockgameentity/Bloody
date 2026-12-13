//! A CPU *read* of a pool view, served without sending the chunk home.
//!
//! The first live run (`target/loop/b4`) demoted all three VRAM chunks within 0.6 s of placing
//! them: something on the CPU touched pool memory. A read by our own code (a texture or placed view
//! made from title memory, a descriptor scan, a telemetry read) wants the GPU's bytes *now*, not the
//! memory for good: the service waits for the work issued so far, reads the stretch of the view
//! back from VRAM into the backing and leaves it `PROT_READ` ([`Book::snapshot_span`]). Writes, and
//! title reads unless `VICTORY_VRAM_POOL_TITLE_READS=snapshot`, still demote. Snapshots are re-armed
//! (`PROT_NONE` again) once a second ([`Book::take_snaps`]), so a later read takes a fresh copy;
//! a write to a snapshot faults (it is read-only) and demotes as before.

use super::{Book, GRANULE, Key, granules, ranges_of};

/// What a title read of pool memory gets (`VICTORY_VRAM_POOL_TITLE_READS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TitleReads {
    /// The chunk goes home (the title's declaration was wrong: it reads the pool).
    Demote,
    /// A snapshot, as for our own readers (stale for at most a second for a later read).
    Snapshot,
}

pub fn parse_title_reads(v: Option<&str>) -> TitleReads {
    match v.map(str::trim) {
        Some("snapshot") => TitleReads::Snapshot,
        _ => TitleReads::Demote,
    }
}

/// The service's answer to one fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer {
    /// Read the stretch back from VRAM and leave it readable.
    Snapshot,
    /// The chunk goes home.
    Demote,
}

/// `known`: the handler gave the access's context (without it, a fault is taken as a write).
/// `ours`: the faulting instruction is host code (our binary, a shared library), not the title's.
pub fn answer(known: bool, write: bool, ours: bool, title_reads: TitleReads) -> Answer {
    if !known || write {
        return Answer::Demote;
    }
    if ours || title_reads == TitleReads::Snapshot { Answer::Snapshot } else { Answer::Demote }
}

/// A stretch of one view to read back: title address `va`, `len` bytes, at chunk offset `off`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snap {
    pub key: Key,
    pub va: u64,
    pub off: u64,
    pub len: u64,
}

impl<C> Book<C> {
    /// [`Book::add_views`] with each range's backing offset `(va, len, offset)`: granules entered
    /// this way can be served by a snapshot.
    pub fn add_views_at(&mut self, key: Key, ranges: &[(u64, u64, u64)]) -> Vec<(u64, u64)> {
        let plain: Vec<(u64, u64)> = ranges.iter().map(|&(va, len, _)| (va, len)).collect();
        let fresh = self.add_views(key, &plain);
        for &(va, len, off) in ranges {
            for g in granules(&[(va, len)]) {
                if self.owner.get(&g) == Some(&key) {
                    self.at.entry(g).or_insert(off.wrapping_add(g).wrapping_sub(va));
                }
            }
        }
        fresh
    }

    /// The stretch to snapshot for a read at `va`: from its granule on, while the next granule
    /// belongs to the same chunk at the next backing offset and is not readable already, at most
    /// `max_granules`. `None`: not a protected granule with a known offset.
    pub fn snapshot_span(&self, va: u64, max_granules: u64) -> Option<Snap> {
        let g0 = va / GRANULE * GRANULE;
        let key = *self.owner.get(&g0)?;
        let off0 = *self.at.get(&g0)?;
        let e = self.chunks.get(&key)?;
        let rel = off0.checked_sub(key.1).filter(|&r| r < e.len)?;
        if self.snaps.contains(&g0) {
            return None;
        }
        let mut n = 1;
        while n < max_granules.max(1) && rel + (n + 1) * GRANULE <= e.len {
            let g = g0 + n * GRANULE;
            if self.owner.get(&g) != Some(&key) || self.at.get(&g) != Some(&(off0 + n * GRANULE)) || self.snaps.contains(&g) {
                break;
            }
            n += 1;
        }
        Some(Snap { key, va: g0, off: rel, len: (n * GRANULE).min(e.len - rel) })
    }

    /// The stretch is readable now (its granules are re-armed by [`Book::take_snaps`]).
    pub fn note_snapshot(&mut self, s: &Snap) {
        self.snaps.extend(granules(&[(s.va, s.len)]).filter(|g| self.owner.contains_key(g)));
    }

    /// Every protected granule as coalesced `(start, len)` ranges, sorted: what a lock-free reader of
    /// `readable_end` needs (see [`super::readable_end_in`]).
    pub fn owner_ranges(&self) -> Vec<(u64, u64)> {
        ranges_of(self.owner.keys().copied())
    }

    /// The live chunks as `(key, len, chunk)`, sorted by key: a published copy for lock-free lookups.
    pub fn chunk_list(&self) -> Vec<(Key, u64, C)>
    where
        C: Clone,
    {
        self.chunks.iter().map(|(&k, e)| (k, e.len, e.chunk.clone())).collect()
    }

    /// Raises a chunk's last-use stamp (placements that never took the book's lock report here).
    pub fn set_last_use(&mut self, key: Key, at: u64) {
        if let Some(e) = self.chunks.get_mut(&key) {
            e.last_use = e.last_use.max(at);
        }
    }

    pub fn is_snapshot(&self, va: u64) -> bool {
        self.snaps.contains(&(va / GRANULE * GRANULE))
    }

    /// The readable stretches to make `PROT_NONE` again (once a second), forgotten here.
    pub fn take_snaps(&mut self) -> Vec<(u64, u64)> {
        ranges_of(std::mem::take(&mut self.snaps))
    }

    /// Whether any granule of title range `start..start+len` is a protected view (a writer of
    /// ours must go through the backing, not the title address: `write_virtual` in victory-hle).
    pub fn owns_any(&self, start: u64, len: u64) -> bool {
        self.owner.range(start / GRANULE * GRANULE..start.saturating_add(len)).next().is_some()
    }

    /// The live chunks overlapping bytes `start..start+len` of `backing`, each with the part of the
    /// range inside it as `(key, chunk offset, len)` (bytes written through the backing go there).
    pub fn overlapping(&self, backing: u64, start: u64, len: u64) -> Vec<(Key, u64, u64)> {
        let end = start.saturating_add(len);
        let first = self.chunk_for(backing, start).map_or(start, |k| k.1);
        self.chunks
            .range((backing, first)..(backing, end))
            .filter_map(|(&k, e)| {
                let (lo, hi) = (start.max(k.1), end.min(k.1 + e.len));
                (hi > lo).then_some((k, lo - k.1, hi - lo))
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "vram_snap_tests.rs"]
mod tests;
