//! Reclaim duplicate memfd pages in bounded, contiguous runs.
use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::{Relaxed, SeqCst}};

use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::PageKey;

use super::super::{CHUNKS, Slot, chunk_geometry, os, vram::BACKING_VIEWS, vram_punch};
use super::{PUNCH_CALLS, PUNCHED_BYTES, REG, TileState};

fn covered(aliases: &BTreeSet<u64>, views: &[(u64, u64, u64)], offset: u64) -> bool {
    !aliases.is_empty()
        && views.len() == aliases.len()
        && aliases
            .iter()
            .zip(views)
            .all(|(&alias, &(va, len, off))| alias == va && len == GRANULE && off == offset)
}

/// Whether a title view of a tile's page is held by something that reads the host page without faulting: a host import of it
/// (`held`: an import pins the pages it was made from, so after a punch it keeps showing those, and a demotion that writes VRAM
/// back into the file and rebinds the import would show the GPU the old bytes) or an import being made right now (`pinned`).
fn host_held(views: &[(u64, u64, u64)], held: impl Fn(u64, u64) -> bool, pinned: impl Fn(u64) -> bool) -> bool {
    views.iter().any(|&(va, len, _)| held(va, len) || pinned(va))
}

/// Whether the backing page of `tile` still holds what a readback just wrote there. A batched snapshot drops the tiles' gates
/// before it opens the views, and the tick may punch in between: opening them then would show the CPU zeros, and the tile,
/// no longer `PROT_NONE`, would be demoted without a second readback.
pub(super) fn may_expose(tile: &TileState) -> bool {
    !tile.punched.load(SeqCst)
}

static SKIPPED_HELD: AtomicU64 = AtomicU64::new(0);

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("vram_tiles.punch_skipped_held".into(), SKIPPED_HELD.load(Relaxed)));
}

/// The chunked physical import (`VICTORY_PHYS_IMPORT`, default on) pins every page it covers, so a punch frees nothing, and a
/// chunk being made is not in [`CHUNKS`] yet, so a punch could land under its pin. No punching with it.
fn phys_imports() -> bool {
    let on = super::super::mode() == super::super::Mode::On;
    if on {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!("VICTORY_VRAM_TILES_PUNCH does nothing with VICTORY_PHYS_IMPORT on: the imports pin the pages"));
    }
    on
}

pub(super) fn punch_tiles(tiles: &[(PageKey, Arc<TileState>)]) {
    if tiles.is_empty() || !vram_punch::tiles_punch_enabled() || phys_imports() {
        return;
    }
    let Some((chunk, _)) = chunk_geometry() else {
        return;
    };
    let Some(views) = BACKING_VIEWS.get() else {
        return;
    };
    if chunk == 0 {
        return;
    }
    // Both promotion and registry walks yield ascending physical keys. Never
    // span a skipped page, backing boundary or host import boundary.
    let mut rest = tiles;
    while let Some(&((backing, first), _)) = rest.first() {
        let start = first * GRANULE;
        let index = start / chunk;
        let mut n = 1;
        while n < rest.len()
            && n < 128
            && rest[n].0 == (backing, first + n as u64)
            && (start + n as u64 * GRANULE) / chunk == index
        {
            n += 1;
        }
        let (batch, tail) = rest.split_at(n);
        rest = tail;
        // Asked before `REG`: the import table has its own lock. No new import covers a tile (`host_gap_for`, the pins).
        let held: Vec<bool> = batch
            .iter()
            .map(|&((backing, page), _)| {
                let imported = |va: u64, len: u64| !crate::resource::imported_overlaps(va, va + len).is_empty();
                let held = host_held(&views(backing, page * GRANULE, GRANULE), imported, super::pin::overlaps_va);
                SKIPPED_HELD.fetch_add(u64::from(held), Relaxed);
                held
            })
            .collect();
        let Some(_writers) = vram_punch::try_write_lock() else {
            return;
        };
        let Some(chunks) = CHUNKS.try_read() else {
            continue;
        };
        if chunks
            .as_ref()
            .is_some_and(|m| matches!(m.get(&(backing, index)), Some(Slot::Ready(_))))
        {
            continue;
        }
        let mut gates = Vec::with_capacity(n);
        let Some(reg) = REG.try_lock() else { continue };
        let mut run = 0;
        for (i, (key, tile)) in batch.iter().enumerate() {
            let at = key.1 * GRANULE;
            let gate = tile.gate.try_lock().filter(|_| {
                (at + GRANULE - 1) / chunk == index
                    && tile.ready.is_ready()
                    && !tile.dead.load(SeqCst)
                    && !held[i]
                    && !tile.punched.load(Relaxed)
                    && !tile.snapshot_started.load(SeqCst)
                    && !tile.upload_failed.load(SeqCst)
                    && tile.keep.strong_count() != 0
                    && reg.get(*key).is_some_and(|e| {
                        Arc::ptr_eq(tile, &e.tile)
                            && e.prot_none
                            // Its host page is being read (`VICTORY_MIXED_HOST_VIEW=2`).
                            && !reg.host_viewed(*key)
                            // The CPU's bytes on a seam page are in the backing until the next flush.
                            && !reg.is_seam(*key)
                            && covered(&e.aliases, &views(backing, at, GRANULE), at)
                            && e.aliases.iter().all(|&va| reg.owner(va) == Some(*key))
                    })
            });
            if let Some(gate) = gate {
                gates.push(gate);
            } else {
                punch(&batch[run..i]);
                gates.clear();
                run = i + 1;
            }
        }
        punch(&batch[run..]);
    }
}

fn punch(run: &[(PageKey, Arc<TileState>)]) {
    let Some((key, tile)) = run.first() else {
        return;
    };
    let len = run.len() as u64 * GRANULE;
    PUNCH_CALLS.fetch_add(1, Relaxed);
    if os::punch(tile.fd.fd(), key.1 * GRANULE, len) {
        for (_, tile) in run {
            tile.punched.store(true, SeqCst);
        }
        PUNCHED_BYTES.fetch_add(len, Relaxed);
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "vram_tiles_punch_stress.rs"]
mod stress;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_an_import_holds_or_is_importing_is_not_punched() {
        let views = [(GRANULE, GRANULE, 0), (3 * GRANULE, GRANULE, 0)];
        assert!(!host_held(&views, |_, _| false, |_| false));
        assert!(host_held(&views, |va, _| va == 3 * GRANULE, |_| false), "one imported alias is enough");
        assert!(host_held(&views, |_, _| false, |va| va == GRANULE));
    }

    #[test]
    fn only_exact_live_alias_coverage_allows_reclamation() {
        let aliases = BTreeSet::from([GRANULE, 3 * GRANULE]);
        let mut views = [(GRANULE, GRANULE, 0), (3 * GRANULE, GRANULE, 0)];
        assert!(covered(&aliases, &views, 0));
        assert!(!covered(&aliases, &views[..1], 0));
        assert!(!covered(&aliases, &views, GRANULE));
        assert!(!covered(&BTreeSet::new(), &[], 0));
        views[1].1 -= 4096;
        assert!(!covered(&aliases, &views, 0));
        views[1] = views[0];
        assert!(!covered(&aliases, &views, 0));
    }
}
