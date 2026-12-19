//! Batched tile readback for `vram_tiles`, its counters, and `VICTORY_VRAM_TILES_BATCH`.
//!
//! One snapshot or demotion of a tile cost one copy submission, one fence wait and one staging lock
//! (`w92`: 52k tiles read back, each its own round trip). A batch reads up to
//! [`READBACK_BATCH`] tiles with one of each; what lands on the host is byte for byte what the
//! per-tile path wrote (`write_back`), only the GPU round trips and the lock hand-overs are shared.
//! `VICTORY_VRAM_TILES_BATCH=0` restores the per-tile paths everywhere (readback, demotion, rearm,
//! publish).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed, Ordering::SeqCst};

use victory_devmem::GRANULE;
use victory_devmem::vram::blocks_to_write;
use victory_devmem::vram_tiles::PageKey;
use victory_vulkan::sparse_window::slabs::{READBACK_BATCH, TILE_SIZE};

use super::super::vram_host::is_hole;
use super::{POOL, TileState};

/// Whether the batched paths run (default on; `VICTORY_VRAM_TILES_BATCH=0` = the per-tile ones).
pub(super) fn batching() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_VRAM_TILES_BATCH").is_some_and(|v| v == "0"))
}

/// Tiles copied back (each readback of a tile, whatever the path), and the copy submissions that did it.
pub(super) static TILES: AtomicU64 = AtomicU64::new(0);
pub(super) static SUBMITS: AtomicU64 = AtomicU64::new(0);
/// Snapshots read and then dropped because a submission was issued meanwhile.
pub(super) static STALE: AtomicU64 = AtomicU64::new(0);
/// Demotions done through the batched path, and the batches.
pub(super) static BATCH_DEMOTED: AtomicU64 = AtomicU64::new(0);
pub(super) static DEMOTE_BATCHES: AtomicU64 = AtomicU64::new(0);
/// Rearms that found work, the tiles they re-trapped, and publishes by kind.
pub(super) static REARMS: AtomicU64 = AtomicU64::new(0);
pub(super) static REARMED_TILES: AtomicU64 = AtomicU64::new(0);
pub(super) static PUBLISH_LIGHT: AtomicU64 = AtomicU64::new(0);
pub(super) static PUBLISH_FULL: AtomicU64 = AtomicU64::new(0);

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("readback_tiles", &TILES),
        ("readback_submits", &SUBMITS),
        ("snapshot_stale", &STALE),
        ("demote_batches", &DEMOTE_BATCHES),
        ("demote_batched", &BATCH_DEMOTED),
        ("rearms", &REARMS),
        ("rearmed_tiles", &REARMED_TILES),
        ("publish_light", &PUBLISH_LIGHT),
        ("publish_full", &PUBLISH_FULL),
    ] {
        out.push((format!("vram_tiles.{name}"), v.load(Relaxed)));
    }
}

/// Writes the non-hole blocks of a read-back tile into its memfd; the bytes written.
pub(super) fn write_back(key: PageKey, tile: &TileState, buf: &[u8]) -> Result<u64, String> {
    // CPU writes to a seam page that VRAM does not hold yet stay on top (`vram_tiles_seam.rs`).
    let merged = super::seam::merge_readback(key, tile, buf);
    let buf = merged.as_deref().unwrap_or(buf);
    let fd = tile.fd.fd();
    let page_start = key.1 * GRANULE;
    let mut written = 0u64;
    for (b, l) in blocks_to_write(buf, 0, GRANULE as usize, &|o, l| is_hole(fd, page_start + o, l)) {
        let at = page_start + b as u64;
        let page = at & !4095;
        let view = crate::phys::map_view(fd, page, (at - page) + l as u64, 4096).ok_or("map_view")?;
        // SAFETY: view maps `(at - page) + l` bytes, shared and writable.
        let out = unsafe { std::slice::from_raw_parts_mut(view.ptr.add((at - page) as usize), l) };
        out.copy_from_slice(&buf[b..b + l]);
        written += l as u64;
    }
    Ok(written)
}

/// Reads `items` back into their memfds, [`READBACK_BATCH`] tiles per GPU submission. One result per
/// item, in order: the bytes written, or why this tile was not restored. The caller holds each tile's
/// gate and has waited for the GPU.
pub(super) fn readback_tiles_to_fd(items: &[(PageKey, &TileState)]) -> Vec<Result<u64, String>> {
    let mut results: Vec<Result<u64, String>> = Vec::with_capacity(items.len());
    let device = crate::record::shared().ok_or("no device");
    let pool = POOL.get().ok_or("no slab pool");
    for chunk in items.chunks(READBACK_BATCH) {
        let ok: Vec<bool> = chunk.iter().map(|c| !c.1.upload_failed.load(SeqCst)).collect();
        let live = ok.iter().filter(|&&o| o).count();
        let mut buf = Vec::new();
        let read = match (&device, &pool) {
            (Ok(q), Ok(pool)) if live != 0 => {
                let slots: Vec<_> = chunk.iter().zip(&ok).filter(|(_, o)| **o).map(|(c, _)| c.1.slot).collect();
                buf.resize(slots.len() * TILE_SIZE as usize, 0u8);
                SUBMITS.fetch_add(1, Relaxed);
                TILES.fetch_add(slots.len() as u64, Relaxed);
                pool.readback_tiles(q.device(), &slots, &mut buf)
            }
            (Err(why), _) | (_, Err(why)) => Err((*why).to_owned()),
            _ => Ok(()),
        };
        let mut next = 0;
        for (&(key, tile), &ok) in chunk.iter().zip(&ok) {
            if !ok {
                results.push(Err("would overwrite a failed host upload".into()));
            } else if let Err(why) = &read {
                results.push(Err(why.clone()));
            } else {
                let at = next * TILE_SIZE as usize;
                next += 1;
                results.push(write_back(key, tile, &buf[at..at + TILE_SIZE as usize]));
            }
        }
    }
    results
}
