//! The end of a promotion batch, once its copies have completed (or failed): bind the tiles' aliases into
//! the sparse window and mark them ready, or roll the batch back. Shared by the synchronous upload (the
//! worker calls it right after its fence wait) and the pipelined one (`vram_tiles_pipe`: the finisher thread
//! calls it after the batch's fence signalled), so both end the same way.

use std::sync::Arc;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};

use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::PageKey;
use victory_vulkan::sparse_window::slabs::TileSlabPool;

use super::super::vram_host::unprotect;
use super::phase;
use super::{ALIAS_BINDS, PROMOTED, REG, TileState, UPLOAD_BYTES, fast, publish_prot, start_tick};

/// A tile made by a batch: its page, whether its views are GPU-written, and its state.
pub(super) struct Made {
    pub(super) key: PageKey,
    pub(super) prot_none: bool,
    pub(super) tile: Arc<TileState>,
}

/// `uploaded == false`: demote every tile of the batch, mark it failed and free its slot. Otherwise bind
/// each live tile's aliases (`punch` list returned for the caller's `punch_tiles`) and set it ready.
pub(super) fn finish_batch(
    made: Vec<Made>,
    uploaded: bool,
    copied_bytes: u64,
    pool: &TileSlabPool,
    device: &victory_vulkan::device::Device,
    now: u64,
    fast: bool,
) {
    if !uploaded {
        roll_back(made, pool, now, fast);
        return;
    }
    // A dispatch that writes one of these pages once was recorded while the copy ran: it writes the host page, so the tile must not be shown.
    let (back, made): (Vec<_>, Vec<_>) = {
        let aliases: Vec<Vec<u64>> = {
            let reg = REG.lock_for(super::remap_fast::Inflight::None);
            made.iter().map(|m| reg.get(m.key).filter(|e| Arc::ptr_eq(&e.tile, &m.tile)).map_or_else(Vec::new, |e| e.aliases.iter().copied().collect())).collect()
        };
        let mut aliases = aliases.into_iter();
        made.into_iter().partition(|_| super::rare::take_back(aliases.next().unwrap_or_default()))
    };
    if !back.is_empty() {
        roll_back(back, pool, now, fast);
    }
    if made.is_empty() {
        return;
    }
    let bind_span = phase::Span::begin();
    UPLOAD_BYTES.fetch_add(copied_bytes, Relaxed);
    let mut punch_list = Vec::new();
    {
        let mut reg = REG.lock_counting_for(Some(&phase::REG_WAIT_WALL), super::remap_fast::Inflight::None);
        let held = phase::Held::now();
        let mut batch_binds = if fast { Vec::with_capacity(made.len()) } else { Vec::new() };
        for m in &made {
            if m.tile.dead.load(SeqCst) {
                m.tile.ready.set(false);
                continue;
            }
            if let Some(entry) = reg.get(m.key) {
                for &alias_va in &entry.aliases {
                    let s = m.tile.slot;
                    if fast {
                        batch_binds.push((alias_va, GRANULE, s.memory, Some(s.memory_type), s.memory_offset));
                    } else {
                        let _ = victory_vulkan::sparse_window::enqueue_bind(
                            device, alias_va, GRANULE, s.memory, Some(s.memory_type), s.memory_offset,
                        );
                    }
                    ALIAS_BINDS.fetch_add(1, Relaxed);
                }
                PROMOTED.fetch_add(1, Relaxed);
                if m.prot_none && super::super::vram_punch::tiles_punch_enabled() {
                    punch_list.push((m.key, m.tile.clone()));
                }
            }
        }
        if fast && !batch_binds.is_empty() {
            let accepted = victory_vulkan::sparse_window::enqueue_binds(device, &batch_binds);
            if accepted != batch_binds.len() {
                tracing::error!(accepted, want = batch_binds.len(), "vram_tiles: sparse_window rejected tile binds");
            }
        }
        for m in &made {
            if !m.tile.dead.load(SeqCst) {
                reg.set_pending(m.key, false);
                m.tile.ready.set(true);
            }
        }
        publish_prot(&reg);
        start_tick();
        held.end();
    }
    bind_span.end(&phase::BIND_WALL, &phase::BIND_CPU);
    let punch_span = phase::Span::begin();
    super::punch::punch_tiles(&punch_list);
    punch_span.end(&phase::PUNCH_WALL, &phase::PUNCH_CPU);
}

fn roll_back(made: Vec<Made>, pool: &TileSlabPool, now: u64, fast: bool) {
    let mut to_free = Vec::with_capacity(made.len());
    if super::smooth::enabled() {
        let (opening, mut reg) = loop {
            let reg = REG.lock_for(super::remap_fast::Inflight::None);
            let mut vas = Vec::new();
            let mut live = Vec::new();
            for m in &made {
                if let Some(e) = reg.get(m.key)
                    && Arc::ptr_eq(&e.tile, &m.tile)
                {
                    vas.extend(e.aliases.iter().copied());
                    live.push(m.tile.clone());
                }
            }
            let ranges = fast::coalesce_page_ranges(vas);
            if ranges.is_empty() {
                break (None, reg);
            }
            match phase::open::try_open(&ranges) {
                Some(opening) => {
                    for t in &live {
                        t.dead.store(true, SeqCst);
                    }
                    super::smooth::note_protect_outside_reg();
                    let reg = opening.run(reg, || unprotect(&ranges), || REG.lock_for(super::remap_fast::Inflight::None));
                    break (Some(opening), reg);
                }
                None => {
                    super::smooth::note_remap_wait();
                    drop(reg);
                    phase::open::wait_remaps(&ranges);
                }
            }
        };
        for m in made {
            let _ = if fast {
                reg.demote_page_cooldown(m.key, now, 30, 3, false)
            } else {
                reg.demote_page(m.key, true, false)
            };
            m.tile.ready.set(false);
            to_free.push(m.tile);
        }
        publish_prot(&reg);
        drop(reg);
        drop(opening);
        for t in to_free {
            pool.free_tile(t.slot.slab_id, t.slot.slot_idx);
        }
        return;
    }
    {
        let mut reg = REG.lock_for(super::remap_fast::Inflight::None);
        let mut demoted_vas = Vec::new();
        for m in made {
            let demoted = if fast {
                reg.demote_page_cooldown(m.key, now, 30, 3, false)
            } else {
                reg.demote_page(m.key, true, false)
            };
            if let Some((_, aliases)) = demoted {
                if fast {
                    demoted_vas.extend(aliases);
                } else {
                    let ranges: Vec<(u64, u64)> = aliases.into_iter().map(|a| (a, GRANULE)).collect();
                    unprotect(&ranges);
                }
            }
            m.tile.ready.set(false);
            to_free.push(m.tile);
        }
        if fast && !demoted_vas.is_empty() {
            unprotect(&fast::coalesce_page_ranges(demoted_vas));
        }
        publish_prot(&reg);
    }
    for t in to_free {
        pool.free_tile(t.slot.slab_id, t.slot.slot_idx);
    }
}
