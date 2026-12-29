//! Whether a run of published words covers a view.

use super::*;

/// Like [`lookup`], also returning the tagged title address when `fast_on` and the run's published
/// granule span already covers `buf..buf + size` at `win_gen`.
#[inline]
pub(super) fn lookup_tagged(keys: &Keys, buf: u64, size: u32, win_gen: u64, fast_on: bool) -> Option<(u64, Option<u64>)> {
    let end = buf.checked_add(u64::from(size.max(1)))?;
    RUNS_HERE.with(|cell| {
        let mut c = cell.borrow_mut();
        let len = c.len;
        if len == 0 {
            return None;
        }
        let r0 = &c.runs[0];
        if r0.lo <= buf && end <= r0.hi && r0.keys == *keys {
            let dev = r0.device + (buf - r0.lo);
            let tag = (fast_on && r0.pub_lo <= buf && end <= r0.pub_hi && r0.win_gen == win_gen)
                .then(|| victory_shader::emit::TITLE_ADDR_TAG | (buf - victory_shader::emit::TITLE_WINDOW_BASE));
            return Some((dev, tag));
        }
        if len >= 4 && victory_blood::table_scan_v2::enabled() {
            let mut valid = 0u64;
            for i in 1..len {
                if c.runs[i].keys == *keys {
                    valid |= 1u64 << i;
                }
            }
            if let Some(i) = victory_blood::table_scan_v2::find_run_avx2(&c.lo, &c.hi, valid, buf, end, len) {
                let r = &c.runs[i];
                let dev = r.device + (buf - r.lo);
                let tag = (fast_on && r.pub_lo <= buf && end <= r.pub_hi && r.win_gen == win_gen)
                    .then(|| victory_shader::emit::TITLE_ADDR_TAG | (buf - victory_shader::emit::TITLE_WINDOW_BASE));
                c.swap(0, i);
                return Some((dev, tag));
            }
            return None;
        }
        for i in 1..len {
            let r = &c.runs[i];
            if r.lo <= buf && end <= r.hi && r.keys == *keys {
                let dev = r.device + (buf - r.lo);
                let tag = (fast_on && r.pub_lo <= buf && end <= r.pub_hi && r.win_gen == win_gen)
                    .then(|| victory_shader::emit::TITLE_ADDR_TAG | (buf - victory_shader::emit::TITLE_WINDOW_BASE));
                c.swap(0, i);
                return Some((dev, tag));
            }
        }
        None
    })
}

/// Extends (or replaces) the published granule span on the active run covering `buf..buf + size` after
/// `title_stamp::word_published` succeeded.
pub(super) fn update_run_published(keys: &Keys, buf: u64, size: u32, pub_lo: u64, pub_hi: u64, win_gen: u64) {
    let Some(end) = buf.checked_add(u64::from(size.max(1))) else { return };
    if Keys::now() != Some(*keys) || crate::resource::title_stamp::windows_gen() != win_gen {
        return;
    }
    RUNS_HERE.with(|cell| {
        let mut c = cell.borrow_mut();
        let len = c.len;
        for idx in 0..len {
            let r = &mut c.runs[idx];
            if r.lo <= buf && end <= r.hi && r.keys == *keys {
                let clo = pub_lo.max(r.lo);
                let chi = pub_hi.min(r.hi);
                if clo >= chi {
                    return;
                }
                if r.win_gen == win_gen && r.pub_lo < r.pub_hi {
                    if clo <= r.pub_hi && chi >= r.pub_lo {
                        r.pub_lo = r.pub_lo.min(clo);
                        r.pub_hi = r.pub_hi.max(chi);
                    } else {
                        r.pub_lo = clo;
                        r.pub_hi = chi;
                    }
                } else {
                    r.pub_lo = clo;
                    r.pub_hi = chi;
                    r.win_gen = win_gen;
                }
                c.sync_pub(idx);
                return;
            }
        }
    });
}

/// Snapshot `(keys, since, win_gen)` for `table_cache`'s Stage 2b fast-skip loop.
#[inline]
pub(in crate::list) fn scan_fast_keys() -> Option<(KeysOut, u64, u64)> {
    let (keys, since) = scan_keys_and_epoch()?;
    let win_gen = crate::resource::title_stamp::windows_gen();
    Some((KeysOut(keys), since, win_gen))
}

/// Returns `false` if imports, mirrors, tiles, or device-local windows changed since [`scan_fast_keys`].
#[inline]
pub(in crate::list) fn scan_fast_valid(keys: KeysOut, since: u64, win_gen: u64) -> bool {
    super::super::stamp_index::epoch() == since
        && Keys::now() == Some(keys.0)
        && crate::resource::title_stamp::windows_gen() == win_gen
}

/// Whether `title..title + size` lies inside a published, window-free granule span of a run under `keys`.
#[inline]
fn run_covers_tagged(keys: &Keys, title: u64, size: u32, win_gen: u64) -> bool {
    let Some(end) = title.checked_add(u64::from(size.max(1))) else { return false };
    RUNS_HERE.with(|cell| {
        let mut c = cell.borrow_mut();
        let len = c.len;
        if len == 0 {
            return false;
        }
        let r0 = &c.runs[0];
        if r0.pub_lo <= title && end <= r0.pub_hi && r0.win_gen == win_gen && r0.keys == *keys {
            return true;
        }
        if len >= 4 && victory_blood::table_scan_v2::enabled() {
            let mut valid = 0u64;
            for i in 1..len {
                if c.runs[i].win_gen == win_gen && c.runs[i].keys == *keys {
                    valid |= 1u64 << i;
                }
            }
            if let Some(i) = victory_blood::table_scan_v2::find_run_avx2(&c.pub_lo, &c.pub_hi, valid, title, end, len) {
                c.swap(0, i);
                return true;
            }
            return false;
        }
        for i in 1..len {
            let r = &c.runs[i];
            if r.pub_lo <= title && end <= r.pub_hi && r.win_gen == win_gen && r.keys == *keys {
                c.swap(0, i);
                return true;
            }
        }
        false
    })
}

/// Stage 2b (`VICTORY_TITLE_ADDR_FAST=1`): returns `true` if the sealed, already-tagged root-table slot
/// at `slot_addr` is covered by a current published `stamp_cbv::Run`, skipping memo, CAS, and `stamp_index`.
#[inline]
pub(in crate::list) fn fast_skip_tagged(slot_addr: u64, words: [u32; 3], keys: KeysOut, win_gen: u64) -> bool {
    use std::sync::atomic::{AtomicU32, Ordering::Acquire};
    use victory_shader::emit::{TITLE_ADDR_TAG, TITLE_SPAN_BITS, TITLE_WINDOW_BASE};
    let kind = words[2] >> 30;
    let tiles_on = keys.0.tiles_on();
    if kind == 0 && tiles_on {
        return false;
    }
    if super::super::heap_transient::indexed(slot_addr) {
        return false;
    }
    // SAFETY: `slot_addr..slot_addr + 32` is readable (`max_slots_at`); read `+12..+32` together.
    let tail = unsafe { ((slot_addr + 12) as *const [u32; 5]).read_unaligned() };
    if (tail[2] & 0x8000_0000) == 0 || tail[4] != super::super::stamp::seal_of(words[1], words[2]) {
        return false;
    }
    // Re-check generation word after tail load (matching `stamp_cas::holds` ordering).
    // SAFETY: `slot_addr + 8` is 4-byte aligned inside the readable 32-byte slot.
    let w8_now = if (slot_addr + 8).is_multiple_of(4) {
        unsafe { AtomicU32::from_ptr((slot_addr + 8) as *mut u32).load(Acquire) }
    } else {
        unsafe { ((slot_addr + 8) as *const u32).read_unaligned() }
    };
    if w8_now != words[2] {
        return false;
    }
    let size = tail[0];
    let w16 = u64::from(tail[1]) | (u64::from(tail[2]) << 32);
    let off = w16 & !TITLE_ADDR_TAG;
    if off >> TITLE_SPAN_BITS != 0 {
        return false;
    }
    let title = TITLE_WINDOW_BASE + off;
    if !run_covers_tagged(&keys.0, title, size, win_gen) {
        return false;
    }
    match kind {
        1 => {
            if crate::descriptor::constant_view(words) != Some((title, size))
                || tail[3] != super::super::stamp_view::cbv_stride()
            {
                return false;
            }
        }
        2 => {
            let recording = super::super::table_shared::recording();
            let note_writes = tiles_on;
            if recording || note_writes {
                let Some((id, addr)) = crate::descriptor::placed_record(words) else { return false };
                if addr == 0 {
                    return false;
                }
                let Some(shape) = placed::lookup(id) else { return false };
                if addr.wrapping_add(shape.off) != title || shape.size != size || tail[3] != shape.word6 {
                    return false;
                }
                if shape.unordered {
                    if note_writes {
                        let _phase = super::super::stamp_stall::table_phase(super::super::stamp_stall::Phase::Written, title);
                        let len = u64::from(size).max(1);
                        crate::phys::vram_tiles_wait::note_view(title, len);
                        crate::phys::vram_tiles::written::note_range(title, len);
                    }
                } else if recording {
                    let owner = addr as usize;
                    super::super::table_shared::note_texture(owner, shape.volatile);
                    let owner_key = placed::with_desc(id, |desc| crate::hazard::placed_owner(addr, desc));
                    if let Some(key) = owner_key
                        && key != owner
                    {
                        super::super::table_shared::note_texture(key, shape.volatile);
                    }
                }
            }
        }
        _ => {}
    }
    // Keep `UNINDEXED` accurate for `table_shared` invalidation on import retire (1 Acquire load in steady state).
    super::super::stamp_memo::note_unindexed_range(title, 1, 0);
    true
}

/// Starts a run from the answers the tables just gave for `buf..buf + size` (`dev`), when `keys` still hold.
/// Returns `true` if `Keys::now() == Some(keys)` was verified.
pub(super) fn build(keys: Keys, buf: u64, size: u32, dev: u64, placed: bool, published: Option<(u64, u64, u64)>) -> bool {
    if dev == 0 || dev == buf || size == 0 {
        return false;
    }
    let Some(span) = crate::resource::host_span(buf, u64::from(size)) else { return false };
    if span.device + (buf - span.start) != dev {
        return false;
    }
    let Some(room_end) = crate::resource::device_room_end(buf, dev) else { return false };
    let hi = span.end.min(room_end);
    if hi <= buf || Keys::now() != Some(keys) {
        return false;
    }
    let (pub_lo, pub_hi, win_gen) = match published {
        Some((lo, p_hi, wg)) if crate::resource::title_stamp::windows_gen() == wg => {
            let clo = lo.max(span.start);
            let chi = p_hi.min(hi);
            if clo < chi { (clo, chi, wg) } else { (0, 0, 0) }
        }
        _ => (0, 0, 0),
    };
    RUNS_HERE.with(|cell| {
        let mut c = cell.borrow_mut();
        let entry = Run { lo: span.start, hi, device: span.device, pub_lo, pub_hi, win_gen, keys };
        let len = c.len;
        if let Some(at) = (0..len).find(|&i| c.runs[i].lo == span.start) {
            let prev = c.runs[at];
            let mut merged = entry;
            if pub_lo < pub_hi && prev.keys == keys && prev.win_gen == win_gen && prev.pub_lo < prev.pub_hi
                && pub_lo <= prev.pub_hi && pub_hi >= prev.pub_lo
            {
                merged.pub_lo = prev.pub_lo.min(pub_lo);
                merged.pub_hi = prev.pub_hi.max(pub_hi);
            }
            c.set(at, merged);
            if at > 0 {
                c.swap(0, at);
            }
        } else if len < RUNS {
            c.set(len, entry);
            if len > 0 {
                c.swap(0, len);
            }
            c.len = len + 1;
        } else {
            // Prefer replacing a stale run from an older key generation; otherwise evict the tail.
            let victim = (0..RUNS).rev().find(|&i| c.runs[i].keys != keys).unwrap_or(RUNS - 1);
            c.set(victim, entry);
            c.rotate_head(victim);
        }
    });
    count(if placed { PLACED + RUN_BUILT } else { RUN_BUILT });
    true
}
