//! The stamped length of a buffer view never runs past the device range its address lies in.
//!
//! A stamp writes the view's device address (`resource::stamp_device_address`: the mirror or
//! import holding the title address) and its byte length. `VICTORY_VIEW_DIRECT` (the emitter's
//! `view_direct.rs`) bounds an access by that length, `min`'d with the guard table's reach from
//! the address; this keeps the length itself honest too: a view longer than the room left in
//! its import (an import cut short at a P3 chunk or run end, a mirror's end) is stamped with
//! that room, so the bytes `[dev, dev + len)` are all device memory backing the title's bytes.
//! Past them lie another import's pages, or none: a store there would land in someone else's
//! memory or fault. A view whose address no import or mirror holds keeps the title's raw
//! pointer (`device_address_of`), which no range of the guard table holds either: every access
//! through it is refused whatever its length, so its length is left as it was.
//!
//! `VICTORY_STAMP_ROOM=0` = old (lengths as the descriptor says). Counters `stamp_room.*`.

use std::sync::atomic::{AtomicU64, Ordering};

static CHECKED: AtomicU64 = AtomicU64::new(0);
static CLAMPED: AtomicU64 = AtomicU64::new(0);
static CLAMPED_BYTES: AtomicU64 = AtomicU64::new(0);
static UNBACKED: AtomicU64 = AtomicU64::new(0);
/// Clamps that cut a view under 1 GiB to less than half: a short run, not an arena-wide view.
static SHORT: AtomicU64 = AtomicU64::new(0);
static LOGGED: AtomicU64 = AtomicU64::new(0);
/// Short cuts by what follows the room (`resource::room_end`): nothing there (a hole), a window of
/// another buffer (scattered chunks), a window of the same buffer (scattered backing pages), and
/// whether the cut view lies in the VRAM pool (host import impossible: its pages are protected).
static CUT_GAP: AtomicU64 = AtomicU64::new(0);
static CUT_OTHER: AtomicU64 = AtomicU64::new(0);
static CUT_SAME: AtomicU64 = AtomicU64::new(0);
static CUT_POOL: AtomicU64 = AtomicU64::new(0);
/// Cuts of a page or more that leave at least half of the view.
static TAIL_CUT: AtomicU64 = AtomicU64::new(0);
/// Short clamps whose cut-off tail is readable title memory (a run/import seam, not unbacked pages).
static TAIL_READABLE: AtomicU64 = AtomicU64::new(0);

/// Distinct short-cut views already logged: the same view is stamped again and again, and the first 64
/// lines of b18 were all boot-time repeats of 13 views (the cut views at frame time never showed).
fn first_time(host: u64, byte_size: u32) -> bool {
    static SEEN: parking_lot::Mutex<Option<std::collections::HashSet<(u64, u32)>>> = parking_lot::Mutex::new(None);
    let mut seen = SEEN.lock();
    let set = seen.get_or_insert_with(Default::default);
    set.len() < 4096 && set.insert((host, byte_size))
}

#[inline]
fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_STAMP_ROOM").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[cold]
fn register_counters() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in
        [("checked", &CHECKED), ("clamped", &CLAMPED), ("clamped_bytes", &CLAMPED_BYTES), ("unbacked", &UNBACKED), ("clamped_short", &SHORT), ("clamped_tail", &TAIL_CUT), ("cut_gap", &CUT_GAP), ("cut_other_buffer", &CUT_OTHER), ("cut_same_buffer", &CUT_SAME), ("cut_in_pool", &CUT_POOL), ("clamped_short_tail_readable", &TAIL_READABLE)]
    {
        out.push((format!("stamp_room.{name}"), v.load(Ordering::Relaxed)));
    }
}

/// What [`clamp`] did with a length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Room {
    /// The view fits in its range (or has no length).
    Fits,
    /// The view ran past its range's end and was cut to the room left.
    Clamped,
    /// No import or mirror holds the address: the raw pointer, refused by every guard.
    Unbacked,
}

/// The length to stamp for a view of `byte_size` bytes whose address has `room` bytes left in the
/// device range holding it (`None`: no range holds it).
pub(super) fn clamp(byte_size: u32, room: Option<u64>) -> (u32, Room) {
    match room {
        None => (byte_size, Room::Unbacked),
        Some(room) if u64::from(byte_size) > room => (room as u32, Room::Clamped),
        Some(_) => (byte_size, Room::Fits),
    }
}

/// Counts one checked view, added to the shared row every 256 (every whole stamp of five threads was an atomic add
/// on one line).
fn checked() {
    thread_local! {
        static HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    let n = HERE.get() + 1;
    if n < 256 {
        HERE.set(n);
    } else {
        HERE.set(0);
        CHECKED.fetch_add(u64::from(n), Ordering::Relaxed);
    }
}

/// [`clamp`] of the view at title address `host` stamped with `dev_addr` (0: no address, unchanged).
pub(crate) fn stamped_len(host: Option<u64>, dev_addr: u64, byte_size: u32) -> u32 {
    let Some(host) = host else { return byte_size };
    if dev_addr == 0 || byte_size == 0 || !enabled() {
        return byte_size;
    }
    static REGISTERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !REGISTERED.load(Ordering::Relaxed) {
        register_counters();
        REGISTERED.store(true, Ordering::Relaxed);
    }
    checked();
    let (len, room) = clamp(byte_size, crate::resource::device_room_for(host, dev_addr));
    match room {
        Room::Fits => {}
        Room::Clamped => {
            CLAMPED.fetch_add(1, Ordering::Relaxed);
            CLAMPED_BYTES.fetch_add(u64::from(byte_size - len), Ordering::Relaxed);
            // Under half is left, or a page and more is gone (w345: 6,202 cuts of ~57 KB that nothing named).
            let short = u64::from(len) * 2 < u64::from(byte_size);
            if byte_size < (1 << 30) && (short || byte_size - len >= 4096) {
                (if short { &SHORT } else { &TAIL_CUT }).fetch_add(1, Ordering::Relaxed);
                let end = crate::resource::room_end(host);
                let by = match end {
                    Some(crate::resource::RoomEnd::Gap) => &CUT_GAP,
                    Some(crate::resource::RoomEnd::SameBuffer) => &CUT_SAME,
                    _ => &CUT_OTHER,
                };
                by.fetch_add(1, Ordering::Relaxed);
                let pool = crate::devmem::pool::contains(host);
                if pool {
                    CUT_POOL.fetch_add(1, Ordering::Relaxed);
                }
                // Is the cut-off tail host memory the title can read (a seam between device windows: the
                // loads past the cut are zeros here but real data) or unbacked pages?
                let readable = crate::resource::readable_end(host).unwrap_or(0);
                let tail_readable = readable >= host + u64::from(byte_size);
                if tail_readable {
                    TAIL_READABLE.fetch_add(1, Ordering::Relaxed);
                }
                // Once per distinct view. Even small (< 4 KiB) CBVs / bone palettes cut short at a
                // run seam read zeros past the cut (`VICTORY_LOAD_BOUNDS`).
                if first_time(host, byte_size) && LOGGED.fetch_add(1, Ordering::Relaxed) < 1024 {
                    tracing::info!(
                        "stamp room: a view of {byte_size:#x} bytes at {host:#x} (device {dev_addr:#x}) is cut to {len:#x}; next: {end:?}, in the VRAM pool: {pool}, tail readable: {tail_readable}"
                    );
                }
            }
        }
        Room::Unbacked => {
            UNBACKED.fetch_add(1, Ordering::Relaxed);
        }
    }
    len
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_view_never_reaches_past_its_range() {
        assert_eq!(clamp(256, Some(4096)), (256, Room::Fits));
        assert_eq!(clamp(4096, Some(4096)), (4096, Room::Fits), "exactly to the end");
        assert_eq!(clamp(4097, Some(4096)), (4096, Room::Clamped));
        assert_eq!(clamp(u32::MAX, Some(12)), (12, Room::Clamped));
        assert_eq!(clamp(64, None), (64, Room::Unbacked), "a raw pointer keeps its length: no guard admits it");
        // Every clamped length lies inside the range.
        for (size, room) in [(1u32, 1u64), (100, 3), (7, 70), (u32::MAX, u64::from(u32::MAX) + 9)] {
            let (len, _) = clamp(size, Some(room));
            assert!(u64::from(len) <= room && len <= size);
        }
    }

    #[test]
    fn a_view_across_two_device_contiguous_windows_keeps_its_length() {
        let _serial = crate::test_serial::lock();
        let (start, dev) = (0x6400_0000_0000u64, 0xd400_0000_0000u64);
        crate::resource::hold_import(start, 0x1_0000, 9, dev);
        // The next window: same buffer, device address continues -> one run.
        crate::resource::hold_import(start + 0x1_0000, 0x1_0000, 9, dev + 0x1_0000);
        let room = crate::resource::device_room(start + 0xff00);
        crate::resource::retire_imports(start, start + 0x2_0000);
        assert_eq!(room, Some(0x1_0100));
    }

    #[test]
    fn a_stamp_against_a_real_import_is_cut_to_its_room() {
        let _serial = crate::test_serial::lock();
        // A 64 KiB import window (the table only; no device needed).
        let (start, dev) = (0x6300_0000_0000u64, 0xd300_0000_0000u64);
        crate::resource::hold_import(start, 0x1_0000, 9, dev);
        assert_eq!(crate::resource::device_room(start + 0x100), Some(0xff00));
        assert_eq!(stamped_len(Some(start + 0x100), dev + 0x100, 0x100), 0x100);
        assert_eq!(stamped_len(Some(start + 0x100), dev + 0x100, 0x2_0000), 0xff00);
        assert_eq!(stamped_len(Some(start + 0xfffc), dev + 0xfffc, 16), 4);
        // No address stamped, or no length: unchanged.
        assert_eq!(stamped_len(Some(start), 0, 0x2_0000), 0x2_0000);
        assert_eq!(stamped_len(None, dev, 0x2_0000), 0x2_0000);
        // Past the import: nothing holds it, the raw pointer keeps its length.
        assert_eq!(crate::resource::device_room(start + 0x1_0000), None);
        assert_eq!(stamped_len(Some(start + 0x1_0000), start + 0x1_0000, 32), 32);
        crate::resource::retire_imports(start, start + 0x1_0000);
    }
}

#[cfg(test)]
mod scattered_tests {
    use crate::resource::{RoomEnd, device_room, hold_import, hold_import_at, retire_imports, room_end};

    /// A 256 KiB view over four 64 KiB title windows, as P3 makes them for pages that are
    /// consecutive in the title and scattered in the backing.
    #[test]
    fn a_view_over_scattered_windows_is_cut_where_the_device_address_jumps() {
        let _serial = crate::test_serial::lock();
        let (va, dev) = (0x6500_0000_0000u64, 0xd500_0000_0000u64);
        let w = 0x1_0000u64;
        // Same chunk buffer 5: pages 0 and 1 continue, page 2 is elsewhere in the chunk.
        hold_import_at(va, w, 5, dev, 0);
        hold_import_at(va + w, w, 5, dev + w, w);
        hold_import_at(va + 2 * w, w, 5, dev + 0x40_0000, 0x40_0000);
        // Page 3: another chunk buffer, its own device address.
        hold_import_at(va + 3 * w, w, 6, 0xd600_0000_0000, 0);
        assert_eq!(device_room(va + 0x100), Some(2 * w - 0x100), "cut at the jump inside one chunk");
        assert_eq!(room_end(va + 0x100), Some(RoomEnd::SameBuffer));
        assert_eq!(room_end(va + 2 * w + 8), Some(RoomEnd::OtherBuffer));
        assert_eq!(super::stamped_len(Some(va), dev, 4 * w as u32), 2 * w as u32);
        retire_imports(va, va + 4 * w);
    }

    #[test]
    fn windows_of_two_buffers_that_continue_in_device_space_are_one_room() {
        let _serial = crate::test_serial::lock();
        let (va, dev) = (0x6600_0000_0000u64, 0xd700_0000_0000u64);
        // The sparse window: every window is K + va, whatever chunk buffer holds it.
        hold_import(va, 0x1_0000, 7, dev);
        hold_import(va + 0x1_0000, 0x1_0000, 8, dev + 0x1_0000);
        // Default (`VICTORY_ROOM_JOIN` unset): one room across the buffers; a hole after is a gap.
        assert_eq!(device_room(va), Some(0x2_0000));
        assert_eq!(room_end(va), Some(RoomEnd::Gap));
        retire_imports(va, va + 0x2_0000);
    }
}
