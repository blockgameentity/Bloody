//! `VICTORY_TABLE_MIRROR=1`, `=issue` or `=issue-all` (off by default; [`Mode`]): the stamped root tables of a draw or dispatch,
//! copied into device-local memory beside the root-parameter slice that names them.
//!
//! # Why
//!
//! A compute or graphics program reads `block[slot]` (the parameter slice: `Class::Upload`, ReBAR VRAM), then
//! the 32-byte view record at `table + off` (the title's own memory: a host-memory import read over PCIe),
//! and only then the data. Every `resolve_table_view_root` / `resolve_table_bounds_root` is such a read, and
//! the emitter's helpers are control-flow barriers (the load sits behind the `live && inside` branch and its
//! result feeds the reach search straight away), so a kernel with N resolves pays N dependent PCIe round
//! trips of ~1-2 us before its first data access. The guard's own tables (header, range table) already sit in
//! VRAM; the table is the one host-resident level left. Placing a copy of it in VRAM turns each of those
//! round trips into a VRAM load (~0.4 us). `docs/status/table-chain-2026-12-20.md` has the chain, the census
//! and the gate (`G21`) that measures it.
//!
//! # Layout
//!
//! One companion area of [`area_bytes`] bytes per parameter slice, in a second `Class::Upload` buffer of
//! `PARAMETERS_SLICES x area` bytes (128 MiB at the 2 KiB default). Area `i` belongs to slice `i`, so the
//! lifetime rule of the slice ring (`write_slice` claims a slice only after every submission that carried it
//! completed, `slice_carry`) covers the area too: nothing here waits for the GPU. A table takes
//! `(len + PAD)` rounded to [`ALIGN`] bytes, the `PAD` bytes written as zeros so a read just past the copied
//! extent finds no view tag (a record of the title's neighbouring memory is not read as one).
//!
//! The whole buffer is one range of the guard's import table ([`crate::sanitize::imported`]): a table's reach
//! is the bytes to the end of the ring, so `ptr_check_root_reach` admits the copied extent and
//! `table_slot_fits` is the same one compare it was.
//!
//! # What this module does not decide
//!
//! Which root slots are tables, how long a table is and when its copy is stale are the recorder's
//! (`victory-gpu` `list/table_mirror.rs`). Here: the area arithmetic ([`plan`], [`Area`]), the copy
//! ([`Area::place`]) and the rewrite of a slice's root word ([`patch_slice`]).

use std::sync::OnceLock;

use smallvec::SmallVec;

use crate::pipeline::{PARAMETERS_SLICES, PARAMETERS_SLICE_BYTES};

/// Default bytes of the area every parameter slice owns (64 table slots of 32 bytes).
pub const DEFAULT_AREA_BYTES: u32 = 2048;

/// [`DEFAULT_AREA_BYTES`] of [`Mode::Issue`] (64 MiB in all): 30 table slots, or fewer and their constants.
pub const ISSUE_AREA_BYTES: u32 = 1024;

/// Alignment of a table's copy inside its area.
pub const ALIGN: u32 = 64;

/// Zero bytes after a copied table.
pub const PAD: u32 = 64;

/// Tables one area can hold at most.
pub const MAX_TABLES: usize = 4;

/// When a table is copied.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// `VICTORY_TABLE_MIRROR=1`: at the publish, again at the issue when its digest moved.
    Publish,
    /// `VICTORY_TABLE_MIRROR=issue`: once, just before the submission that carries the slice is recorded, compute
    /// slices only, the small constant buffers its records name with it (`victory-gpu` `list/table_mirror_issue.rs`).
    Issue,
    /// `VICTORY_TABLE_MIRROR=issue-all`: [`Mode::Issue`] for graphics slices too. The areas are the same: no more memory.
    IssueAll,
}

impl Mode {
    /// Whether the copy is made when the submission is recorded.
    pub fn at_issue(self) -> bool {
        self != Mode::Publish
    }
}

/// `capture`: a frame capture is on. It finds the tables by the addresses in the slices, which the issue modes have moved by then.
fn mode_of(v: Option<&str>, capture: bool) -> Option<Mode> {
    match v.map(str::trim) {
        Some("1") => Some(Mode::Publish),
        Some("issue") if !capture => Some(Mode::Issue),
        Some("issue-all") if !capture => Some(Mode::IssueAll),
        _ => None,
    }
}

/// What `VICTORY_TABLE_MIRROR` asks for. Read once.
pub fn mode() -> Option<Mode> {
    static MODE: OnceLock<Option<Mode>> = OnceLock::new();
    *MODE.get_or_init(|| {
        let capture = std::env::var_os("VICTORY_CAPTURE").is_some_and(|v| !v.is_empty() && v != "0");
        mode_of(std::env::var("VICTORY_TABLE_MIRROR").ok().as_deref(), capture)
    })
}

/// Whether the switch asks for the mirror.
pub fn requested() -> bool {
    mode().is_some()
}

/// Bytes of one slice's area (`VICTORY_TABLE_MIRROR_AREA`, a multiple of [`ALIGN`], 256..=16384).
pub fn area_bytes_from_env() -> u32 {
    let asked = std::env::var("VICTORY_TABLE_MIRROR_AREA").ok().and_then(|v| v.trim().parse::<u32>().ok());
    clamp_area(asked.unwrap_or(if mode().is_some_and(Mode::at_issue) { ISSUE_AREA_BYTES } else { DEFAULT_AREA_BYTES }))
}

/// `bytes` rounded up to [`ALIGN`] and held to 256..=16384.
pub fn clamp_area(bytes: u32) -> u32 {
    bytes.next_multiple_of(ALIGN).clamp(256, 16384)
}

/// Bytes a table of `len` bytes takes in an area: its copy and its zero pad, aligned.
pub fn footprint(len: u32) -> u32 {
    len.saturating_add(PAD).checked_next_multiple_of(ALIGN).unwrap_or(u32::MAX)
}

/// Where each of `lens` (bytes of the tables, in root order) goes in an area of `area` bytes: its byte offset,
/// or `None` for a table that no longer fits (first fit in order: a later, smaller table may still go in).
pub fn plan(area: u32, lens: &[u32]) -> SmallVec<[Option<u32>; MAX_TABLES]> {
    let mut at = 0u32;
    lens.iter()
        .take(MAX_TABLES)
        .map(|&len| {
            let take = footprint(len);
            if len == 0 || at.checked_add(take).is_none_or(|end| end > area) {
                return None;
            }
            let here = at;
            at += take;
            Some(here)
        })
        .collect()
}

/// The mirror buffer: where it is mapped, its device address and the bytes of one slice's area.
#[derive(Clone, Copy, Debug)]
pub struct Area {
    ptr: usize,
    dev: u64,
    area: u32,
}

impl Area {
    /// # Safety
    /// `ptr` is a live writable mapping of `PARAMETERS_SLICES * area` bytes at device address `dev` that
    /// outlives every use of the value.
    pub unsafe fn new(ptr: usize, dev: u64, area: u32) -> Self {
        Self { ptr, dev, area }
    }

    /// Bytes of one slice's area.
    pub fn area(&self) -> u32 {
        self.area
    }

    /// Bytes of the whole buffer.
    pub fn total(&self) -> u64 {
        PARAMETERS_SLICES * u64::from(self.area)
    }

    /// The device address of byte `off` of slice `idx`'s area.
    pub fn device(&self, idx: u32, off: u32) -> u64 {
        self.dev + u64::from(idx) * u64::from(self.area) + u64::from(off)
    }

    /// Copies `bytes` to byte `off` of slice `idx`'s area. `false`, and nothing written, when they leave it.
    pub fn put(&self, idx: u32, off: u32, bytes: &[u8]) -> bool {
        if u64::from(idx) >= PARAMETERS_SLICES || off as usize + bytes.len() > self.area as usize {
            return false;
        }
        let to = (self.ptr + idx as usize * self.area as usize + off as usize) as *mut u8;
        // SAFETY: inside the mapping (checked above), which nothing else borrows; `bytes` is ordinary memory.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to, bytes.len()) };
        true
    }

    /// Copies `len` bytes from `src` to byte `off` of slice `idx`'s area, then zeroes the [`PAD`] after them,
    /// and returns the device address of the copy. `None` when `idx` is outside the ring or the copy and its
    /// pad leave the area.
    ///
    /// # Safety
    /// `src..src + len` is readable.
    pub unsafe fn place(&self, idx: u32, off: u32, src: *const u8, len: u32) -> Option<u64> {
        let end = off.checked_add(footprint(len))?;
        if u64::from(idx) >= PARAMETERS_SLICES || len == 0 || end > self.area {
            return None;
        }
        let to = (self.ptr + idx as usize * self.area as usize + off as usize) as *mut u8;
        // SAFETY: `to..to + footprint(len)` is inside the mapping (checked above); `src` is the caller's.
        unsafe {
            std::ptr::copy_nonoverlapping(src, to, len as usize);
            std::ptr::write_bytes(to.add(len as usize), 0, (footprint(len) - len) as usize);
        }
        Some(self.device(idx, off))
    }
}

static AREA: OnceLock<Area> = OnceLock::new();

/// The open mirror, when [`open`] made one.
pub fn area() -> Option<&'static Area> {
    AREA.get()
}

/// Makes the mirror buffer when the switch asks for it and the device can: `Ok(true)` when open.
pub fn open(device: &crate::device::Device) -> Result<bool, String> {
    if !requested() {
        return Ok(false);
    }
    if AREA.get().is_some() {
        return Ok(true);
    }
    if !device.extensions.buffer_device_address {
        return Err("no bufferDeviceAddress: the table mirror needs the area's address".to_owned());
    }
    let area = area_bytes_from_env();
    let bytes = PARAMETERS_SLICES * u64::from(area);
    // SAFETY: the device is live and outlives this heap, which is never freed.
    let mut heap = unsafe { device.heap(crate::resource::Class::Upload, bytes)? };
    let (Some(dev), Some(ptr)) = (heap.address(), heap.pointer()) else {
        return Err("the table mirror heap has no device address or no mapping".to_owned());
    };
    if let Err(e) = crate::guard_form::admit(dev, bytes, false) {
        // SAFETY: made above on this device; nothing names it.
        unsafe { heap.destroy(device.device()) };
        return Err(e);
    }
    // The memory lasts as long as the device: forgetting the handle keeps it (as the guard's table does).
    std::mem::forget(heap);
    // SAFETY: the heap was asked for `bytes`, is mapped and never freed.
    unsafe { std::ptr::write_bytes(ptr.as_ptr(), 0, bytes as usize) };
    crate::sanitize::imported(dev, bytes);
    // SAFETY: as above.
    let _ = AREA.set(unsafe { Area::new(ptr.as_ptr() as usize, dev, area) });
    tracing::info!(
        area,
        total_mib = bytes >> 20,
        address = format_args!("{dev:#x}"),
        "VICTORY_TABLE_MIRROR: the table mirror is in device-local memory"
    );
    Ok(true)
}

/// Rewrites root words of the parameter slice at ring byte `offset`: `(slot, value)`. The slice is the
/// caller's own, written and not yet issued, so nothing reads it while it is patched. `false` when the ring
/// does not exist or a slot is outside the slice's root words.
pub fn patch_slice(offset: u32, words: &[(u32, u64)]) -> bool {
    let done = crate::pipeline::parameters_base().is_some_and(|base| patch_at(base, offset, words));
    if done {
        // `VICTORY_SLICE_LINES` must know these lines, or the root address stays in a later slice.
        for &(slot, _) in words {
            crate::pipeline::parameters_patched(offset as usize + slot as usize * 8);
        }
    }
    done
}

/// [`patch_slice`] over the ring mapped at `base`.
fn patch_at(base: usize, offset: u32, words: &[(u32, u64)]) -> bool {
    if u64::from(offset) + PARAMETERS_SLICE_BYTES > crate::pipeline::PARAMETERS_BYTES || words.iter().any(|(s, _)| *s >= 64) {
        return false;
    }
    for &(slot, value) in words {
        // SAFETY: the slice is inside the mapped ring (checked above) and `slot < 64` is inside its 512 root bytes.
        unsafe { ((base + offset as usize) as *mut u64).add(slot as usize).write_unaligned(value) };
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arena(area: u32) -> (Vec<u8>, Area) {
        // Only the first few areas are touched: a small allocation stands for the ring by keeping `idx` small.
        let mut buf = vec![0xAAu8; 8 * area as usize];
        let a = unsafe { Area::new(buf.as_mut_ptr() as usize, 0x7000_0000_0000, area) };
        (buf, a)
    }

    #[test]
    fn a_footprint_keeps_a_zero_pad_and_the_alignment() {
        assert_eq!(footprint(32), 128);
        assert_eq!(footprint(64), 128);
        assert_eq!(footprint(1), 128);
        assert_eq!(footprint(320), 384);
        assert!(footprint(7).is_multiple_of(ALIGN) && footprint(7) >= 7 + PAD);
    }

    #[test]
    fn tables_take_the_area_in_order_and_one_that_does_not_fit_is_left_out() {
        let p = plan(2048, &[352, 704, 1500, 96]);
        assert_eq!(p.as_slice(), &[Some(0), Some(448), None, Some(1216)], "first fit: the big one is out, the small one follows");
        assert_eq!(plan(256, &[0, 32]).as_slice(), &[None, Some(0)], "an empty table is not placed");
        assert_eq!(plan(2048, &[32; 6]).len(), MAX_TABLES);
        let q = plan(2048, &[u32::MAX]);
        assert_eq!(q.as_slice(), &[None], "an absurd length does not overflow");
    }

    #[test]
    fn the_copy_lands_in_its_slices_area_and_is_followed_by_zeros() {
        let (buf, a) = arena(512);
        let src: Vec<u8> = (0..96u32).map(|i| i as u8 | 1).collect();
        let dev = unsafe { a.place(3, 64, src.as_ptr(), 96) }.unwrap();
        assert_eq!(dev, 0x7000_0000_0000 + 3 * 512 + 64);
        let at = 3 * 512 + 64;
        assert_eq!(&buf[at..at + 96], src.as_slice());
        assert!(buf[at + 96..at + footprint(96) as usize].iter().all(|&b| b == 0), "the pad is zero, not the previous lap's bytes");
        assert_eq!(buf[at - 1], 0xAA, "nothing before the copy is touched");
        assert_eq!(buf[at + footprint(96) as usize], 0xAA, "nothing after the pad is touched");
        assert_eq!(buf[2 * 512], 0xAA, "another slice's area is untouched");
    }

    #[test]
    fn a_copy_that_would_leave_its_area_is_refused_before_a_byte_moves() {
        let (buf, a) = arena(256);
        let src = [1u8; 300];
        assert!(unsafe { a.place(0, 0, src.as_ptr(), 300) }.is_none());
        assert!(unsafe { a.place(0, 192, src.as_ptr(), 100) }.is_none(), "the pad counts against the area");
        assert!(unsafe { a.place(0, 0, src.as_ptr(), 0) }.is_none());
        assert!(unsafe { a.place(PARAMETERS_SLICES as u32, 0, src.as_ptr(), 32) }.is_none());
        assert!(buf.iter().all(|&b| b == 0xAA));
    }

    #[test]
    fn a_second_lap_replaces_the_bytes_and_the_pad_of_the_first() {
        let (buf, a) = arena(512);
        let long = [7u8; 224];
        unsafe { a.place(1, 0, long.as_ptr(), 224) }.unwrap();
        let short = [9u8; 64];
        unsafe { a.place(1, 0, short.as_ptr(), 64) }.unwrap();
        let at = 512;
        assert_eq!(&buf[at..at + 64], &short);
        assert!(buf[at + 64..at + 128].iter().all(|&b| b == 0));
        assert!(buf[at + 128..at + 224].iter().all(|&b| b == 7), "past the new footprint the old lap's bytes stay: nothing reads them");
    }

    #[test]
    fn a_patch_rewrites_only_the_named_root_words_of_its_slice() {
        // 64 MiB of zeros, untouched pages never committed.
        let mut ring = vec![0u8; crate::pipeline::PARAMETERS_BYTES as usize];
        let base = ring.as_mut_ptr() as usize;
        let slice = 5 * PARAMETERS_SLICE_BYTES as u32;
        let at = |slot: usize| slice as usize + slot * 8;
        for slot in 0..128 {
            ring[at(slot)..at(slot) + 8].copy_from_slice(&(0x1000 + slot as u64).to_le_bytes());
        }
        assert!(patch_at(base, slice, &[(0, 0xAAAA_0000_0000_0000), (3, 0xBBBB)]));
        let word = |slot: usize| u64::from_le_bytes(ring[at(slot)..at(slot) + 8].try_into().unwrap());
        assert_eq!((word(0), word(3)), (0xAAAA_0000_0000_0000, 0xBBBB));
        assert_eq!((word(1), word(2), word(4), word(63), word(64)), (0x1001, 0x1002, 0x1004, 0x103f, 0x1040), "no other word moves");
        let before = word(0);
        assert!(!patch_at(base, slice, &[(64, 1)]), "a constants slot is not a root word");
        assert!(!patch_at(base, crate::pipeline::PARAMETERS_BYTES as u32 - 4, &[(0, 1)]), "a slice outside the ring is refused");
        assert_eq!(word(0), before);
    }

    #[test]
    fn the_switch_names_when_the_copy_is_made() {
        assert_eq!(mode_of(None, false), None);
        assert_eq!(mode_of(Some("0"), false), None);
        assert_eq!(mode_of(Some("1"), true), Some(Mode::Publish));
        assert_eq!(mode_of(Some(" issue "), false), Some(Mode::Issue));
        assert_eq!(mode_of(Some("issue-all"), false), Some(Mode::IssueAll));
        assert!(Mode::Issue.at_issue() && Mode::IssueAll.at_issue() && !Mode::Publish.at_issue());
        assert_eq!(mode_of(Some("issue"), true), None, "off in a frame capture");
        assert_eq!(mode_of(Some("issue-all"), true), None);
    }

    #[test]
    fn put_stays_inside_the_slices_area() {
        let (buf, a) = arena(256);
        assert!(a.put(2, 192, &[5; 64]));
        assert!(!a.put(2, 193, &[6; 64]) && !a.put(PARAMETERS_SLICES as u32, 0, &[6]));
        assert!(buf[704..768].iter().all(|&b| b == 5));
        assert!(buf[..704].iter().chain(&buf[768..]).all(|&b| b == 0xAA));
    }

    #[test]
    fn area_sizes_are_held_to_the_supported_range() {
        assert_eq!(clamp_area(1), 256);
        assert_eq!(clamp_area(2000), 2048);
        assert_eq!(clamp_area(1 << 20), 16384);
        assert_eq!(clamp_area(DEFAULT_AREA_BYTES), DEFAULT_AREA_BYTES);
    }
}
