//! Title memory the frame's root parameters name, kept as it was at submission.
//!
//! A replay of `wcap-4` drew no fans where the live run did; the capture reads title memory
//! after the frame, so data the GPU read at submission time and the title (or a streaming
//! write) changed before the capture read it is lost. At each parameter block a submission
//! binds (ring offset from `PushDescriptorBuffer` / `SetDescriptorOffsets` / dynamic offsets),
//! every root slot holding a device address inside an import is followed:
//! - a descriptor table (`VIEW`-tagged 32-byte stamps): each view's bytes, up to
//!   `VICTORY_CAPTURE_VIEW_KEEP_KIB` (default 4096) per view;
//! - any other pointer (a root SRV/CBV): `VICTORY_CAPTURE_ROOT_KEEP_KIB` (default 1024) from it.
//!
//! A span is kept once and again only when its bytes changed since (counted); all of it is bounded
//! by `VICTORY_CAPTURE_KEEP_MIB` (default 768). `compare` says how many spans differ after the frame.

use std::collections::{HashMap, HashSet};

use victory_vulkan::capture::CmdRec;
use victory_vulkan::capture::model::HostData;

use crate::resource::ImportRange;

/// The emitter's view tag (`"vVIE"`).
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");
/// Root slots looked at: 60 and up are the host's (heap base, probe, guard table).
const SLOTS: u64 = 60;
/// Bytes of a table scanned for views.
const TABLE_BYTES: u64 = 4096;

fn kib(var: &str, default: u64) -> u64 {
    std::env::var(var).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default) << 10
}

/// What the frame's root pointers held at submission.
#[derive(Default)]
pub(crate) struct Kept {
    pub recs: Vec<HostData>,
    /// The kept bytes, on disk (`spill`), `len` of them: never in RAM.
    pub store: Option<super::spill::Spill>,
    pub len: u64,
    /// Title address -> (len, hash of the first [`PREFIX`] bytes) of the last kept copy.
    last: HashMap<u64, (u64, u64)>,
    /// What one root slot's pointer names, scanned once a frame (tables are read once).
    slots: HashMap<u64, Vec<(u64, u64)>>,
    /// `(submission, title)` already looked at: a span is checked at most once per submission.
    checked: HashSet<(u32, u64)>,
    pub blocks: u64,
    pub changed_within: u64,
    pub over_budget: u64,
    pub unreadable: u64,
}

/// Bytes of a kept span re-read to tell whether it changed since (the whole span is not re-read:
/// that is tens of GB a frame on the title's submit thread, and the title's watchdog fired, `wcap-5`).
const PREFIX: u64 = 4096;

/// The parameter-block ring offset a command binds, if it binds one.
pub(crate) fn block_offset(rec: &CmdRec) -> Option<u64> {
    match rec {
        CmdRec::PushDescriptorBuffer { offset, .. } => Some(*offset),
        CmdRec::SetDescriptorOffsets { offsets, .. } => offsets.first().copied(),
        CmdRec::BindDescriptorSets { dynamic_offsets, .. } => dynamic_offsets.first().map(|v| u64::from(*v)),
        _ => None,
    }
}

/// The import holding device address `v`, and `v`'s distance into it.
fn import_of(ranges: &[ImportRange], v: u64) -> Option<(&ImportRange, u64)> {
    ranges.iter().find(|r| r.device != 0 && v >= r.device && v < r.device + r.len).map(|r| (r, v - r.device))
}

fn word(b: &[u8], at: usize) -> Option<u64> {
    b.get(at..at + 8).map(|w| u64::from_le_bytes(w.try_into().unwrap()))
}

/// Spans `(device address, len)` one root slot's pointer `v` names: a table's views and the table,
/// or the bytes from a plain pointer.
fn slot_spans(v: u64, ranges: &[ImportRange], read: &dyn Fn(u64, u64) -> Option<Vec<u8>>) -> Vec<(u64, u64)> {
    let (root_keep, view_keep) = (kib("VICTORY_CAPTURE_ROOT_KEEP_KIB", 1024), kib("VICTORY_CAPTURE_VIEW_KEEP_KIB", 4096));
    let Some((r, into)) = import_of(ranges, v) else { return Vec::new() };
    let table = read(r.base + into, TABLE_BYTES.min(r.len - into)).unwrap_or_default();
    let mut out = Vec::new();
    for at in (0..table.len().saturating_sub(31)).step_by(16) {
        if u32::from_le_bytes(table[at..at + 4].try_into().unwrap()) != VIEW_TAG {
            continue;
        }
        let len = u64::from(u32::from_le_bytes(table[at + 12..at + 16].try_into().unwrap()));
        let Some(addr) = word(&table, at + 16) else { continue };
        if len > 0 && import_of(ranges, addr).is_some() {
            out.push((addr, len.min(view_keep)));
        }
    }
    let own = if out.is_empty() { root_keep } else { table.len() as u64 };
    out.push((v, own));
    out
}

/// Spans `(device address, len)` one block names: table views and plain pointers.
pub(crate) fn spans(block: &[u8], ranges: &[ImportRange], read: &dyn Fn(u64, u64) -> Option<Vec<u8>>) -> Vec<(u64, u64)> {
    (0..SLOTS as usize).map_while(|slot| word(block, slot * 8)).flat_map(|v| slot_spans(v, ranges, read)).collect()
}

/// Keeps the spans block `offset` of the ring names, for stream `submission`.
pub(crate) fn note(kept: &mut Kept, submission: u32, offset: u64, ranges: &[ImportRange], read: &dyn Fn(u64, u64) -> Option<Vec<u8>>) {
    let Some(block) = victory_vulkan::pipeline::read_parameter_span(offset, SLOTS * 8) else { return };
    kept.blocks += 1;
    let budget = kib("VICTORY_CAPTURE_KEEP_MIB", 768) << 10;
    let mut named = Vec::new();
    for v in (0..SLOTS as usize).map_while(|slot| word(&block, slot * 8)) {
        if import_of(ranges, v).is_none() {
            continue;
        }
        named.extend(kept.slots.entry(v).or_insert_with(|| slot_spans(v, ranges, read)).iter().copied());
    }
    for (v, want) in named {
        let Some((r, into)) = import_of(ranges, v) else { continue };
        let len = want.min(r.len - into);
        let title = r.base + into;
        if !kept.checked.insert((submission, title)) {
            continue;
        }
        if let Some(&(l, h)) = kept.last.get(&title) {
            let now = read(title, PREFIX.min(len)).map(|b| xxhash_rust::xxh3::xxh3_64(&b));
            if l == len && now == Some(h) {
                continue;
            }
            kept.changed_within += 1;
        }
        if kept.len + len > budget {
            kept.over_budget += 1;
            continue;
        }
        let Some(bytes) = read(title, len) else {
            kept.unreadable += 1;
            continue;
        };
        kept.last.insert(title, (len, xxhash_rust::xxh3::xxh3_64(&bytes[..PREFIX.min(len) as usize])));
        if kept.store.is_none() {
            kept.store = super::dir().and_then(|d| super::spill::Spill::create(d).ok());
        }
        let Some(at) = kept.store.as_ref().and_then(|s| s.append(&bytes).ok()) else {
            kept.unreadable += 1;
            continue;
        };
        kept.len += len;
        kept.recs.push(HostData { submission, buffer: r.buffer, offset: r.offset + into, title, len, at });
    }
}

/// A `Meta::transients` line: how many kept spans read differently after the frame.
pub(crate) fn compare(kept: &Kept, read: &dyn Fn(u64, u64) -> Option<Vec<u8>>) -> String {
    let (mut moved, mut moved_bytes) = (0usize, 0u64);
    for h in &kept.recs {
        let Some(then) = kept.store.as_ref().and_then(|s| s.read_vec(h.at, h.len)) else { continue };
        if let Some(now) = read(h.title, h.len) {
            let diff = now.iter().zip(then.iter()).filter(|(a, b)| a != b).count() as u64;
            if diff > 0 {
                moved += 1;
                moved_bytes += diff;
            }
        }
    }
    format!(
        "root targets: {} blocks, {} spans kept at submission ({} MiB on disk; {} changed within the frame, {} over budget, {} unreadable); {moved} read differently after the frame ({moved_bytes} bytes differ)",
        kept.blocks,
        kept.recs.len(),
        kept.len >> 20,
        kept.changed_within,
        kept.over_budget,
        kept.unreadable
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x1000_0000;
    const DEV: u64 = 0x5_0000_0000;

    fn ranges() -> Vec<ImportRange> {
        vec![ImportRange { base: BASE, len: 0x1_0000, buffer: 7, device: DEV, offset: 0x200 }]
    }

    /// Title memory: a table at +0x100 holding one view of 64 bytes at +0x4000, zeros elsewhere.
    fn read(at: u64, len: u64) -> Option<Vec<u8>> {
        let mut out = vec![0u8; len as usize];
        let table = BASE + 0x100;
        for (k, b) in out.iter_mut().enumerate() {
            let a = at + k as u64;
            if (table..table + 32).contains(&a) {
                let mut view = [0u8; 32];
                view[..4].copy_from_slice(&VIEW_TAG.to_le_bytes());
                view[12..16].copy_from_slice(&64u32.to_le_bytes());
                view[16..24].copy_from_slice(&(DEV + 0x4000).to_le_bytes());
                *b = view[(a - table) as usize];
            }
        }
        Some(out)
    }

    #[test]
    fn a_block_names_table_views_tables_and_plain_pointers() {
        let _serial = crate::test_serial::lock();
        let mut block = vec![0u8; (SLOTS * 8) as usize];
        block[0..8].copy_from_slice(&(DEV + 0x100).to_le_bytes()); // a table
        block[8..16].copy_from_slice(&(DEV + 0x8000).to_le_bytes()); // a root SRV
        block[16..24].copy_from_slice(&0xdead_u64.to_le_bytes()); // in no import
        let s = spans(&block, &ranges(), &read);
        assert_eq!(s, vec![(DEV + 0x4000, 64), (DEV + 0x100, 4096), (DEV + 0x8000, 1 << 20)]);
    }

    #[test]
    fn a_span_maps_to_its_buffer_offset_and_title_address() {
        let _serial = crate::test_serial::lock();
        let r = ranges();
        let (imp, into) = import_of(&r, DEV + 0x4000).unwrap();
        assert_eq!((imp.buffer, imp.offset + into, imp.base + into), (7, 0x4200, BASE + 0x4000));
        assert!(import_of(&r, DEV + 0x1_0000).is_none());
    }
}
