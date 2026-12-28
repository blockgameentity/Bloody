//! [`Shaders`] from a frame capture: the images a draw's or dispatch's root
//! tables name.
//!
//! The command's root block is its parameter-ring slice (the last ring push,
//! descriptor-buffer offset or dynamic offset of its bind point). Each of block
//! slots 0..[`TABLE_SLOTS`] that holds a captured device address is scanned for
//! [`SCAN_BYTES`] for our 32-byte view records (`VIEW` tag at `+0`, texture slot
//! in the low half of `+24`); the slot names a view in Set 1 (read) and/or Set 2
//! (read and write), as the capture's slot tables held them when it was taken.
//!
//! An approximation in both directions: slot tables are an end-of-frame
//! snapshot, the scan window is fixed, the bindless heap (block slot 60) is not
//! scanned and table memory is read as the frame ended.

use std::collections::HashMap;
use std::fs::File;

use super::graph::Shaders;
use crate::capture::model::{Meta, memory_section};
use crate::capture::{CmdRec, Opened};

/// Block slots read as table pointers.
pub const TABLE_SLOTS: usize = 8;
/// Bytes of each table scanned for view records.
pub const SCAN_BYTES: u64 = 8192;
const VIEW_TAG: u32 = 0x4549_5676;
/// Section bytes kept in memory before the cache is dropped.
const CACHE_LIMIT: usize = 2 << 30;

/// The capture's memory and slot tables, with per-block answers cached.
pub struct CaptureShaders {
    open: Opened<File>,
    ring: Vec<u8>,
    /// `(device address, len, section)` sorted by address.
    ranges: Vec<(u64, u64, String)>,
    cache: HashMap<String, Vec<u8>>,
    cached_bytes: usize,
    /// Ring offset per `(submission, command)` for draws and dispatches.
    offsets: HashMap<(usize, usize), u64>,
    blocks: HashMap<u64, (Vec<u64>, Vec<u64>)>,
    sampled: HashMap<u32, u64>,
    storage: HashMap<u32, u64>,
    /// Commands with no ring offset, block pointers outside every range.
    pub no_block: usize,
    pub unmapped_tables: usize,
}

impl CaptureShaders {
    pub fn new(mut open: Opened<File>) -> Self {
        let meta: Meta = open.meta.clone();
        let ring = meta.ring.first().and_then(|r| open.blob(&r.section).ok()).unwrap_or_default();
        let mut ranges: Vec<(u64, u64, String)> =
            meta.memory.iter().filter_map(|m| Some((m.device_address?, m.len, memory_section(m.base)))).collect();
        ranges.sort();
        let view_image: HashMap<u64, u64> = meta.views.iter().map(|v| (v.handle, v.image)).collect();
        let sampled = meta.sampled_slots.iter().filter_map(|(s, v, _)| Some((*s, *view_image.get(v)?))).collect();
        let storage = meta.storage_slots.iter().filter_map(|(s, v)| Some((*s, *view_image.get(v)?))).collect();
        let ring_buffers: Vec<u64> = meta.buffers.iter().filter(|b| b.kind == "ring").map(|b| b.handle).collect();
        let mut offsets = HashMap::new();
        for (si, sub) in open.submissions.iter().enumerate() {
            let mut at: [Option<u64>; 2] = [None, None];
            for (ci, c) in sub.iter().enumerate() {
                match c {
                    CmdRec::PushDescriptorBuffer { compute, buffer, offset, .. } if ring_buffers.contains(buffer) => {
                        at[usize::from(*compute)] = Some(*offset);
                    }
                    CmdRec::SetDescriptorOffsets { compute, offsets: o, .. } => at[usize::from(*compute)] = o.first().copied(),
                    CmdRec::BindDescriptorSets { compute, dynamic_offsets, .. } if !dynamic_offsets.is_empty() => {
                        at[usize::from(*compute)] = Some(u64::from(dynamic_offsets[0]));
                    }
                    CmdRec::Dispatch { .. } | CmdRec::DispatchIndirect { .. } => {
                        if let Some(o) = at[1] {
                            offsets.insert((si, ci), o);
                        }
                    }
                    _ if c.name().starts_with("draw") || c.name().starts_with("multi_draw") => {
                        if let Some(o) = at[0] {
                            offsets.insert((si, ci), o);
                        }
                    }
                    _ => {}
                }
            }
        }
        CaptureShaders {
            open,
            ring,
            ranges,
            cache: HashMap::new(),
            cached_bytes: 0,
            offsets,
            blocks: HashMap::new(),
            sampled,
            storage,
            no_block: 0,
            unmapped_tables: 0,
        }
    }

    /// One blob of the capture (a SPIR-V module, ...).
    pub fn blob(&mut self, name: &str) -> Option<Vec<u8>> {
        self.open.blob(name).ok()
    }

    /// Up to `n` bytes at device address `at`, clipped to its range.
    fn read(&mut self, at: u64, n: u64) -> Option<Vec<u8>> {
        let i = self.ranges.partition_point(|r| r.0 <= at).checked_sub(1)?;
        let (base, len, section) = self.ranges[i].clone();
        if at >= base + len {
            return None;
        }
        if !self.cache.contains_key(&section) {
            let blob = self.open.blob(&section).ok()?;
            if self.cached_bytes + blob.len() > CACHE_LIMIT {
                self.cache.clear();
                self.cached_bytes = 0;
            }
            self.cached_bytes += blob.len();
            self.cache.insert(section.clone(), blob);
        }
        let blob = &self.cache[&section];
        let from = (at - base) as usize;
        let to = (from + n as usize).min(blob.len());
        blob.get(from..to).map(<[u8]>::to_vec)
    }

    fn block(&mut self, offset: u64) -> (Vec<u64>, Vec<u64>) {
        if let Some(b) = self.blocks.get(&offset) {
            return b.clone();
        }
        let words: Vec<u64> = (0..TABLE_SLOTS)
            .filter_map(|k| {
                let at = offset as usize + 8 * k;
                self.ring.get(at..at + 8).map(|w| u64::from_le_bytes(w.try_into().expect("8 bytes")))
            })
            .collect();
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        for p in words.into_iter().filter(|p| *p != 0) {
            let Some(bytes) = self.read(p, SCAN_BYTES) else {
                self.unmapped_tables += 1;
                continue;
            };
            for rec in bytes.as_chunks::<32>().0 {
                let w = |k: usize| u32::from_le_bytes(rec[4 * k..4 * k + 4].try_into().expect("4 bytes"));
                let slot = w(6) & 0xffff;
                if w(0) != VIEW_TAG || slot == 0 {
                    continue;
                }
                if let Some(img) = self.sampled.get(&slot) {
                    reads.push(*img);
                }
                if let Some(img) = self.storage.get(&slot) {
                    reads.push(*img);
                    writes.push(*img);
                }
            }
        }
        for v in [&mut reads, &mut writes] {
            v.sort_unstable();
            v.dedup();
        }
        self.blocks.insert(offset, (reads.clone(), writes.clone()));
        (reads, writes)
    }
}

impl Shaders for CaptureShaders {
    fn images(&mut self, sub: usize, cmd: usize, _compute: bool) -> (Vec<u64>, Vec<u64>) {
        match self.offsets.get(&(sub, cmd)).copied() {
            Some(o) => self.block(o),
            None => {
                self.no_block += 1;
                (Vec::new(), Vec::new())
            }
        }
    }
}
