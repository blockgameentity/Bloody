//! What a batch records between its barriers: the pushes and dispatches.
//!
//! `VICTORY_CLAMP_TABLE` (on by default, `=0` = old). The old form is one push block and one
//! dispatch for every range of a batch (about 10.7 one-group dispatches a batch, 2,200 a frame).
//! The table form names up to [`SLOTS`] ranges in the push block and dispatches all their groups at
//! once ([`super::table_shader`]); a batch with more takes one dispatch per full table. The table
//! lives in the command buffer (push constants), so no memory has to outlive a submission, and the
//! barriers, the ring layout, the redirects and the plan are untouched. The slot the shader reads
//! depends only on its workgroup and the push block, so every index into the push array is
//! dynamically uniform, as Vulkan requires.
//!
//! [`dispatches`] is pure apart from the addresses it is given, so the tests run both forms of one
//! batch through the compiled shaders and compare the memory they leave.
//!
//! Slot layout (16 bytes at `40 + 16 * k`): source address, destination relative to the batch's
//! ring space, and `records | words << 24 | counted << 31`. A counted range is followed by a second
//! slot holding its count word's address and relative destination.

use ash::vk;

use super::gpu::push_bytes;
use super::{Batch, Kind, Limits};
use crate::stream::Command;

/// Table slots one dispatch holds.
pub(crate) const SLOTS: usize = 13;
/// Bytes before the first slot: two addresses and six words.
const HEADER: usize = 40;
/// The table form's whole push block (a dispatch pushes only the slots it uses): within the 256 bytes of NVIDIA, AMD and most Intel devices.
pub(crate) const TABLE_PUSH_BYTES: u32 = (HEADER + SLOTS * 16) as u32;
/// The most groups one dispatch may name (the guaranteed `maxComputeWorkGroupCount`).
const MAX_GROUPS: u32 = 65_535;

/// Whether the table form is on (`VICTORY_CLAMP_TABLE=0` turns it off).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_CLAMP_TABLE").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Buffer device addresses, asking the driver once per run of one buffer (a batch's ranges are
/// sorted by buffer).
pub(crate) struct Addresses<F> {
    ask: F,
    last: (vk::Buffer, u64),
}

impl<F: FnMut(vk::Buffer) -> u64> Addresses<F> {
    pub(crate) fn new(ask: F) -> Self {
        Addresses { ask, last: (vk::Buffer::null(), 0) }
    }

    pub(crate) fn of(&mut self, buffer: vk::Buffer) -> u64 {
        if self.last.0 != buffer || buffer == vk::Buffer::null() {
            self.last = (buffer, (self.ask)(buffer));
        }
        self.last.1
    }
}

/// Where a batch writes: its ring space and its statistics slot.
#[derive(Clone, Copy)]
pub(crate) struct Targets {
    pub(crate) ring: u64,
    pub(crate) stats: u64,
}

/// The limits of the batch's kind (`draw_total` for vertex draws).
#[derive(Clone, Copy)]
pub(crate) struct Rule<'a> {
    pub(crate) limits: &'a Limits,
    pub(crate) draw_total: u64,
}

/// Calls `emit(push, groups)` for every push and dispatch of `batch`, in order; returns how many.
pub(crate) fn dispatches<F: FnMut(vk::Buffer) -> u64>(
    batch: &Batch,
    at: Targets,
    rule: Rule<'_>,
    table: bool,
    addr: &mut Addresses<F>,
    mut emit: impl FnMut(&[u8], u32),
) -> u32 {
    if table {
        return tables(batch, at, rule, addr, emit);
    }
    for g in &batch.groups {
        let (count_src, count_dst) = match g.count {
            Some((buf, off)) => (addr.of(buf) + off, at.ring + g.count_dst),
            None => (0, 0),
        };
        let (src, dst) = (addr.of(g.src) + g.src_offset, at.ring + g.dst);
        let bytes = if batch.kind == Kind::Draw {
            super::draw::push_bytes(src, dst, count_src, count_dst, at.stats, g.records, g.words, rule.draw_total)
        } else {
            push_bytes(src, dst, count_src, count_dst, at.stats, g.records, rule.limits)
        };
        emit(&bytes, g.records.div_ceil(64));
    }
    batch.groups.len() as u32
}

fn slot(push: &mut [u8], k: usize, src: u64, dst: u64, meta: u32) {
    let b = &mut push[HEADER + 16 * k..HEADER + 16 * (k + 1)];
    b[..8].copy_from_slice(&src.to_le_bytes());
    // Relative to the batch's ring space, which is under 4 MiB.
    b[8..12].copy_from_slice(&(dst as u32).to_le_bytes());
    b[12..].copy_from_slice(&meta.to_le_bytes());
}

fn tables<F: FnMut(vk::Buffer) -> u64>(
    batch: &Batch,
    at: Targets,
    rule: Rule<'_>,
    addr: &mut Addresses<F>,
    mut emit: impl FnMut(&[u8], u32),
) -> u32 {
    let (axis, total) = if batch.kind == Kind::Draw {
        ([0; 3], rule.draw_total)
    } else {
        (rule.limits.axis, rule.limits.total)
    };
    let mut push = [0u8; TABLE_PUSH_BYTES as usize];
    push[..8].copy_from_slice(&at.ring.to_le_bytes());
    push[8..16].copy_from_slice(&at.stats.to_le_bytes());
    for (k, w) in [axis[0], axis[1], axis[2], total as u32, (total >> 32) as u32].into_iter().enumerate() {
        push[20 + 4 * k..24 + 4 * k].copy_from_slice(&w.to_le_bytes());
    }
    let (mut used, mut groups, mut made) = (0usize, 0u32, 0u32);
    let mut flush = |push: &mut [u8], used: &mut usize, groups: &mut u32| {
        push[16..20].copy_from_slice(&(*used as u32).to_le_bytes());
        // Only the slots in use: the shader reads no slot at or past `n`.
        emit(&push[..HEADER + 16 * *used], *groups);
        (*used, *groups) = (0, 0);
        made += 1;
    };
    for g in &batch.groups {
        let slots = 1 + usize::from(g.count.is_some());
        let need = g.records.div_ceil(64);
        if used + slots > SLOTS || (used > 0 && groups + need > MAX_GROUPS) {
            flush(&mut push, &mut used, &mut groups);
        }
        let counted = u32::from(g.count.is_some()) << 31;
        slot(&mut push, used, addr.of(g.src) + g.src_offset, g.dst, g.records | g.words << 24 | counted);
        if let Some((buf, off)) = g.count {
            slot(&mut push, used + 1, addr.of(buf) + off, g.count_dst, 0);
        }
        used += slots;
        groups += need;
    }
    if used > 0 {
        flush(&mut push, &mut used, &mut groups);
    }
    made
}

/// Keeps `push` among the title's compute pushes to record again after a batch, whose own push
/// block overwrote them: an earlier one is dropped only when `push` covers all of its range, so
/// replaying the list in order leaves every byte the title ever pushed as it was.
pub(crate) fn keep_push<'c>(kept: &mut Vec<&'c Command>, push: &'c Command) {
    let Command::PushConstants { offset, constants, .. } = push else { return };
    let (start, end) = (*offset, *offset + 4 * constants.len() as u32);
    kept.retain(|c| {
        !matches!(c, Command::PushConstants { offset, constants, .. }
            if start <= *offset && *offset + 4 * constants.len() as u32 <= end)
    });
    kept.push(push);
}
