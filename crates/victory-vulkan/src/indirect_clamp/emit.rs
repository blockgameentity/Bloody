//! One run of indirect commands into a [`Batch`]: its copies and the redirects into them.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use ash::vk;
use smallvec::SmallVec;

use super::{Batch, Group, Item, Kind, MERGE_GAP, Plan, Redirect};
use crate::stream::Command;

/// A map keyed by a command index or a buffer handle: [`Plan::batch_at`] is asked for every command
/// of a stream, which SipHash is too dear for.
pub(super) type Map<K, V> = HashMap<K, V, BuildHasherDefault<IdHasher>>;

#[derive(Default)]
pub(super) struct IdHasher(u64);

impl Hasher for IdHasher {
    #[inline]
    fn finish(&self) -> u64 {
        // The table takes its bucket from the low bits and its tag from the high ones.
        self.0.rotate_left(26)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&b| self.write_u64(u64::from(b)));
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
}

pub(super) fn align16(v: u64) -> u64 {
    (v + 15) & !15
}

fn place(plan: &mut Plan, batch: usize, group: usize, item: &Item, g: &Group, rel: u64) {
    plan.redirects.insert(
        item.index,
        Redirect {
            batch,
            group,
            dst: g.dst + rel,
            count_dst: item.count.map(|_| g.count_dst),
        },
    );
}

/// Bytes of `records` records of `words` words.
pub(super) fn span(records: u32, words: u32) -> u64 {
    u64::from(records) * u64::from(words) * 4
}

fn union_record(
    a: Option<super::precise::Record>,
    b: Option<super::precise::Record>,
) -> Option<super::precise::Record> {
    let (Some(a), Some(b)) = (a, b) else { return None };
    let start = a.at.0.min(b.at.0);
    let end = a.at.0.saturating_add(a.at.1).max(b.at.0.saturating_add(b.at.1));
    Some(super::precise::Record {
        at: (start, end.saturating_sub(start)),
        in_uav: a.in_uav || b.in_uav,
    })
}

/// Turns one run into a batch: items of one buffer and record size with no
/// count word merge into shared copies when their ranges touch and their
/// records line up.
pub(super) fn emit(plan: &mut Plan, kind: Kind, mut items: Vec<Item>, consumers: Vec<u64>) {
    let start = items.iter().map(|i| i.index).min().unwrap_or(0);
    let batch = plan.batches.len();
    let records = items.iter().map(|i| i.record).collect();
    let mut groups: Vec<Group> = Vec::with_capacity(items.len());
    let mut bytes = 0u64;
    // Counted items first, as they came; then the plain ones by buffer, record size and offset.
    items.sort_by_key(|i| match i.count {
        Some(_) => (false, 0, 0, 0),
        None => (true, vk::Handle::as_raw(i.src), i.words, i.src_offset),
    });
    let counted = items.partition_point(|i| i.count.is_some());
    let (counted, plain) = items.split_at(counted);
    for item in counted {
        let dst = bytes;
        bytes = align16(bytes + span(item.records, item.words));
        let count_dst = bytes;
        bytes += 16;
        let g_idx = groups.len();
        groups.push(Group {
            src: item.src,
            src_offset: item.src_offset,
            records: item.records,
            words: item.words,
            count: item.count,
            dst,
            count_dst,
            // Count buffer address is not tracked by DispatchHint.
            record: None,
        });
        place(plan, batch, g_idx, item, &groups[g_idx], 0);
    }
    // The group of each plain item.
    let mut member_of: SmallVec<[u32; 32]> = SmallVec::with_capacity(plain.len());
    let mut open: Option<usize> = None;
    for item in plain {
        let rec = u64::from(item.words) * 4;
        let end = item.src_offset + span(item.records, item.words);
        match open.map(|g| (g, &groups[g])) {
            // A record of one draw read from the middle of another's would be judged at the
            // wrong word: only records that line up merge.
            Some((g, cur))
                if cur.src == item.src
                    && cur.words == item.words
                    && (item.src_offset - cur.src_offset) % rec == 0
                    && item.src_offset <= cur.src_offset + span(cur.records, cur.words) + MERGE_GAP =>
            {
                let new_end = end.max(cur.src_offset + span(cur.records, cur.words));
                groups[g].records = ((new_end - cur.src_offset) / rec) as u32;
                groups[g].record = union_record(groups[g].record, item.record);
                member_of.push(g as u32);
            }
            _ => {
                groups.push(Group {
                    src: item.src,
                    src_offset: item.src_offset,
                    records: item.records,
                    words: item.words,
                    count: None,
                    dst: 0,
                    count_dst: 0,
                    record: item.record,
                });
                open = Some(groups.len() - 1);
                member_of.push(groups.len() as u32 - 1);
            }
        }
    }
    // Plain groups were pushed after the counted ones and have no ring
    // offsets yet: lay them out now that their sizes are final.
    for g in groups.iter_mut().filter(|g| g.count.is_none()) {
        g.dst = bytes;
        bytes = align16(bytes + span(g.records, g.words));
    }
    for (item, &g_idx) in plain.iter().zip(&member_of) {
        let g_idx = g_idx as usize;
        let g = &groups[g_idx];
        place(plan, batch, g_idx, item, g, item.src_offset - g.src_offset);
    }
    plan.at.entry(start).or_default().push(batch);
    plan.batches.push(Batch { start, kind, groups, bytes, consumers, records });
}

/// The indirect draw `command` as a run item: `(item, is a vertex draw)`.
pub(super) fn draw_item(index: usize, command: &Command) -> Option<(Item, bool)> {
    let item = |buffer: &vk::Buffer, offset: &u64, records: u32, words: u32, count: Option<(vk::Buffer, u64)>| Item {
        index,
        src: *buffer,
        src_offset: *offset,
        records,
        words,
        count,
        record: None,
    };
    let (it, vertex) = match command {
        Command::DrawMeshTasksIndirect { buffer, offset, count } => (item(buffer, offset, *count, 3, None), false),
        Command::DrawMeshTasksIndirectCount { buffer, offset, count_buffer, count_offset, max_count } => {
            (item(buffer, offset, *max_count, 3, Some((*count_buffer, *count_offset))), false)
        }
        Command::DrawIndirect { buffer, offset, count } => (item(buffer, offset, *count, super::DRAW_WORDS, None), true),
        Command::DrawIndexedIndirect { buffer, offset, count } => {
            (item(buffer, offset, *count, super::INDEXED_WORDS, None), true)
        }
        Command::DrawIndirectCount { buffer, offset, count_buffer, count_offset, max_count } => {
            (item(buffer, offset, *max_count, super::DRAW_WORDS, Some((*count_buffer, *count_offset))), true)
        }
        Command::DrawIndexedIndirectCount { buffer, offset, count_buffer, count_offset, max_count } => {
            (item(buffer, offset, *max_count, super::INDEXED_WORDS, Some((*count_buffer, *count_offset))), true)
        }
        _ => return None,
    };
    (1..=super::MAX_RECORDS).contains(&it.records).then_some((it, vertex))
}

#[cfg(test)]
#[path = "tests_emit.rs"]
mod tests;
