//! One run of indirect commands into a [`Batch`]: its copies and the redirects into them.

use ash::vk;

use super::{Batch, Group, Item, Kind, MERGE_GAP, Plan, Redirect};

fn align16(v: u64) -> u64 {
    (v + 15) & !15
}

fn place(plan: &mut Plan, batch: usize, item: &Item, g: &Group, rel: u64) {
    plan.redirects.insert(
        item.index,
        Redirect {
            batch,
            dst: g.dst + rel,
            count_dst: item.count.map(|_| g.count_dst),
        },
    );
}

/// Bytes of `records` records of `words` words.
fn span(records: u32, words: u32) -> u64 {
    u64::from(records) * u64::from(words) * 4
}

/// Turns one run into a batch: items of one buffer and record size with no
/// count word merge into shared copies when their ranges touch and their
/// records line up.
pub(super) fn emit(plan: &mut Plan, kind: Kind, items: Vec<Item>, consumers: Vec<u64>) {
    let start = items.iter().map(|i| i.index).min().unwrap_or(0);
    let batch = plan.batches.len();
    let mut groups: Vec<Group> = Vec::new();
    let mut bytes = 0u64;
    let (counted, plain): (Vec<&Item>, Vec<&Item>) = items.iter().partition(|i| i.count.is_some());
    for item in counted {
        let dst = bytes;
        bytes = align16(bytes + span(item.records, item.words));
        let count_dst = bytes;
        bytes += 16;
        groups.push(Group {
            src: item.src,
            src_offset: item.src_offset,
            records: item.records,
            words: item.words,
            count: item.count,
            dst,
            count_dst,
        });
        place(plan, batch, item, &groups[groups.len() - 1], 0);
    }
    let mut plain = plain;
    plain.sort_by_key(|i| (vk::Handle::as_raw(i.src), i.words, i.src_offset));
    let mut members: Vec<(usize, &Item)> = Vec::new();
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
                members.push((g, item));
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
                });
                open = Some(groups.len() - 1);
                members.push((groups.len() - 1, item));
            }
        }
    }
    // Plain groups were pushed after the counted ones and have no ring
    // offsets yet: lay them out now that their sizes are final.
    for g in groups.iter_mut().filter(|g| g.count.is_none()) {
        g.dst = bytes;
        bytes = align16(bytes + span(g.records, g.words));
    }
    for (g, item) in members {
        let rel = item.src_offset - groups[g].src_offset;
        place(plan, batch, item, &groups[g], rel);
    }
    plan.at.entry(start).or_default().push(batch);
    plan.batches.push(Batch {
        start,
        kind,
        groups,
        bytes,
        consumers,
    });
}
