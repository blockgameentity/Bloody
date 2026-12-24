//! [`emit`]: whatever merges, every command still reads exactly its own records, from a copy inside
//! the batch's ring space that no other range overlaps.

use ash::vk;
use ash::vk::Handle as _;

use super::{Item, Kind, Plan, emit, span};

fn next(state: &mut u64, n: u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state % n
}

#[test]
fn every_item_is_redirected_to_a_copy_of_exactly_its_records() {
    let mut rng = 0x1234_5678_9abc_def1u64;
    let (mut merged, mut counted) = (0, 0);
    for _ in 0..3000 {
        let items: Vec<Item> = (0..1 + next(&mut rng, 70) as usize)
            .map(|index| {
                let words = 3 + next(&mut rng, 3) as u32;
                Item {
                    index,
                    src: vk::Buffer::from_raw(1 + next(&mut rng, 3)),
                    src_offset: 4 * next(&mut rng, 200),
                    records: 1 + next(&mut rng, 5) as u32,
                    words,
                    count: (next(&mut rng, 6) == 0).then(|| (vk::Buffer::from_raw(9), 4 * index as u64)),
                    record: None,
                }
            })
            .collect();
        let wanted: Vec<_> = items.iter().map(|i| (i.index, i.src, i.src_offset, i.records, i.words, i.count)).collect();
        let mut plan = Plan::default();
        emit(&mut plan, Kind::Mesh, items, Vec::new());
        let batch = &plan.batches[0];

        let mut ring: Vec<(u64, u64)> = Vec::new();
        for g in &batch.groups {
            ring.push((g.dst, g.dst + span(g.records, g.words)));
            if g.count.is_some() {
                ring.push((g.count_dst, g.count_dst + 4));
            }
        }
        ring.sort_unstable();
        assert!(ring.windows(2).all(|w| w[0].1 <= w[1].0), "ring ranges overlap: {ring:?}");
        assert!(ring.last().is_some_and(|r| r.1 <= batch.bytes), "past the batch's bytes: {ring:?}");

        for (index, src, offset, records, words, count) in wanted {
            let r = plan.redirect(index).expect("every item has a redirect");
            let len = span(records, words);
            let g = batch
                .groups
                .iter()
                .find(|g| r.dst >= g.dst && r.dst + len <= g.dst + span(g.records, g.words))
                .expect("the redirect lies inside one group");
            let rel = r.dst - g.dst;
            assert_eq!((g.src, g.words, g.src_offset + rel), (src, words, offset));
            assert_eq!(rel % (u64::from(words) * 4), 0, "judged at a record boundary");
            assert_eq!(g.count, count);
            assert_eq!(r.count_dst, count.map(|_| g.count_dst));
            counted += u32::from(count.is_some());
        }
        merged += u32::from(batch.groups.len() < plan.redirects.len());
    }
    assert!(merged > 100 && counted > 100, "{merged} {counted}");
}
