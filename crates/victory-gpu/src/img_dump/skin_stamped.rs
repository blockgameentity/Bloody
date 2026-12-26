//! GPU-only views for the facial animation trace. A "gpu." part has zero padding
//! in the CPU half of the .in file, never a purported sample of protected memory.
use super::{Part, word};
use crate::resource::stamped_span;
use victory_blood::stamp_memo::VIEW_TAG;

pub(super) fn view(table: &[u8], slot: usize, skip: u64, cap: u64) -> Option<Part> {
    let record = table.get(slot..slot.checked_add(32)?)?;
    let words = [word(record, 0) as u32, word(record, 1) as u32, word(record, 2) as u32];
    if words[0] != VIEW_TAG {
        return None;
    }
    let (at, full) = crate::frame_dump::host_and_full(crate::descriptor::view_of_record(words));
    let dev = word(record, 4) | (word(record, 5) << 32);
    let len = word(record, 3).min(full?);
    plan(format!("gpu.{slot:x}"), at?, dev, len, skip, cap, stamped_span)
}

fn plan(
    name: String, host: u64, dev: u64, len: u64, skip: u64, cap: u64,
    resolve: impl Fn(u64, u64) -> Option<(u64, u64, u64)>,
) -> Option<Part> {
    if dev == 0 || (dev | host | skip) & 3 != 0 {
        return None;
    }
    let address = host.checked_add(skip)?;
    let device = dev.checked_add(skip)?;
    let want = len.checked_sub(skip)?.min(cap) & !3;
    let mut pieces = Vec::new();
    let mut got = 0;
    while got < want && pieces.len() < 64 {
        let Some((buffer, offset, room)) = resolve(address.checked_add(got)?, device.checked_add(got)?) else { break };
        let take = room.min(want - got) & !3;
        if buffer == 0 || offset & 3 != 0 || take == 0 {
            break;
        }
        pieces.push((buffer, offset, take));
        got += take;
    }
    (got > 0).then(|| Part { name, address, cpu: Vec::new(), at: 0, pieces })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_head_crosses_backings_only_while_the_stamp_matches() {
        let start = 0x13984;
        let part = plan("gpu.60".into(), 0x700000, 0x400000, 2809960, start, 65536, |h, d| {
            assert_eq!(h - d, 0x300000);
            match h - 0x700000 - start {
                0 => Some((1, 16, 28)),
                28 => Some((2, 0, 53488)),
                _ => None,
            }
        }).unwrap();
        assert_eq!(part.pieces, [(1, 16, 28), (2, 0, 53488)]);
        assert_eq!(part.address, 0x713984);
        let file = super::super::file(&[part], &vec![7; 53516], 0);
        assert!(file.starts_with(b"gpu.60\0"));
        assert!(file[32..32+53516].iter().all(|&b| b == 7));
        assert!(file[32+53516..].iter().all(|&b| b == 0));
    }

    #[test]
    fn clipped_to_view_budget_and_backing_or_refused() {
        let read = |len, skip, cap| plan(String::new(), 4, 8, len, skip, cap, |_, _| Some((1, 8, 24)));
        assert_eq!(read(50, 32, 32).unwrap().len(), 16);
        assert_eq!(read(100, 4, 20).unwrap().len(), 20);
        assert!(read(32, 32, 20).is_none());
        assert!(read(32, 34, 20).is_none());
        assert!(read(32, 2, 20).is_none());
        assert!(plan(String::new(), 4, 0, 32, 4, 20, |_, _| unreachable!()).is_none());
    }
}
