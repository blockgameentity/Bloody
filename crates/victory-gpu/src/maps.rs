//! A short-lived snapshot of `/proc/self/maps`.
//!
//! `resource::readable_end` asks "how far is this address readable" for every
//! texture a descriptor stamps, and a title process has tens of thousands of
//! mappings: re-reading and parsing the file per question cost seconds per
//! publish once the title streamed (the render thread's frames fell from
//! ~500/s to ~10/s). The rows are kept for [`TTL`]; a question the snapshot
//! cannot answer is asked again on a fresh one.

use parking_lot::Mutex;
use std::time::{Duration, Instant};

/// How long a snapshot answers "readable"; an unmap inside it is the same
/// race the file read always had, only wider.
const TTL: Duration = Duration::from_millis(20);

/// `(start, end, readable)` per mapping, in address order.
type Rows = Vec<(u64, u64, bool)>;

static SNAP: Mutex<(Option<Instant>, Rows)> = Mutex::new((None, Vec::new()));

/// Parses the text of `/proc/self/maps`; lines that do not parse are skipped.
pub(crate) fn parse(text: &str) -> Rows {
    text.lines()
        .filter_map(|line| {
            let mut fields = line.split(' ');
            let (range, perms) = (fields.next()?, fields.next()?);
            let (lo, hi) = range.split_once('-')?;
            Some((
                u64::from_str_radix(lo, 16).ok()?,
                u64::from_str_radix(hi, 16).ok()?,
                perms.starts_with('r'),
            ))
        })
        .collect()
}

/// Where the readable memory at `address` ends: the end of its mapping,
/// extended over adjacent readable ones. `None` when it is not readable.
pub(crate) fn end_in(rows: &[(u64, u64, bool)], address: u64) -> Option<u64> {
    let at = rows.partition_point(|r| r.1 <= address);
    let &(lo, hi, readable) = rows.get(at)?;
    if address < lo || !readable {
        return None;
    }
    let mut end = hi;
    for &(lo, hi, readable) in &rows[at + 1..] {
        if lo != end || !readable {
            break;
        }
        end = hi;
    }
    Some(end)
}

/// [`end_in`] over the live mappings, from a snapshot at most [`TTL`] old.
pub(crate) fn readable_end(address: u64) -> Option<u64> {
    let mut snap = SNAP.lock();
    let mut fresh = false;
    if snap.0.is_none_or(|at| at.elapsed() > TTL) {
        refresh(&mut snap);
        fresh = true;
    }
    let found = end_in(&snap.1, address);
    if found.is_none() && !fresh {
        refresh(&mut snap);
        return end_in(&snap.1, address);
    }
    found
}

fn refresh(snap: &mut (Option<Instant>, Rows)) {
    if let Ok(text) = std::fs::read_to_string("/proc/self/maps") {
        *snap = (Some(Instant::now()), parse(&text));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_readable_mappings_extend_and_others_stop() {
        let rows = parse(
            "1000-2000 r--p 0 00:00 0 \n2000-3000 rw-p 0 00:00 0 [heap]\n3000-4000 ---p 0 00:00 0 \n5000-6000 r--p 0 00:00 0 \n",
        );
        assert_eq!(end_in(&rows, 0x1800), Some(0x3000));
        assert_eq!(end_in(&rows, 0x2000), Some(0x3000));
        assert_eq!(end_in(&rows, 0x3800), None);
        assert_eq!(end_in(&rows, 0x4800), None);
        assert_eq!(end_in(&rows, 0x5000), Some(0x6000));
        assert_eq!(end_in(&rows, 0x7000), None);
    }
}
