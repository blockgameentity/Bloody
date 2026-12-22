//! When the GPU was busy, in host time: the graphics submissions' first-to-last GPU marks (`G` lines), put on
//! the Unix clock by the same ring-depth clock join the anatomy uses (`anatomy::calibrate`). For the critical-path
//! analysis (`crate::critpath`), which splits a wait for the GPU into time the GPU was busy and time it was
//! waiting for work.

use std::collections::HashMap;

use super::anatomy::{self, Row};

/// `(start, end)` Unix us of each graphics submission's GPU span; empty when there are no GPU marks or the
/// clock join found nothing to go on.
pub fn intervals_unix_us(text: &str) -> Vec<(u64, u64)> {
    // value -> (enter, wait, exec, prep)
    let mut subs: Vec<(u64, [u64; 4], bool)> = Vec::new();
    let mut gpu: HashMap<u64, (u64, u64)> = HashMap::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split_ascii_whitespace().collect();
        let num = |i: usize| f.get(i).and_then(|s| s.parse::<u64>().ok());
        match f.first().copied() {
            Some("S") if f.get(1) == Some(&"g") => {
                if let (Some(value), Some(enter), Some(wait), Some(exec), Some(lists)) = (num(2), num(3), num(4), num(5), num(6)) {
                    subs.push((value, [enter, wait, exec, num(8).unwrap_or(0)], lists > 0));
                }
            }
            Some("G") if f.get(1) == Some(&"g") => {
                if let (Some(value), Some(first), Some(last)) = (num(2), num(4), num(5)) {
                    let e = gpu.entry(value).or_insert((first, last));
                    e.0 = e.0.min(first);
                    e.1 = e.1.max(last);
                }
            }
            _ => {}
        }
    }
    let rows: Vec<(Row, (u64, u64))> = subs
        .iter()
        .filter(|(_, _, nonempty)| *nonempty)
        .filter_map(|(value, [enter, wait, exec, prep], _)| {
            let &(first, last) = gpu.get(value)?;
            Some((Row { enter_us: *enter, prep_us: *prep, wait_us: *wait, exec_us: *exec, head_us: *prep, plan_us: 0, entry_us: 0, first_ns: first, last_ns: last }, (first, last)))
        })
        .collect();
    let plain: Vec<Row> = rows.iter().map(|r| r.0).collect();
    let Some((_, offsets)) = anatomy::calibrate(&plain) else { return Vec::new() };
    rows.iter()
        .filter_map(|(row, (first, last))| {
            let o = anatomy::offset_at(&offsets, row.enter_us)?;
            Some((((*first as f64 + o) / 1e3) as u64, ((*last as f64 + o) / 1e3) as u64))
        })
        .collect()
}
