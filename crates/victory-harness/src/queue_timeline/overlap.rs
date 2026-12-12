//! The compute lane's share of the `perf queue` line (`VICTORY_ASYNC_COMPUTE=1`
//! runs): how much of its GPU time ran beside graphics work, and how often a
//! submission waited across lanes (`W` lines, `victory_gpu::record::xqueue`).
//!
//! Both lanes' marks are timestamps of the same device, so their intervals
//! are compared directly (one clock domain per device).

use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Overlap {
    /// Compute-lane submissions in the window.
    pub submits: usize,
    /// Their GPU time (first to last mark), summed, ms.
    pub span_ms: f64,
    /// Of that, the time some graphics submission's marks also covered, ms.
    pub beside_ms: f64,
    /// Submissions (either lane) that waited on the other lane's timeline.
    pub cross_waits: usize,
}

/// `subs[lane]`: values of the window's submissions; `gpu[lane]`: value ->
/// (first, last) ns; `waits`: (lane, value) of the `W` lines.
pub fn measure(subs: [&HashSet<u64>; 2], gpu: [&HashMap<u64, (u64, u64)>; 2], waits: &[(usize, u64)]) -> Overlap {
    let mut graphics: Vec<(u64, u64)> = subs[0].iter().filter_map(|v| gpu[0].get(v).copied()).filter(|(a, b)| b > a).collect();
    graphics.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (a, b) in graphics {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let mut o = Overlap { submits: subs[1].len(), ..Overlap::default() };
    for (a, b) in subs[1].iter().filter_map(|v| gpu[1].get(v).copied()).filter(|(a, b)| b > a) {
        o.span_ms += (b - a) as f64 / 1e6;
        let start = merged.partition_point(|m| m.1 <= a);
        let beside: u64 = merged[start..].iter().take_while(|m| m.0 < b).map(|m| m.1.min(b).saturating_sub(m.0.max(a))).sum();
        o.beside_ms += beside as f64 / 1e6;
    }
    o.cross_waits = waits.iter().filter(|(lane, v)| subs[*lane].contains(v)).count();
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beside_is_the_compute_time_inside_merged_graphics_intervals() {
        let g: HashSet<u64> = [1, 2].into();
        let c: HashSet<u64> = [7, 8].into();
        let gg: HashMap<u64, (u64, u64)> = [(1, (0, 2_000_000)), (2, (1_000_000, 4_000_000))].into();
        // 7: 3..5 ms (1 ms beside), 8: 6..7 ms (none).
        let cg: HashMap<u64, (u64, u64)> = [(7, (3_000_000, 5_000_000)), (8, (6_000_000, 7_000_000))].into();
        let o = measure([&g, &c], [&gg, &cg], &[(1, 7), (0, 2), (1, 99)]);
        assert_eq!(o.submits, 2);
        assert!((o.span_ms - 3.0).abs() < 1e-9 && (o.beside_ms - 1.0).abs() < 1e-9, "{o:?}");
        assert_eq!(o.cross_waits, 2, "a wait of a submission outside the window is not counted");
    }
}
