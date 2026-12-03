//! The order a pass's draws were recorded in.

use std::collections::HashMap;

use super::{PassRecord, PipelineMeta};

/// The pass's draws in the order they were recorded, run-length coded by the
/// pixel shader's first four hex digits: `ba53x18 e075x1 ...`. The grouped
/// listing below it is sorted by draw, which hides which pipeline a draw ran
/// under relative to its neighbours.
pub(super) fn order_line(pass: &PassRecord, pipes: &HashMap<u64, PipelineMeta>) -> String {
    let mut runs: Vec<(String, usize)> = Vec::new();
    for d in &pass.draws {
        let name = pipes.get(&d.key.pipeline_raw).map_or_else(
            || "none".to_owned(),
            |m| {
                let pixel = m.label.split('+').find_map(|s| s.strip_prefix("pixel:")).unwrap_or("?");
                pixel.chars().take(4).collect()
            },
        );
        match runs.last_mut() {
            Some((last, n)) if *last == name => *n += 1,
            _ => runs.push((name, 1)),
        }
    }
    let each: Vec<String> = runs.iter().map(|(name, n)| format!("{name}x{n}")).collect();
    format!("  order: {}\n", each.join(" "))
}
