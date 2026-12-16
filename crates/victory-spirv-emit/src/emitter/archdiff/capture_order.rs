//! `ARCHDIFF_CAPTURE=<frame.vcap> ARCHDIFF_ORDER=<hash>[,<hash>...]`: the capture's submissions in
//! the order they were recorded, each with its queue kind and lane, its dispatch and draw counts,
//! and the commands whose pipeline holds one of the hashes (`-` for every submission's first
//! programs). Which queue ran a producer and which ran its consumer, without a device: how two
//! batches of one producer writing the same memory are ordered against the reads between them.
//!
//! `ARCHDIFF_CAPTURE=<vcap> ARCHDIFF_ORDER=8df13f178f238e11,2eb961c49a94f0ba cargo nextest run -p
//! victory-spirv-emit capture_order --run-ignored all --no-capture`. `ARCHDIFF_ORDER_ALL=1` also
//! prints submissions with no match.

use std::collections::HashMap;
use std::fs::File;

use victory_vulkan::capture::{CmdRec, Opened};

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE and ARCHDIFF_ORDER"]
fn capture_order() {
    let (Ok(path), Ok(want)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_ORDER")) else { return };
    let want: Vec<String> = want.split(',').map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect();
    let all = std::env::var("ARCHDIFF_ORDER_ALL").is_ok_and(|v| v == "1");
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let meta = &open.meta;
    let names: HashMap<u64, Vec<String>> =
        meta.pipelines.iter().map(|p| (p.handle, p.stages.iter().map(|s| s.hash.clone()).collect())).collect();
    for (si, sub) in open.submissions.iter().enumerate() {
        let info = meta.submissions.get(si);
        let (mut compute, mut graphics) = (None::<u64>, None::<u64>);
        let (mut dispatches, mut draws) = (0usize, 0usize);
        let mut hits: Vec<String> = Vec::new();
        for (ci, c) in sub.iter().enumerate() {
            let bound = match c {
                CmdRec::BindPipeline { compute: true, pipeline, .. } => {
                    compute = Some(*pipeline);
                    continue;
                }
                CmdRec::BindPipeline { compute: false, pipeline, .. } => {
                    graphics = Some(*pipeline);
                    continue;
                }
                CmdRec::Dispatch { .. } | CmdRec::DispatchIndirect { .. } => {
                    dispatches += 1;
                    compute
                }
                CmdRec::Draw { .. }
                | CmdRec::DrawIndexed { .. }
                | CmdRec::DrawIndirect { .. }
                | CmdRec::DrawIndirectCount { .. }
                | CmdRec::DrawMeshTasks { .. }
                | CmdRec::DrawMeshTasksIndirect { .. }
                | CmdRec::DrawMeshTasksIndirectCount { .. }
                | CmdRec::MultiDraw { .. }
                | CmdRec::MultiDrawIndexed { .. } => {
                    draws += 1;
                    graphics
                }
                _ => continue,
            };
            let stages = bound.and_then(|b| names.get(&b)).cloned().unwrap_or_default();
            if let Some(h) = stages.iter().find(|h| want.iter().any(|w| w == *h)) {
                hits.push(format!("{ci}:{}", &h[..8]));
            }
        }
        if hits.is_empty() && !all {
            continue;
        }
        let (kind, lane) = info.map_or((u32::MAX, "?"), |i| (i.queue_kind, i.lane.as_str()));
        println!(
            "sub {si:4} queue_kind {kind} lane {lane:8} commands {:5} dispatches {dispatches:4} draws {draws:4} | {}",
            sub.len(),
            hits.join(" ")
        );
    }
}
