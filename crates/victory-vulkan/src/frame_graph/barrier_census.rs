//! What a real frame's barriers come to, from its recorded streams (no device):
//! `VICTORY_GRAPH_CAPTURE=<frame.vcap> scripts/shell cargo nextest run -p victory-vulkan
//! frame_graph::barrier_census --run-ignored all --no-capture`.
//!
//! The title's own barriers are counted as captured; the indirect clamp's are the plan's batches
//! (`VICTORY_DISPATCH_BARRIERS=all`, the default: a drain in front and a barrier behind each) with
//! the drain replaced by the `VICTORY_CLAMP_PRE=scoped` one where the model says it can go; pass
//! round trips are dispatches and copies recorded inside an open title pass. The idle estimate is
//! the number of full drains times a per-drain cost the GPU gate G16 measures (5, 10, 20 us here).

use std::collections::BTreeMap;
use std::fs::File;

use ash::vk::PipelineStageFlags2 as S;

use super::capture_tests::streams;
use crate::barrier_census::class;
use crate::capture::Opened;
use crate::command::Barrier;
use crate::indirect_clamp::{Barriers, plan_with, scope::Since};
use crate::stream::Command;

#[derive(Default)]
struct Tally {
    title_entries: usize,
    title_calls: usize,
    title_drains: usize,
    scopes: BTreeMap<String, usize>,
    batches: usize,
    pre_full: usize,
    pre_scoped: usize,
    pre_none: usize,
    pass_dispatches: usize,
    pass_groups: usize,
}

fn stages(b: &Barrier) -> Option<(S, S)> {
    match *b {
        Barrier::Memory { .. } => Some((S::ALL_COMMANDS, S::ALL_COMMANDS)),
        Barrier::MemoryScoped { src_stage, dst_stage, .. } => Some((src_stage, dst_stage)),
        Barrier::Image { .. } => None,
    }
}

fn tally(commands: &[Command], t: &mut Tally) {
    let plan = plan_with(commands, Barriers::All);
    let mut since = Since::new();
    let mut pass_open = false;
    let mut group_open = false;
    for (i, c) in commands.iter().enumerate() {
        if plan.batch_at(i).is_some() {
            t.batches += 1;
            match since.barrier_for_batch(false) {
                None => t.pre_none += 1,
                Some(Barrier::MemoryScoped { src_stage, .. }) if !src_stage.contains(S::ALL_COMMANDS) => t.pre_scoped += 1,
                Some(_) => t.pre_full += 1,
            }
        }
        match c {
            Command::Barrier(bs) => {
                t.title_calls += 1;
                let mut drain = false;
                for b in bs {
                    since.barrier(b);
                    if let Some((s, d)) = stages(b) {
                        t.title_entries += 1;
                        let (sc, dc) = (class(s), class(d));
                        *t.scopes.entry(format!("{sc:?}->{dc:?}")).or_default() += 1;
                        drain |= sc == crate::barrier_census::Class::All || dc == crate::barrier_census::Class::All;
                    }
                }
                t.title_drains += usize::from(drain);
                pass_open = false;
                group_open = false;
            }
            Command::BeginTarget { .. } | Command::BeginRendering { .. } => pass_open = true,
            Command::EndRendering => pass_open = false,
            Command::Dispatch { .. } | Command::DispatchIndirect { .. } | Command::CopyImageRegion(_) | Command::CopyImageToBuffer(_)
                if pass_open =>
            {
                t.pass_dispatches += 1;
                if !group_open {
                    t.pass_groups += 1;
                    group_open = true;
                }
            }
            c if crate::stream_opt::is_draw(c) => group_open = false,
            _ => {}
        }
        since.work(c);
    }
}

#[test]
#[ignore = "needs VICTORY_GRAPH_CAPTURE=<frame.vcap>"]
fn capture_barrier_census() {
    let Ok(path) = std::env::var("VICTORY_GRAPH_CAPTURE") else { return };
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let mut t = Tally::default();
    let streams = streams(&open.submissions);
    for s in &streams {
        tally(s.commands(), &mut t);
    }
    let clamp_calls = 2 * t.batches;
    let image_pairs = 2 * t.pass_groups;
    let all = t.title_calls + clamp_calls + image_pairs;
    println!("submissions {}, title barrier calls {} ({} entries, {} with an ALL_COMMANDS side)", streams.len(), t.title_calls, t.title_entries, t.title_drains);
    let mut scopes: Vec<_> = t.scopes.iter().collect();
    scopes.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    for (k, n) in scopes.iter().take(10) {
        println!("  title scope {k:<22} {n}");
    }
    println!(
        "clamp batches {} (VICTORY_DISPATCH_BARRIERS=all): {} pre-drains + {} posts; scoped pre: {} full, {} narrowed, {} gone",
        t.batches, t.batches, t.batches, t.pre_full, t.pre_scoped, t.pre_none
    );
    println!(
        "dispatches/copies inside an open title pass: {} in {} groups (each group = one close + reopen: ~{} image barrier calls)",
        t.pass_dispatches, t.pass_groups, image_pairs
    );
    println!("estimated barrier calls per frame: {all} = title {} + clamp {clamp_calls} + pass round trips {image_pairs}", t.title_calls);
    let full_drains = t.title_drains + t.batches;
    println!(
        "full drains per frame (all-commands side): default {full_drains}; with VICTORY_CLAMP_PRE=scoped {}",
        t.title_drains + t.pre_full
    );
    for us in [5.0f64, 10.0, 20.0] {
        println!(
            "  at {us:>4} us per drain: default {:.1} ms idle/frame, scoped pre {:.1} ms (clamp pre-drains {:.1} -> {:.1} ms)",
            full_drains as f64 * us / 1000.0,
            (t.title_drains + t.pre_full + t.pre_scoped) as f64 * us / 1000.0,
            t.batches as f64 * us / 1000.0,
            (t.pre_full + t.pre_scoped) as f64 * us / 1000.0,
        );
    }
}
