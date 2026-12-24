//! An elision plan checked against what a barrier means, independently of the
//! planner's two rules: for every dropped barrier `B`, every piece of work `W`
//! before it in a stage of `B.src` and every piece of work `C` after it in a
//! stage of `B.dst` (earlier submissions are work in every stage before the
//! stream, later ones after it), a single kept global barrier `K` between `W`
//! and `C` orders `W`'s stages before `C`'s with `B`'s accesses. Kept generic
//! and unmodelled barriers are not credited (they could only add ordering).

use ash::vk::PipelineStageFlags2 as S;

use super::elide::{Event, Plan, events};
use super::stages::{Scope, expand_stages};
use crate::stream::Command;

/// `Ok` when every drop of `plan` on `commands` keeps every ordering `B` gave.
pub fn verify(commands: &[Command], plan: &Plan) -> Result<(), String> {
    let all = expand_stages(S::ALL_COMMANDS).expect("modelled");
    // (position, stages) of work; (position, scope, kept, command, entry) of global barriers.
    let mut work: Vec<(usize, S)> = vec![(0, all)];
    let mut globals: Vec<(usize, Scope, bool, usize, usize)> = Vec::new();
    for (i, e) in events(commands, |_, _| true).into_iter().enumerate() {
        let at = i + 1;
        match e {
            Event::Work(s) | Event::Edge(s) => work.push((at, s)),
            Event::Global { command, entry, scope: Some(s), .. } => globals.push((at, s, plan.keeps(command, entry), command, entry)),
            Event::Global { command, entry, scope: None, .. } if !plan.keeps(command, entry) => {
                return Err(format!("command {command} entry {entry}: an unmodelled barrier was dropped"));
            }
            _ => {}
        }
    }
    work.push((usize::MAX, all));
    for &(b, s, kept, command, entry) in &globals {
        if kept {
            continue;
        }
        // Per distinct stage set, the latest work before B and the earliest after it
        // are the hardest to order: the rest follows from them.
        let mut before: Vec<(usize, S)> = Vec::new();
        for &(w, stages) in work.iter().filter(|(w, _)| *w < b) {
            let need = stages & s.src_stage;
            if need.is_empty() {
                continue;
            }
            match before.iter_mut().find(|(_, n)| *n == need) {
                Some(x) => x.0 = w,
                None => before.push((w, need)),
            }
        }
        let mut after: Vec<(usize, S)> = Vec::new();
        for &(c, stages) in work.iter().filter(|(c, _)| *c > b) {
            let need = stages & s.dst_stage;
            if !need.is_empty() && !after.iter().any(|(_, n)| *n == need) {
                after.push((c, need));
            }
        }
        for &(w, need_w) in &before {
            for &(c, need_c) in &after {
                let ordered = globals.iter().any(|&(k, ks, kept, ..)| {
                    kept && k > w
                        && k < c
                        && ks.src_stage.contains(need_w)
                        && ks.dst_stage.contains(need_c)
                        && ks.src_access.contains(s.src_access)
                        && ks.dst_access.contains(s.dst_access)
                });
                if !ordered {
                    return Err(format!(
                        "command {command} entry {entry}: work at {w} ({:#x}) is no longer ordered before work at {c} ({:#x})",
                        need_w.as_raw(),
                        need_c.as_raw()
                    ));
                }
            }
        }
    }
    Ok(())
}
