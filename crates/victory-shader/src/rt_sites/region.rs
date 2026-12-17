//! A root check can skip the walk directly to its miss epilogue. Retain the
//! bypass edges separately so a query replacement never drops their targets.
use super::Site;
use crate::gfx10::{self, Flow, Instruction};

pub(super) fn check(site: &Site, raw: &[Instruction]) -> Result<Vec<(usize, usize)>, String> {
    let entry = site.entry as usize;
    let exit = site.exit as usize;
    let inside = |at| (entry..exit).contains(&at);
    let mut bypass = Vec::new();
    let Some(last) = raw.last() else {
        return Err("no native instructions".into());
    };
    let size = last.offset + last.words.len() * 4;
    let mut reaches_exit = false;
    for inst in raw {
        let from = inst.offset;
        let next = from + inst.words.len() * 4;
        let flow = gfx10::control(inst, size, |at| raw[..raw.partition_point(|i| i.offset < at)].last())
            .map_err(|why| why.to_string())?;
        let mut edge = |to| {
            if inside(from) && !inside(to) {
                if to != exit {
                    return Err(format!("walk exits early {from:#x} -> {to:#x}"));
                }
                reaches_exit = true;
            }
            if !inside(from) && inside(to) && to != entry {
                if from < entry && to > site.stop as usize {
                    bypass.push((from, to));
                    return Ok(());
                }
                return Err(format!("branch into walk {from:#x} -> {to:#x}"));
            }
            Ok(())
        };
        match flow {
            Flow::Next => edge(next)?,
            Flow::Branch(t) => {
                edge(t)?;
                edge(next)?;
            }
            Flow::Jump(t) => edge(t)?,
            Flow::Stop if inside(from) => return Err(format!("program ends inside walk at {from:#x}")),
            Flow::Stop => {}
        }
    }
    if !reaches_exit {
        return Err("walk never reaches exit".into());
    }
    for &(_, to) in &bypass {
        let mut at = to;
        while at < exit {
            let inst = &raw[raw
                .binary_search_by_key(&at, |i| i.offset)
                .map_err(|_| format!("bad bypass {at:#x}"))?];
            if inst
                .name()
                .is_some_and(|s| s.starts_with("s_branch") || s.starts_with("s_cbranch"))
            {
                return Err(format!("branch on miss path {at:#x}"));
            }
            at += 4 * inst.words.len();
        }
    }
    Ok(bypass)
}
