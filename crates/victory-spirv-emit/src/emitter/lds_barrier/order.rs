//! Which LDS accesses of a program no barrier orders, and what `VICTORY_LDS_NO_SKIP` changes about it.
//!
//! `ARCHDIFF_LDS_ORDER=1` lists, over the archive, the split-wave compute programs whose plan loses barriers with the
//! switch on. `new` are the pairs `first>second` (code offsets, `w`rite, `a`tomic, `r`ead) that were ordered on every
//! path with the switch off and are not with it on: look at each. A program without `new` pairs lost only barriers that
//! its remaining order does not need. The switch-off order may itself have been a barrier some lanes never reach, so a
//! pair is a question, not a fault. Write after write and atomic after atomic are left out. `=all` prints every pair,
//! not the first 16.
//! `ARCHDIFF_LDS_ORDER=open` lists every program with an unordered pair, whatever the switch does to it; `lds_open_runs`
//! (`archdiff/tests_lds_open.rs`) then says whether data makes such a pair race.
//! `ARCHDIFF_SHARD=i/n` runs a part (48 parts, four at a time: about a minute).

use std::collections::BTreeSet;

use victory_shader::ir::Program;
use victory_shader::native::StageIo;

use super::super::archdiff::archive::{self, Entry};
use super::{LdsAccess, LdsPhase, SplitWaveLdsPlan, lds_access};

type Pairs = BTreeSet<(usize, usize)>;

/// Whether a barrier belongs between the two, wherever they may meet.
fn conflict(first: LdsAccess, second: LdsAccess) -> bool {
    first != second
}

/// Whether the emitter puts a barrier before `second` in a uniform block (`lds_barrier_due`).
fn due(phase: LdsPhase, second: LdsAccess) -> bool {
    match phase {
        LdsPhase::Clean => false,
        LdsPhase::DirtyWrite => second != LdsAccess::PlainWrite,
        LdsPhase::DirtyAtomic => second != LdsAccess::Atomic,
    }
}

/// One block: the accesses still unordered at its end, from those at its start.
fn walk(ir: &Program, plan: &mut SplitWaveLdsPlan, b: usize, mut open: BTreeSet<usize>, kinds: &[LdsAccess], ids: &[Vec<usize>], pairs: &mut Pairs) -> BTreeSet<usize> {
    let uniform = plan.uniform_blocks[b];
    let mut phase = LdsPhase::Clean;
    plan.read_first.enter(b);
    if plan.needs_entry_barrier[b] {
        open.clear();
        plan.read_first.pending = false;
    }
    let mut ids = ids[b].iter().copied();
    for inst in &ir.blocks[b].insts {
        if inst.name() == "s_barrier" {
            open.clear();
            (phase, plan.read_first.pending) = (LdsPhase::Clean, false);
        }
        let Some(access) = lds_access(inst) else { continue };
        let id = ids.next().expect("one id an access");
        if uniform && (due(phase, access) || plan.read_first.pending && access != LdsAccess::Read) {
            open.clear();
            (phase, plan.read_first.pending) = (LdsPhase::Clean, false);
        }
        pairs.extend(open.iter().filter(|&&o| conflict(kinds[o], access)).map(|&o| (o, id)));
        open.insert(id);
        match access {
            LdsAccess::Read => plan.read_first.read(),
            LdsAccess::PlainWrite => phase = LdsPhase::DirtyWrite,
            LdsAccess::Atomic => phase = LdsPhase::DirtyAtomic,
        }
    }
    let written = phase != LdsPhase::Clean && plan.has_lds_access_after[b];
    let tile = plan.tile_boundaries.is_some_and(|ends| ends.contains(&b));
    if tile || uniform && (written || plan.read_first.due_at_exit(b)) {
        open.clear();
    }
    open
}

/// The conflicting accesses some path joins without a barrier, by their place among the program's accesses.
fn unordered(ir: &Program, plan: &mut SplitWaveLdsPlan) -> Pairs {
    let mut pairs = Pairs::new();
    if !plan.active {
        return pairs;
    }
    let (mut kinds, mut ids) = (Vec::new(), Vec::new());
    for block in &ir.blocks {
        let first = kinds.len();
        kinds.extend(block.insts.iter().filter_map(lds_access));
        ids.push((first..kinds.len()).collect::<Vec<_>>());
    }
    let mut start = vec![BTreeSet::new(); ir.blocks.len()];
    let mut work: BTreeSet<usize> = (0..ir.blocks.len()).collect();
    while let Some(b) = work.pop_first() {
        let end = walk(ir, plan, b, start[b].clone(), &kinds, &ids, &mut pairs);
        for t in ir.blocks[b].exit.successors() {
            let before = start[t].len();
            start[t].extend(&end);
            if start[t].len() > before {
                work.insert(t);
            }
        }
    }
    pairs
}

struct Order {
    pairs: Pairs,
    /// Code offsets of the blocks with a barrier.
    barriers: BTreeSet<usize>,
    /// `lds_stack`: every lane has slots of its own.
    own: bool,
}

fn order(e: &Entry) -> Option<Order> {
    victory_shader::emit::with_host_max_wave(32, || {
        let ir = victory_shader::spill::build(&e.program).ok()?;
        let io = victory_shader::io::raise(&ir, &e.program).ok()?;
        let st = crate::emitter::exact_structure(&e.program, &ir, &io).ok()?;
        let own = super::super::lds_no_skip::own_stacks(&e.program, &ir, &st);
        let mut plan = SplitWaveLdsPlan::analyze(&e.program, &ir, &st, 32);
        let start = |b: usize| ir.blocks[b].insts.first().map_or(0, |i| i.machine.offset);
        let barriers = (0..plan.emits.len()).filter(|&b| plan.emits[b]).map(start).collect();
        Some(Order { pairs: unordered(&ir, &mut plan), barriers, own })
    })
}

/// Every access of the program: its offset and kind, in the order the pairs count them.
fn accesses(e: &Entry) -> Vec<String> {
    let Ok(ir) = victory_shader::spill::build(&e.program) else { return Vec::new() };
    let mark = |a| match a {
        LdsAccess::Read => 'r',
        LdsAccess::PlainWrite => 'w',
        LdsAccess::Atomic => 'a',
    };
    ir.blocks.iter().flat_map(|b| &b.insts).filter_map(|i| Some(format!("{:x}{}", i.machine.offset, mark(lds_access(i)?)))).collect()
}

/// A wave64 compute program of more than one host subgroup that writes LDS.
fn wanted(e: &Entry) -> bool {
    let StageIo::Cs(cs) = &e.program.io else { return false };
    e.program.wave64
        && cs.threads.iter().map(|t| (*t).max(1)).product::<u32>() > 32
        && accesses(e).iter().any(|a| !a.ends_with('r'))
}

#[test]
fn lds_order_census() {
    use rayon::prelude::*;
    let (Some(_), Some(data)) = (std::env::var_os("ARCHDIFF_LDS_ORDER"), archive::open()) else { return };
    let mut programs = archive::compute(&data, "", usize::MAX);
    programs = programs.into_par_iter().filter(wanted).collect();
    let [off, on]: [Vec<Option<Order>>; 2] = ["0", "1"].map(|switch| {
        // SAFETY: nextest runs each test in its own process, and the workers read it only below.
        unsafe { std::env::set_var("VICTORY_LDS_NO_SKIP", switch) };
        programs.par_iter().map(order).collect()
    });
    let (mut refused, mut lost, mut open) = (0, 0, 0);
    for ((e, off), on) in programs.iter().zip(&off).zip(&on) {
        let (Some(off), Some(on)) = (off, on) else {
            refused += 1;
            println!("order REFUSED {} {}", e.hash, e.name);
            continue;
        };
        let new: Vec<_> = on.pairs.difference(&off.pairs).collect();
        let gone = off.barriers.difference(&on.barriers).count();
        if std::env::var("ARCHDIFF_LDS_ORDER").is_ok_and(|v| v == "open") {
            if !on.pairs.is_empty() {
                open += 1;
                let names = accesses(e);
                let StageIo::Cs(cs) = &e.program.io else { continue };
                let list: Vec<String> = on.pairs.iter().map(|(a, b)| format!("{}>{}", names[*a], names[*b])).collect();
                println!("open {} {} bytes {} threads {:?} barriers {} own {} pairs {} {}", e.hash, e.name, e.program.code.len(), cs.threads, on.barriers.len(), on.own, list.len(), list.join(" "));
            }
            continue;
        }
        if gone == 0 && new.is_empty() {
            continue;
        }
        lost += 1;
        open += usize::from(!new.is_empty());
        let names = accesses(e);
        let most = if std::env::var("ARCHDIFF_LDS_ORDER").is_ok_and(|v| v == "all") { usize::MAX } else { 16 };
        let list: Vec<String> = new.iter().take(most).map(|(a, b)| format!("{}>{}", names[*a], names[*b])).collect();
        println!(
            "order {} {} bytes {} barriers {} -> {} lost {gone} own {} unordered {} -> {} new {} {}",
            e.hash, e.name, e.program.code.len(), off.barriers.len(), on.barriers.len(), on.own, off.pairs.len(), on.pairs.len(), new.len(), list.join(" ")
        );
    }
    println!("lds order census: {} programs, {refused} refused, {lost} lose barriers or order, {open} with new pairs", programs.len());
}

/// The unordered pairs of a program as code offsets, with the switches as they are.
pub(in super::super) fn open_pairs(e: &Entry) -> BTreeSet<(usize, usize)> {
    let at: Vec<usize> = accesses(e).iter().filter_map(|a| usize::from_str_radix(&a[..a.len() - 1], 16).ok()).collect();
    order(e).map(|o| o.pairs.iter().map(|(a, b)| (at[*a], at[*b])).collect()).unwrap_or_default()
}
