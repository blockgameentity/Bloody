//! Loop-invariant hoist of descriptor-table resolves (on by default as `VICTORY_RESOLVE_LICM=spec` since 2026-12-13; `=1` only
//! the blocks that run every iteration, `=0` off; per-loop register cap `VICTORY_LICM_REGS`, default 96 dwords, `=off` none).
//!
//! The console loads a buffer descriptor into SGPRs once, before a loop; the
//! translation resolves it again at every use, so a loop body executes
//! `resolve_table_*` (five loads and a pointer-range check) per access although
//! its table offset never changes inside the loop. `NVIDIA` cannot hoist a
//! `DontInline` call. This pass moves such a call, and the chain of pure
//! instructions that feeds it, to the loop's preheader on the finished module.
//!
//! What is invariant: a call of a `table` helper whose operands are invariant;
//! a load of a `Function` variable that is stored nowhere in the loop (and is
//! never address-taken); a load through the root-parameter block when nothing
//! in the function writes a `StorageBuffer` (the `VICTORY_GVN_ROOT` rule);
//! whitelisted pure arithmetic of invariants. Only a call in a block that
//! dominates every latch (it runs each iteration) moves, to the loop's single
//! non-latch predecessor when that block ends in a plain `OpBranch`. Nested
//! loops hoist one level per round.
//!
//! `VICTORY_LICM_MIN_SITES=<n>` (default 0 = off): a resolve class whose in-loop sites weigh less than `n` stays
//! where it is (a site in a block every iteration runs weighs 4, one in a conditional block 1). The speculative
//! hoist keeps every such class live across the whole loop for a resolve that one branch needs; on
//! `CS_GenerateShadowMasks_*` that is 13 views of 4-6 live dwords (`docs/status/register-pressure-2026-12-21.md`).
//!
//! The cap only sees what enters a loop, so a second limit (`peak:<n>/<spare>` of the same variable, default
//! 160/32) takes the loop's worst instruction: a loop already there takes a small hoist or none
//! (`licm_budget::peak`).
//!
//! `VICTORY_LICM_VARS` (keyed; `auto` default, `1` always, `0` off): the register cap also counts the register-file
//! variables live into a loop (`licm_vars.rs`; the cap then defaults to 128). On `CS_GenerateShadowMasks_*` the cap used
//! to see 45 of the 110 dwords the 26k-line loop keeps live and let 61 more join (`docs/status/shadowmask-regs-2026-12-21.md`).
//! `auto` keeps that build only where no loop runs more loads or helper calls per iteration (`licm_cost.rs`).
//!
//! `VICTORY_LICM_SMEM=1` (off; needs `VICTORY_GVN_SMEM=1`, which records which calls are
//! SMEM reads): an SMEM read (`s_load_*` / `s_buffer_load_*` as a `guarded_load_*` call)
//! with invariant operands moves too, as a table call does. On the console such a read
//! inside a loop is a scalar-cache hit of the same value every iteration: the compiler
//! makes a load scalar only when no store of the program reaches it, and the program's
//! vector stores do not update the scalar cache (`gvn::smem_enabled` leaves programs with
//! `s_dcache_inv` out). The console's compiler rematerialises such reads inside a loop to
//! save SGPRs (`CS_Gather_Classified_0` reloads ~160 descriptors and constants per
//! iteration); here each is a per-lane guarded load, so it is hoisted instead, within a
//! per-loop budget of live dwords ([`super::licm_budget`]).

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::parse::{Instruction, parse};

use super::cfg_dom::dominators_with_idom;
use super::gvn::Roles;

const STORAGE_BUFFER: u32 = 12;
const FUNCTION: u32 = 7;

/// Whether call `i` is an SMEM read (`VICTORY_GVN_SMEM` recorded it).
fn smem_call(i: &Instruction<'_>, roles: &Roles) -> bool {
    let o = i.operands();
    roles.loads.contains(&o[2]) && roles.is_smem(o[1])
}

/// Whether call `i` (an `OpFunctionCall`) is one this pass may move: a table helper, or an
/// SMEM read the loop's budget admits (`smem_ok`, `VICTORY_LICM_SMEM`).
fn movable_call(i: &Instruction<'_>, roles: &Roles, smem_ok: bool) -> bool {
    smem_ok && (roles.table.contains(&i.operands()[2]) || smem_call(i, roles))
}

pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_RESOLVE_LICM").is_none_or(|v| v == "1" || v == "spec")
}

/// `VICTORY_RESOLVE_LICM=spec`: also hoist a resolve that sits in a conditional block of the loop. The
/// helpers check the table pointer and its range themselves (`ptr_check_admits`, `>= 64 KiB`), so a
/// resolve that the loop would not have run is harmless: five guarded loads once per loop entry.
fn speculative() -> bool {
    std::env::var_os("VICTORY_RESOLVE_LICM").is_none_or(|v| v == "spec")
}

/// Hoists until no loop changes (at most four rounds, one nesting level each). `VICTORY_LICM_VARS=auto`
/// (the default) builds the module with the plain cap and with the variable-aware one and keeps the second
/// where no loop pays more loads or calls per iteration for it ([`super::licm_cost::pick`]).
#[allow(dead_code)] pub(crate) fn run(spirv: Vec<u8>, roles: &Roles) -> Vec<u8> {
    match variants(spirv, roles) {
        Hoisted::One(m) => m,
        // The driver finishes both builds before it compares them (`driver::assemble`); a caller with
        // nothing after the hoist compares the hoisted modules themselves.
        Hoisted::Two { plain, vars } => super::licm_cost::pick(plain, vars),
    }
}

/// What the hoist made of a module.
pub(crate) enum Hoisted {
    /// The one build the mode asks for (or both builds came out alike).
    One(Vec<u8>),
    /// `VICTORY_LICM_VARS=auto` and the builds differ: the plain cap's and the variable-aware one's.
    Two { plain: Vec<u8>, vars: Vec<u8> },
}

/// The hoist under the mode of `VICTORY_LICM_VARS` ([`super::licm_vars::mode`]).
pub(crate) fn variants(spirv: Vec<u8>, roles: &Roles) -> Hoisted {
    use super::licm_vars::Mode;
    match super::licm_vars::mode() {
        Mode::Off => Hoisted::One(run_as(spirv, roles, false)),
        Mode::On => Hoisted::One(run_as(spirv, roles, true)),
        // With no cap the variables are never counted: the two builds are one.
        Mode::Auto if super::licm_budget::regs(false).is_none() => Hoisted::One(run_as(spirv, roles, false)),
        Mode::Auto => {
            let plain = run_as(spirv.clone(), roles, false);
            let vars = run_as(spirv, roles, true);
            if plain == vars { Hoisted::One(plain) } else { Hoisted::Two { plain, vars } }
        }
    }
}

/// [`run`] with the variables counted by the cap (`vars`) or not.
fn run_as(mut spirv: Vec<u8>, roles: &Roles, vars: bool) -> Vec<u8> {
    for _ in 0..4 {
        match round(&spirv, roles, vars) {
            Some(out) => spirv = out,
            None => break,
        }
    }
    spirv
}

struct Block {
    first: usize,
    end: usize,
    succ: Vec<usize>,
}

fn pure(op: u32) -> bool {
    matches!(op, 12 | 65 | 66 | 79 | 80 | 81 | 83 | 109..=152 | 164..=190 | 194..=205)
}

fn dominates(dom: &[Vec<u64>], a: usize, b: usize) -> bool {
    dom[b].get(a / 64).is_some_and(|w| w >> (a % 64) & 1 != 0)
}

fn round(spirv: &[u8], roles: &Roles, vars: bool) -> Option<Vec<u8>> {
    let all = parse(spirv)?;
    let main = all.iter().find(|i| i.op == Op::EntryPoint as u32)?.operands()[1];
    let start = all.iter().position(|i| i.op == Op::Function as u32 && i.operands()[1] == main)?;
    let stop = start + all[start..].iter().position(|i| i.op == Op::FunctionEnd as u32)?;
    let body = &all[start + 1..stop];

    let mut ptr_class: HashMap<u32, u32> = HashMap::new();
    let mut ptr_to: HashMap<u32, u32> = HashMap::new();
    let mut res_ty: HashMap<u32, u32> = HashMap::new();
    let mut fvars: HashSet<u32> = HashSet::new();
    for i in &all {
        let o = i.operands();
        match i.op {
            x if x == Op::TypePointer as u32 => {
                ptr_class.insert(o[0], o[1]);
                ptr_to.insert(o[0], o[2]);
            }
            x if x == Op::Variable as u32 => {
                res_ty.insert(o[1], o[0]);
                if o[2] == FUNCTION {
                    fvars.insert(o[1]);
                }
            }
            x if [Op::AccessChain, Op::InBoundsAccessChain, Op::CopyObject, Op::ConvertUToPtr].iter().any(|p| *p as u32 == x) => {
                res_ty.insert(o[1], o[0]);
            }
            _ => {}
        }
    }
    let class_of = |ptr: u32| res_ty.get(&ptr).and_then(|t| ptr_class.get(t)).copied();

    // Function variables that only loads and stores touch, and where they are stored.
    let mut escaped: HashSet<u32> = HashSet::new();
    let mut stores_at: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut writes_sb = false;
    for (k, i) in body.iter().enumerate() {
        let o = i.operands();
        let skip = match i.op {
            x if x == Op::Load as u32 => 2,
            x if x == Op::Store as u32 => {
                stores_at.entry(o[0]).or_default().push(k);
                1
            }
            _ => 0,
        };
        if skip == 0 && i.op != Op::Variable as u32 {
            for w in o {
                if fvars.contains(w) {
                    escaped.insert(*w);
                }
            }
        } else if i.op == Op::Store as u32 {
            if o.get(1).is_some_and(|w| fvars.contains(w)) {
                escaped.insert(o[1]);
            }
            let c = class_of(o[0]);
            writes_sb |= !matches!(c, Some(7 | 6 | 3 | 4 | 5349 | 5364));
        }
        if i.op == Op::FunctionCall as u32 {
            let f = o[2];
            if !roles.table.contains(&f) && !roles.loads.contains(&f) && !roles.neutral.contains(&f) && !roles.stores.contains(&f) {
                writes_sb = true;
            }
        }
        if i.op == Op::ImageWrite as u32 || (Op::AtomicExchange as u32..=Op::AtomicXor as u32).contains(&i.op) {
            let c = if i.op == Op::ImageWrite as u32 { None } else { class_of(o[2]) };
            writes_sb |= c.is_none_or(|c| c == STORAGE_BUFFER) && i.op != Op::ImageWrite as u32;
        }
    }

    // Blocks.
    let mut blocks: Vec<Block> = Vec::new();
    let mut at: HashMap<u32, usize> = HashMap::new();
    let mut block_of = vec![0usize; body.len()];
    for (k, i) in body.iter().enumerate() {
        if i.op == Op::Label as u32 {
            if let Some(b) = blocks.last_mut() {
                b.end = k;
            }
            at.insert(i.operands()[0], blocks.len());
            blocks.push(Block { first: k + 1, end: body.len(), succ: Vec::new() });
        }
        block_of[k] = blocks.len().saturating_sub(1);
    }
    for b in &mut blocks {
        let term = body.get(b.end.checked_sub(1)?)?;
        let o = term.operands();
        let labels: Vec<u32> = match term.op {
            x if x == Op::Branch as u32 => vec![o[0]],
            x if x == Op::BranchConditional as u32 => vec![o[1], o[2]],
            x if x == Op::Switch as u32 => {
                let mut v = vec![o[1]];
                v.extend(o[2..].chunks(2).map(|c| c[1]));
                v
            }
            _ => Vec::new(),
        };
        b.succ = labels.iter().filter_map(|l| at.get(l).copied()).collect();
    }
    let n = blocks.len();
    if n == 0 {
        return None;
    }
    let mut reachable = vec![false; n];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(v) = stack.pop() {
        for &s in &blocks[v].succ {
            if !reachable[s] {
                reachable[s] = true;
                stack.push(s);
            }
        }
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (v, b) in blocks.iter().enumerate() {
        if reachable[v] {
            for &s in &b.succ {
                preds[s].push(v);
            }
        }
    }
    let (dom, _) = dominators_with_idom(&reachable, &preds);

    let def: HashMap<u32, usize> = body
        .iter()
        .enumerate()
        .filter(|(_, i)| i.op != Op::Label as u32 && i.op != Op::Store as u32 && i.word_count() >= 3 && has_result(i))
        .map(|(k, i)| (i.operands()[1], k))
        .collect();

    // Loops, smallest first.
    let mut loops: Vec<(usize, Vec<usize>, Vec<usize>)> = Vec::new();
    for (v, b) in blocks.iter().enumerate() {
        if !reachable[v] || b.end < 2 || body[b.end - 2].op != Op::LoopMerge as u32 {
            continue;
        }
        let latches: Vec<usize> = preds[v].iter().copied().filter(|&p| dominates(&dom, v, p)).collect();
        if latches.is_empty() {
            continue;
        }
        let mut inside: HashSet<usize> = HashSet::from([v]);
        let mut work = latches.clone();
        while let Some(x) = work.pop() {
            if inside.insert(x) {
                work.extend(preds[x].iter().copied());
            }
        }
        let mut members: Vec<usize> = inside.into_iter().collect();
        members.sort_unstable();
        loops.push((v, latches, members));
    }
    loops.sort_by_key(|l| l.2.len());

    let types = super::licm_pressure::Types::of(&all);
    if std::env::var_os("VICTORY_LICM_TRACE").is_some() {
        eprintln!("LICM round");
    }
    let smem = super::licm_budget::budget();
    let regs = super::licm_budget::regs(vars);
    let uses = (smem.is_some() || regs.is_some()).then(|| super::licm_budget::Uses::typed(body, &types));
    let mut moved: HashSet<usize> = HashSet::new();
    let dedup = super::licm_dedup::enabled();
    let mut subst: HashMap<u32, u32> = HashMap::new(); // a replaced call's result id -> the hoisted call's
    let mut inserts: HashMap<usize, Vec<usize>> = HashMap::new(); // insertion body index -> moved body indices
    let sets: Vec<HashSet<usize>> = loops.iter().map(|l| l.2.iter().copied().collect()).collect();
    // Reuse the function definition index and visit only instructions in
    // this loop. Disjoint loops used to rescan the entire function twice each.
    let mut lives: Vec<usize> = if regs.is_some() || std::env::var_os("VICTORY_LICM_TRACE").is_some() {
        sets.iter().zip(&loops).map(|(set, (_, _, members))| {
            let indices = members.iter().flat_map(|&b| blocks[b].first..blocks[b].end);
            super::licm_pressure::live_in(body, &block_of, set, &types, &def, indices)
        }).collect()
    } else { Vec::new() };
    // The register file's dwords, and each loop's worst instruction before anything moves.
    let words: HashMap<u32, usize> = fvars
        .iter()
        .filter(|v| !escaped.contains(v))
        .filter_map(|v| Some((*v, types.dwords(*ptr_to.get(res_ty.get(v)?)?)?)))
        .collect();
    let spans: Vec<(usize, usize)> = blocks.iter().map(|b| (b.first, b.end)).collect();
    let succ: Vec<&[usize]> = blocks.iter().map(|b| b.succ.as_slice()).collect();
    if regs.is_some() && vars {
        // The variables live into each loop count against the cap (`licm_vars`).
        let vars = super::licm_vars::live_in(body, &spans, &succ, &words);
        for (l, (h, _, _)) in lives.iter_mut().zip(&loops) {
            *l += vars[*h];
        }
    }
    let mut peaks = super::licm_budget::Peaks::of(regs.is_some(), &sets, || super::licm_pressure::block_peaks(body, &spans, &succ, &types, &words), loops.iter().map(|l| l.2.as_slice()));
    for (li, (h, latches, members)) in loops.iter().enumerate() {
        let in_loop: HashSet<usize> = members.iter().copied().collect();
        let outside: Vec<usize> = preds[*h].iter().copied().filter(|p| !latches.contains(p)).collect();
        let trace = std::env::var_os("VICTORY_LICM_TRACE").is_some();
        let calls_in = |bk: usize| (blocks[bk].first..blocks[bk].end).filter(|&k| body[k].op == Op::FunctionCall as u32 && movable_call(&body[k], roles, true)).count();
        if trace {
            eprintln!("LICM loop header=%{} live_in_words={} peak_words={:?}", body[blocks[*h].first - 1].operands()[0], lives[li], peaks.of_loop(li));
            let total: usize = members.iter().map(|&bk| calls_in(bk)).sum();
            let dom_calls: usize = members.iter().filter(|&&bk| latches.iter().all(|&l| dominates(&dom, bk, l))).map(|&bk| calls_in(bk)).sum();
            eprintln!("LICM loop header=%{} blocks={} latches={} outside_preds={} resolves={} in_dominating_blocks={} writes_sb={}", body[blocks[*h].first - 1].operands()[0], members.len(), latches.len(), outside.len(), total, dom_calls, writes_sb);
        }
        let mut classes = super::licm_dedup::Classes::default();
        let mut reps: HashMap<u32, u32> = HashMap::new(); // value class -> result id of its hoisted call
        let mut cls_of: HashMap<usize, u32> = HashMap::new(); // candidate call -> its value class
        let [pre] = outside[..] else { continue };
        let term = blocks[pre].end - 1;
        if body[term].op != Op::Branch as u32 {
            if trace {
                eprintln!("LICM   preheader ends in op {} (not OpBranch): {} resolves stay", body[term].op, members.iter().map(|&bk| calls_in(bk)).sum::<usize>());
            }
            continue;
        }
        let mut ins = term;
        if ins > blocks[pre].first && matches!(body[ins - 1].op, 246 | 247) {
            ins -= 1;
        }
        let stored_in_loop = |var: u32| stores_at.get(&var).is_some_and(|v| v.iter().any(|&k| in_loop.contains(&block_of[k])));
        let eligible = |bk: usize| speculative() || latches.iter().all(|&l| dominates(&dom, bk, l));
        // The calls this loop may move under a budget: every invariant one evaluated with the calls
        // of its kind movable, then the budget picks (`licm_budget::pick`): SMEM reads by their
        // dwords (`VICTORY_LICM_SMEM`), table resolves by the estimated register pressure left
        // under `VICTORY_LICM_REGS` (`licm_pressure`).
        let allowed: HashSet<usize> = match (&uses, smem.is_some() || regs.is_some()) {
            (Some(uses), true) => {
                let all = |k: usize| !smem_call(&body[k], roles) || smem.is_some();
                // What a value hoisted out of this loop adds to sits live across the loops inside it
                // too: the pressure to beat is the highest of them, with what this round already moved.
                let room = regs.map(|cap| {
                    let top = (0..loops.len())
                        .filter(|&m| sets[m].is_subset(&in_loop))
                        .map(|m| lives[m])
                        .max()
                        .unwrap_or(0);
                    cap.saturating_sub(top)
                });
                let (mut smem_cands, mut table_cands) = (Vec::new(), Vec::new());
                // `VICTORY_LICM_MIN_SITES`: what moving a class out of this loop is worth, in weighted sites.
                let mut class_weight: HashMap<u32, usize> = HashMap::new();
                let mut site_weight: HashMap<usize, usize> = HashMap::new();
                for &bk in members.iter().filter(|&&bk| eligible(bk)) {
                    let w = super::licm_budget::site_weight(latches.iter().all(|&l| dominates(&dom, bk, l)));
                    for k in blocks[bk].first..blocks[bk].end {
                        let i = &body[k];
                        let is_smem = i.op == Op::FunctionCall as u32 && smem_call(i, roles);
                        if i.op != Op::FunctionCall as u32 || !(is_smem || roles.table.contains(&i.operands()[2])) || moved.contains(&k) {
                            continue;
                        }
                        let (mut chain, mut scratch) = (Vec::new(), HashMap::new());
                        if i.operands()[3..].iter().all(|w| invariant(*w, body, &def, &in_loop, &block_of, &moved, &fvars, &escaped, &stored_in_loop, &class_of, writes_sb, roles, &all, &mut scratch, &mut chain)) {
                            // Sites of one value are priced once, through the first.
                            site_weight.insert(k, w);
                            if dedup {
                                let cls = classes.of(i.operands()[1], body, &def, &in_loop, &block_of);
                                let first = !cls_of.values().any(|&c| c == cls);
                                cls_of.insert(k, cls);
                                *class_weight.entry(cls).or_default() += w;
                                if !first {
                                    continue;
                                }
                            }
                            chain.push(k);
                            chain.retain(|&c| body[c].op == Op::FunctionCall as u32 && (!is_smem || smem_call(&body[c], roles)));
                            chain.sort_unstable();
                            chain.dedup();
                            if is_smem { smem_cands.push((k, chain)) } else { table_cands.push((k, chain)) }
                        }
                    }
                }
                let w = |k: usize| uses.words(body, body[k].operands()[1]);
                // A class too rarely run to pay for the dwords it keeps live stays where it is.
                let min_sites = super::licm_budget::min_sites();
                if min_sites > 1 {
                    let benefit = |k: usize| cls_of.get(&k).and_then(|c| class_weight.get(c)).or(site_weight.get(&k)).copied().unwrap_or(usize::MAX);
                    let before = table_cands.len();
                    table_cands.retain(|(k, _)| benefit(*k) >= min_sites);
                    if trace {
                        eprintln!("LICM   {} of {before} table candidates are worth {min_sites} weighted sites", table_cands.len());
                    }
                }
                let mut picked = smem.map_or_else(HashSet::new, |b| super::licm_budget::pick(smem_cands, w, b));
                if let Some(room) = room {
                    if trace {
                        eprintln!("LICM   register room {room} words, {} table candidates", table_cands.len());
                    }
                    let room = peaks.room(room, &in_loop, &table_cands, w);
                    picked.extend(super::licm_budget::pick(table_cands, w, room));
                }
                picked
            }
            _ => HashSet::new(),
        };
        if let (Some(_), Some(uses)) = (regs, &uses) {
            let added: usize = allowed.iter().filter(|&&k| !smem_call(&body[k], roles)).map(|&k| uses.words(body, body[k].operands()[1])).sum();
            // The hoist increases pressure in this loop and all nested loops.
            if added != 0 {
                for (m, set) in sets.iter().enumerate() {
                    if set.is_subset(&in_loop) {
                        lives[m] += added;
                    }
                }
                peaks.add(&in_loop, added);
            }
        }
        let allowed_cls: HashSet<u32> = allowed.iter().filter_map(|k| cls_of.get(k).copied()).collect();
        let member = |k: usize| cls_of.get(&k).is_some_and(|c| allowed_cls.contains(c));
        let smem_ok = |k: usize| if smem_call(&body[k], roles) { allowed.contains(&k) || member(k) } else { regs.is_none() || allowed.contains(&k) || member(k) };
        let mut memo: HashMap<u32, bool> = HashMap::new();
        for &bk in members {
            if !eligible(bk) {
                continue;
            }
            for k in blocks[bk].first..blocks[bk].end {
                let i = &body[k];
                if i.op != Op::FunctionCall as u32 || !movable_call(i, roles, smem_ok(k)) || moved.contains(&k) {
                    continue;
                }
                let mut chain: Vec<usize> = Vec::new();
                let ok = i.operands()[3..].iter().all(|w| invariant(*w, body, &def, &in_loop, &block_of, &moved, &fvars, &escaped, &stored_in_loop, &class_of, writes_sb, roles, &smem_ok, &mut memo, &mut chain));
                if !ok && trace {
                    let bad = i.operands()[3..].iter().find(|w| { let (mut c, mut m) = (Vec::new(), HashMap::new()); !invariant(**w, body, &def, &in_loop, &block_of, &moved, &fvars, &escaped, &stored_in_loop, &class_of, writes_sb, roles, &smem_ok, &mut m, &mut c) });
                    let what = bad.map(|w| def.get(w).map_or("no def".to_owned(), |&d| format!("%{w} = op {}{}", body[d].op, if body[d].op == Op::Load as u32 { format!(" of %{} (fvar {}, escaped {}, stored in loop {})", body[d].operands()[2], fvars.contains(&body[d].operands()[2]), escaped.contains(&body[d].operands()[2]), stored_in_loop(body[d].operands()[2])) } else { String::new() })));
                    eprintln!("LICM   stays: call %{} operand {:?}", i.operands()[1], what);
                }
                if ok {
                    if dedup {
                        let r = i.operands()[1];
                        let cls = classes.of(r, body, &def, &in_loop, &block_of);
                        if let Some(&first) = reps.get(&cls) {
                            // The same value is already in the preheader: this site reads it.
                            subst.insert(r, first);
                            moved.insert(k);
                            continue;
                        }
                        reps.insert(cls, r);
                    }
                    chain.push(k);
                    chain.sort_unstable();
                    chain.dedup();
                    moved.extend(chain.iter().copied());
                    inserts.entry(ins).or_default().extend(chain);
                }
            }
        }
    }
    if moved.is_empty() {
        return None;
    }

    let mut out = Vec::with_capacity(spirv.len());
    out.extend_from_slice(&spirv[..20]);
    let mut refused = false;
    let mut put = |out: &mut Vec<u8>, i: &Instruction<'_>, in_body: bool| {
        use super::licm_dedup::Emit;
        let ops = match super::licm_dedup::emit(i, &subst, in_body) {
            Emit::Words(ops) => ops,
            Emit::Drop => return,
            Emit::Refused => {
                refused = true;
                i.operands().to_vec()
            }
        };
        out.extend_from_slice(&((ops.len() as u32 + 1) << 16 | i.op).to_le_bytes());
        for w in ops {
            out.extend_from_slice(&w.to_le_bytes());
        }
    };
    for (idx, i) in all.iter().enumerate() {
        let in_body = idx > start && idx < stop;
        if in_body {
            let k = idx - start - 1;
            if let Some(list) = inserts.get(&k) {
                let mut sorted = list.clone();
                sorted.sort_unstable();
                sorted.dedup();
                for m in sorted {
                    put(&mut out, &body[m], true);
                }
            }
            if moved.contains(&k) {
                continue;
            }
        }
        put(&mut out, i, in_body);
    }
    (!refused).then_some(out)
}

/// Whether the instruction defines a result id at operand 1 (type first).
pub(crate) fn has_result(i: &Instruction<'_>) -> bool {
    // Every result-bearing instruction a loop body holds starts `[type, result, ..]`;
    // statements (stores, branches, merges, barriers) are listed out.
    !matches!(i.op, 0 | 62 | 63 | 99 | 218 | 219 | 224 | 225 | 228 | 246..=255)
        && i.operands().len() >= 2
}

/// Whether value `id` is the same at every iteration; the in-loop defs it needs go to `chain`.
#[allow(clippy::too_many_arguments)]
fn invariant(
    id: u32,
    body: &[Instruction<'_>],
    def: &HashMap<u32, usize>,
    in_loop: &HashSet<usize>,
    block_of: &[usize],
    moved: &HashSet<usize>,
    fvars: &HashSet<u32>,
    escaped: &HashSet<u32>,
    stored_in_loop: &dyn Fn(u32) -> bool,
    class_of: &dyn Fn(u32) -> Option<u32>,
    writes_sb: bool,
    roles: &Roles,
    smem_ok: &dyn Fn(usize) -> bool,
    memo: &mut HashMap<u32, bool>,
    chain: &mut Vec<usize>,
) -> bool {
    let Some(&k) = def.get(&id) else { return true };
    if !in_loop.contains(&block_of[k]) {
        return true;
    }
    if let Some(&r) = memo.get(&id) {
        if r {
            chain.push(k);
        }
        return r;
    }
    if moved.contains(&k) {
        return false;
    }
    let i = &body[k];
    let o = i.operands();
    let rec = |ids: &[u32], chain: &mut Vec<usize>, memo: &mut HashMap<u32, bool>| {
        ids.iter().all(|w| invariant(*w, body, def, in_loop, block_of, moved, fvars, escaped, stored_in_loop, class_of, writes_sb, roles, smem_ok, memo, chain))
    };
    let ok = match i.op {
        x if x == Op::Load as u32 => {
            let ptr = o[2];
            if fvars.contains(&ptr) {
                !escaped.contains(&ptr) && !stored_in_loop(ptr) && o.len() == 3
            } else if class_of(ptr) == Some(STORAGE_BUFFER) {
                !writes_sb && o.len() == 3 && rec(&[ptr], chain, memo)
            } else {
                false
            }
        }
        x if x == Op::FunctionCall as u32 => movable_call(i, roles, smem_ok(k)) && rec(&o[3..], chain, memo),
        x if pure(x) => {
            let chain_ok = if x == Op::AccessChain as u32 || x == Op::InBoundsAccessChain as u32 { class_of(o[1]) == Some(STORAGE_BUFFER) } else { true };
            chain_ok && rec(&o[2..], chain, memo)
        }
        _ => false,
    };
    memo.insert(id, ok);
    if ok {
        chain.push(k);
    }
    ok
}
