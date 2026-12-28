//! `VICTORY_RESOLVE_BATCH` (keyed; unset: every stage but pixel; `=all` every stage, `=0` off, `=1` mesh programs only, `=all:<n>` n dwords a group): the view
//! records a program needs are fetched together.
//!
//! `resolve_table_bounds_root(slot, offset)` reads a view's record from the title's table and then the guard's word for the
//! address in it; both reads sit behind a branch on what the read before them said, so every call is two waits of its own and
//! nothing after it starts sooner. The console loads its descriptors side by side. A skinned depth mesh makes 10 to 50 such
//! calls one after another, and its draws are as long as that chain: drawing one twice costs the same (2026-12-26).
//!
//! [`run`] moves calls of the guard's helpers up to an earlier one whose block dominates them, at most [`budget`] dwords of
//! answers to a group, and writes each group out without branches ([`super::resolve_batch_flat`]): all root words, then all
//! records, then all guard words. A call whose arguments are not constants (or answers of a group) moves inside its own block only.
//! No call enters or leaves a loop. One that a dominating call with the same arguments has answered goes.
//!
//! The checks are the helpers' own, each made before the address it admits is used; a load they refuse reads the zeros. A
//! moved call can run where none ran before: it reads a table its own check admits. Under `=1` a module that writes title memory
//! or images, or holds atomics, is left alone; unset and under `=all` a call passes a write only where [`super::resolve_batch_order`] says so.

use std::collections::{HashMap, HashSet};

use victory_shader::ir::Program;
use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::guard_spv::{
    FnCfg, OP_COMPOSITE_EXTRACT, OP_FUNCTION, OP_LOOP_MERGE, build_cfg, def_id, find_functions, lca, ops_of,
    rewrite_values, scan_meta, to_words,
};
use super::resolve_batch_flat::{Decls, Flat, Func, Val};
use super::resolve_batch_order::{Fences, Native};
use super::zero_redirect::Main;
use super::gvn::Roles;
use crate::module::Stage;

const OP_STORE: u32 = Op::Store as u32;
const OP_CALL: u32 = Op::FunctionCall as u32;
const OP_PARAMETER: u32 = Op::FunctionParameter as u32;
const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_TYPE_ARRAY: u32 = Op::TypeArray as u32;
const OP_TYPE_STRUCT: u32 = Op::TypeStruct as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
/// Every `OpAtomic*` of the core instruction set.
const ATOMICS: std::ops::RangeInclusive<u32> = 227..=242;

/// Dwords of answers a group may hold by default, five or six views. More saves few rounds and holds more registers (15520833:
/// 147 rounds; 87, 82 and 75 with 40, 72 and 1000 dwords; b89c24c5: 73 dwords live at once; 81, 95 and 125).
const DEFAULT_DWORDS: usize = 40;

/// The stages taken.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stages {
    Mesh,
    /// The default: pixel programs lost 0.03 ms a frame [0.01, 0.05] by it (w363).
    NoPixel,
    Every,
}

/// The stages, and the dwords a group may hold: `=1` the default, a larger number itself; `None` when off.
/// On since w354 (2026-12-26): half the binds of 283 compute programs with it took 0.21 ms a frame less in all [-0.27, -0.16].
fn setting() -> Option<(Stages, usize)> {
    let Ok(v) = std::env::var("VICTORY_RESOLVE_BATCH") else { return Some((Stages::NoPixel, DEFAULT_DWORDS)) };
    let (stages, dwords) = match v.trim().strip_prefix("all") {
        Some("") => (Stages::Every, 1),
        Some(n) => (Stages::Every, n.strip_prefix(':')?.parse().ok()?),
        None => (Stages::Mesh, v.trim().parse().ok()?),
    };
    match dwords {
        0 => None,
        1 => Some((stages, DEFAULT_DWORDS)),
        n => Some((stages, n)),
    }
}

/// Before `read_load_cse`. `interlock`: the module is a primitive-ordered one, whose order is not in it yet.
pub(crate) fn apply(stage: Stage, program: &Program, roles: &Roles, interlock: bool, spirv: &mut Vec<u8>) {
    let Some((stages, dwords)) = setting().filter(|_| super::zero_redirect::enabled()) else { return };
    let fresh = super::read_load_cse::wants_fresh(program);
    let every = stages == Stages::Every || (stages == Stages::NoPixel && stage != Stage::Pixel);
    let out = if every && !interlock {
        let order = Order { native: Native::of(program), records: roles.speculable.iter().copied().collect(), fresh };
        batch(spirv, dwords, Some(&order))
    } else if stage == Stage::Mesh && !fresh {
        run(spirv, dwords)
    } else {
        None
    };
    if let Some(out) = out {
        *spirv = out;
    }
}

/// What decides whether a call may pass a write.
pub(super) struct Order {
    pub(super) native: Native,
    /// The helpers `f(slot, offset, ..)` that read the record at `offset` of a root parameter's table.
    pub(super) records: HashSet<u32>,
    /// The program asks for memory newer than its caches hold: its data is read where it says.
    pub(super) fresh: bool,
}

/// One call of a helper: its place in `main`.
struct Call {
    at: usize,
    block: usize,
    func: u32,
    result: u32,
    ty: u32,
    args: Vec<u32>,
    /// It may pass a write.
    free: bool,
}

struct Group {
    at: usize,
    block: usize,
    dwords: usize,
    calls: Vec<Call>,
}

/// `main`'s blocks and the loops around each.
struct Places {
    cfg: FnCfg,
    block_of: Vec<usize>,
    loops: Vec<Vec<usize>>,
    /// Where each value of `main` is made.
    made: HashMap<u32, usize>,
    fences: Fences,
}

impl Places {
    /// Whether the instruction at `a` runs before the one at `b` on every way to it.
    fn before(&self, a: usize, b: usize) -> bool {
        let (x, y) = (self.block_of[a], self.block_of[b]);
        if x == y { a < b } else { lca(&self.cfg, x, y) == x }
    }

    /// Whether `c` may run at `at`, which is before it.
    fn moves(&self, c: &Call, at: usize) -> bool {
        c.free || !self.fences.between((at, self.block_of[at]), (c.at, c.block))
    }
}

fn declarations(w: &[u32], insts: &[super::guard_spv::Inst], first: usize, entry: u32) -> Decls {
    let meta = scan_meta(w, insts);
    let mut d = Decls { bool_ty: meta.bool_ty, u64_ty: meta.u64_ty, glsl: meta.glsl_id, ..Default::default() };
    for &i in &insts[..first] {
        let o = ops_of(w, i);
        match i.op {
            // Before SPIR-V 1.4 (pixel modules) one `bool` selects between scalars only.
            OP_TYPE_VECTOR | OP_TYPE_ARRAY if w[1] < 0x0001_0400 => _ = d.whole.insert(o[0]),
            OP_TYPE_STRUCT => _ = d.structs.insert(o[0], o[1..].to_vec()),
            OP_TYPE_POINTER => _ = d.pointers.insert(o[0], o[1]),
            OP_VARIABLE => _ = d.variables.insert(o[1], o[2]),
            _ => {}
        }
    }
    for (fs, fe) in find_functions(insts) {
        let id = ops_of(w, insts[fs])[1];
        let params: Vec<u32> =
            insts[fs + 1..fe].iter().take_while(|i| i.op == OP_PARAMETER).map(|&i| ops_of(w, i)[1]).collect();
        let body = &insts[fs + 1 + params.len()..fe];
        // A decorated result (`NoContraction`) would lose its decoration in a copy.
        if id != entry && !body.iter().any(|&i| def_id(w, i).is_some_and(|r| meta.decorated.contains(&r))) {
            d.funcs.insert(id, Func { params, body: body.iter().map(|i| w[i.at..i.at + i.len].to_vec()).collect() });
        }
    }
    d
}

/// Whether nothing in the module writes what a helper may read.
fn reads_only(w: &[u32], insts: &[super::guard_spv::Inst], d: &Decls) -> bool {
    let mut physical = HashSet::new();
    insts.iter().all(|&i| {
        let o = ops_of(w, i);
        let class = o.first().and_then(|ty| d.pointers.get(ty)).copied();
        if let (Some(id), Some(c)) = (def_id(w, i), class)
            && (c == StorageClass::PhysicalStorageBuffer as u32 || c == StorageClass::StorageBuffer as u32)
        {
            physical.insert(id);
        }
        !(i.op == OP_STORE && physical.contains(&o[0]) || i.op == OP_IMAGE_WRITE || ATOMICS.contains(&i.op))
    })
}

/// The module with its helper calls in groups; `None` when it is left as it is.
pub(super) fn run(bytes: &[u8], dwords: usize) -> Option<Vec<u8>> {
    let (w, insts) = to_words(bytes)?;
    let first = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    reads_only(&w, &insts, &declarations(&w, &insts, first, 0)).then(|| batch(bytes, dwords, None)).flatten()
}

/// The same for a module that writes nothing the helpers read (`order` `None`), or with the calls kept in `order`.
pub(super) fn batch(bytes: &[u8], dwords: usize, order: Option<&Order>) -> Option<Vec<u8>> {
    let mut main = Main::read(bytes)?;
    let (w, insts) = to_words(bytes)?;
    let first = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let (fs, fe) = *find_functions(&insts).first()?;
    let entry = ops_of(&w, insts[fs])[1];
    let decls = declarations(&w, &insts, first, entry);
    let mut places = places(&w, &insts, fs, fe)?;
    if order.is_some() {
        places.fences = Fences::of(&w, &insts, (fs, fe), &places.cfg, decls.glsl);
    }
    let constants = scan_meta(&w, &insts).const_u32;
    let zeros = main.page();
    let mut flat = Flat::new(&decls, main.bound(), zeros);
    let settled = usable(&w, &insts, (fs, fe), &mut flat);

    let calls: Vec<Call> = (fs..fe)
        .filter(|&k| insts[k].op == OP_CALL)
        .filter_map(|k| {
            let (o, at) = (ops_of(&w, insts[k]), k - fs);
            // The guard's variables hold their words from here on.
            let &(last, title) = settled.get(&o[2])?;
            let mut free = true;
            if let Some(order) = order.filter(|_| title) {
                let record = order.records.contains(&o[2]);
                free = record && o.get(4).and_then(|a| constants.get(a)).is_some_and(|&at| order.native.early(at));
                if !free && (if record { order.native.rereads } else { order.fresh }) {
                    return None;
                }
            }
            (last < at && places.cfg.reachable[places.block_of[at]]).then(|| Call {
                at,
                block: places.block_of[at],
                func: o[2],
                result: o[1],
                ty: o[0],
                args: o[3..].to_vec(),
                free,
            })
        })
        .collect();
    if calls.is_empty() {
        return None;
    }
    let (groups, same) = group(calls, &decls, &places, dwords);

    // What each call answers, then every use of it.
    let mut answers: HashMap<u32, Val> = HashMap::new();
    let whole = whole_uses(&w, &insts[fs..fe]);
    let reuse = super::resolve_hoist::enabled();
    let group_locs: Vec<(usize, usize)> = groups.iter().map(|g| (g.at, g.block)).collect();
    let mut code: HashMap<usize, Vec<u32>> = HashMap::new();
    for (gi, g) in groups.into_iter().enumerate() {
        if reuse {
            let (cur_at, cur_blk) = group_locs[gi];
            flat.begin_group(gi, |prev_g, is_title_dep| {
                let (prev_at, prev_blk) = group_locs[prev_g];
                places.before(prev_at, cur_at)
                    && (!is_title_dep || !places.fences.between((prev_at, prev_blk), (cur_at, cur_blk)))
            });
        }
        for c in &g.calls {
            let args: Vec<Val> = c.args.iter().map(|a| {
                let a = same.get(a).unwrap_or(a);
                answers.get(a).cloned().unwrap_or(Val::Id(*a))
            }).collect();
            let v = flat.call(c.func, &args, None)?;
            let needed = whole.contains(&c.result) || same.iter().any(|(k, v)| *v == c.result && whole.contains(k));
            if let (Val::Struct(members), true) = (&v, needed) {
                flat.construct(c.ty, c.result, members);
            }
            answers.insert(c.result, v);
            main.clear(c.at);
        }
        code.insert(g.at, flat.take());
    }
    let mut values: HashMap<u32, u32> = HashMap::new();
    for (&dead, &kept) in &same {
        values.insert(dead, kept);
        main.clear(places.made[&dead]);
    }
    for (&result, v) in &answers {
        if let Val::Id(id) = v {
            values.insert(result, *id);
        }
    }
    #[allow(clippy::needless_range_loop)] for k in fs..fe {
        let o = ops_of(&w, insts[k]);
        if insts[k].op == OP_COMPOSITE_EXTRACT
            && let Some(Val::Struct(members)) = answers.get(same.get(&o[2]).unwrap_or(&o[2]))
        {
            values.insert(o[1], members[o[3] as usize]);
            main.clear(k - fs);
        }
    }
    let bound = flat.bound;
    for (at, words) in code {
        main.put(at, words);
    }
    main.set_bound(bound);
    main.rename(&values, &HashMap::new());
    Some(main.write())
}

/// The helpers that can run without their branches, each with the last place in `main` that sets a variable it reads and
/// whether it reads title memory.
fn usable(w: &[u32], insts: &[super::guard_spv::Inst], main: (usize, usize), flat: &mut Flat) -> HashMap<u32, (usize, bool)> {
    let mut stores: HashMap<u32, usize> = HashMap::new();
    for (k, &i) in insts.iter().enumerate().filter(|(_, i)| i.op == OP_STORE) {
        // One in another function can run at any time.
        let at = if (main.0..main.1).contains(&k) { k - main.0 } else { usize::MAX };
        let last = stores.entry(ops_of(w, i)[0]).or_default();
        *last = at.max(*last);
    }
    let decls = flat.decls;
    let mut out = HashMap::new();
    for (&id, f) in &decls.funcs {
        let mut trial = Flat::new(decls, flat.bound, 0);
        let args: Vec<Val> = f.params.iter().map(|&p| Val::Id(p)).collect();
        if trial.call(id, &args, None).is_some() {
            let last = trial.private.iter().filter_map(|v| stores.get(v)).copied().max().unwrap_or(0);
            out.insert(id, (last, trial.title));
        }
    }
    out
}

fn places(w: &[u32], insts: &[super::guard_spv::Inst], fs: usize, fe: usize) -> Option<Places> {
    let cfg = build_cfg(w, insts, fs, fe)?;
    let mut block_of = vec![0; fe - fs + 1];
    let labels: HashMap<u32, usize> = cfg.blocks.iter().enumerate().map(|(k, b)| (b.0, k)).collect();
    let mut loops = vec![Vec::new(); cfg.blocks.len()];
    for (k, &(_, from, to)) in cfg.blocks.iter().enumerate() {
        block_of[from - fs..to - fs].fill(k);
        let Some(&m) = insts[from..to].iter().find(|i| i.op == OP_LOOP_MERGE) else { continue };
        let after = *labels.get(&ops_of(w, m)[0])?;
        for (b, around) in loops.iter_mut().enumerate() {
            if cfg.reachable[b] && lca(&cfg, k, b) == k && !(cfg.reachable[after] && lca(&cfg, after, b) == after) {
                around.push(k);
            }
        }
    }
    let made = (fs..fe).filter_map(|k| Some((def_id(w, insts[k])?, k - fs))).collect();
    Some(Places { cfg, block_of, loops, made, fences: Fences::none() })
}

/// Results of `main` used other than by taking a member out.
fn whole_uses(w: &[u32], main: &[super::guard_spv::Inst]) -> HashSet<u32> {
    let mut out = HashSet::new();
    for &i in main {
        let o = ops_of(w, i);
        let member = i.op == OP_COMPOSITE_EXTRACT && o.len() == 4;
        if !member {
            rewrite_values(i.op, &mut o.to_vec(), |id| {
                out.insert(id);
                id
            });
        }
    }
    out
}

/// The calls by groups in the order of their places, and the calls an earlier one answers (`dead -> kept`).
fn group(calls: Vec<Call>, d: &Decls, places: &Places, dwords: usize) -> (Vec<Group>, HashMap<u32, u32>) {
    let mut groups: Vec<Group> = Vec::new();
    let mut same: HashMap<u32, u32> = HashMap::new();
    // The group each result belongs to; the results by helper and arguments.
    let mut owner: HashMap<u32, usize> = HashMap::new();
    let mut known: HashMap<(u32, Vec<u32>), Vec<u32>> = HashMap::new();
    for c in calls {
        let args: Vec<u32> = c.args.iter().map(|a| *same.get(a).unwrap_or(a)).collect();
        let answers = known.entry((c.func, args.clone())).or_default();
        if let Some(&kept) = answers.iter().find(|r| {
            let at = groups[owner[*r]].at;
            places.before(at, c.at) && places.moves(&c, at)
        }) {
            same.insert(c.result, kept);
            continue;
        }
        answers.push(c.result);
        let size = d.structs.get(&c.ty).map_or(1, |s| s.len().saturating_sub(1));
        let constant = args.iter().all(|a| !places.made.contains_key(a) || owner.contains_key(a));
        let fits = |g: &usize| {
            let at = &groups[*g];
            at.dwords + size <= dwords
                && places.before(at.at, c.at)
                && places.moves(&c, at.at)
                && places.loops[at.block] == places.loops[c.block]
                && (constant || at.block == c.block)
                && args.iter().all(|a| match (owner.get(a), places.made.get(a)) {
                    (Some(o), _) => o == g || places.before(groups[*o].at, at.at),
                    (None, Some(&made)) => places.before(made, at.at),
                    (None, None) => true,
                })
        };
        let found = (0..groups.len()).rev().find(fits);
        let g = found.unwrap_or_else(|| {
            groups.push(Group { at: c.at, block: c.block, dwords: 0, calls: Vec::new() });
            groups.len() - 1
        });
        groups[g].dwords += size;
        owner.insert(c.result, g);
        groups[g].calls.push(c);
    }
    (groups, same)
}

#[cfg(test)]
#[path = "tests_resolve_batch.rs"]
mod tests;
