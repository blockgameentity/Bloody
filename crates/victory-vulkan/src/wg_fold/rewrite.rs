//! The word-level rewrite of a compute module (see the module notes of [`super`]).

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use super::{Folded, Limits, Skip, X_PUSH_OFFSET};

const MAGIC: u32 = 0x0723_0203;

// Opcodes.
const OP_PHI: u32 = 245;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COMPOSITE_INSERT: u32 = 82;
const OP_IADD: u32 = 128;
const OP_IMUL: u32 = 132;
const OP_UDIV: u32 = 134;
const OP_UMOD: u32 = 137;
const OP_LOGICAL_OR: u32 = 166;
const OP_SELECT: u32 = 169;
const OP_IEQUAL: u32 = 170;
const OP_INOT_EQUAL: u32 = 171;
const OP_UGREATER_EQUAL: u32 = 174;
const OP_ATOMIC_LOAD: u32 = 227;
const OP_ATOMIC_EXCHANGE: u32 = 229;
const OP_ATOMIC_CMPXCHG: u32 = 230;
const OP_ATOMIC_CMPXCHG_WEAK: u32 = 231;
const OP_CONTROL_BARRIER: u32 = 224;
const OP_LABEL: u32 = 248;
const OP_SELECTION_MERGE: u32 = 247;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_RETURN: u32 = 253;

// Enumerants.
const MODEL_GLCOMPUTE: u32 = 5;
const MODE_LOCAL_SIZE: u32 = 17;
const MODE_LOCAL_SIZE_ID: u32 = 38;
const MODE_DERIVATIVE_QUADS: u32 = 5289;
const MODE_DERIVATIVE_LINEAR: u32 = 5290;
const DEC_BLOCK: u32 = 2;
const DEC_BUILTIN: u32 = 11;
const DEC_OFFSET: u32 = 35;
const BUILTIN_NUM_WORKGROUPS: u32 = 24;
const BUILTIN_WORKGROUP_SIZE: u32 = 25;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_SUBGROUP_SIZE: u32 = 36;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
/// `Scope Subgroup`.
const SCOPE_SUBGROUP: u32 = 3;
const STORAGE_INPUT: u32 = 1;
const STORAGE_WORKGROUP: u32 = 4;
const STORAGE_PUSH_CONSTANT: u32 = 9;

type Span = Range<usize>;
type Res<T> = Result<T, Skip>;

struct Mod {
    words: Vec<u32>,
    spans: Vec<Span>,
}

impl Mod {
    fn op(&self, s: &Span) -> u32 {
        self.words[s.start] & 0xffff
    }
}

fn parse(spirv: &[u8]) -> Res<Mod> {
    if spirv.len() % 4 != 0 || spirv.len() < 20 {
        return Err("not a module");
    }
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if words[0] != MAGIC {
        return Err("no SPIR-V magic");
    }
    let mut spans = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if n == 0 || at + n > words.len() {
            return Err("a malformed instruction");
        }
        spans.push(at..at + n);
        at += n;
    }
    Ok(Mod { words, spans })
}

/// New ids and the instructions declared with them.
struct Gen {
    bound: u32,
    /// Annotations (before the first type).
    annots: Vec<u32>,
    /// Types, constants and variables (before the first function).
    globals: Vec<u32>,
}

fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = vec![(((operands.len() + 1) as u32) << 16) | op];
    v.extend_from_slice(operands);
    v
}

impl Gen {
    fn id(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }
}

/// What the module declares, found once.
struct Types {
    uint: u32,
    boolean: Option<u32>,
    uvec3: u32,
}

/// Whether `op` is a group/subgroup operation (core `OpGroup*`, `OpGroupNonUniform*`, ballot, NV partition).
fn is_subgroup_op(op: u32) -> bool {
    (264..=276).contains(&op) || (333..=366).contains(&op) || (4421..=4432).contains(&op) || op == 5296
}

/// Whether the op's first operand after its result id is an execution scope (`OpGroup*`, `OpGroupNonUniform*`).
fn scoped_op(op: u32) -> bool {
    (264..=276).contains(&op) || (333..=366).contains(&op)
}

/// The scope constant of a scoped op, when it is a literal constant of the module.
fn scope_of_op(text: &[u32], consts: &HashMap<u32, u32>) -> Option<u32> {
    text.get(3).and_then(|id| consts.get(id)).copied()
}

/// `limits.subgroup`: the device's subgroup width when ops on subgroups may be folded (see
/// `subgroup_ok_shape`), 0 refuses any module with one.
pub(super) fn fold(spirv: &[u8], threads: u32, indirect: bool, limits: Limits) -> Res<Folded> {
    let m = parse(spirv)?;
    let w = &m.words;
    let entries: Vec<&Span> = m.spans.iter().filter(|s| m.op(s) == OP_ENTRY_POINT).collect();
    let [entry] = entries[..] else { return Err("not one entry point") };
    if w[entry.start + 1] != MODEL_GLCOMPUTE {
        return Err("not a compute entry point");
    }
    let main_fn = w[entry.start + 2];
    // The thread group and the other execution modes.
    let mut local_size_at = None;
    for s in &m.spans {
        if m.op(s) == OP_EXECUTION_MODE && w[s.start + 1] == main_fn {
            match w[s.start + 2] {
                MODE_LOCAL_SIZE => local_size_at = Some(s.start + 3),
                MODE_LOCAL_SIZE_ID | MODE_DERIVATIVE_QUADS | MODE_DERIVATIVE_LINEAR => {
                    return Err("LocalSizeId or a derivative group");
                }
                _ => {}
            }
        }
    }
    let Some(ls) = local_size_at else { return Err("no LocalSize") };
    let local = [w[ls], w[ls + 1], w[ls + 2]];
    let volume = u64::from(local[0]) * u64::from(local[1]) * u64::from(local[2]);
    if volume == 0 || volume >= u64::from(threads) {
        return Err("workgroup already wide");
    }
    let mut k = threads.div_ceil(volume as u32);
    k = k.min(limits.size_x / local[0].max(1)).min(limits.invocations / volume as u32);
    if k < 2 {
        return Err("no room to fold");
    }
    // Built-ins by variable; storage classes of globals; scan for what rules a module out.
    let first_fn = m.spans.iter().position(|s| m.op(s) == OP_FUNCTION).ok_or("no function")?;
    let mut builtin_of: HashMap<u32, u32> = HashMap::new();
    for s in &m.spans[..first_fn] {
        let op = m.op(s);
        if op == OP_DECORATE && s.len() >= 4 && w[s.start + 2] == DEC_BUILTIN {
            if w[s.start + 3] == BUILTIN_WORKGROUP_SIZE {
                return Err("a WorkgroupSize constant");
            }
            builtin_of.insert(w[s.start + 1], w[s.start + 3]);
        } else if op == OP_MEMBER_DECORATE && s.len() >= 5 && w[s.start + 3] == DEC_BUILTIN {
            return Err("a member built-in");
        }
    }
    let mut var_type: HashMap<u32, u32> = HashMap::new();
    for s in &m.spans[..first_fn] {
        if m.op(s) == OP_VARIABLE {
            match w[s.start + 3] {
                STORAGE_WORKGROUP => return Err("workgroup memory"),
                STORAGE_PUSH_CONSTANT => return Err("a push constant block already"),
                _ => {}
            }
            var_type.insert(w[s.start + 2], w[s.start + 1]);
        }
    }
    let builtin_vars: HashSet<u32> = builtin_of.keys().copied().collect();
    // Subgroup ops fold only when an original group is a whole number of the device's subgroups laid
    // out along x (then invocation `i` of the folded group is lane `i % width` of the same group's
    // subgroup as before, and a surplus group's subgroups return together).
    let subgroup_ok_shape = limits.subgroup > 0 && local[1] == 1 && local[2] == 1 && local[0] % limits.subgroup == 0;
    let mut uint_consts: HashMap<u32, u32> = HashMap::new();
    for s in &m.spans[..first_fn] {
        if m.op(s) == OP_CONSTANT && s.len() == 4 {
            uint_consts.insert(w[s.start + 2], w[s.start + 3]);
        }
    }
    let var_of = |b: u32| builtin_of.iter().find(|(v, x)| **x == b && var_type.contains_key(v)).map(|(v, _)| *v);
    let (lid, wid) = (var_of(BUILTIN_LOCAL_INVOCATION_ID), var_of(BUILTIN_WORKGROUP_ID));
    for s in &m.spans[first_fn..] {
        let op = m.op(s);
        if op == OP_CONTROL_BARRIER {
            return Err("a workgroup barrier");
        }
        if is_subgroup_op(op) {
            // Subgroup-aware fold: each original group must be whole subgroups, so the ops see the
            // lanes they saw before and a surplus group's subgroups exit as a whole.
            let scope_ok = !scoped_op(op) || scope_of_op(&w[s.clone()], &uint_consts) == Some(SCOPE_SUBGROUP);
            if !(subgroup_ok_shape && scope_ok) {
                return Err("a subgroup operation");
            }
        }
        // An atomic load, exchange or compare-exchange is what a spin on another workgroup's flag
        // reads with; folded together the two would share a warp. Counters (add, min, ...) are fine.
        if matches!(op, OP_ATOMIC_LOAD | OP_ATOMIC_EXCHANGE | OP_ATOMIC_CMPXCHG | OP_ATOMIC_CMPXCHG_WEAK) {
            return Err("an atomic load, exchange or compare-exchange (a possible spin)");
        }
        if op == OP_LOAD {
            let ptr = w[s.start + 3];
            if let Some(&b) = builtin_of.get(&ptr) {
                let lane_builtin = matches!(b, BUILTIN_SUBGROUP_SIZE | BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID);
                if b != BUILTIN_LOCAL_INVOCATION_ID && b != BUILTIN_WORKGROUP_ID && !(lane_builtin && subgroup_ok_shape) {
                    return Err(if b == BUILTIN_NUM_WORKGROUPS { "NumWorkgroups" } else { "a built-in other than the ids" });
                }
            }
        } else if s.clone().skip(1).any(|i| builtin_vars.contains(&w[i])) && !is_literal_heavy(op) {
            return Err("a built-in used through a derived pointer");
        }
    }
    // Declared types.
    let mut types = Types { uint: 0, boolean: None, uvec3: 0 };
    for s in &m.spans[..first_fn] {
        match m.op(s) {
            OP_TYPE_INT if w[s.start + 2] == 32 && w[s.start + 3] == 0 => types.uint = w[s.start + 1],
            OP_TYPE_BOOL => types.boolean = Some(w[s.start + 1]),
            _ => {}
        }
    }
    if types.uint == 0 {
        return Err("no u32 type");
    }
    for s in &m.spans[..first_fn] {
        if m.op(s) == OP_TYPE_VECTOR && w[s.start + 2] == types.uint && w[s.start + 3] == 3 {
            types.uvec3 = w[s.start + 1];
        }
    }
    let version = w[1];
    let mut g = Gen { bound: w[3], annots: Vec::new(), globals: Vec::new() };
    let mut iface: Vec<u32> = Vec::new();
    if types.uvec3 == 0 {
        types.uvec3 = g.id();
        g.globals.extend(inst(OP_TYPE_VECTOR, &[types.uvec3, types.uint, 3]));
    }
    // A built-in variable that exists must be a `uvec3` input.
    let pointee = |ptr_ty: u32| {
        m.spans[..first_fn]
            .iter()
            .find(|s| m.op(s) == OP_TYPE_POINTER && w[s.start + 1] == ptr_ty)
            .map(|s| (w[s.start + 2], w[s.start + 3]))
    };
    let num = if indirect { var_of(BUILTIN_NUM_WORKGROUPS) } else { None };
    for v in [lid, wid, num].into_iter().flatten() {
        if pointee(var_type[&v]) != Some((STORAGE_INPUT, types.uvec3)) {
            return Err("an id built-in that is not a uvec3 input");
        }
    }
    // Pointer types, found or made.
    let find_ptr = |storage: u32, to: u32| {
        m.spans[..first_fn]
            .iter()
            .find(|s| m.op(s) == OP_TYPE_POINTER && w[s.start + 2] == storage && w[s.start + 3] == to)
            .map(|s| w[s.start + 1])
    };
    let mut ptr_made: HashMap<(u32, u32), u32> = HashMap::new();
    let mut ptr = |g: &mut Gen, storage: u32, to: u32| -> u32 {
        if let Some(id) = find_ptr(storage, to).or_else(|| ptr_made.get(&(storage, to)).copied()) {
            return id;
        }
        let id = g.id();
        g.globals.extend(inst(OP_TYPE_POINTER, &[id, storage, to]));
        ptr_made.insert((storage, to), id);
        id
    };
    let mut consts: HashMap<u32, u32> = HashMap::new();
    for s in &m.spans[..first_fn] {
        if m.op(s) == OP_CONSTANT && w[s.start + 1] == types.uint {
            consts.entry(w[s.start + 3]).or_insert(w[s.start + 2]);
        }
    }
    let mut constant = |g: &mut Gen, v: u32| -> u32 {
        *consts.entry(v).or_insert_with(|| {
            let id = g.id();
            g.globals.extend(inst(OP_CONSTANT, &[types.uint, id, v]));
            id
        })
    };
    let (c_lx, c_k, c_zero) = (constant(&mut g, local[0]), constant(&mut g, k), constant(&mut g, 0));
    let mut ensure = |g: &mut Gen, existing: Option<u32>, builtin: u32| -> u32 {
        if let Some(v) = existing {
            return v;
        }
        let p = ptr(g, STORAGE_INPUT, types.uvec3);
        let v = g.id();
        g.globals.extend(inst(OP_VARIABLE, &[p, v, STORAGE_INPUT]));
        g.annots.extend(inst(OP_DECORATE, &[v, DEC_BUILTIN, builtin]));
        iface.push(v);
        v
    };
    let lid = ensure(&mut g, lid, BUILTIN_LOCAL_INVOCATION_ID);
    let wid = ensure(&mut g, wid, BUILTIN_WORKGROUP_ID);
    let grid = indirect.then(|| ensure(&mut g, num, BUILTIN_NUM_WORKGROUPS));
    // The push constant: `struct { uint x }` at `X_PUSH_OFFSET`.
    let boolean = match types.boolean {
        Some(b) => b,
        None => {
            let b = g.id();
            g.globals.extend(inst(OP_TYPE_BOOL, &[b]));
            b
        }
    };
    let block = g.id();
    g.globals.extend(inst(OP_TYPE_STRUCT, &[block, types.uint]));
    g.annots.extend(inst(OP_DECORATE, &[block, DEC_BLOCK]));
    g.annots.extend(inst(OP_MEMBER_DECORATE, &[block, 0, DEC_OFFSET, X_PUSH_OFFSET]));
    let p_block = ptr(&mut g, STORAGE_PUSH_CONSTANT, block);
    let p_uint = ptr(&mut g, STORAGE_PUSH_CONSTANT, types.uint);
    let pc = g.id();
    g.globals.extend(inst(OP_VARIABLE, &[p_block, pc, STORAGE_PUSH_CONSTANT]));
    if version >= 0x0001_0400 {
        iface.push(pc);
    }
    // Emit.
    let annot_at = m.spans[..first_fn]
        .iter()
        .position(|s| {
            let op = m.op(s);
            (19..=52).contains(&op) || op == OP_VARIABLE || op == 1
        })
        .unwrap_or(first_fn);
    let mut out: Vec<u32> = w[..5].to_vec();
    let v3 = types.uvec3;
    let u = types.uint;
    // 0: not in main's entry block yet, 1: in it among its variables, 2: past them (or another function).
    let mut stage = 2u8;
    let mut entry_label = 0;
    let mut continuation = 0;
    for (i, s) in m.spans.iter().enumerate() {
        if i == annot_at {
            out.extend_from_slice(&g.annots);
        }
        if i == first_fn {
            out.extend_from_slice(&g.globals);
        }
        let op = m.op(s);
        let text = &w[s.clone()];
        if i >= first_fn {
            if op == OP_FUNCTION {
                stage = if text[2] == main_fn { 0 } else { 2 };
            } else if stage == 0 && op == OP_LABEL {
                entry_label = text[1];
                stage = 1;
            } else if stage == 1 && op != OP_VARIABLE {
                stage = 2;
                continuation = guard(&mut out, &mut g, [v3, u, boolean], [lid, wid], [c_lx, c_k, c_zero], [pc, p_uint], grid);
            }
        }
        match op {
            // The guard splits main's first block. Its outgoing edges now
            // originate in the continuation, including loop initial values.
            OP_PHI if continuation != 0 => {
                let start = out.len();
                out.extend_from_slice(text);
                for parent in out[start + 4..].iter_mut().step_by(2) {
                    if *parent == entry_label {
                        *parent = continuation;
                    }
                }
            }
            OP_ENTRY_POINT => {
                let mut v = text.to_vec();
                v.extend_from_slice(&iface);
                v[0] = ((v.len() as u32) << 16) | OP_ENTRY_POINT;
                out.extend(v);
            }
            OP_EXECUTION_MODE if s.start + 3 == ls => {
                let mut v = text.to_vec();
                v[3] *= k;
                out.extend(v);
            }
            OP_LOAD if i >= first_fn && builtin_of.get(&text[3]) == Some(&BUILTIN_LOCAL_INVOCATION_ID) => {
                let (ty, res) = (text[1], text[2]);
                if ty != v3 {
                    return Err("an id loaded as another type");
                }
                let (t, x, mx) = (g.id(), g.id(), g.id());
                let mut load_ops = vec![ty, t, text[3]];
                load_ops.extend_from_slice(&text[4..]);
                out.extend(inst(OP_LOAD, &load_ops));
                out.extend(inst(OP_COMPOSITE_EXTRACT, &[u, x, t, 0]));
                out.extend(inst(OP_UMOD, &[u, mx, x, c_lx]));
                out.extend(inst(OP_COMPOSITE_INSERT, &[ty, res, mx, t, 0]));
            }
            OP_LOAD if i >= first_fn && builtin_of.get(&text[3]) == Some(&BUILTIN_WORKGROUP_ID) => {
                let (ty, res) = (text[1], text[2]);
                if ty != v3 {
                    return Err("an id loaded as another type");
                }
                let [t, l, x, lx, sub, mx, nx] = [(); 7].map(|()| g.id());
                let mut load_ops = vec![ty, t, text[3]];
                load_ops.extend_from_slice(&text[4..]);
                out.extend(inst(OP_LOAD, &load_ops));
                out.extend(inst(OP_LOAD, &[ty, l, lid]));
                out.extend(inst(OP_COMPOSITE_EXTRACT, &[u, x, t, 0]));
                out.extend(inst(OP_COMPOSITE_EXTRACT, &[u, lx, l, 0]));
                out.extend(inst(OP_UDIV, &[u, sub, lx, c_lx]));
                out.extend(inst(OP_IMUL, &[u, mx, x, c_k]));
                out.extend(inst(OP_IADD, &[u, nx, mx, sub]));
                out.extend(inst(OP_COMPOSITE_INSERT, &[ty, res, nx, t, 0]));
            }
            _ => out.extend_from_slice(text),
        }
    }
    out[3] = g.bound;
    Ok(Folded { spirv: out.iter().flat_map(|x| x.to_le_bytes()).collect(), k, local })
}

/// `LocalSize` of the first `OpExecutionMode`.
pub(super) fn local_size(spirv: &[u8]) -> Option<[u32; 3]> {
    let m = parse(spirv).ok()?;
    m.spans
        .iter()
        .find(|s| m.op(s) == OP_EXECUTION_MODE && m.words[s.start + 2] == MODE_LOCAL_SIZE)
        .map(|s| [m.words[s.start + 3], m.words[s.start + 4], m.words[s.start + 5]])
}

/// Opcodes whose operands include literals that can equal an id by chance.
fn is_literal_heavy(op: u32) -> bool {
    matches!(op, 12 | 79 | 81 | 82 | 251 | 71 | 72 | 5 | 6)
}

/// The tail guard at the start of `main`: `if (folded group x >= X) return`, then the original
/// entry block goes on in a block of its own.
fn guard(out: &mut Vec<u32>, g: &mut Gen, ty: [u32; 3], var: [u32; 2], c: [u32; 3], pc: [u32; 2], grid: Option<u32>) -> u32 {
    let [v3, u, boolean] = ty;
    let [lid, wid] = var;
    let [c_lx, c_k, c_zero] = c;
    let [pcvar, p_uint] = pc;
    let [l, lx, sub, wv, wx, mx, gx, chain, limit, oob, exit, cont] = [(); 12].map(|()| g.id());
    out.extend(inst(OP_LOAD, &[v3, l, lid]));
    out.extend(inst(OP_COMPOSITE_EXTRACT, &[u, lx, l, 0]));
    out.extend(inst(OP_UDIV, &[u, sub, lx, c_lx]));
    out.extend(inst(OP_LOAD, &[v3, wv, wid]));
    out.extend(inst(OP_COMPOSITE_EXTRACT, &[u, wx, wv, 0]));
    out.extend(inst(OP_IMUL, &[u, mx, wx, c_k]));
    out.extend(inst(OP_IADD, &[u, gx, mx, sub]));
    out.extend(inst(OP_ACCESS_CHAIN, &[p_uint, chain, pcvar, c_zero]));
    out.extend(inst(OP_LOAD, &[u, limit, chain]));
    if let Some(grid) = grid {
        // Indirect leaves the original grid intact. Zero cannot be a live
        // direct dispatch's pushed width, so it selects NumWorkgroups.x.
        let [dims, n, indirect, end, past, parent, wrapped] = [(); 7].map(|()| g.id());
        out.extend(inst(OP_LOAD, &[v3, dims, grid]));
        out.extend(inst(OP_COMPOSITE_EXTRACT, &[u, n, dims, 0]));
        out.extend(inst(OP_IEQUAL, &[boolean, indirect, limit, c_zero]));
        out.extend(inst(OP_SELECT, &[u, end, indirect, n, limit]));
        out.extend(inst(OP_UGREATER_EQUAL, &[boolean, past, gx, end]));
        // A surplus physical group can wrap wx*k+sub even on a valid
        // Vulkan grid. Its logical x will no longer divide back to wx.
        out.extend(inst(OP_UDIV, &[u, parent, gx, c_k]));
        out.extend(inst(OP_INOT_EQUAL, &[boolean, wrapped, parent, wx]));
        out.extend(inst(OP_LOGICAL_OR, &[boolean, oob, past, wrapped]));
    } else {
        out.extend(inst(OP_UGREATER_EQUAL, &[boolean, oob, gx, limit]));
    }
    out.extend(inst(OP_SELECTION_MERGE, &[cont, 0]));
    out.extend(inst(OP_BRANCH_CONDITIONAL, &[oob, exit, cont]));
    out.extend(inst(OP_LABEL, &[exit]));
    out.extend(inst(OP_RETURN, &[]));
    out.extend(inst(OP_LABEL, &[cont]));
    cont
}
