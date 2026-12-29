//! `VICTORY_READ_LOAD_CSE=1` (default off; keyed): one load for a repeated read of title memory nothing in the module writes.
//!
//! [`super::known_range`] and [`super::zero_redirect`] run after [`super::late_gvn`]. They make addresses equal and turn
//! guarded loads into unconditional ones, and nothing looked for repeats after them; `late_gvn` never merges a load at all.
//! The tiled-lighting pixel programs read a light record two or three times in one trip of their light loop that way
//! (2026-12-26). Static, in the cached modules: 14 loads of 232 in `5ff099d1`, 17 of 217 in `ce74af93`, 14 of 241 in
//! `ed5c57c1`, 11 of 209 in `000d0757`, four dwords each. Whether the driver merges them already is not measured.
//!
//! [`run`] numbers pure values again, then lets a dominating `OpLoad` from `PhysicalStorageBuffer` stand for a later one of
//! the same type, pointer id and memory operands, and repeats while that makes more addresses equal. The pointer id carries
//! the guard: two loads behind different conditions have two `ok ? base : zeros` and stay two.
//!
//! There is no alias analysis. A module is taken only when *none* of its functions holds an instruction that could change
//! what a load reads or order it against another invocation ([`reads_only`]): the instructions known to be harmless are
//! listed, everything else refuses the module, which is then returned byte for byte. So does a module with no repeated load:
//! the numbering alone is never kept, and the switch measures loads and what follows from them.
//!
//! The module does not say everything: a load's cache bits and the cache invalidations of the native program leave no trace
//! in it. [`wants_fresh`] reads them from the decoded instructions, and `post_licm::finish` then leaves the pass out.

use victory_shader::gfx10::Fields;
use victory_shader::ir::Program;
use victory_spirv::enums::{Decoration, StorageClass, memory_access};
use victory_spirv::ops::Op;

use super::guard_spv::{
    Inst, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_FUNCTION, OP_FUNCTION_END,
    def_id, find_functions, is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};

const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_EXECUTION_MODE: u32 = Op::ExecutionMode as u32;
const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
/// `OpDecorationGroup`, `OpGroupDecorate`, `OpGroupMemberDecorate`: this writer makes none, and nothing here reads them.
const DECORATION_GROUPS: std::ops::RangeInclusive<u32> = 73..=75;
/// The six `*Interlock{Ordered,Unordered}EXT` execution modes.
const INTERLOCK_MODES: std::ops::RangeInclusive<u32> = 5366..=5371;
/// `Modf` and `Frexp` of `GLSL.std.450` write through a pointer.
const GLSL_WRITES: [u32; 2] = [35, 51];

const PHYSICAL: u32 = StorageClass::PhysicalStorageBuffer as u32;

/// Rounds of numbering and merging: each follows one more pointer read through a merged load.
const ROUNDS: usize = 8;

/// Off unless asked for: the driver may merge these itself, and a value kept over a loop costs a register.
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_READ_LOAD_CSE").is_some_and(|v| v == "1")
}

/// Whether the native program asks for memory newer than its caches hold: an access with `glc`, `slc` or `dlc`, or an invalidation of
/// the scalar data cache (`s_dcache_inv*`) or of a vector cache level (`*_gl0_inv`, `*_gl1_inv`). A repeated load may then be
/// there to see another value. Not `s_dcache_wb` (it writes back) nor `s_icache_inv` (instructions).
pub(super) fn wants_fresh(program: &Program) -> bool {
    program.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        let name = i.name();
        let invalidates = name.starts_with("s_dcache_inv") || name.contains("_gl") && name.ends_with("_inv");
        let past_caches = match &i.fields {
            Fields::Smem { cache, .. }
            | Fields::Buffer { cache, .. }
            | Fields::Image { cache, .. }
            | Fields::Flat { cache, .. } => cache.glc || cache.slc || cache.dlc,
            _ => false,
        };
        invalidates || past_caches
    })
}

pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some(out) = run(spirv)
    {
        *spirv = out;
    }
}

/// The module with its repeated loads merged; `None` when it may write memory or repeats no load.
pub(super) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    if !reads_only(bytes) {
        return None;
    }
    let mut module_opt: Option<Vec<u8>> = None;
    let mut merged = 0usize;
    for _ in 0..ROUNDS {
        let cur = module_opt.as_deref().unwrap_or(bytes);
        if let Some(numbered) = super::late_gvn::run(cur) {
            module_opt = Some(numbered);
        }
        let cur = module_opt.as_deref().unwrap_or(bytes);
        let Some((fewer, loads)) = merge(cur) else { break };
        module_opt = Some(fewer);
        merged += loads;
    }
    if merged == 0 {
        return None;
    }
    tracing::debug!(merged, "repeated read-only loads merged");
    module_opt
}

/// An instruction of a function body that neither writes memory another load could read nor orders memory accesses.
/// Loads, stores and extended instructions have more to them: [`reads_only`].
pub(super) fn harmless(op: u32) -> bool {
    matches!(
        op,
        0 | 1 // Nop, Undef
            | 8 // Line
            | 54..=57 // Function, its parameters, its end, a call (the callee is checked like any function)
            | 59 // Variable
            | 65 | 66 // AccessChain
            | 77..=84 // vectors and composites
            | 86..=97 // SampledImage, sampling, fetch, gather; not ImageRead (98) or ImageWrite (99)
            | 100 | 103..=107 // Image, its queries
            | 109..=117 | 120 | 124 // conversions
            | 126..=205 // arithmetic, logic, bits
            | 207..=215 // derivatives
            | 245..=257 // control flow, Kill, variable lifetimes
            | 333..=366 // GroupNonUniform*: values between lanes, no memory
    )
}

/// Whether nothing in the module can change what a load from title memory reads while it runs: no store but to the
/// invocation's own variables and outputs, no atomic, image write, barrier, interlock, nor any instruction not listed as
/// harmless, and no access that asks for coherence. `false` as well for whatever cannot be read.
fn reads_only(bytes: &[u8]) -> bool {
    let Some((w, insts)) = to_words(bytes) else { return false };
    let bound = (w[3] as usize).max(1) + 1;
    let mut classes = vec![u32::MAX; bound];
    let mut pointers = vec![u32::MAX; bound];
    let mut scratch: Vec<u32> = Vec::with_capacity(16);
    let (mut glsl, mut inside) = (None, false);
    for &i in &insts {
        let o = ops_of(&w, i);
        if i.op == OP_FUNCTION {
            inside = true;
        }
        if (inside || i.op == OP_VARIABLE)
            && let Some(id) = def_id(&w, i)
            && (id as usize) < bound
            && let Some(&ty) = o.first()
            && (ty as usize) < bound
            && classes[ty as usize] != u32::MAX
        {
            pointers[id as usize] = classes[ty as usize];
        }
        let fine = match i.op {
            OP_TYPE_POINTER if o.len() == 3 => {
                if (o[0] as usize) < bound {
                    classes[o[0] as usize] = o[1];
                }
                true
            }
            OP_EXT_INST_IMPORT => {
                if o.get(1..) == Some(&[*b"GLSL", *b".std", *b".450", [0; 4]].map(u32::from_le_bytes)[..]) {
                    glsl = o.first().copied();
                }
                true
            }
            OP_EXECUTION_MODE => !o.get(1).is_some_and(|m| INTERLOCK_MODES.contains(m)),
            OP_DECORATE => !o.get(1).is_some_and(|&d| coherent(d)),
            OP_MEMBER_DECORATE => !o.get(2).is_some_and(|&d| coherent(d)),
            op if DECORATION_GROUPS.contains(&op) => false,
            _ if !inside => true,
            OP_LOAD => o.len() >= 3 && plain(&o[3..]),
            OP_STORE => {
                o.len() >= 2
                    && plain(&o[2..])
                    && (o[0] as usize) < bound
                    && pointers[o[0] as usize] != u32::MAX
                    && own(pointers[o[0] as usize])
            }
            OP_EXT_INST => o.len() >= 4 && Some(o[2]) == glsl && !GLSL_WRITES.contains(&o[3]),
            op => harmless(op),
        };
        if !fine {
            return false;
        }
        if inside {
            scratch.clear();
            scratch.extend_from_slice(o);
            if !rewrite_values(i.op, &mut scratch, |id| id) {
                return false;
            }
        }
    }
    inside
}

fn coherent(decoration: u32) -> bool {
    decoration == Decoration::Volatile as u32 || decoration == Decoration::Coherent as u32
}

/// Memory only this invocation reads, or that no shader reads as title memory.
fn own(class: u32) -> bool {
    [StorageClass::Function, StorageClass::Private, StorageClass::Output].iter().any(|&c| c as u32 == class)
}

/// No memory operands, or an alignment and nothing else: not volatile, non-temporal, made visible or non-private.
fn plain(access: &[u32]) -> bool {
    matches!(access, [] | [memory_access::ALIGNED, _])
}

/// One walk down each function's dominator tree: the module without the loads a dominating one answers, and how many.
fn merge(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (mut w, insts) = to_words(bytes)?;
    let bound = (w[3] as usize).max(1) + 1;
    let mut physical = vec![false; bound];
    let mut decorated = vec![false; bound];
    let mut pointers = vec![false; bound];
    for &i in &insts {
        let o = ops_of(&w, i);
        match i.op {
            OP_TYPE_POINTER if o.get(1) == Some(&PHYSICAL) && (o[0] as usize) < bound => {
                physical[o[0] as usize] = true;
            }
            OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() && (o[0] as usize) < bound => {
                decorated[o[0] as usize] = true;
            }
            _ => {}
        }
        if let Some(id) = def_id(&w, i)
            && (id as usize) < bound
            && let Some(&ty) = o.first()
            && (ty as usize) < bound
            && physical[ty as usize]
        {
            pointers[id as usize] = true;
        }
    }
    // By result id: the load that stands for it (0 = unchanged).
    let mut same = vec![0u32; bound];
    let mut merged_count = 0usize;
    let mut seen = super::late_gvn::ExprTable::with_capacity(insts.len() / 8);
    let mut stack: Vec<Result<usize, (usize, usize)>> = Vec::new();
    for (start, end) in find_functions(&insts) {
        let Some((blocks, children)) = super::late_gvn::build_dom_children(&w, &insts, start, end) else { continue };
        stack.clear();
        stack.push(Ok(0));
        while let Some(next) = stack.pop() {
            let block = match next {
                Ok(block) => block,
                Err(mark) => {
                    seen.pop_to(mark);
                    continue;
                }
            };
            stack.push(Err(seen.mark()));
            for &i in &insts[blocks[block].1..blocks[block].2] {
                let o = ops_of(&w, i);
                if i.op != OP_LOAD || o.len() < 3 {
                    continue;
                }
                let (res, ptr) = (o[1] as usize, o[2] as usize);
                if ptr >= bound || !pointers[ptr] || res >= bound || decorated[res] {
                    continue;
                }
                let off = seen.args_pool.len();
                seen.args_pool.extend_from_slice(&o[2..]);
                let len = o.len() - 2;
                let hash = super::late_gvn::expr_hash(OP_LOAD, o[0], 0, &seen.args_pool[off..off + len]);
                if let Some(first) = seen.find_pooled(hash, OP_LOAD, o[0], 0, off, len) {
                    seen.args_pool.truncate(off);
                    same[res] = first;
                    merged_count += 1;
                } else {
                    seen.insert_pooled(hash, OP_LOAD, o[0], 0, off, len, o[1]);
                }
            }
            stack.extend(children[block].iter().map(|&c| Ok(c)));
        }
        seen.pop_to((0, 0));
    }
    if merged_count == 0 {
        return None;
    }
    let gone = |w: &[u32], i: Inst| {
        let id = if is_id_annotation(i.op) { ops_of(w, i).first().copied() } else { def_id(w, i) };
        id.is_some_and(|id| (id as usize) < bound && same[id as usize] != 0)
    };
    let (mut out, mut inside) = (Vec::with_capacity(w.len()), false);
    out.extend_from_slice(&w[..5]);
    for &i in &insts {
        inside = inside && i.op != OP_FUNCTION_END || i.op == OP_FUNCTION;
        if gone(&w, i) {
            continue;
        }
        if inside {
            let known = rewrite_values(i.op, &mut w[i.at + 1..i.at + i.len], |id| {
                let u = id as usize;
                if u < bound && same[u] != 0 { same[u] } else { id }
            });
            if !known {
                return None;
            }
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    Some((to_bytes(&out), merged_count))
}

#[cfg(test)]
#[path = "tests_read_load_cse.rs"]
pub(super) mod tests;
