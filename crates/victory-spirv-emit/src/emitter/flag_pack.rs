//! Bit-packing for structured-CFG constant-only `Function` flag variables (`VICTORY_FLAG_PACK=1`, keyed).
//!
//! `structure.rs` emits one `OpVariable %_ptr_Function_int Function` per deferred jump/exit flag.
//! On large multi-exit compute shaders like `CS_ScreenProbes_ActivateRays` (`19f092b5`), 403 such
//! variables only ever store small non-negative integer constants (634 bits total = 20 `uint32` words),
//! yet each occupies a full 32-bit slot and inflates register pressure and local memory spills.
//!
//! When `VICTORY_FLAG_PACK=1`, every `Function`-scope `int` variable in a function whose:
//! - uses are strictly `OpStore %v %const_c` (non-negative `OpConstant %int`) and `OpLoad %int %v`,
//! - max stored constant fits in `<= 16` bits (`width = 1` for `0..=1`, else `max.bit_length()`),
//! - is not referenced by any other instruction (besides `OpName` / `OpDecorate`),
//! is packed into disjoint bit slices of fresh `OpVariable %_ptr_Function_uint Function` words using
//! first-fit decreasing bin packing. Only runs when it strictly reduces the variable count.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::opt::defined_id_index;

const OP_NAME: u32 = 5;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_DECORATE: u32 = 71;
const OP_DECORATE_ID: u32 = 332;
const OP_BITCAST: u32 = 124;
const OP_BITWISE_OR: u32 = 197;
const OP_BITWISE_AND: u32 = 199;
const OP_BITFIELD_UEXTRACT: u32 = 203;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_SWITCH: u32 = 251;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_RETURN: u32 = 253;
const OP_RETURN_VALUE: u32 = 254;
const OP_UNREACHABLE: u32 = 255;

const SC_FUNCTION: u32 = 7;
const MAX_FLAG_BITS: u32 = 16;

/// Summary counts from [`run`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) vars_packed: usize,
    pub(crate) pack_words: usize,
    pub(crate) total_bits: usize,
}

/// Whether `VICTORY_FLAG_PACK=1` is enabled (opt-in, keyed).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_FLAG_PACK").is_some_and(|v| v == "1")
}

/// Applies `flag_pack` in place to `spirv` when `VICTORY_FLAG_PACK=1`.
/// Variables in `protected` (e.g. guest register variables tracked by `Emitter::vars`) are never packed.
pub(crate) fn apply(spirv: &mut Vec<u8>, protected: &HashSet<u32>) {
    if !enabled() {
        return;
    }
    if let Some((out, stats)) = run_excluding(spirv, protected) {
        tracing::debug!(
            vars_packed = stats.vars_packed,
            pack_words = stats.pack_words,
            total_bits = stats.total_bits,
            "flag_pack finished"
        );
        *spirv = out;
    }
}

#[derive(Clone)]
struct Inst {
    op: u32,
    ops: Vec<u32>,
}

impl Inst {
    fn push_words(&self, out: &mut Vec<u32>) {
        let wc = (self.ops.len() + 1) as u32;
        out.push((wc << 16) | self.op);
        out.extend_from_slice(&self.ops);
    }
}

fn parse_module(bytes: &[u8]) -> Option<([u32; 5], Vec<Inst>)> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return None;
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words[0] != victory_spirv::MAGIC {
        return None;
    }
    let header = [words[0], words[1], words[2], words[3], words[4]];
    let mut insts = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let wc = (words[at] >> 16) as usize;
        let op = words[at] & 0xffff;
        if wc == 0 || at + wc > words.len() {
            return None;
        }
        insts.push(Inst { op, ops: words[at + 1..at + wc].to_vec() });
        at += wc;
    }
    Some((header, insts))
}

fn encode_module(mut header: [u32; 5], insts: &[Inst], bound: u32) -> Vec<u8> {
    header[3] = bound;
    let mut words = Vec::with_capacity(insts.len() * 4 + 5);
    words.extend_from_slice(&header);
    for inst in insts {
        inst.push_words(&mut words);
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

struct Ctx {
    bound: u32,
    i32_ty: u32,
    u32_ty: u32,
    ptr_fn_i32: u32,
    ptr_fn_u32: u32,
    need_ptr_fn_u32: bool,
    u32_consts: HashMap<u32, u32>,
    new_consts: Vec<Inst>,
    i32_const_val: HashMap<u32, i32>,
}

impl Ctx {
    fn next_id(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }

    fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            return id;
        }
        let id = self.next_id();
        self.new_consts.push(Inst { op: OP_CONSTANT, ops: vec![self.u32_ty, id, val] });
        self.u32_consts.insert(val, id);
        id
    }

    fn emit(&mut self, op: u32, ty: u32, args: &[u32]) -> (u32, Inst) {
        let id = self.next_id();
        let mut ops = Vec::with_capacity(args.len() + 2);
        ops.push(ty);
        ops.push(id);
        ops.extend_from_slice(args);
        (id, Inst { op, ops })
    }
}

#[derive(Clone, Copy)]
struct Slot {
    word_var: u32,
    offset: u32,
    width: u32,
}

fn is_terminator_or_merge(op: u32) -> bool {
    matches!(
        op,
        OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_LOOP_MERGE
            | OP_SELECTION_MERGE
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
    )
}

/// Bit-packs eligible constant-only `Function` `int` flag variables. Returns `None` if nothing shrinks.
#[cfg(test)]
pub(crate) fn run(spirv: &[u8]) -> Option<(Vec<u8>, Stats)> {
    run_excluding(spirv, &HashSet::default())
}

/// Bit-packs eligible constant-only `Function` `int` flag variables, skipping IDs in `protected`.
pub(crate) fn run_excluding(spirv: &[u8], protected: &HashSet<u32>) -> Option<(Vec<u8>, Stats)> {
    let (header, mut insts) = parse_module(spirv)?;
    let mut i32_ty = 0;
    let mut u32_ty = 0;
    let mut ptr_fn_i32 = 0;
    let mut ptr_fn_u32 = 0;
    let mut u32_consts: HashMap<u32, u32> = HashMap::default();
    let mut i32_const_val: HashMap<u32, i32> = HashMap::default();

    for i in &insts {
        match i.op {
            OP_TYPE_INT if i.ops.len() == 3 && i.ops[1] == 32 && i.ops[2] == 1 => i32_ty = i.ops[0],
            OP_TYPE_INT if i.ops.len() == 3 && i.ops[1] == 32 && i.ops[2] == 0 => u32_ty = i.ops[0],
            OP_TYPE_POINTER if i.ops.len() == 3 && i.ops[1] == SC_FUNCTION => {
                if i.ops[2] == i32_ty && i32_ty != 0 {
                    ptr_fn_i32 = i.ops[0];
                } else if i.ops[2] == u32_ty && u32_ty != 0 {
                    ptr_fn_u32 = i.ops[0];
                }
            }
            OP_CONSTANT if i.ops.len() == 3 && u32_ty != 0 && i.ops[0] == u32_ty => {
                u32_consts.entry(i.ops[2]).or_insert(i.ops[1]);
            }
            OP_CONSTANT if i.ops.len() == 3 && i32_ty != 0 && i.ops[0] == i32_ty => {
                i32_const_val.insert(i.ops[1], i.ops[2] as i32);
            }
            _ => {}
        }
    }
    if i32_ty == 0 || u32_ty == 0 || ptr_fn_i32 == 0 {
        return None;
    }

    let mut ctx = Ctx {
        bound: header[3],
        i32_ty,
        u32_ty,
        ptr_fn_i32,
        ptr_fn_u32,
        need_ptr_fn_u32: false,
        u32_consts,
        new_consts: Vec::new(),
        i32_const_val,
    };

    let mut funcs: Vec<(usize, usize)> = Vec::new();
    let mut open = None;
    for (k, i) in insts.iter().enumerate() {
        if i.op == OP_FUNCTION {
            open = Some(k);
        } else if i.op == OP_FUNCTION_END
            && let Some(s) = open.take()
        {
            funcs.push((s, k));
        }
    }

    let mut stats = Stats::default();
    let mut removed_vars: HashSet<u32> = HashSet::default();
    for &(fs, fe) in funcs.iter().rev() {
        if let Some((new_body, fn_removed)) = pack_function(&insts[fs + 1..fe], &mut ctx, protected, &mut stats) {
            removed_vars.extend(fn_removed);
            insts.splice(fs + 1..fe, new_body);
        }
    }

    if removed_vars.is_empty() {
        return None;
    }

    // Drop any OpName / OpDecorate targeting removed variable IDs.
    insts.retain(|i| {
        if matches!(i.op, OP_NAME | OP_DECORATE | OP_DECORATE_ID)
            && i.ops.first().is_some_and(|id| removed_vars.contains(id))
        {
            return false;
        }
        true
    });

    // Emit `_ptr_Function_uint` if the module didn't already have one.
    if ctx.need_ptr_fn_u32 {
        let pos = insts
            .iter()
            .rposition(|i| i.op == OP_TYPE_POINTER)
            .map(|p| p + 1)
            .or_else(|| insts.iter().position(|i| i.op == OP_FUNCTION))
            .unwrap_or(insts.len());
        insts.insert(pos, Inst { op: OP_TYPE_POINTER, ops: vec![ctx.ptr_fn_u32, SC_FUNCTION, ctx.u32_ty] });
    }
    if !ctx.new_consts.is_empty() {
        let pos = insts
            .iter()
            .position(|i| i.op == OP_FUNCTION)
            .unwrap_or(insts.len());
        let extra = std::mem::take(&mut ctx.new_consts);
        insts.splice(pos..pos, extra);
    }

    Some((encode_module(header, &insts, ctx.bound), stats))
}

fn pack_function(body: &[Inst], ctx: &mut Ctx, protected: &HashSet<u32>, stats: &mut Stats) -> Option<(Vec<Inst>, Vec<u32>)> {
    let entry_label = body.iter().position(|i| i.op == OP_LABEL)?;
    // Candidate variables: all `OpVariable %_ptr_Function_int Function` in the entry block.
    let mut cands: HashMap<u32, (u32, bool, bool)> = HashMap::default(); // var -> (max_val, ok, has_store)
    let mut last_var_at = entry_label;
    for (k, i) in body.iter().enumerate().skip(entry_label + 1) {
        if i.op == OP_VARIABLE {
            last_var_at = k;
            if i.ops.len() == 3 && i.ops[0] == ctx.ptr_fn_i32 && i.ops[2] == SC_FUNCTION && !protected.contains(&i.ops[1]) {
                cands.insert(i.ops[1], (0, true, false));
            }
        } else {
            break;
        }
    }
    if cands.len() < 2 {
        return None;
    }

    // Verify every reference to a candidate var is a simple `OpLoad %int %v` or `OpStore %v %const_c`.
    for i in body.iter().skip(entry_label + 1) {
        if i.op == OP_VARIABLE {
            continue;
        }
        if i.op == OP_STORE && i.ops.len() == 2 && cands.contains_key(&i.ops[0]) {
            let entry = cands.get_mut(&i.ops[0]).unwrap();
            match ctx.i32_const_val.get(&i.ops[1]).copied() {
                Some(v) if v >= 0 => {
                    let uv = v as u32;
                    let width = if uv <= 1 { 1 } else { 32 - uv.leading_zeros() };
                    if width > MAX_FLAG_BITS {
                        entry.1 = false;
                    } else {
                        entry.0 = entry.0.max(uv);
                        entry.2 = true;
                    }
                }
                _ => entry.1 = false,
            }
            continue;
        }
        if i.op == OP_LOAD && i.ops.len() == 3 && i.ops[0] == ctx.i32_ty && cands.contains_key(&i.ops[2]) {
            continue;
        }
        // Any other use disqualifies the variable.
        let ops_start = match defined_id_index(i.op as u16) {
            Some(Some(1)) if i.ops.len() >= 2 => 2,
            Some(Some(0)) if i.ops.len() >= 1 => 1,
            _ => 0,
        };
        for &id in &i.ops[ops_start..] {
            if let Some(entry) = cands.get_mut(&id) {
                entry.1 = false;
            }
        }
    }

    // Gather eligible variables (must have at least one store; zero-store vars are already dead).
    let mut eligible: Vec<(u32, u32)> = cands
        .into_iter()
        .filter_map(|(var, (max_val, ok, has_store))| {
            if !ok || !has_store {
                return None;
            }
            let width = if max_val <= 1 { 1 } else { 32 - max_val.leading_zeros() };
            Some((var, width))
        })
        .collect();
    if eligible.len() < 2 {
        return None;
    }

    // Sort widest-first (first-fit decreasing), tie-breaking by variable ID for determinism.
    eligible.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // Pack into 32-bit bins.
    let mut bins: Vec<u32> = Vec::new(); // bits used per bin
    let mut assign: Vec<(u32, usize, u32, u32)> = Vec::with_capacity(eligible.len()); // (var, bin, off, width)
    let mut total_bits = 0usize;
    for &(var, width) in &eligible {
        total_bits += width as usize;
        if let Some((bi, used)) = bins.iter_mut().enumerate().find(|(_, u)| **u + width <= 32) {
            assign.push((var, bi, *used, width));
            *used += width;
        } else {
            let bi = bins.len();
            bins.push(width);
            assign.push((var, bi, 0, width));
        }
    }
    if bins.len() >= eligible.len() {
        return None;
    }

    // Allocate `_ptr_Function_uint` if missing and create one Function variable per bin.
    if ctx.ptr_fn_u32 == 0 {
        ctx.ptr_fn_u32 = ctx.next_id();
        ctx.need_ptr_fn_u32 = true;
    }
    let ptr_fn_u32 = ctx.ptr_fn_u32;
    let bin_vars: Vec<u32> = (0..bins.len()).map(|_| ctx.next_id()).collect();
    let mut slots: HashMap<u32, Slot> = HashMap::default();
    for (var, bi, off, width) in assign {
        slots.insert(var, Slot { word_var: bin_vars[bi], offset: off, width });
    }

    let c0 = ctx.const_u32(0);
    let mut out = Vec::with_capacity(body.len() + bins.len() * 2 + 64);
    let mut in_entry = true;
    let mut entry_loaded_or_nonzero: HashSet<u32> = HashSet::default();
    let mut new_vars_inserted = false;

    for (k, i) in body.iter().enumerate() {
        if in_entry && k > entry_label && is_terminator_or_merge(i.op) {
            in_entry = false;
        }
        // Drop replaced OpVariable declarations.
        if i.op == OP_VARIABLE && i.ops.len() == 3 && slots.contains_key(&i.ops[1]) {
            if k == last_var_at && !new_vars_inserted {
                for &bv in &bin_vars {
                    out.push(Inst { op: OP_VARIABLE, ops: vec![ptr_fn_u32, bv, SC_FUNCTION] });
                }
                for &bv in &bin_vars {
                    out.push(Inst { op: OP_STORE, ops: vec![bv, c0] });
                }
                new_vars_inserted = true;
            }
            continue;
        }
        // Insert packed bin OpVariables and zero-inits right after the last entry OpVariable.
        if k == last_var_at && !new_vars_inserted {
            out.push(i.clone());
            for &bv in &bin_vars {
                out.push(Inst { op: OP_VARIABLE, ops: vec![ptr_fn_u32, bv, SC_FUNCTION] });
            }
            for &bv in &bin_vars {
                out.push(Inst { op: OP_STORE, ops: vec![bv, c0] });
            }
            new_vars_inserted = true;
            continue;
        }
        if i.op == OP_STORE && i.ops.len() == 2 && let Some(&slot) = slots.get(&i.ops[0]) {
            let val = ctx.i32_const_val[&i.ops[1]] as u32;
            // Redundant zero-init in entry block before any load/non-zero store to this var: drop it!
            if in_entry && val == 0 && !entry_loaded_or_nonzero.contains(&i.ops[0]) {
                continue;
            }
            if in_entry {
                entry_loaded_or_nonzero.insert(i.ops[0]);
            }
            let mask = ((1u32 << slot.width) - 1) << slot.offset;
            let (cur, i_ld) = ctx.emit(OP_LOAD, ctx.u32_ty, &[slot.word_var]);
            out.push(i_ld);
            if slot.width == 1 && val == 1 {
                let bit = ctx.const_u32(1u32 << slot.offset);
                let (nxt, i_or) = ctx.emit(OP_BITWISE_OR, ctx.u32_ty, &[cur, bit]);
                out.push(i_or);
                out.push(Inst { op: OP_STORE, ops: vec![slot.word_var, nxt] });
            } else if val == 0 {
                let clear = ctx.const_u32(!mask);
                let (nxt, i_and) = ctx.emit(OP_BITWISE_AND, ctx.u32_ty, &[cur, clear]);
                out.push(i_and);
                out.push(Inst { op: OP_STORE, ops: vec![slot.word_var, nxt] });
            } else {
                let clear = ctx.const_u32(!mask);
                let bits = ctx.const_u32(val << slot.offset);
                let (cleared, i_and) = ctx.emit(OP_BITWISE_AND, ctx.u32_ty, &[cur, clear]);
                let (nxt, i_or) = ctx.emit(OP_BITWISE_OR, ctx.u32_ty, &[cleared, bits]);
                out.push(i_and);
                out.push(i_or);
                out.push(Inst { op: OP_STORE, ops: vec![slot.word_var, nxt] });
            }
            continue;
        }
        if i.op == OP_LOAD && i.ops.len() == 3 && let Some(&slot) = slots.get(&i.ops[2]) {
            if in_entry {
                entry_loaded_or_nonzero.insert(i.ops[2]);
            }
            let (cur, i_ld) = ctx.emit(OP_LOAD, ctx.u32_ty, &[slot.word_var]);
            let c_off = ctx.const_u32(slot.offset);
            let c_w = ctx.const_u32(slot.width);
            let (ext, i_ext) = ctx.emit(OP_BITFIELD_UEXTRACT, ctx.u32_ty, &[cur, c_off, c_w]);
            out.push(i_ld);
            out.push(i_ext);
            out.push(Inst { op: OP_BITCAST, ops: vec![ctx.i32_ty, i.ops[1], ext] });
            continue;
        }
        out.push(i.clone());
    }

    stats.vars_packed += slots.len();
    stats.pack_words += bins.len();
    stats.total_bits += total_bits;
    let removed: Vec<u32> = slots.into_keys().collect();
    Some((out, removed))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(bound: u32, body: &[Inst]) -> Vec<u8> {
        encode_module([victory_spirv::MAGIC, victory_spirv::VERSION, 0, bound, 0], body, bound)
    }

    fn i(op: u32, ops: Vec<u32>) -> Inst {
        Inst { op, ops }
    }

    fn sample_module(extra_var_use: Option<Inst>, extra_store_val: Option<u32>) -> Vec<u8> {
        let mut insts = vec![
            // types: void=1, i32=2, u32=3, fn_ty=4, ptr_fn_i32=5
            i(19, vec![1]),
            i(OP_TYPE_INT, vec![2, 32, 1]),
            i(OP_TYPE_INT, vec![3, 32, 0]),
            i(33, vec![4, 1]),
            i(OP_TYPE_POINTER, vec![5, SC_FUNCTION, 2]),
            // constants: i0=10, i1=11, i5=12, i_neg=13
            i(OP_CONSTANT, vec![2, 10, 0]),
            i(OP_CONSTANT, vec![2, 11, 1]),
            i(OP_CONSTANT, vec![2, 12, 5]),
            i(OP_CONSTANT, vec![2, 13, (-1i32) as u32]),
            // fn main
            i(OP_FUNCTION, vec![1, 20, 0, 4]),
            i(OP_LABEL, vec![21]),
            i(OP_VARIABLE, vec![5, 30, SC_FUNCTION]),
            i(OP_VARIABLE, vec![5, 31, SC_FUNCTION]),
            i(OP_VARIABLE, vec![5, 32, SC_FUNCTION]),
            i(OP_STORE, vec![30, 10]),
            i(OP_STORE, vec![31, 10]),
            i(OP_STORE, vec![32, 10]),
            i(OP_BRANCH, vec![22]),
            i(OP_LABEL, vec![22]),
            i(OP_STORE, vec![30, 11]),
            i(OP_STORE, vec![31, extra_store_val.unwrap_or(11)]),
            i(OP_STORE, vec![32, 12]),
            i(OP_LOAD, vec![2, 40, 30]),
            i(OP_LOAD, vec![2, 41, 31]),
            i(OP_LOAD, vec![2, 42, 32]),
        ];
        if let Some(u) = extra_var_use {
            insts.push(u);
        }
        insts.push(i(OP_RETURN, vec![]));
        insts.push(i(OP_FUNCTION_END, vec![]));
        encode(50, &insts)
    }

    #[test]
    fn packs_const_only_flags_into_one_word() {
        let spv = sample_module(None, None);
        let (out, stats) = run(&spv).expect("should pack 3 vars into 1 word");
        assert_eq!(stats.vars_packed, 3);
        assert_eq!(stats.pack_words, 1);
        assert_eq!(stats.total_bits, 5); // 1 + 1 + 3 bits
        let (_, parsed) = parse_module(&out).unwrap();
        assert!(parsed.iter().any(|x| x.op == OP_BITFIELD_UEXTRACT));
        assert!(parsed.iter().any(|x| x.op == OP_BITCAST && x.ops[1] == 40));
        // Old Function int variables must be gone.
        assert!(!parsed.iter().any(|x| x.op == OP_VARIABLE && matches!(x.ops[1], 30..=32)));
        // Entry-block zero-inits for replaced vars must be replaced by a single pack-word zero-init.
        assert_eq!(parsed.iter().filter(|x| x.op == OP_VARIABLE).count(), 1);
    }

    #[test]
    fn skips_negative_or_escaping_vars() {
        // %31 stores -1 -> disqualified; %30 and %32 still pack into 1 word.
        let spv = sample_module(None, Some(13));
        let (out, stats) = run(&spv).expect("should pack remaining 2 vars");
        assert_eq!(stats.vars_packed, 2);
        assert_eq!(stats.pack_words, 1);
        let (_, parsed) = parse_module(&out).unwrap();
        assert!(parsed.iter().any(|x| x.op == OP_VARIABLE && x.ops[1] == 31));

        // %30 used as non-Load/non-Store operand (OpCopyObject) -> disqualified; %31 and %32 still pack.
        let spv2 = sample_module(Some(i(83, vec![5, 43, 30])), None);
        let (_, stats2) = run(&spv2).expect("should pack remaining 2 vars");
        assert_eq!(stats2.vars_packed, 2);
        assert_eq!(stats2.pack_words, 1);
    }

    #[test]
    #[ignore]
    fn sample_flag_pack_dump() {
        for name in ["19f092b5c239b260", "0c9f3d9ebbfdbfb6", "b2c93c42aec7b260"] {
            let path = format!("/tmp/{name}.spv");
            let spv = std::fs::read(&path).expect("missing sample spv");
            match run(&spv) {
                Some((out, stats)) => {
                    println!("{name} flag_pack: {stats:?} ({} B -> {} B)", spv.len(), out.len());
                    std::fs::write(format!("/tmp/{name}.packed.spv"), &out).unwrap();
                }
                None => println!("{name} flag_pack: no change"),
            }
        }
    }
}
