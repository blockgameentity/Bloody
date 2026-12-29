//! Shared lightweight flat-word IR, CFG, dominator tree, and decoration pruning
//! helpers for `VICTORY_PROBES_SLIM=1`.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::{ExecutionMode, Op};

use super::super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID,
    OP_DECORATE_STRING, OP_EXT_INST_IMPORT, OP_LABEL, OP_LOOP_MERGE, OP_MEMBER_NAME, OP_NAME,
    OP_SELECTION_MERGE, OP_SWITCH, OP_TYPE_BOOL, OP_TYPE_INT, def_id, encode, ops_of, to_bytes,
};

pub(super) const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(super) const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
pub(super) const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
pub(super) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(super) const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
pub(super) const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
pub(super) const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
pub(super) const OP_TYPE_IMAGE: u32 = Op::TypeImage as u32;
pub(super) const OP_TYPE_SAMPLED_IMAGE: u32 = Op::TypeSampledImage as u32;
pub(super) const OP_TYPE_SAMPLER: u32 = Op::TypeSampler as u32;
pub(super) const OP_TYPE_VOID: u32 = Op::TypeVoid as u32;
pub(super) const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
pub(super) const OP_EXECUTION_MODE: u32 = Op::ExecutionMode as u32;
pub(super) const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
pub(super) const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
pub(super) const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
pub(super) const OP_IMAGE_FETCH: u32 = Op::ImageFetch as u32;

pub(super) const SC_UNIFORM_CONSTANT: u32 = 0;
pub(super) const SC_FUNCTION: u32 = 7;
pub(super) const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

pub(super) const GLSL_FABS: u32 = 4;
pub(super) const GLSL_FLOOR: u32 = 8;
pub(super) const GLSL_CEIL: u32 = 9;
pub(super) const GLSL_TRUNC: u32 = 3;
pub(super) const GLSL_ROUND_EVEN: u32 = 2;
pub(super) const GLSL_SQRT: u32 = 31;
pub(super) const GLSL_INVERSE_SQRT: u32 = 32;
pub(super) const GLSL_EXP2: u32 = 28;
pub(super) const GLSL_FRACT: u32 = 10;
pub(super) const GLSL_FMIN: u32 = 37;
pub(super) const GLSL_FMAX: u32 = 40;
pub(super) const GLSL_NMIN: u32 = 79;
pub(super) const GLSL_NMAX: u32 = 80;
pub(super) const GLSL_UMIN: u32 = 38;
pub(super) const GLSL_UMAX: u32 = 41;
pub(super) const GLSL_SMIN: u32 = 39;
pub(super) const GLSL_SMAX: u32 = 42;
pub(super) const GLSL_UNPACK_HALF_2X16: u32 = 58;

#[derive(Clone, Default)]
pub(super) struct ModInfo {
    pub(super) glsl_ext: u32,
    pub(super) bool_ty: u32,
    pub(super) u32_ty: u32,
    pub(super) f32_ty: u32,
    pub(super) ftz32: bool,
    pub(super) ptr_storage: HashMap<u32, (u32, u32)>,
    pub(super) int_width: HashMap<u32, (u32, u32)>,
    pub(super) float_width: HashMap<u32, u32>,
    pub(super) opaque_tys: HashSet<u32>,
    pub(super) const_u32: HashMap<u32, u32>,
    pub(super) const_f32: HashMap<u32, u32>,
    pub(super) const_bool: HashMap<u32, bool>,
    pub(super) ty_of_const: HashMap<u32, u32>,
    pub(super) const_u32_by_ty: HashMap<(u32, u32), u32>,
    pub(super) const_f32_by_bits: HashMap<u32, u32>,
    pub(super) const_bool_id: [Option<u32>; 2],
    pub(super) globals: HashMap<u32, u32>,
    pub(super) fn_names: HashMap<u32, String>,
    pub(super) const_end_idx: usize,
}

impl ModInfo {
    pub(super) fn scan(w: &[u32], insts: &[Inst]) -> Self {
        let mut info = Self::default();
        for (idx, &inst) in insts.iter().enumerate() {
            let o = ops_of(w, inst);
            match inst.op {
                OP_EXT_INST_IMPORT if o.len() >= 2 && read_str(&o[1..]) == "GLSL.std.450" => {
                    info.glsl_ext = o[0];
                }
                OP_EXECUTION_MODE
                    if o.len() >= 3
                        && o[1] == ExecutionMode::DenormFlushToZero as u32
                        && o[2] == 32 =>
                {
                    info.ftz32 = true;
                }
                OP_NAME if o.len() >= 2 => {
                    info.fn_names.insert(o[0], read_str(&o[1..]));
                }
                OP_TYPE_VOID | OP_TYPE_VECTOR => info.const_end_idx = idx + 1,
                OP_TYPE_BOOL if !o.is_empty() => {
                    info.bool_ty = o[0];
                    info.const_end_idx = idx + 1;
                }
                OP_TYPE_INT if o.len() >= 3 => {
                    info.int_width.insert(o[0], (o[1], o[2]));
                    if o[1] == 32 && o[2] == 0 {
                        info.u32_ty = o[0];
                    }
                    info.const_end_idx = idx + 1;
                }
                OP_TYPE_FLOAT if o.len() >= 2 => {
                    info.float_width.insert(o[0], o[1]);
                    if o[1] == 32 {
                        info.f32_ty = o[0];
                    }
                    info.const_end_idx = idx + 1;
                }
                OP_TYPE_IMAGE | OP_TYPE_SAMPLED_IMAGE | OP_TYPE_SAMPLER if !o.is_empty() => {
                    info.opaque_tys.insert(o[0]);
                    info.const_end_idx = idx + 1;
                }
                OP_TYPE_POINTER if o.len() >= 3 => {
                    info.ptr_storage.insert(o[0], (o[1], o[2]));
                    info.const_end_idx = idx + 1;
                }
                OP_CONSTANT_TRUE if o.len() >= 2 => {
                    info.const_bool.insert(o[1], true);
                    info.ty_of_const.insert(o[1], o[0]);
                    info.const_bool_id[1] = Some(o[1]);
                    info.const_end_idx = idx + 1;
                }
                OP_CONSTANT_FALSE if o.len() >= 2 => {
                    info.const_bool.insert(o[1], false);
                    info.ty_of_const.insert(o[1], o[0]);
                    info.const_bool_id[0] = Some(o[1]);
                    info.const_end_idx = idx + 1;
                }
                OP_CONSTANT if o.len() == 3 => {
                    let (ty, id, val) = (o[0], o[1], o[2]);
                    info.ty_of_const.insert(id, ty);
                    if info.int_width.get(&ty).is_some_and(|&(bw, _)| bw == 32) {
                        info.const_u32.insert(id, val);
                        info.const_u32_by_ty.insert((ty, val), id);
                    } else if info.float_width.get(&ty).copied() == Some(32) {
                        info.const_f32.insert(id, val);
                        info.const_f32_by_bits.insert(val, id);
                    }
                    info.const_end_idx = idx + 1;
                }
                OP_CONSTANT_NULL if o.len() >= 2 => {
                    let (ty, id) = (o[0], o[1]);
                    info.ty_of_const.insert(id, ty);
                    if info.int_width.get(&ty).is_some_and(|&(bw, _)| bw == 32) {
                        info.const_u32.insert(id, 0);
                        info.const_u32_by_ty.insert((ty, 0), id);
                    } else if info.float_width.get(&ty).copied() == Some(32) {
                        info.const_f32.insert(id, 0);
                        info.const_f32_by_bits.insert(0, id);
                    } else if ty == info.bool_ty {
                        info.const_bool.insert(id, false);
                        info.const_bool_id[0].get_or_insert(id);
                    }
                    info.const_end_idx = idx + 1;
                }
                OP_VARIABLE if o.len() >= 3 && info.const_end_idx > 0 => {
                    info.globals.entry(o[1]).or_insert(o[0]);
                }
                op if op == Op::Function as u32 => break,
                19..=39 | 41..=51 | 54..=56 | 59 => {
                    info.const_end_idx = idx + 1;
                }
                _ => {}
            }
        }
        info
    }

    pub(super) fn is_scalar_int32_ty(&self, ty: u32) -> bool {
        self.int_width.get(&ty).is_some_and(|&(bw, _)| bw == 32)
    }

    pub(super) fn is_scalar_f32_ty(&self, ty: u32) -> bool {
        self.float_width.get(&ty).copied() == Some(32)
    }

    pub(super) fn is_scalar_32_or_bool_ty(&self, ty: u32) -> bool {
        ty == self.bool_ty || self.is_scalar_int32_ty(ty) || self.is_scalar_f32_ty(ty)
    }

    pub(super) fn get_or_add_u32_const(
        &mut self,
        ty: u32,
        val: u32,
        bound: &mut u32,
        extra_consts: &mut Vec<Vec<u32>>,
    ) -> u32 {
        if let Some(&id) = self.const_u32_by_ty.get(&(ty, val)) {
            return id;
        }
        let id = *bound;
        *bound += 1;
        extra_consts.push(encode(OP_CONSTANT, &[ty, id, val]));
        self.const_u32.insert(id, val);
        self.const_u32_by_ty.insert((ty, val), id);
        self.ty_of_const.insert(id, ty);
        id
    }

    pub(super) fn get_or_add_f32_const(
        &mut self,
        bits: u32,
        bound: &mut u32,
        extra_consts: &mut Vec<Vec<u32>>,
    ) -> Option<u32> {
        if self.f32_ty == 0 {
            return None;
        }
        if let Some(&id) = self.const_f32_by_bits.get(&bits) {
            return Some(id);
        }
        let id = *bound;
        *bound += 1;
        extra_consts.push(encode(OP_CONSTANT, &[self.f32_ty, id, bits]));
        self.const_f32.insert(id, bits);
        self.const_f32_by_bits.insert(bits, id);
        self.ty_of_const.insert(id, self.f32_ty);
        Some(id)
    }

    pub(super) fn get_or_add_bool_const(
        &mut self,
        val: bool,
        bound: &mut u32,
        extra_consts: &mut Vec<Vec<u32>>,
    ) -> Option<u32> {
        if self.bool_ty == 0 {
            return None;
        }
        let slot = usize::from(val);
        if let Some(id) = self.const_bool_id[slot] {
            return Some(id);
        }
        let id = *bound;
        *bound += 1;
        let op = if val { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE };
        extra_consts.push(encode(op, &[self.bool_ty, id]));
        self.const_bool.insert(id, val);
        self.const_bool_id[slot] = Some(id);
        self.ty_of_const.insert(id, self.bool_ty);
        Some(id)
    }
}

fn read_str(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &word in words {
        for b in word.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

pub(super) fn is_barrier_or_call(op: u32) -> bool {
    op == OP_CONTROL_BARRIER || op == OP_MEMORY_BARRIER || op == OP_FUNCTION_CALL
}

pub(super) fn branch_targets(op: u32, o: &[u32]) -> Vec<u32> {
    match op {
        OP_BRANCH if !o.is_empty() => vec![o[0]],
        OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
            if o[1] == o[2] { vec![o[1]] } else { vec![o[1], o[2]] }
        }
        OP_SWITCH if o.len() >= 2 => {
            let mut out = vec![o[1]];
            let mut k = 2;
            while k + 1 < o.len() {
                if !out.contains(&o[k + 1]) {
                    out.push(o[k + 1]);
                }
                k += 2;
            }
            out
        }
        _ => Vec::new(),
    }
}

pub(super) struct Block {
    pub(super) label: u32,
    pub(super) insts: Vec<Vec<u32>>,
    pub(super) succs: Vec<usize>,
    pub(super) preds: Vec<usize>,
    pub(super) merge: Option<(u32, u32)>,
}

pub(super) struct FnCfg {
    pub(super) header: Vec<Vec<u32>>,
    pub(super) vars: Vec<Vec<u32>>,
    pub(super) blocks: Vec<Block>,
    pub(super) rpo: Vec<usize>,
    pub(super) idom: Vec<Option<usize>>,
    pub(super) dom_children: Vec<Vec<usize>>,
    pub(super) label_to_blk: HashMap<u32, usize>,
}

impl FnCfg {
    pub(super) fn parse(w: &[u32], insts: &[Inst], fstart: usize, fend: usize) -> Option<Self> {
        let mut header = Vec::new();
        let mut vars = Vec::new();
        let mut blocks: Vec<Block> = Vec::new();
        let mut label_to_blk = HashMap::new();
        let mut in_body = false;
        let mut cur_vars_phase = true;

        for &inst in &insts[fstart..=fend] {
            let words = w[inst.at..inst.at + inst.len].to_vec();
            if inst.op == Op::FunctionEnd as u32 {
                break;
            }
            if inst.op == OP_LABEL {
                in_body = true;
                label_to_blk.insert(words[1], blocks.len());
                blocks.push(Block {
                    label: words[1],
                    insts: Vec::new(),
                    succs: Vec::new(),
                    preds: Vec::new(),
                    merge: None,
                });
                continue;
            }
            if !in_body {
                header.push(words);
            } else {
                let is_entry = blocks.len() == 1;
                if is_entry && cur_vars_phase && inst.op == OP_VARIABLE {
                    vars.push(words);
                    continue;
                }
                let blk = blocks.last_mut()?;
                cur_vars_phase = false;
                if inst.op == OP_SELECTION_MERGE || inst.op == OP_LOOP_MERGE {
                    blk.merge = Some((inst.op, words[1]));
                }
                blk.insts.push(words);
            }
        }
        if blocks.is_empty() {
            return None;
        }
        for b in 0..blocks.len() {
            if let Some(term) = blocks[b].insts.last() {
                for t in branch_targets(term[0] & 0xFFFF, &term[1..]) {
                    if let Some(&s) = label_to_blk.get(&t) {
                        blocks[b].succs.push(s);
                        blocks[s].preds.push(b);
                    }
                }
            }
        }
        let (rpo, idom, dom_children) = compute_dom(&blocks);
        Some(Self { header, vars, blocks, rpo, idom, dom_children, label_to_blk })
    }

    pub(super) fn rebuild(&self, out: &mut Vec<Vec<u32>>) {
        out.extend(self.header.iter().cloned());
        for (i, blk) in self.blocks.iter().enumerate() {
            out.push(encode(OP_LABEL, &[blk.label]));
            if i == 0 {
                out.extend(self.vars.iter().cloned());
            }
            out.extend(blk.insts.iter().cloned());
        }
        out.push(encode(Op::FunctionEnd as u32, &[]));
    }
}

fn compute_dom(blocks: &[Block]) -> (Vec<usize>, Vec<Option<usize>>, Vec<Vec<usize>>) {
    let n = blocks.len();
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    visited[0] = true;
    while let Some((u, next_i)) = stack.pop() {
        if next_i < blocks[u].succs.len() {
            stack.push((u, next_i + 1));
            let v = blocks[u].succs[next_i];
            if !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            post.push(u);
        }
    }
    post.reverse();
    let rpo = post;
    let mut rpo_num = vec![usize::MAX; n];
    for (idx, &b) in rpo.iter().enumerate() {
        rpo_num[b] = idx;
    }

    let mut idom = vec![None; n];
    idom[0] = Some(0);
    let intersect = |mut a: usize, mut b: usize, idom: &[Option<usize>]| -> usize {
        while a != b {
            while rpo_num[a] > rpo_num[b] {
                a = idom[a].unwrap_or(0);
            }
            while rpo_num[b] > rpo_num[a] {
                b = idom[b].unwrap_or(0);
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &rpo[1..] {
            let mut new_idom = None;
            for &p in &blocks[b].preds {
                if idom[p].is_none() {
                    continue;
                }
                new_idom = Some(match new_idom {
                    None => p,
                    Some(cur) => intersect(cur, p, &idom),
                });
            }
            if new_idom.is_some() && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    idom[0] = None;
    let mut dom_children = vec![Vec::new(); n];
    for (b, &p) in idom.iter().enumerate() {
        if let Some(parent) = p {
            dom_children[parent].push(b);
        }
    }
    (rpo, idom, dom_children)
}

/// Removes dangling `OpDecorate`/`OpDecorateId`/`OpDecorateString`/
/// `OpMemberDecorate`/`OpName`/`OpMemberName` targeting undefined IDs.
pub(super) fn prune_dead_decorations(bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, insts) = super::super::guard_spv::to_words(bytes)?;
    let mut defined: HashSet<u32> = HashSet::with_capacity(insts.len());
    for &inst in &insts {
        if let Some(id) = def_id(&w, inst) {
            defined.insert(id);
        }
        let o = ops_of(&w, inst);
        if !o.is_empty() && matches!(inst.op, 7 | 11 | 19..=39 | 248 | 322 | 5340..=5349 | 6090) {
            defined.insert(o[0]);
        } else if o.len() >= 2 && matches!(inst.op, 41..=52 | 54 | 55 | 59) {
            defined.insert(o[1]);
        }
    }
    let mut removed = false;
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    for &inst in &insts {
        let o = ops_of(&w, inst);
        let dead = matches!(
            inst.op,
            OP_DECORATE
                | OP_DECORATE_ID
                | OP_DECORATE_STRING
                | OP_MEMBER_DECORATE
                | OP_NAME
                | OP_MEMBER_NAME
        ) && !o.is_empty()
            && !defined.contains(&o[0]);
        if dead {
            removed = true;
        } else {
            out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
        }
    }
    removed.then(|| to_bytes(&out))
}

/// Rebuilds a SPIR-V module with replaced function bodies and optional extra constants.
pub(super) fn rebuild_module(
    w: &[u32],
    insts: &[Inst],
    bound: u32,
    const_end_idx: usize,
    extra_consts: &[Vec<u32>],
    replacements: &HashMap<usize, Vec<Vec<u32>>>,
    fn_spans: &[(usize, usize)],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(w.len() + extra_consts.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    let mut span_by_start: HashMap<usize, usize> = HashMap::new();
    for &(fs, fe) in fn_spans {
        span_by_start.insert(fs, fe);
    }
    let mut idx = 0;
    while idx < insts.len() {
        if idx == const_end_idx {
            for c in extra_consts {
                out.extend_from_slice(c);
            }
        }
        if let Some(&fe) = span_by_start.get(&idx) {
            if let Some(body) = replacements.get(&idx) {
                for line in body {
                    out.extend_from_slice(line);
                }
            } else {
                for &i in &insts[idx..=fe] {
                    out.extend_from_slice(&w[i.at..i.at + i.len]);
                }
            }
            idx = fe + 1;
            continue;
        }
        let i = insts[idx];
        out.extend_from_slice(&w[i.at..i.at + i.len]);
        idx += 1;
    }
    to_bytes(&out)
}
