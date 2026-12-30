//! Lightweight O(N) SPIR-V IR, CFG, dominator tree, `may_have_psb_store`
//! reachability, pure/subgroup DCE, and dangling `OpDecorate`/`OpName` pruning
//! for [`super::tiled_dof_slim`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::BuiltIn;

#[path = "tiled_dof_slim_cfg.rs"]
mod cfg;
#[path = "tiled_dof_slim_ops.rs"]
mod ops;

pub(super) use self::cfg::{
    Cfg, apply_replacements, build_cfg, may_have_psb_write, pure_dce, resolve_alias, succ_labels,
};
pub(super) use self::ops::*;

pub(super) struct Block {
    pub(super) label: u32,
    pub(super) insts: Vec<Vec<u32>>,
}

pub(super) struct FuncIr {
    pub(super) header: Vec<Vec<u32>>,
    pub(super) blocks: Vec<Block>,
}

pub(super) struct ModIr {
    pub(super) header: [u32; 5],
    pub(super) preamble: Vec<Vec<u32>>,
    pub(super) funcs: Vec<FuncIr>,
    pub(super) glsl_id: u32,
    pub(super) bool_ty: u32,
    pub(super) u32_ty: u32,
    pub(super) f32_ty: u32,
    pub(super) local_size_prod: Option<u32>,
    pub(super) has_demote_or_kill: bool,
    pub(super) int_width: HashMap<u32, u32>,
    pub(super) int_signed: HashMap<u32, bool>,
    pub(super) float_width: HashMap<u32, u32>,
    pub(super) ptr_sc: HashMap<u32, u32>,
    pub(super) ptr_elem: HashMap<u32, u32>,
    pub(super) array_len: HashMap<u32, u32>,
    pub(super) var_sc: HashMap<u32, u32>,
    pub(super) var_ptr_ty: HashMap<u32, u32>,
    pub(super) builtin_vars: HashMap<u32, u32>,
    pub(super) type_of: HashMap<u32, u32>,
    pub(super) const_int: HashMap<u32, (u32, u64)>,
    pub(super) const_int_by_val: HashMap<(u32, u64), u32>,
    pub(super) const_f32: HashMap<u32, u32>,
    pub(super) const_f32_by_bits: HashMap<u32, u32>,
    pub(super) const_bool: HashMap<u32, bool>,
    pub(super) true_id: u32,
    pub(super) false_id: u32,
    pub(super) non_writable_vars: HashSet<u32>,
    pub(super) non_writable_members: HashSet<(u32, u32)>,
    pub(super) no_contraction: HashSet<u32>,
    pub(super) readonly_fns: HashSet<u32>,
    first_const_idx: usize,
}

impl ModIr {
    pub(super) fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
            return None;
        }
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        if words[0] != SPIRV_MAGIC {
            return None;
        }
        let header = [words[0], words[1], words[2], words[3], words[4]];
        let mut preamble: Vec<Vec<u32>> = Vec::new();
        let mut funcs: Vec<FuncIr> = Vec::new();
        let mut at = 5usize;
        let mut cur_fn: Option<FuncIr> = None;
        let mut cur_blk: Option<Block> = None;

        while at < words.len() {
            let wc = (words[at] >> 16) as usize;
            if wc == 0 || at + wc > words.len() {
                return None;
            }
            let slice = &words[at..at + wc];
            let op = slice[0] & 0xffff;
            at += wc;
            match op {
                OP_FUNCTION => {
                    if cur_fn.is_some() {
                        return None;
                    }
                    cur_fn = Some(FuncIr { header: vec![slice.to_vec()], blocks: Vec::new() });
                }
                OP_FUNCTION_PARAMETER if cur_fn.is_some() && cur_blk.is_none() => {
                    cur_fn.as_mut()?.header.push(slice.to_vec());
                }
                OP_LABEL if cur_fn.is_some() && slice.len() == 2 => {
                    if let Some(b) = cur_blk.take() {
                        cur_fn.as_mut()?.blocks.push(b);
                    }
                    cur_blk = Some(Block { label: slice[1], insts: Vec::new() });
                }
                OP_FUNCTION_END if cur_fn.is_some() => {
                    if let Some(b) = cur_blk.take() {
                        cur_fn.as_mut()?.blocks.push(b);
                    }
                    funcs.push(cur_fn.take()?);
                }
                _ => {
                    if let Some(b) = cur_blk.as_mut() {
                        b.insts.push(slice.to_vec());
                    } else if let Some(f) = cur_fn.as_mut() {
                        f.header.push(slice.to_vec());
                    } else {
                        preamble.push(slice.to_vec());
                    }
                }
            }
        }
        if cur_fn.is_some() || cur_blk.is_some() {
            return None;
        }
        let mut m = Self {
            header,
            preamble,
            funcs,
            glsl_id: 0,
            bool_ty: 0,
            u32_ty: 0,
            f32_ty: 0,
            local_size_prod: None,
            has_demote_or_kill: false,
            int_width: HashMap::default(),
            int_signed: HashMap::default(),
            float_width: HashMap::default(),
            ptr_sc: HashMap::default(),
            ptr_elem: HashMap::default(),
            array_len: HashMap::default(),
            var_sc: HashMap::default(),
            var_ptr_ty: HashMap::default(),
            builtin_vars: HashMap::default(),
            type_of: HashMap::default(),
            const_int: HashMap::default(),
            const_int_by_val: HashMap::default(),
            const_f32: HashMap::default(),
            const_f32_by_bits: HashMap::default(),
            const_bool: HashMap::default(),
            true_id: 0,
            false_id: 0,
            non_writable_vars: HashSet::default(),
            non_writable_members: HashSet::default(),
            no_contraction: HashSet::default(),
            readonly_fns: HashSet::default(),
            first_const_idx: 0,
        };
        m.index();
        Some(m)
    }

    fn index(&mut self) {
        self.first_const_idx = self.preamble.len();
        let mut non_writable_structs: HashSet<u32> = HashSet::default();
        for (idx, iw) in self.preamble.iter().enumerate() {
            let op = inst_op(iw);
            match op {
                OP_EXT_INST_IMPORT if iw.len() >= 3 => {
                    let s = decode_string(&iw[2..]);
                    if s == "GLSL.std.450" {
                        self.glsl_id = iw[1];
                    }
                }
                OP_EXECUTION_MODE if iw.len() >= 6 && iw[2] == 17 => {
                    let p = iw[3].checked_mul(iw[4]).and_then(|v| v.checked_mul(iw[5]));
                    self.local_size_prod = p;
                }
                OP_DECORATE if iw.len() >= 3 => {
                    let (target, dec) = (iw[1], iw[2]);
                    if dec == DEC_NO_CONTRACTION {
                        self.no_contraction.insert(target);
                    } else if dec == DEC_NON_WRITABLE {
                        self.non_writable_vars.insert(target);
                    } else if dec == DEC_BUILTIN && iw.len() >= 4 {
                        self.builtin_vars.insert(target, iw[3]);
                    }
                }
                OP_MEMBER_DECORATE if iw.len() >= 4 && iw[3] == DEC_NON_WRITABLE => {
                    self.non_writable_members.insert((iw[1], iw[2]));
                    non_writable_structs.insert(iw[1]);
                }
                OP_TYPE_BOOL if iw.len() >= 2 => self.bool_ty = iw[1],
                OP_TYPE_INT if iw.len() >= 4 => {
                    self.int_width.insert(iw[1], iw[2]);
                    self.int_signed.insert(iw[1], iw[3] != 0);
                    if iw[2] == 32 && iw[3] == 0 && self.u32_ty == 0 {
                        self.u32_ty = iw[1];
                    }
                }
                OP_TYPE_FLOAT if iw.len() >= 3 => {
                    self.float_width.insert(iw[1], iw[2]);
                    if iw[2] == 32 && self.f32_ty == 0 {
                        self.f32_ty = iw[1];
                    }
                }
                OP_TYPE_POINTER if iw.len() >= 4 => {
                    self.ptr_sc.insert(iw[1], iw[2]);
                    self.ptr_elem.insert(iw[1], iw[3]);
                }
                OP_TYPE_ARRAY if iw.len() >= 4 => {
                    if let Some(&(_, len)) = self.const_int.get(&iw[3]) {
                        self.array_len.insert(iw[1], len as u32);
                    }
                }
                OP_CONSTANT_TRUE if iw.len() == 3 => {
                    self.first_const_idx = self.first_const_idx.min(idx);
                    self.type_of.insert(iw[2], iw[1]);
                    self.const_bool.insert(iw[2], true);
                    self.true_id = iw[2];
                }
                OP_CONSTANT_FALSE if iw.len() == 3 => {
                    self.first_const_idx = self.first_const_idx.min(idx);
                    self.type_of.insert(iw[2], iw[1]);
                    self.const_bool.insert(iw[2], false);
                    self.false_id = iw[2];
                }
                OP_CONSTANT if iw.len() >= 4 => {
                    self.first_const_idx = self.first_const_idx.min(idx);
                    let (ty, id) = (iw[1], iw[2]);
                    self.type_of.insert(id, ty);
                    if self.int_width.contains_key(&ty) {
                        let val = if iw.len() == 4 {
                            iw[3] as u64
                        } else {
                            (iw[3] as u64) | ((iw[4] as u64) << 32)
                        };
                        self.const_int.insert(id, (ty, val));
                        self.const_int_by_val.entry((ty, val)).or_insert(id);
                    } else if self.float_width.get(&ty) == Some(&32) && iw.len() == 4 {
                        self.const_f32.insert(id, iw[3]);
                        self.const_f32_by_bits.entry(iw[3]).or_insert(id);
                    }
                }
                OP_CONSTANT_NULL if iw.len() == 3 => {
                    self.first_const_idx = self.first_const_idx.min(idx);
                    let (ty, id) = (iw[1], iw[2]);
                    self.type_of.insert(id, ty);
                    if self.int_width.contains_key(&ty) {
                        self.const_int.insert(id, (ty, 0));
                        self.const_int_by_val.entry((ty, 0)).or_insert(id);
                    } else if self.float_width.get(&ty) == Some(&32) {
                        self.const_f32.insert(id, 0);
                        self.const_f32_by_bits.entry(0).or_insert(id);
                    } else if ty == self.bool_ty {
                        self.const_bool.insert(id, false);
                        if self.false_id == 0 {
                            self.false_id = id;
                        }
                    }
                }
                OP_CONSTANT_COMPOSITE | OP_UNDEF if iw.len() >= 3 => {
                    self.first_const_idx = self.first_const_idx.min(idx);
                    self.type_of.insert(iw[2], iw[1]);
                }
                OP_VARIABLE if iw.len() >= 4 => {
                    self.type_of.insert(iw[2], iw[1]);
                    self.var_ptr_ty.insert(iw[2], iw[1]);
                    self.var_sc.insert(iw[2], iw[3]);
                    if let Some(&elem) = self.ptr_elem.get(&iw[1])
                        && non_writable_structs.contains(&elem)
                    {
                        self.non_writable_vars.insert(iw[2]);
                    }
                }
                _ => {}
            }
        }
        for f in &self.funcs {
            let mut fid = 0u32;
            let mut ro = true;
            for iw in &f.header {
                let op = inst_op(iw);
                if op == OP_FUNCTION && iw.len() >= 3 {
                    fid = iw[2];
                } else if op == OP_FUNCTION_PARAMETER && iw.len() >= 3 {
                    self.type_of.insert(iw[2], iw[1]);
                }
            }
            for b in &f.blocks {
                for iw in &b.insts {
                    let op = inst_op(iw);
                    if matches!(op, OP_KILL | OP_DEMOTE_TO_HELPER) {
                        self.has_demote_or_kill = true;
                    }
                    if op == OP_VARIABLE && iw.len() >= 4 {
                        self.type_of.insert(iw[2], iw[1]);
                        self.var_ptr_ty.insert(iw[2], iw[1]);
                        self.var_sc.insert(iw[2], iw[3]);
                    } else if let Some(d) = def_id(iw)
                        && matches!(victory_spirv::opt::defined_id_index(op as u16), Some(Some(1)))
                        && iw.len() >= 3
                    {
                        self.type_of.insert(d, iw[1]);
                    }
                    let writes_global = matches!(op, OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_IMAGE_WRITE | OP_FUNCTION_CALL)
                        || is_atomic_op(op)
                        || (op == OP_STORE
                            && iw.len() >= 2
                            && !matches!(
                                self.type_of
                                    .get(&iw[1])
                                    .and_then(|t| self.ptr_sc.get(t))
                                    .copied()
                                    .or_else(|| self.var_sc.get(&iw[1]).copied()),
                                Some(SC_FUNCTION | SC_PRIVATE)
                            ));
                    if writes_global {
                        ro = false;
                    }
                }
            }
            if ro && fid != 0 {
                self.readonly_fns.insert(fid);
            }
        }
    }

    pub(super) fn ensure_int_const(&mut self, ty: u32, val: u64) -> Option<u32> {
        let w = *self.int_width.get(&ty)?;
        let masked = if w == 32 { (val as u32) as u64 } else if w == 64 { val } else { return None };
        if let Some(&id) = self.const_int_by_val.get(&(ty, masked)) {
            return Some(id);
        }
        let id = self.header[3];
        self.header[3] += 1;
        let inst = if w == 32 {
            enc(OP_CONSTANT, &[ty, id, masked as u32])
        } else {
            enc(OP_CONSTANT, &[ty, id, masked as u32, (masked >> 32) as u32])
        };
        let pos = self.preamble.len();
        self.preamble.insert(pos, inst);
        self.type_of.insert(id, ty);
        self.const_int.insert(id, (ty, masked));
        self.const_int_by_val.insert((ty, masked), id);
        Some(id)
    }

    pub(super) fn ensure_f32_const(&mut self, bits: u32) -> Option<u32> {
        if let Some(&id) = self.const_f32_by_bits.get(&bits) {
            return Some(id);
        }
        let ty = self.f32_ty;
        if ty == 0 {
            return None;
        }
        let id = self.header[3];
        self.header[3] += 1;
        let pos = self.preamble.len();
        self.preamble.insert(pos, enc(OP_CONSTANT, &[ty, id, bits]));
        self.type_of.insert(id, ty);
        self.const_f32.insert(id, bits);
        self.const_f32_by_bits.insert(bits, id);
        Some(id)
    }

    pub(super) fn ensure_bool_const(&mut self, val: bool) -> Option<u32> {
        let slot = if val { self.true_id } else { self.false_id };
        if slot != 0 {
            return Some(slot);
        }
        let ty = self.bool_ty;
        if ty == 0 {
            return None;
        }
        let id = self.header[3];
        self.header[3] += 1;
        let op = if val { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE };
        let pos = self.preamble.len();
        self.preamble.insert(pos, enc(op, &[ty, id]));
        self.type_of.insert(id, ty);
        self.const_bool.insert(id, val);
        if val { self.true_id = id } else { self.false_id = id }
        Some(id)
    }

    /// Returns `true` if `ptr` points to immutable memory (`UniformConstant`, `Input` builtin,
    /// or `NonWritable StorageBuffer` member).
    pub(super) fn is_immutable_ptr(&self, ptr: u32, ac_map: &HashMap<u32, (u32, Vec<u32>)>) -> bool {
        if let Some(&sc) = self.var_sc.get(&ptr) {
            if sc == SC_UNIFORM_CONSTANT {
                return true;
            }
            if sc == SC_INPUT
                && self.builtin_vars.get(&ptr).is_some_and(|&b| {
                    b == BuiltIn::LocalInvocationIndex as u32
                        || b == BuiltIn::LocalInvocationId as u32
                        || b == BuiltIn::WorkgroupId as u32
                        || b == BuiltIn::SubgroupLocalInvocationId as u32
                        || b == BuiltIn::NumWorkgroups as u32
                        || b == BuiltIn::GlobalInvocationId as u32
                })
            {
                return true;
            }
            if sc == SC_STORAGE_BUFFER && self.non_writable_vars.contains(&ptr) {
                return true;
            }
            return false;
        }
        let Some((base, idxs)) = ac_map.get(&ptr) else { return false };
        match self.var_sc.get(base).copied() {
            Some(SC_UNIFORM_CONSTANT) => true,
            Some(SC_STORAGE_BUFFER) => {
                if self.non_writable_vars.contains(base) {
                    return true;
                }
                let Some(&pty) = self.var_ptr_ty.get(base) else { return false };
                let Some(&sty) = self.ptr_elem.get(&pty) else { return false };
                let Some(&idx0) = idxs.first() else { return false };
                let Some(&(_, m)) = self.const_int.get(&idx0) else { return false };
                self.non_writable_members.contains(&(sty, m as u32))
            }
            _ => false,
        }
    }

    pub(super) fn is_psb_ptr(&self, ptr: u32, ac_map: &HashMap<u32, (u32, Vec<u32>)>) -> bool {
        if let Some(&ty) = self.type_of.get(&ptr)
            && self.ptr_sc.get(&ty) == Some(&SC_PSB)
        {
            return true;
        }
        if let Some((base, _)) = ac_map.get(&ptr)
            && let Some(&ty) = self.type_of.get(base)
            && self.ptr_sc.get(&ty) == Some(&SC_PSB)
        {
            return true;
        }
        false
    }

    /// Serializes the module to SPIR-V bytes, pruning any dangling `OpDecorate*` /
    /// `OpName` / `OpMemberName` targeting IDs no longer defined in the module.
    pub(super) fn finish(self) -> Vec<u32> {
        let mut defined: HashSet<u32> = HashSet::default();
        for iw in &self.preamble {
            let op = inst_op(iw);
            if matches!(op, OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING | OP_NAME | OP_MEMBER_NAME) {
                continue;
            }
            if let Some(d) = def_id(iw) {
                defined.insert(d);
            } else if matches!(op, 11 | 19..=39) && iw.len() >= 2 {
                // OpExtInstImport and OpType* define result ID at operand 0 (iw[1]).
                defined.insert(iw[1]);
            }
        }
        for f in &self.funcs {
            for iw in &f.header {
                if let Some(d) = def_id(iw) {
                    defined.insert(d);
                }
            }
            for b in &f.blocks {
                defined.insert(b.label);
                for iw in &b.insts {
                    if let Some(d) = def_id(iw) {
                        defined.insert(d);
                    }
                }
            }
        }
        let mut words = Vec::with_capacity(64 + self.preamble.len() * 4);
        words.extend_from_slice(&self.header);
        // Track emitted NoContraction decorations to avoid duplicates after transfer.
        let mut emitted_nc: HashSet<u32> = HashSet::default();
        let mut nc_targets: Vec<u32> = Vec::new();
        for iw in &self.preamble {
            let op = inst_op(iw);
            match op {
                OP_NAME | OP_MEMBER_NAME | OP_DECORATE_ID | OP_DECORATE_STRING
                    if iw.len() >= 2 && !defined.contains(&iw[1]) =>
                {
                    continue;
                }
                OP_DECORATE if iw.len() >= 3 => {
                    if !defined.contains(&iw[1]) {
                        continue;
                    }
                    if iw[2] == DEC_NO_CONTRACTION {
                        emitted_nc.insert(iw[1]);
                    }
                }
                _ => {}
            }
            words.extend_from_slice(iw);
        }
        for &id in &self.no_contraction {
            if defined.contains(&id) && emitted_nc.insert(id) {
                nc_targets.push(id);
            }
        }
        if !nc_targets.is_empty() {
            nc_targets.sort_unstable();
            // Insert newly transferred NoContraction decorations right before first OpType*/OpVariable/etc.
            let insert_at = find_decorate_insert_pos(&words);
            let mut extra = Vec::with_capacity(nc_targets.len() * 3);
            for id in nc_targets {
                extra.extend_from_slice(&enc(OP_DECORATE, &[id, DEC_NO_CONTRACTION]));
            }
            words.splice(insert_at..insert_at, extra);
        }
        for f in &self.funcs {
            for iw in &f.header {
                words.extend_from_slice(iw);
            }
            for b in &f.blocks {
                words.extend_from_slice(&enc(OP_LABEL, &[b.label]));
                for iw in &b.insts {
                    words.extend_from_slice(iw);
                }
            }
            words.extend_from_slice(&enc(OP_FUNCTION_END, &[]));
        }
        words
    }
}

pub(super) fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn find_decorate_insert_pos(words: &[u32]) -> usize {
    let mut at = 5usize;
    let mut last_dec_end = 5usize;
    while at < words.len() {
        let wc = (words[at] >> 16) as usize;
        let op = words[at] & 0xffff;
        if wc == 0 || at + wc > words.len() {
            break;
        }
        if matches!(op, OP_DECORATE | OP_MEMBER_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING) {
            last_dec_end = at + wc;
        } else if last_dec_end > 5 || matches!(op, 19..=33 | OP_FUNCTION) {
            return if last_dec_end > 5 { last_dec_end } else { at };
        }
        at += wc;
    }
    last_dec_end
}

fn decode_string(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}
