//! `ModIr` parser, type/decoration metadata, and `finish()` annotation pruning
//! for [`super::tail_slim`].

use victory_spirv::det::{HashMap, HashSet};

use super::{
    DEC_NON_WRITABLE, DEC_NO_CONTRACTION, FnBlock, FnIr, OP_CONSTANT, OP_CONSTANT_COMPOSITE,
    OP_CONSTANT_FALSE, OP_CONSTANT_NULL, OP_CONSTANT_TRUE, OP_DECORATE, OP_EXT_INST_IMPORT,
    OP_FUNCTION, OP_FUNCTION_END, OP_FUNCTION_PARAMETER, OP_LABEL, OP_MEMBER_DECORATE,
    OP_TYPE_BOOL, OP_TYPE_FLOAT, OP_TYPE_INT, OP_TYPE_POINTER, OP_TYPE_VECTOR, OP_UNDEF,
    OP_VARIABLE, SC_STORAGE_BUFFER, SC_UNIFORM_CONSTANT, SPIRV_MAGIC, def_id_of, enc, inst_op,
    is_id_annotation,
};

pub(in super::super) struct ModIr {
    pub(in super::super) header: [u32; 5],
    pub(in super::super) preamble: Vec<Vec<u32>>,
    pub(in super::super) funcs: Vec<FnIr>,
    pub(in super::super) glsl_ext: u32,
    pub(in super::super) int_width: HashMap<u32, u32>,
    #[allow(dead_code)]
    pub(in super::super) vec_info: HashMap<u32, (u32, u32)>,
    pub(in super::super) ptr_sc: HashMap<u32, (u32, u32)>,
    pub(in super::super) struct_nonwritable: HashSet<u32>,
    pub(in super::super) member_nonwritable: HashSet<(u32, u32)>,
    pub(in super::super) var_sc: HashMap<u32, u32>,
    pub(in super::super) var_nonwritable: HashSet<u32>,
    pub(in super::super) type_of: HashMap<u32, u32>,
    pub(in super::super) const_u64: HashMap<u32, u64>,
    pub(in super::super) const_bool: HashMap<u32, bool>,
    pub(in super::super) bool_ty: Option<u32>,
    pub(in super::super) no_contraction: HashSet<u32>,
    pub(in super::super) orig_fn_defs: HashSet<u32>,
}

impl ModIr {
    pub(in super::super) fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
            return None;
        }
        let nwords = bytes.len() / 4;
        let mut w = Vec::with_capacity(nwords);
        for chunk in bytes.as_chunks::<4>().0 {
            w.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        if w[0] != SPIRV_MAGIC {
            return None;
        }
        let header = [w[0], w[1], w[2], w[3], w[4]];
        let mut preamble = Vec::new();
        let mut funcs = Vec::new();
        let mut i = 5usize;
        while i < nwords {
            let wc = (w[i] >> 16) as usize;
            if wc == 0 || i + wc > nwords {
                return None;
            }
            let op = w[i] & 0xffff;
            if op == OP_FUNCTION {
                break;
            }
            preamble.push(w[i..i + wc].to_vec());
            i += wc;
        }
        while i < nwords {
            let wc = (w[i] >> 16) as usize;
            if wc == 0 || i + wc > nwords {
                return None;
            }
            if (w[i] & 0xffff) != OP_FUNCTION {
                break;
            }
            let mut fn_header = vec![w[i..i + wc].to_vec()];
            i += wc;
            let mut blocks: Vec<FnBlock> = Vec::new();
            let mut cur_blk: Option<FnBlock> = None;
            while i < nwords {
                let wc = (w[i] >> 16) as usize;
                if wc == 0 || i + wc > nwords {
                    return None;
                }
                let op = w[i] & 0xffff;
                let ins = w[i..i + wc].to_vec();
                i += wc;
                if op == OP_FUNCTION_END {
                    if let Some(b) = cur_blk.take() {
                        blocks.push(b);
                    }
                    break;
                } else if op == OP_LABEL {
                    if let Some(b) = cur_blk.take() {
                        blocks.push(b);
                    }
                    cur_blk = Some(FnBlock { label: ins[1], insts: Vec::new() });
                } else if let Some(b) = cur_blk.as_mut() {
                    b.insts.push(ins);
                } else {
                    fn_header.push(ins);
                }
            }
            funcs.push(FnIr { header: fn_header, blocks });
        }

        let mut glsl_ext = 0u32;
        let mut int_width = HashMap::default();
        let mut vec_info = HashMap::default();
        let mut ptr_sc = HashMap::default();
        let mut struct_nonwritable = HashSet::default();
        let mut member_nonwritable = HashSet::default();
        let mut var_sc = HashMap::default();
        let mut var_nonwritable = HashSet::default();
        let mut type_of = HashMap::default();
        let mut const_u64 = HashMap::default();
        let mut const_bool = HashMap::default();
        let mut bool_ty = None;
        let mut no_contraction = HashSet::default();

        for ins in &preamble {
            match inst_op(ins) {
                OP_EXT_INST_IMPORT if ins.len() >= 3 => {
                    let s = read_cstr(&ins[2..]);
                    if s == "GLSL.std.450" {
                        glsl_ext = ins[1];
                    }
                }
                OP_TYPE_BOOL if ins.len() == 2 => {
                    bool_ty = Some(ins[1]);
                }
                OP_TYPE_INT if ins.len() == 4 => {
                    int_width.insert(ins[1], ins[2]);
                }
                OP_TYPE_VECTOR if ins.len() == 4 => {
                    vec_info.insert(ins[1], (ins[2], ins[3]));
                }
                OP_TYPE_POINTER if ins.len() == 4 => {
                    ptr_sc.insert(ins[1], (ins[2], ins[3]));
                }
                OP_DECORATE if ins.len() >= 3 => {
                    if ins[2] == DEC_NO_CONTRACTION {
                        no_contraction.insert(ins[1]);
                    } else if ins[2] == DEC_NON_WRITABLE {
                        struct_nonwritable.insert(ins[1]);
                        var_nonwritable.insert(ins[1]);
                    }
                }
                OP_MEMBER_DECORATE if ins.len() >= 4 && ins[3] == DEC_NON_WRITABLE => {
                    member_nonwritable.insert((ins[1], ins[2]));
                }
                OP_VARIABLE if ins.len() >= 4 => {
                    var_sc.insert(ins[2], ins[3]);
                    type_of.insert(ins[2], ins[1]);
                }
                OP_CONSTANT_TRUE if ins.len() == 3 => {
                    type_of.insert(ins[2], ins[1]);
                    const_bool.insert(ins[2], true);
                }
                OP_CONSTANT_FALSE if ins.len() == 3 => {
                    type_of.insert(ins[2], ins[1]);
                    const_bool.insert(ins[2], false);
                }
                OP_CONSTANT if ins.len() >= 4 => {
                    type_of.insert(ins[2], ins[1]);
                    if let Some(&bw) = int_width.get(&ins[1]) {
                        let v = if bw == 64 && ins.len() >= 5 {
                            (ins[3] as u64) | ((ins[4] as u64) << 32)
                        } else if bw <= 32 {
                            ins[3] as u64
                        } else {
                            continue;
                        };
                        const_u64.insert(ins[2], v);
                    }
                }
                OP_CONSTANT_NULL if ins.len() == 3 => {
                    type_of.insert(ins[2], ins[1]);
                    if int_width.contains_key(&ins[1]) {
                        const_u64.insert(ins[2], 0);
                    } else if Some(ins[1]) == bool_ty {
                        const_bool.insert(ins[2], false);
                    }
                }
                OP_CONSTANT_COMPOSITE | OP_UNDEF if ins.len() >= 3 => {
                    type_of.insert(ins[2], ins[1]);
                }
                _ => {}
            }
        }

        let mut orig_fn_defs = HashSet::default();
        for f in &funcs {
            for ins in &f.header {
                if inst_op(ins) == OP_FUNCTION_PARAMETER && ins.len() == 3 {
                    type_of.insert(ins[2], ins[1]);
                    orig_fn_defs.insert(ins[2]);
                }
            }
            for b in &f.blocks {
                orig_fn_defs.insert(b.label);
                for ins in &b.insts {
                    if let Some(d) = def_id_of(ins) {
                        orig_fn_defs.insert(d);
                        if ins.len() >= 3 && inst_op(ins) != OP_VARIABLE {
                            type_of.insert(d, ins[1]);
                        } else if inst_op(ins) == OP_VARIABLE && ins.len() >= 4 {
                            type_of.insert(d, ins[1]);
                            var_sc.insert(d, ins[3]);
                        }
                    }
                }
            }
        }

        Some(Self {
            header,
            preamble,
            funcs,
            glsl_ext,
            int_width,
            vec_info,
            ptr_sc,
            struct_nonwritable,
            member_nonwritable,
            var_sc,
            var_nonwritable,
            type_of,
            const_u64,
            const_bool,
            bool_ty,
            no_contraction,
            orig_fn_defs,
        })
    }

    pub(in super::super) fn promote_no_contraction(&mut self, from: u32, to: u32) {
        if self.no_contraction.contains(&from) && self.no_contraction.insert(to) {
            let pos = self
                .preamble
                .iter()
                .position(|i| inst_op(i) == OP_DECORATE)
                .unwrap_or_else(|| {
                    self.preamble
                        .iter()
                        .position(|i| matches!(inst_op(i), OP_TYPE_BOOL | OP_TYPE_INT | OP_TYPE_FLOAT))
                        .unwrap_or(self.preamble.len())
                });
            self.preamble.insert(pos, enc(OP_DECORATE, &[to, DEC_NO_CONTRACTION]));
        }
    }

    pub(in super::super) fn finish(&self) -> Vec<u8> {
        let mut live_fn_defs = HashSet::default();
        for f in &self.funcs {
            for ins in &f.header {
                if let Some(d) = def_id_of(ins) {
                    live_fn_defs.insert(d);
                }
            }
            for b in &f.blocks {
                live_fn_defs.insert(b.label);
                for ins in &b.insts {
                    if let Some(d) = def_id_of(ins) {
                        live_fn_defs.insert(d);
                    }
                }
            }
        }
        let mut words = Vec::with_capacity(self.header.len() + self.preamble.len() * 4);
        words.extend_from_slice(&self.header);
        for p in &self.preamble {
            if is_id_annotation(inst_op(p))
                && p.len() >= 2
                && self.orig_fn_defs.contains(&p[1])
                && !live_fn_defs.contains(&p[1])
            {
                continue;
            }
            words.extend_from_slice(p);
        }
        for f in &self.funcs {
            for ins in &f.header {
                words.extend_from_slice(ins);
            }
            for b in &f.blocks {
                words.extend_from_slice(&enc(OP_LABEL, &[b.label]));
                for ins in &b.insts {
                    words.extend_from_slice(ins);
                }
            }
            words.extend_from_slice(&enc(OP_FUNCTION_END, &[]));
        }
        let mut out = Vec::with_capacity(words.len() * 4);
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Returns true if `ptr` is provably immutable (`UniformConstant` or a
    /// `NonWritable` `StorageBuffer` variable/access chain).
    pub(in super::super) fn is_immutable_ptr(
        &self,
        ptr: u32,
        ac_base: &HashMap<u32, (u32, Vec<u32>)>,
    ) -> bool {
        let mut cur = ptr;
        let mut steps = 0usize;
        let mut first_idx = None;
        while let Some(&(base, ref idxs)) = ac_base.get(&cur) {
            if steps >= 16 {
                return false;
            }
            if !idxs.is_empty() {
                first_idx = self.const_u64.get(&idxs[0]).map(|&v| v as u32);
            }
            cur = base;
            steps += 1;
        }
        if self.var_sc.get(&cur) == Some(&SC_UNIFORM_CONSTANT) {
            return true;
        }
        if self.var_nonwritable.contains(&cur) {
            return true;
        }
        if self.var_sc.get(&cur) == Some(&SC_STORAGE_BUFFER)
            && let Some(&pty) = self.type_of.get(&cur)
            && let Some(&(_, sty)) = self.ptr_sc.get(&pty)
        {
            if self.struct_nonwritable.contains(&sty) {
                return true;
            }
            if let Some(fi) = first_idx
                && self.member_nonwritable.contains(&(sty, fi))
            {
                return true;
            }
        }
        false
    }
}

fn read_cstr(words: &[u32]) -> String {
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

