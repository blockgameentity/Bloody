//! SPIR-V IR representation, module parse/encode, `Ctx` scanner, and CFG helpers
//! for [`super::wave_split_v3`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::opt::defined_id_index;

pub(super) const OP_EXT_INST_IMPORT: u32 = 11;
pub(super) const OP_EXT_INST: u32 = 12;
pub(super) const OP_ENTRY_POINT: u32 = 15;
pub(super) const OP_TYPE_BOOL: u32 = 20;
pub(super) const OP_TYPE_INT: u32 = 21;
pub(super) const OP_TYPE_ARRAY: u32 = 28;
pub(super) const OP_TYPE_POINTER: u32 = 32;
pub(super) const OP_CONSTANT_TRUE: u32 = 41;
pub(super) const OP_CONSTANT: u32 = 43;
pub(super) const OP_FUNCTION: u32 = 54;
pub(super) const OP_FUNCTION_END: u32 = 56;
pub(super) const OP_FUNCTION_CALL: u32 = 57;
pub(super) const OP_VARIABLE: u32 = 59;
pub(super) const OP_LOAD: u32 = 61;
pub(super) const OP_STORE: u32 = 62;
pub(super) const OP_ACCESS_CHAIN: u32 = 65;
pub(super) const OP_DECORATE: u32 = 71;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = 81;
pub(super) const OP_COPY_OBJECT: u32 = 83;
pub(super) const OP_IMAGE_WRITE: u32 = 99;
pub(super) const OP_BITCAST: u32 = 124;
pub(super) const OP_IADD: u32 = 128;
pub(super) const OP_ISUB: u32 = 130;
pub(super) const OP_IMUL: u32 = 132;
pub(super) const OP_LOGICAL_OR: u32 = 166;
pub(super) const OP_LOGICAL_AND: u32 = 167;
pub(super) const OP_LOGICAL_NOT: u32 = 168;
pub(super) const OP_SELECT: u32 = 169;
pub(super) const OP_IEQUAL: u32 = 170;
pub(super) const OP_INOT_EQUAL: u32 = 171;
pub(super) const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
pub(super) const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
pub(super) const OP_BITWISE_OR: u32 = 197;
pub(super) const OP_BITWISE_XOR: u32 = 198;
pub(super) const OP_BITWISE_AND: u32 = 199;
pub(super) const OP_NOT: u32 = 200;
pub(super) const OP_BITFIELD_UEXTRACT: u32 = 203;
pub(super) const OP_CONTROL_BARRIER: u32 = 224;
pub(super) const OP_MEMORY_BARRIER: u32 = 225;
pub(super) const OP_ATOMIC_EXCHANGE: u32 = 229;
pub(super) const OP_ATOMIC_END: u32 = 242;
pub(super) const OP_PHI: u32 = 245;
pub(super) const OP_LOOP_MERGE: u32 = 246;
pub(super) const OP_SELECTION_MERGE: u32 = 247;
pub(super) const OP_LABEL: u32 = 248;
pub(super) const OP_BRANCH: u32 = 249;
pub(super) const OP_BRANCH_CONDITIONAL: u32 = 250;
pub(super) const OP_SWITCH: u32 = 251;
pub(super) const OP_KILL: u32 = 252;
pub(super) const OP_RETURN: u32 = 253;
pub(super) const OP_RETURN_VALUE: u32 = 254;
pub(super) const OP_UNREACHABLE: u32 = 255;
pub(super) const OP_GROUP_BALLOT: u32 = 339;
pub(super) const OP_TERMINATE_INVOCATION: u32 = 4416;
pub(super) const OP_DEMOTE_TO_HELPER: u32 = 5380;

pub(super) const SC_WORKGROUP: u32 = 4;
pub(super) const SC_FUNCTION: u32 = 7;
pub(super) const DECORATION_BUILTIN: u32 = 11;
pub(super) const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
pub(super) const BARRIER_SEM_ACQREL_WG: u32 = 0x108;
pub(super) const GLSL_FIND_ILSB: u32 = 73;

/// One decoded SPIR-V instruction.
#[derive(Clone, Debug)]
pub(super) struct Inst {
    pub(super) op: u32,
    pub(super) ops: Vec<u32>,
}

impl Inst {
    pub(super) fn def(&self) -> Option<u32> {
        match defined_id_index(self.op as u16) {
            Some(Some(idx)) => self.ops.get(idx).copied(),
            _ => None,
        }
    }

    pub(super) fn res_type(&self) -> Option<u32> {
        match defined_id_index(self.op as u16) {
            Some(Some(1)) => self.ops.first().copied(),
            _ => None,
        }
    }

    pub(super) fn value_operands(&self) -> &[u32] {
        if self.op == OP_STORE {
            return &self.ops;
        }
        let skip = match defined_id_index(self.op as u16) {
            Some(Some(idx)) => idx + 1,
            _ => 0,
        };
        if self.op == OP_EXT_INST {
            return self.ops.get(4..).unwrap_or(&[]);
        }
        self.ops.get(skip..).unwrap_or(&[])
    }

    pub(super) fn push_words(&self, out: &mut Vec<u32>) {
        out.push((((self.ops.len() + 1) as u32) << 16) | (self.op & 0xffff));
        out.extend_from_slice(&self.ops);
    }
}

pub(super) fn parse_module(bytes: &[u8]) -> Option<([u32; 5], Vec<Inst>)> {
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    if words[0] != victory_spirv::MAGIC {
        return None;
    }
    let header = [words[0], words[1], words[2], words[3], words[4]];
    let mut insts = Vec::with_capacity(words.len() / 4);
    let mut at = 5;
    while at < words.len() {
        let wc = (words[at] >> 16) as usize;
        if wc == 0 || at + wc > words.len() {
            return None;
        }
        insts.push(Inst { op: words[at] & 0xffff, ops: words[at + 1..at + wc].to_vec() });
        at += wc;
    }
    Some((header, insts))
}

pub(super) fn encode_module(mut header: [u32; 5], insts: &[Inst], bound: u32) -> Vec<u8> {
    header[3] = bound;
    let mut words = Vec::with_capacity(insts.len() * 4 + 5);
    words.extend_from_slice(&header);
    for inst in insts {
        inst.push_words(&mut words);
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn decode_str(words: &[u32]) -> String {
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

pub(super) fn is_subgroup_op(op: u32) -> bool {
    matches!(op, 333..=366)
}

pub(super) fn is_pure_no_subgroup(op: u32) -> bool {
    matches!(
        op,
        OP_EXT_INST
            | OP_COMPOSITE_EXTRACT
            | OP_COPY_OBJECT
            | OP_BITCAST
            | OP_IADD
            | OP_ISUB
            | OP_IMUL
            | OP_LOGICAL_OR
            | OP_LOGICAL_AND
            | OP_LOGICAL_NOT
            | OP_SELECT
            | OP_IEQUAL
            | OP_INOT_EQUAL
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_SHIFT_LEFT_LOGICAL
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_BITWISE_AND
            | OP_NOT
            | OP_BITFIELD_UEXTRACT
            | 129
            | 131
            | 133..=165
            | 172..=195
            | 201..=205
    )
}

pub(super) fn is_pure_hoistable(op: u32) -> bool {
    is_pure_no_subgroup(op) || is_subgroup_op(op)
}

pub(super) fn is_side_effect_hazard(inst: &Inst, fn_vars: &HashSet<u32>, wg_acs: &HashMap<u32, u32>) -> bool {
    match inst.op {
        OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_FUNCTION_CALL | OP_IMAGE_WRITE => true,
        OP_ATOMIC_EXCHANGE..=OP_ATOMIC_END => true,
        OP_STORE if !inst.ops.is_empty() => !fn_vars.contains(&inst.ops[0]) && !wg_acs.contains_key(&inst.ops[0]),
        _ => false,
    }
}

pub(super) struct Ctx {
    pub(super) bound: u32,
    pub(super) bool_ty: u32,
    pub(super) u32_ty: u32,
    pub(super) i32_ty: u32,
    pub(super) glsl_ext: u32,
    pub(super) ptr_wg_u32: u32,
    pub(super) ptr_fn_u32: u32,
    pub(super) local_idx_var: u32,
    pub(super) wg_array: u32,
    pub(super) bank_size: u32,
    u32_consts: HashMap<u32, u32>,
    pub(super) const_u32: HashMap<u32, u32>,
    pub(super) const_i32: HashMap<u32, i32>,
    pub(super) const_true: HashSet<u32>,
    pub(super) fn_vars: HashSet<u32>,
    pub(super) wg_vars: HashSet<u32>,
    pub(super) new_decls: Vec<Inst>,
}

impl Ctx {
    pub(super) fn next_id(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }

    pub(super) fn u32_const(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            return id;
        }
        let id = self.next_id();
        self.new_decls.push(Inst { op: OP_CONSTANT, ops: vec![self.u32_ty, id, val] });
        self.u32_consts.insert(val, id);
        self.const_u32.insert(id, val);
        id
    }

    pub(super) fn emit(&mut self, op: u32, ty: u32, args: &[u32]) -> (u32, Inst) {
        let id = self.next_id();
        let mut ops = Vec::with_capacity(args.len() + 2);
        ops.push(ty);
        ops.push(id);
        ops.extend_from_slice(args);
        (id, Inst { op, ops })
    }

    pub(super) fn is_wg_barrier(&self, i: &Inst) -> bool {
        i.op == OP_CONTROL_BARRIER
            && i.ops.len() == 3
            && self.const_u32.get(&i.ops[0]) == Some(&2)
            && self.const_u32.get(&i.ops[1]) == Some(&2)
            && self.const_u32.get(&i.ops[2]) == Some(&BARRIER_SEM_ACQREL_WG)
    }

    pub(super) fn barrier_subsumes(&self, a: &Inst, b: &Inst) -> bool {
        if a.op != OP_CONTROL_BARRIER || b.op != OP_CONTROL_BARRIER || a.ops.len() != 3 || b.ops.len() != 3 {
            return false;
        }
        let (Some(&ea), Some(&eb)) = (self.const_u32.get(&a.ops[0]), self.const_u32.get(&b.ops[0])) else {
            return false;
        };
        let (Some(&ma), Some(&mb)) = (self.const_u32.get(&a.ops[1]), self.const_u32.get(&b.ops[1])) else {
            return false;
        };
        let (Some(&sa), Some(&sb)) = (self.const_u32.get(&a.ops[2]), self.const_u32.get(&b.ops[2])) else {
            return false;
        };
        ea <= eb && ma <= mb && (sa & sb) == sb
    }

    pub(super) fn is_li_load(&self, i: &Inst) -> bool {
        i.op == OP_LOAD && i.ops.len() >= 3 && i.ops[2] == self.local_idx_var
    }
}

pub(super) fn scan_ctx(insts: &[Inst], bound: u32) -> Result<Ctx, &'static str> {
    if insts.iter().any(|i| matches!(i.op, OP_DEMOTE_TO_HELPER | OP_KILL | OP_TERMINATE_INVOCATION)) {
        return Err("has kill/demote/terminate");
    }
    let (mut bool_ty, mut u32_ty, mut i32_ty, mut glsl_ext) = (0, 0, 0, 0);
    let (mut ptr_wg_u32, mut ptr_fn_u32, mut local_idx_var) = (0, 0, 0);
    let mut ptr_sc: HashMap<u32, (u32, u32)> = HashMap::default();
    let mut arr_types: HashMap<u32, (u32, u32)> = HashMap::default();
    let (mut u32_consts, mut const_u32, mut const_i32) = (HashMap::default(), HashMap::default(), HashMap::default());
    let mut const_true = HashSet::default();
    let mut wg_list = Vec::new();
    let mut builtins: HashMap<u32, u32> = HashMap::default();
    let mut fn_vars = HashSet::default();
    let mut wg_vars = HashSet::default();
    for i in insts {
        match i.op {
            OP_EXT_INST_IMPORT if i.ops.len() >= 2 && decode_str(&i.ops[1..]) == "GLSL.std.450" => glsl_ext = i.ops[0],
            OP_TYPE_BOOL if i.ops.len() == 1 => bool_ty = i.ops[0],
            OP_TYPE_INT if i.ops.len() == 3 && i.ops[1] == 32 => {
                if i.ops[2] == 0 {
                    u32_ty = i.ops[0];
                } else {
                    i32_ty = i.ops[0];
                }
            }
            OP_TYPE_ARRAY if i.ops.len() == 3 => {
                arr_types.insert(i.ops[0], (i.ops[1], i.ops[2]));
            }
            OP_TYPE_POINTER if i.ops.len() == 3 => {
                ptr_sc.insert(i.ops[0], (i.ops[1], i.ops[2]));
            }
            OP_CONSTANT_TRUE if i.ops.len() == 2 => {
                const_true.insert(i.ops[1]);
            }
            OP_CONSTANT if i.ops.len() == 3 => {
                if i.ops[0] == u32_ty && u32_ty != 0 {
                    u32_consts.insert(i.ops[2], i.ops[1]);
                    const_u32.insert(i.ops[1], i.ops[2]);
                } else if i.ops[0] == i32_ty && i32_ty != 0 {
                    const_i32.insert(i.ops[1], i.ops[2] as i32);
                }
            }
            OP_DECORATE if i.ops.len() >= 3 && i.ops[1] == DECORATION_BUILTIN => {
                builtins.insert(i.ops[0], i.ops[2]);
            }
            OP_VARIABLE if i.ops.len() >= 3 => {
                if i.ops[2] == SC_WORKGROUP {
                    wg_list.push((i.ops[0], i.ops[1]));
                    wg_vars.insert(i.ops[1]);
                } else if i.ops[2] == SC_FUNCTION {
                    fn_vars.insert(i.ops[1]);
                }
                if builtins.get(&i.ops[1]) == Some(&BUILTIN_LOCAL_INVOCATION_INDEX) {
                    local_idx_var = i.ops[1];
                }
            }
            _ => {}
        }
    }
    if u32_ty == 0 || bool_ty == 0 || i32_ty == 0 || local_idx_var == 0 || glsl_ext == 0 {
        return Err("missing core type/builtin/glsl");
    }
    for (&pid, &(sc, ty)) in &ptr_sc {
        if sc == SC_WORKGROUP && ty == u32_ty && ptr_wg_u32 == 0 {
            ptr_wg_u32 = pid;
        }
        if sc == SC_FUNCTION && ty == u32_ty && ptr_fn_u32 == 0 {
            ptr_fn_u32 = pid;
        }
    }
    let mut ac_uses: HashMap<u32, usize> = HashMap::default();
    for i in insts {
        if i.op == OP_ACCESS_CHAIN && i.ops.len() >= 4 {
            *ac_uses.entry(i.ops[2]).or_default() += 1;
        }
    }
    let Some((wg_array, bank_size)) = wg_list
        .into_iter()
        .filter_map(|(pty, vid)| {
            let &(sc, aty) = ptr_sc.get(&pty)?;
            if sc != SC_WORKGROUP {
                return None;
            }
            let &(elem, len_id) = arr_types.get(&aty)?;
            if elem != u32_ty {
                return None;
            }
            let len = *const_u32.get(&len_id)?;
            let bank = len / 2;
            (len % 2 == 0 && bank >= 64 && bank.is_power_of_two() && bank <= 1024)
                .then_some((vid, bank, ac_uses.get(&vid).copied().unwrap_or(0)))
        })
        .max_by_key(|&(_, _, uses)| uses)
        .map(|(v, b, _)| (v, b))
    else {
        return Err("no lane_exact wg_array");
    };
    if ptr_wg_u32 == 0 || ptr_fn_u32 == 0 {
        return Err("missing ptr_wg_u32/ptr_fn_u32");
    }
    Ok(Ctx {
        bound, bool_ty, u32_ty, i32_ty, glsl_ext, ptr_wg_u32, ptr_fn_u32,
        local_idx_var, wg_array, bank_size,
        u32_consts, const_u32, const_i32, const_true, fn_vars, wg_vars,
        new_decls: Vec::new(),
    })
}

pub(super) fn selection_merge_target(block: &[Inst]) -> Option<u32> {
    if block.len() >= 2 && block[block.len() - 2].op == OP_SELECTION_MERGE {
        block[block.len() - 2].ops.first().copied()
    } else {
        None
    }
}

pub(super) fn block_succs(blocks: &[Vec<Inst>], lbl_to_idx: &HashMap<u32, usize>) -> Vec<Vec<usize>> {
    blocks
        .iter()
        .map(|b| {
            let mut s = Vec::new();
            if let Some(t) = b.last() {
                match t.op {
                    OP_BRANCH if !t.ops.is_empty() => {
                        if let Some(&i) = lbl_to_idx.get(&t.ops[0]) {
                            s.push(i);
                        }
                    }
                    OP_BRANCH_CONDITIONAL if t.ops.len() >= 3 => {
                        if let Some(&i) = lbl_to_idx.get(&t.ops[1]) {
                            s.push(i);
                        }
                        if let Some(&i) = lbl_to_idx.get(&t.ops[2]) {
                            s.push(i);
                        }
                    }
                    OP_SWITCH if t.ops.len() >= 2 => {
                        if let Some(&i) = lbl_to_idx.get(&t.ops[1]) {
                            s.push(i);
                        }
                        for p in t.ops[2..].chunks(2) {
                            if let Some(&l) = p.get(1)
                                && let Some(&i) = lbl_to_idx.get(&l)
                            {
                                s.push(i);
                            }
                        }
                    }
                    _ => {}
                }
            }
            s.sort_unstable();
            s.dedup();
            s
        })
        .collect()
}
