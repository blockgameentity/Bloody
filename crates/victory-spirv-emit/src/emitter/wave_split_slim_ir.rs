//! Parsing, module context, bank peeling, ballot classification, and CFG hoisting helpers
//! for [`super::wave_split_slim`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::opt::defined_id_index;

pub(super) const OP_ENTRY_POINT: u32 = 15;
pub(super) const OP_EXT_INST_IMPORT: u32 = 11;
pub(super) const OP_EXT_INST: u32 = 12;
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
pub(super) const OP_LOOP_MERGE: u32 = 246;
#[cfg(test)]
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
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return None;
    }
    let words: Vec<u32> = bytes
        .as_chunks::<4>().0.iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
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

pub(super) fn is_pure_hoistable(op: u32) -> bool {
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
            | OP_GROUP_BALLOT
            | 340..=366
            | 129 | 131 | 133..=165 | 172..=195 | 201..=205
    )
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
    let mut wg_vars = Vec::new();
    let mut builtins: HashMap<u32, u32> = HashMap::default();
    let mut fn_vars = HashSet::default();
    for i in insts {
        match i.op {
            OP_EXT_INST_IMPORT if i.ops.len() >= 2 && decode_str(&i.ops[1..]) == "GLSL.std.450" => glsl_ext = i.ops[0],
            OP_TYPE_BOOL if i.ops.len() == 1 => bool_ty = i.ops[0],
            OP_TYPE_INT if i.ops.len() == 3 && i.ops[1] == 32 => {
                if i.ops[2] == 0 { u32_ty = i.ops[0]; } else { i32_ty = i.ops[0]; }
            }
            OP_TYPE_ARRAY if i.ops.len() == 3 => { arr_types.insert(i.ops[0], (i.ops[1], i.ops[2])); }
            OP_TYPE_POINTER if i.ops.len() == 3 => { ptr_sc.insert(i.ops[0], (i.ops[1], i.ops[2])); }
            OP_CONSTANT_TRUE if i.ops.len() == 2 => { const_true.insert(i.ops[1]); }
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
                if i.ops[2] == SC_WORKGROUP { wg_vars.push((i.ops[0], i.ops[1])); }
                else if i.ops[2] == SC_FUNCTION { fn_vars.insert(i.ops[1]); }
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
        if sc == SC_WORKGROUP && ty == u32_ty && ptr_wg_u32 == 0 { ptr_wg_u32 = pid; }
        if sc == SC_FUNCTION && ty == u32_ty && ptr_fn_u32 == 0 { ptr_fn_u32 = pid; }
    }
    let Some((wg_array, bank_size)) = wg_vars.into_iter().find_map(|(pty, vid)| {
        let &(sc, aty) = ptr_sc.get(&pty)?;
        if sc != SC_WORKGROUP { return None; }
        let &(elem, len_id) = arr_types.get(&aty)?;
        if elem != u32_ty { return None; }
        let len = *const_u32.get(&len_id)?;
        let bank = len / 2;
        (len % 2 == 0 && bank >= 64 && bank % 64 == 0 && bank <= 1024).then_some((vid, bank))
    }) else { return Err("no lane_exact wg_array"); };
    if ptr_wg_u32 == 0 || ptr_fn_u32 == 0 { return Err("missing ptr_wg_u32/ptr_fn_u32"); }
    Ok(Ctx {
        bound, bool_ty, u32_ty, i32_ty, glsl_ext, ptr_wg_u32, ptr_fn_u32,
        local_idx_var, wg_array, bank_size,
        u32_consts, const_u32, const_i32, const_true, fn_vars,
        new_decls: Vec::new(),
    })
}

/// Peels a `lane_exact` bank offset `(x & 1) << log2(bank_size)`, `(x & 1) * bank_size`, `0`, or
/// `bank_size` from `idx`. Returns `(is_banked, lane_id)` (`None` = constant lane `0`).
pub(super) fn peel_bank(idx: u32, defs: &HashMap<u32, &Inst>, ctx: &Ctx) -> (bool, Option<u32>) {
    let shift = ctx.bank_size.trailing_zeros();
    let is_bank_off = |id: u32| -> bool {
        let Some(d) = defs.get(&id) else { return false };
        match d.op {
            OP_SHIFT_LEFT_LOGICAL if d.ops.len() == 4 => {
                ctx.const_u32.get(&d.ops[3]) == Some(&shift)
                    && defs.get(&d.ops[2]).is_some_and(|a| a.op == OP_BITWISE_AND && a.ops.len() == 4 && ctx.const_u32.get(&a.ops[3]) == Some(&1))
            }
            OP_IMUL if d.ops.len() == 4 => {
                let chk = |p, c| {
                    ctx.const_u32.get(&c) == Some(&ctx.bank_size)
                        && defs.get(&p).is_some_and(|x| x.op == OP_BITWISE_AND && x.ops.len() == 4 && ctx.const_u32.get(&x.ops[3]) == Some(&1))
                };
                chk(d.ops[2], d.ops[3]) || chk(d.ops[3], d.ops[2])
            }
            _ => false,
        }
    };
    if is_bank_off(idx) { return (true, None); }
    if let Some(d) = defs.get(&idx) && d.op == OP_IADD && d.ops.len() == 4 {
        let (a, b) = (d.ops[2], d.ops[3]);
        if is_bank_off(a) || ctx.const_u32.get(&a) == Some(&ctx.bank_size) || ctx.const_u32.get(&a) == Some(&0) {
            return (true, Some(b));
        }
        if is_bank_off(b) || ctx.const_u32.get(&b) == Some(&ctx.bank_size) || ctx.const_u32.get(&b) == Some(&0) {
            return (true, Some(a));
        }
    }
    fn is_bank0(id: u32, depth: u32, defs: &HashMap<u32, &Inst>, ctx: &Ctx) -> bool {
        if depth == 0 { return false; }
        let small_c = |x: u32| {
            ctx.const_u32.get(&x).is_some_and(|&c| c < ctx.bank_size)
                || ctx.const_i32.get(&x).is_some_and(|&c| c >= 0 && (c as u32) < ctx.bank_size)
        };
        if small_c(id) { return true; }
        let Some(d) = defs.get(&id) else { return false };
        if ctx.is_li_load(d) { return true; }
        match d.op {
            OP_SELECT if d.ops.len() == 5 => {
                is_bank0(d.ops[3], depth - 1, defs, ctx) && is_bank0(d.ops[4], depth - 1, defs, ctx)
            }
            OP_BITWISE_AND if d.ops.len() == 4 && (small_c(d.ops[2]) || small_c(d.ops[3])) => true,
            OP_BITWISE_XOR | OP_BITWISE_AND | OP_IADD if d.ops.len() == 4 => {
                let (a, b) = (d.ops[2], d.ops[3]);
                let a_ok = is_bank0(a, depth - 1, defs, ctx);
                let b_ok = is_bank0(b, depth - 1, defs, ctx);
                (a_ok && (b_ok || ctx.const_u32.contains_key(&b)))
                    || (b_ok && (a_ok || ctx.const_u32.contains_key(&a)))
            }
            _ => false,
        }
    }
    (is_bank0(idx, 6, defs, ctx), Some(idx))
}

#[derive(Clone, Debug)]
pub(super) enum BallotKind {
    None,
    Raw(u32),
    Ff1(u32),
}

pub(super) fn is_peer_lane(lane: Option<u32>, defs: &HashMap<u32, &Inst>, ctx: &Ctx) -> bool {
    let Some(id) = lane else { return false };
    let Some(d) = defs.get(&id) else { return false };
    if d.op != OP_BITWISE_XOR || d.ops.len() != 4 { return false; }
    let (a, b) = (d.ops[2], d.ops[3]);
    let is_li = |x: u32| defs.get(&x).is_some_and(|i| ctx.is_li_load(i));
    (is_li(a) && ctx.const_u32.get(&b) == Some(&32)) || (is_li(b) && ctx.const_u32.get(&a) == Some(&32))
}

pub(super) fn classify_ballot(val: u32, defs: &HashMap<u32, &Inst>, ctx: &Ctx) -> BallotKind {
    let Some(d) = defs.get(&val) else { return BallotKind::None };
    if d.op == OP_COMPOSITE_EXTRACT && d.ops.len() == 4 && d.ops[3] == 0
        && let Some(b) = defs.get(&d.ops[2])
        && b.op == OP_GROUP_BALLOT && b.ops.len() == 4 && ctx.const_u32.get(&b.ops[2]) == Some(&3)
    {
        return BallotKind::Raw(b.ops[3]);
    }
    let inner = if d.op == OP_BITCAST && d.ops.len() == 3 { d.ops[2] } else { val };
    let Some(sel1) = defs.get(&inner) else { return BallotKind::None };
    if sel1.op != OP_SELECT || sel1.ops.len() != 5 { return BallotKind::None; }
    if ctx.const_i32.get(&sel1.ops[3]) != Some(&-1) && ctx.const_u32.get(&sel1.ops[3]) != Some(&u32::MAX) {
        return BallotKind::None;
    }
    let Some(add_hi) = defs.get(&sel1.ops[4]) else { return BallotKind::None };
    if add_hi.op != OP_IADD || add_hi.ops.len() != 4 { return BallotKind::None; }
    let is_li_and_32 = defs.get(&add_hi.ops[3]).is_some_and(|x| {
        x.op == OP_BITWISE_AND && x.ops.len() == 4
            && defs.get(&x.ops[2]).is_some_and(|l| ctx.is_li_load(l))
            && ctx.const_u32.get(&x.ops[3]) == Some(&32)
    });
    if !is_li_and_32 { return BallotKind::None; }
    let Some(sel2) = defs.get(&add_hi.ops[2]) else { return BallotKind::None };
    if sel2.op != OP_SELECT || sel2.ops.len() != 5 { return BallotKind::None; }
    let Some(lsb_lo) = defs.get(&sel2.ops[4]) else { return BallotKind::None };
    if lsb_lo.op != OP_EXT_INST || lsb_lo.ops.len() != 5 || lsb_lo.ops[2] != ctx.glsl_ext || lsb_lo.ops[3] != GLSL_FIND_ILSB {
        return BallotKind::None;
    }
    let lo_id = match defs.get(&lsb_lo.ops[4]) {
        Some(bc) if bc.op == OP_BITCAST && bc.ops.len() == 3 => bc.ops[2],
        _ => lsb_lo.ops[4],
    };
    if let Some(ext) = defs.get(&lo_id)
        && ext.op == OP_COMPOSITE_EXTRACT && ext.ops.len() == 4 && ext.ops[3] == 0
        && let Some(b) = defs.get(&ext.ops[2])
        && b.op == OP_GROUP_BALLOT && b.ops.len() == 4 && ctx.const_u32.get(&b.ops[2]) == Some(&3)
    {
        return BallotKind::Ff1(b.ops[3]);
    }
    BallotKind::None
}

#[allow(clippy::too_many_arguments)] pub(super) fn collect_hoist_slice(
    roots: &[u32],
    blk_insts: &[&[Inst]],
    def_loc: &HashMap<u32, (usize, usize)>,
    ctx: &Ctx,
    dom_of_a: &[u64],
    a_blk: usize,
    a_bar_at: usize,
    forbidden: &HashSet<u32>,
) -> Option<Vec<(usize, usize)>> {
    let mut visited = HashSet::default();
    let mut need: Vec<u32> = roots.to_vec();
    let mut to_move: Vec<(usize, usize)> = Vec::new();
    while let Some(id) = need.pop() {
        if forbidden.contains(&id) { return None; }
        if !visited.insert(id) { continue; }
        let Some(&(b, k)) = def_loc.get(&id) else { continue };
        if (b == a_blk && k < a_bar_at) || (b != a_blk && super::cfg_graph::bit_is_set(dom_of_a, b)) {
            continue;
        }
        let inst = &blk_insts[b][k];
        if ctx.is_li_load(inst) || is_pure_hoistable(inst.op) {
            to_move.push((b, k));
            if to_move.len() > 48 { return None; }
            for &op in inst.value_operands() { need.push(op); }
        } else {
            return None;
        }
    }
    let move_set: HashSet<(usize, usize)> = to_move.iter().copied().collect();
    let mut ordered = Vec::with_capacity(to_move.len());
    let mut state: HashMap<(usize, usize), u8> = HashMap::default();
    fn visit(
        node: (usize, usize),
        blk_insts: &[&[Inst]],
        def_loc: &HashMap<u32, (usize, usize)>,
        move_set: &HashSet<(usize, usize)>,
        state: &mut HashMap<(usize, usize), u8>,
        ordered: &mut Vec<(usize, usize)>,
    ) -> bool {
        match state.get(&node).copied() {
            Some(2) => return true,
            Some(1) => return false,
            _ => {}
        }
        state.insert(node, 1);
        for &op in blk_insts[node.0][node.1].value_operands() {
            if let Some(&loc) = def_loc.get(&op) && move_set.contains(&loc)
                && !visit(loc, blk_insts, def_loc, move_set, state, ordered)
            {
                return false;
            }
        }
        state.insert(node, 2);
        ordered.push(node);
        true
    }
    for &n in &to_move {
        if !visit(n, blk_insts, def_loc, &move_set, &mut state, &mut ordered) { return None; }
    }
    Some(ordered)
}

pub(super) fn clean_diamond(
    a: usize,
    b: usize,
    succs: &[Vec<usize>],
    preds: &[Vec<usize>],
    blocks: &[Vec<Inst>],
    ctx: &Ctx,
) -> bool {
    if a == b || succs[a].is_empty() { return false; }
    let mut visited = HashSet::default();
    let mut stack = succs[a].clone();
    while let Some(x) = stack.pop() {
        if x == b { continue; }
        if x == a || !visited.insert(x) || visited.len() > 8 { return false; }
        let body = &blocks[x];
        if body.iter().any(|i| {
            matches!(
                i.op,
                OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_FUNCTION_CALL | OP_IMAGE_WRITE
                    | OP_LOOP_MERGE | OP_RETURN | OP_RETURN_VALUE | OP_UNREACHABLE
                    | OP_KILL | OP_TERMINATE_INVOCATION | OP_ATOMIC_EXCHANGE..=OP_ATOMIC_END
            ) || (i.op == OP_ACCESS_CHAIN && i.ops.get(2) == Some(&ctx.wg_array))
                || (i.op == OP_STORE && !ctx.fn_vars.contains(&i.ops[0]))
        }) {
            return false;
        }
        if succs[x].is_empty() { return false; }
        for &s in &succs[x] {
            if s != b {
                if visited.contains(&s) || s == a { return false; }
                stack.push(s);
            }
        }
    }
    preds[b].iter().all(|&p| p == a || visited.contains(&p))
}

pub(super) fn block_succs(blocks: &[Vec<Inst>], lbl_to_idx: &HashMap<u32, usize>) -> Vec<Vec<usize>> {
    blocks.iter().map(|b| {
        let mut s = Vec::new();
        if let Some(t) = b.last() {
            match t.op {
                OP_BRANCH if !t.ops.is_empty() => {
                    if let Some(&i) = lbl_to_idx.get(&t.ops[0]) { s.push(i); }
                }
                OP_BRANCH_CONDITIONAL if t.ops.len() >= 3 => {
                    if let Some(&i) = lbl_to_idx.get(&t.ops[1]) { s.push(i); }
                    if let Some(&i) = lbl_to_idx.get(&t.ops[2]) { s.push(i); }
                }
                OP_SWITCH if t.ops.len() >= 2 => {
                    if let Some(&i) = lbl_to_idx.get(&t.ops[1]) { s.push(i); }
                    for p in t.ops[2..].chunks(2) {
                        if let Some(&l) = p.get(1) && let Some(&i) = lbl_to_idx.get(&l) { s.push(i); }
                    }
                }
                _ => {}
            }
        }
        s.sort_unstable();
        s.dedup();
        s
    }).collect()
}
