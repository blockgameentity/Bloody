//! Dense ID-indexed metadata table and constant pool for [`super`].

use victory_spirv::det::HashMap;
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    Inst, OP_CONSTANT, OP_CONSTANT_FALSE, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING,
    OP_FUNCTION, OP_TYPE_BOOL, OP_TYPE_INT, encode, ops_of,
};

const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_TYPE_ARRAY: u32 = Op::TypeArray as u32;
const OP_TYPE_STRUCT: u32 = Op::TypeStruct as u32;
const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_CONSTANT_COMPOSITE: u32 = Op::ConstantComposite as u32;
const OP_SPEC_CONSTANT: u32 = Op::SpecConstant as u32;
const OP_SPEC_CONSTANT_TRUE: u32 = Op::SpecConstantTrue as u32;
const OP_SPEC_CONSTANT_FALSE: u32 = Op::SpecConstantFalse as u32;
const OP_SPEC_CONSTANT_COMPOSITE: u32 = Op::SpecConstantComposite as u32;
const OP_UNDEF: u32 = Op::Undef as u32;
const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
const OP_MEMBER_DECORATE_STRING: u32 = 5633;

#[inline]
pub(super) fn width_mask(w: u32) -> u64 {
    if w >= 64 { u64::MAX } else { (1u64 << w) - 1 }
}

#[inline]
pub(super) fn sign_ext(bits: u64, w: u32) -> i64 {
    if w >= 64 { bits as i64 } else { let sh = 64 - w; ((bits << sh) as i64) >> sh }
}

pub(super) struct Meta {
    pub(super) bool_ty: u32,
    pub(super) true_id: u32,
    pub(super) false_id: u32,
    /// Sparse type metadata (typically < 100 entries per module).
    int_info: HashMap<u32, u8>,
    vec_info: HashMap<u32, (u32, u32)>,
    struct_len: HashMap<u32, u32>,
    array_elem: HashMap<u32, u32>,
    const_null: HashMap<u32, u32>,
    int_const_id: HashMap<(u32, u64), u32>,
    const_comp: HashMap<u32, (u32, Vec<u32>)>,
    /// Dense ID-indexed hot tables (sized `bound`, reused across rounds).
    const_int_ty: Vec<u32>,
    const_int_val: Vec<u64>,
    type_of: Vec<u32>,
    decorated: Vec<bool>,
    pub(super) first_fn_inst: usize,
    pub(super) bound: u32,
    pub(super) new_consts: Vec<Vec<u32>>,
}

impl Meta {
    #[inline]
    fn ensure_id(&mut self, id: usize) {
        if id >= self.type_of.len() {
            let n = id + 1;
            self.type_of.resize(n, 0);
            self.const_int_ty.resize(n, 0);
            self.const_int_val.resize(n, 0);
            self.decorated.resize(n, false);
        }
    }

    #[inline] pub(super) fn is_decorated(&self, id: u32) -> bool { self.decorated.get(id as usize).copied().unwrap_or(false) }
    #[inline] pub(super) fn type_of_id(&self, id: u32) -> u32 { self.type_of.get(id as usize).copied().unwrap_or(0) }
    #[inline] pub(super) fn const_int_of(&self, id: u32) -> Option<(u32, u64)> {
        let u = id as usize;
        let ty = *self.const_int_ty.get(u)?;
        (ty != 0).then(|| (ty, self.const_int_val[u]))
    }
    #[inline] pub(super) fn int_width_any(&self, ty: u32) -> Option<u32> { self.int_info.get(&ty).map(|&v| (v & 0x7f) as u32) }
    #[inline] pub(super) fn int_width(&self, ty: u32) -> Option<u32> { self.int_width_any(ty).filter(|&w| w == 32 || w == 64) }
    #[inline] pub(super) fn vec_of(&self, ty: u32) -> Option<(u32, u32)> { self.vec_info.get(&ty).copied() }
    #[inline] pub(super) fn comp_len(&self, ty: u32) -> Option<usize> {
        self.vec_info.get(&ty).map(|&(_, n)| n as usize)
            .or_else(|| self.struct_len.get(&ty).map(|&n| n as usize))
    }
    #[inline] pub(super) fn is_composite_ty(&self, ty: u32) -> bool {
        self.vec_info.contains_key(&ty) || self.array_elem.contains_key(&ty) || self.struct_len.contains_key(&ty)
    }
    #[inline] pub(super) fn is_null_of(&self, ty: u32, comp: u32) -> bool {
        ty != 0 && self.const_null.get(&ty).copied() == Some(comp)
    }
    #[inline] pub(super) fn const_comp_of(&self, comp: u32) -> Option<&[u32]> { self.const_comp.get(&comp).map(|(_, v)| v.as_slice()) }
    #[inline] pub(super) fn same_ty(&self, id: u32, ty: u32) -> bool { ty != 0 && self.type_of_id(id) == ty }

    pub(super) fn bool_const(&mut self, v: bool) -> Option<u32> {
        if self.bool_ty == 0 { return None; }
        let cur = if v { self.true_id } else { self.false_id };
        if cur != 0 { return Some(cur); }
        let id = self.bound;
        self.bound += 1;
        let op = if v { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE };
        self.new_consts.push(encode(op, &[self.bool_ty, id]));
        if v { self.true_id = id; } else { self.false_id = id; }
        self.ensure_id(id as usize);
        self.type_of[id as usize] = self.bool_ty;
        Some(id)
    }

    pub(super) fn int_const(&mut self, ty: u32, raw: u64) -> Option<u32> {
        let w = self.int_width(ty)?;
        let val = raw & width_mask(w);
        if let Some(&id) = self.int_const_id.get(&(ty, val)) { return Some(id); }
        let id = self.bound;
        self.bound += 1;
        if w == 32 {
            self.new_consts.push(encode(OP_CONSTANT, &[ty, id, val as u32]));
        } else {
            self.new_consts.push(encode(OP_CONSTANT, &[ty, id, val as u32, (val >> 32) as u32]));
        }
        self.int_const_id.insert((ty, val), id);
        self.ensure_id(id as usize);
        self.const_int_ty[id as usize] = ty;
        self.const_int_val[id as usize] = val;
        self.type_of[id as usize] = ty;
        Some(id)
    }

    pub(super) fn null_const(&mut self, ty: u32) -> Option<u32> {
        if ty == 0 { return None; }
        if let Some(&id) = self.const_null.get(&ty) { return Some(id); }
        if ty == self.bool_ty { return self.bool_const(false); }
        if self.int_width_any(ty).is_some() { return self.int_const(ty, 0); }
        let id = self.bound;
        self.bound += 1;
        self.new_consts.push(encode(OP_CONSTANT_NULL, &[ty, id]));
        self.const_null.insert(ty, id);
        self.ensure_id(id as usize);
        self.type_of[id as usize] = ty;
        Some(id)
    }

    pub(super) fn refill(&mut self, w: &[u32], insts: &[Inst], bound: u32) {
        let b = (bound as usize).max(1) + 1;
        self.bool_ty = 0; self.true_id = 0; self.false_id = 0;
        self.int_info.clear(); self.vec_info.clear(); self.struct_len.clear();
        self.array_elem.clear(); self.const_null.clear(); self.int_const_id.clear();
        self.const_comp.clear(); self.new_consts.clear();
        if self.type_of.len() < b {
            self.type_of.resize(b, 0);
            self.const_int_ty.resize(b, 0);
            self.const_int_val.resize(b, 0);
            self.decorated.resize(b, false);
        } else {
            self.type_of[..b].fill(0);
            self.const_int_ty[..b].fill(0);
            self.decorated[..b].fill(false);
        }
        self.first_fn_inst = insts.len();
        self.bound = bound;
        for (idx, &i) in insts.iter().enumerate() {
            let o = ops_of(w, i);
            match i.op {
                OP_TYPE_BOOL if o.len() == 1 => self.bool_ty = o[0],
                OP_TYPE_INT if o.len() == 3 && matches!(o[1], 8 | 16 | 32 | 64) => {
                    self.int_info.insert(o[0], (o[1] as u8) | if o[2] != 0 { 0x80 } else { 0 });
                }
                OP_TYPE_VECTOR if o.len() == 3 => { self.vec_info.insert(o[0], (o[1], o[2])); }
                OP_TYPE_STRUCT if !o.is_empty() => { self.struct_len.insert(o[0], (o.len() - 1) as u32); }
                OP_TYPE_ARRAY if o.len() == 3 => { self.array_elem.insert(o[0], o[1]); }
                OP_CONSTANT_TRUE if o.len() == 2 && self.bool_ty != 0 && o[0] == self.bool_ty => {
                    self.true_id = o[1];
                    if (o[1] as usize) < b { self.type_of[o[1] as usize] = o[0]; }
                }
                OP_CONSTANT_FALSE if o.len() == 2 && self.bool_ty != 0 && o[0] == self.bool_ty => {
                    self.false_id = o[1];
                    if (o[1] as usize) < b { self.type_of[o[1] as usize] = o[0]; }
                }
                OP_CONSTANT_NULL if o.len() == 2 => {
                    let (ty, id) = (o[0], o[1]);
                    self.const_null.entry(ty).or_insert(id);
                    if (id as usize) < b {
                        self.type_of[id as usize] = ty;
                        if ty == self.bool_ty {
                            self.false_id = id;
                        } else if self.int_width_any(ty).is_some() {
                            self.const_int_ty[id as usize] = ty;
                            self.const_int_val[id as usize] = 0;
                            self.int_const_id.entry((ty, 0)).or_insert(id);
                        }
                    }
                }
                OP_CONSTANT if o.len() >= 3 => {
                    let (ty, id) = (o[0], o[1]);
                    if (id as usize) < b { self.type_of[id as usize] = ty; }
                    if let Some(width) = self.int_width_any(ty) {
                        let raw = if width == 64 && o.len() >= 4 {
                            u64::from(o[2]) | (u64::from(o[3]) << 32)
                        } else if width <= 32 { u64::from(o[2]) } else { continue };
                        let val = raw & width_mask(width);
                        if (id as usize) < b {
                            self.const_int_ty[id as usize] = ty;
                            self.const_int_val[id as usize] = val;
                        }
                        self.int_const_id.entry((ty, val)).or_insert(id);
                    }
                }
                OP_CONSTANT_COMPOSITE if o.len() >= 2 => {
                    if (o[1] as usize) < b { self.type_of[o[1] as usize] = o[0]; }
                    self.const_comp.insert(o[1], (o[0], o[2..].to_vec()));
                }
                OP_SPEC_CONSTANT | OP_SPEC_CONSTANT_TRUE | OP_SPEC_CONSTANT_FALSE
                | OP_SPEC_CONSTANT_COMPOSITE | OP_UNDEF if o.len() >= 2 => {
                    if (o[1] as usize) < b { self.type_of[o[1] as usize] = o[0]; }
                }
                OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING | OP_MEMBER_DECORATE
                | OP_MEMBER_DECORATE_STRING if !o.is_empty() => {
                    if (o[0] as usize) < b { self.decorated[o[0] as usize] = true; }
                }
                OP_FUNCTION if self.first_fn_inst == insts.len() => self.first_fn_inst = idx,
                _ => {
                    if o.len() >= 2 && matches!(defined_id_index(i.op as u16), Some(Some(1)))
                        && (o[1] as usize) < b
                    { self.type_of[o[1] as usize] = o[0]; }
                }
            }
        }
    }
}

pub(super) struct Bufs {
    pub(super) meta: Meta,
    pub(super) defs: Vec<u32>,
    pub(super) uses: Vec<u32>,
    pub(super) remap: Vec<u32>,
    pub(super) orig_fn_ids: Vec<bool>,
    pub(super) live_ids: Vec<bool>,
    pub(super) def_touched: Vec<u32>,
    pub(super) use_touched: Vec<u32>,
    pub(super) remap_touched: Vec<u32>,
    pub(super) orig_touched: Vec<u32>,
}

impl Bufs {
    pub(super) fn new() -> Self {
        Self {
            meta: Meta {
                bool_ty: 0, true_id: 0, false_id: 0,
                int_info: HashMap::default(), vec_info: HashMap::default(), struct_len: HashMap::default(),
                array_elem: HashMap::default(), const_null: HashMap::default(), int_const_id: HashMap::default(),
                const_comp: HashMap::default(), const_int_ty: Vec::new(), const_int_val: Vec::new(),
                type_of: Vec::new(), decorated: Vec::new(), first_fn_inst: 0, bound: 0, new_consts: Vec::new(),
            },
            defs: Vec::new(), uses: Vec::new(), remap: Vec::new(),
            orig_fn_ids: Vec::new(), live_ids: Vec::new(),
            def_touched: Vec::new(), use_touched: Vec::new(), remap_touched: Vec::new(), orig_touched: Vec::new(),
        }
    }

    pub(super) fn prepare(&mut self, bound: usize) {
        if self.defs.len() < bound {
            self.defs.resize(bound, u32::MAX);
            self.uses.resize(bound, 0);
            self.remap.resize(bound, 0);
            self.orig_fn_ids.resize(bound, false);
            self.live_ids.resize(bound, false);
        }
        for &id in &self.orig_touched { self.orig_fn_ids[id as usize] = false; }
        self.orig_touched.clear();
    }
}
