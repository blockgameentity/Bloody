//! `VICTORY_LOAD_BOUNDS` (default on): buffer loads range-checked against their descriptor,
//! as the console's hardware does it (`victory_isa_ref::buffer` is the oracle).
//!
//! The console answers zero for a load past the end of a buffer, and titles
//! rely on it: culling kernels read one past an array and take the zero as
//! "no more". Before this, only stores checked the stamped byte length; a load
//! read whatever lay behind the buffer, which inside one of the host's 256 MiB
//! physical import chunks is a neighbour's bytes, not zero.
//!
//! `VICTORY_VIEW_BOUNDED_LOADS` (`view_bounds.rs`) is the coarser whole-access
//! version for table views only; with both set, this check takes the loads it
//! covers and that one is not applied to them.
//!
//! What a descriptor says, by where it comes from:
//!
//! - **A table view** (`Source::Loaded`, the title's D3D12 views): the host
//!   stamps the view's byte length (`+12`), element stride (`+24`) and device
//!   address (`+16`) over the 32-byte slot, so the V# itself never exists. The
//!   view is modelled as the D3D12 runtime builds it: an `idxen` access is
//!   structured (`OOB_SELECT` 1: out when `index >= byte_len / stride`), any
//!   other a raw one (`OOB_SELECT` 3: out when the dword's bytes at `offset`
//!   reach past `byte_len`). A slot without the view tag, or with byte length
//!   0 (a texture, an unknown size), is not bounded: that is what the store
//!   path already does with it.
//! - **A V# the program builds** (`Source::Built`): dwords 2 and 3 are
//!   constants, so the rule is decided at translation: `NUM_RECORDS`
//!   `0xffffffff` (every root descriptor this title builds: `OOB_SELECT` 1,
//!   stride 1, no index) needs no check; otherwise the four `OOB_SELECT` modes.
//!   Swizzled or `ADD_TID_ENABLE` descriptors are left unchecked.
//!
//! The checked offset is the instruction's constant plus the `offen` VGPR; the
//! SGPR `soffset` and the index scaling are not part of it. Dwords of a plain
//! `dwordxN` load are checked one by one; format, sub-dword, `d16` and typed
//! loads are all or nothing. `s_buffer_load_*` checks `imm + soffset` (dword
//! aligned) against the byte length, dword by dword.
//!
//! Cost: one helper call per view per block (it replaces the address helper
//! the load already called; it also returns the length, the dword bounds and
//! the element count, so a call site extracts one field), then an unsigned
//! compare and a select per load (plus a compare and a select per further
//! dword). The whole-access condition becomes a null base, so the existing
//! null guard does the zeroing on every load path. Measured
//! (`tests_bounds::load_bounds_cost`, `shaders.rpf`): SPIR-V instructions
//! +3.0 % over the 15 largest compute programs (1.5-4.2 % each, 7.7 % on
//! `CS_RaytracingResolve`), +5.4 % over a sample of 200 smaller ones, +3.7 to
//! +4.9 % on the `InstanceCulling` / `meshlet_culling` batch-cull kernels.
//! On by default since 2026-12-13 (`VICTORY_LOAD_BOUNDS=0` = unchecked): hot programs +0.3..2.9 %.

use std::cell::Cell;

use victory_shader::ir::{Inst, Reg};
use victory_shader::resource::{Address, REGISTER, Source};
use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::Emitter;
use super::memory::AccessBase;
use super::smem_bounds::SmemMode;
use super::memory_guard::{
    DWORD, MIN_DEVICE_ADDRESS, SLOT_BYTE_LEN_OFFSET, SLOT_DEV_ADDR_OFFSET, SLOT_STRIDE_OFFSET, VIEW_TAG,
};
use crate::Error;

/// The byte length that means "not bounded".
const UNBOUNDED: u32 = u32::MAX;

/// The default when `VICTORY_LOAD_BOUNDS` is unset: on (2026-12-13: +0.3..2.9 % SPIR-V on hot compute, tests match victory_isa_ref); it was off because the check
/// costs more than the 3 % of instructions it was allowed (see the module doc).
const DEFAULT_ON: bool = true;

thread_local! {
    static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
}

thread_local! {
    static STRUCT_FORCE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Tests turn the structured-view rule without touching the process environment.
#[cfg(test)]
pub(crate) fn force_structured_offen(on: Option<bool>) {
    STRUCT_FORCE.with(|f| f.set(on));
}

/// `VICTORY_BOUNDS_STRUCT_OFFEN=0` turns off the structured-view rule (see `Bound::loose`): on by default.
pub(crate) fn structured_offen() -> bool {
    STRUCT_FORCE.with(Cell::get).unwrap_or_else(|| std::env::var("VICTORY_BOUNDS_STRUCT_OFFEN").map_or(true, |v| v != "0"))
}

/// Tests turn the switch without touching the process environment.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCE.with(|f| f.set(on));
}

/// Whether loads are range-checked: `VICTORY_LOAD_BOUNDS=1` turns it on, `0` off.
pub(crate) fn enabled() -> bool {
    FORCE.with(Cell::get).unwrap_or_else(|| match std::env::var("VICTORY_LOAD_BOUNDS") {
        Ok(v) => v != "0",
        Err(_) => DEFAULT_ON,
    })
}

/// A table view as one load sees it: its address, and the helper's result the
/// other fields are taken from when an access needs them.
#[derive(Clone, Copy, Debug)]
pub(super) struct TableView {
    pub addr: Id,
    call: Id,
}

/// Fields of `resolve_table_bounds`' result.
const FIELD_STRIDE: u32 = 1;
const FIELD_LEN: u32 = 2;
const FIELD_LIM: u32 = 3;
pub(super) const FIELD_LIM4: u32 = 4;
const FIELD_ELEMS: u32 = 5;
/// `VICTORY_VIEW_DIRECT` only: how many bytes from the view's address stay inside one guard range
/// (`ptr_check_reach`), so a load takes its inline bound from the same call.
pub(super) const FIELD_REACH: u32 = 6;

/// Where a raw bound's byte length comes from.
#[derive(Clone, Copy, Debug)]
enum Len {
    View(TableView),
    /// The view, for an offset whose low two bits the hardware drops.
    Dwords(TableView),
    Known(u32),
}

/// Per-block cache of views and the fields taken from them.
#[derive(Debug, Default)]
pub(crate) struct BoundsCache {
    on: bool,
    /// `VICTORY_SMEM_BOUNDS`: how scalar buffer loads through table views are checked.
    smem: SmemMode,
    block: Option<Id>,
    /// `(table address, default stride) -> view`.
    views: Vec<((Address, Id), TableView)>,
    /// `(helper result, field) -> extracted value`.
    fields: Vec<((Id, u32), Id)>,
}

impl BoundsCache {
    pub(crate) fn new() -> BoundsCache {
        BoundsCache { on: enabled(), smem: super::smem_bounds::mode(), ..BoundsCache::default() }
    }

    fn sync(&mut self, block: Option<Id>) {
        if self.block != block || block.is_none() {
            self.block = block;
            self.views.clear();
            self.fields.clear();
        }
    }
}

/// What the access computed that the check reads.
pub(super) struct BoundInputs {
    /// `inst_offset + vgpr_offset`.
    pub rel: Id,
    /// `rel` when it is a constant (no `offen`).
    pub rel_const: Option<u32>,
    /// The `idxen` index.
    pub index: Option<Id>,
    /// `index * stride`.
    pub scaled: Option<Id>,
    pub view: Option<TableView>,
}

/// A raw (byte) bound on `rel`.
#[derive(Clone, Copy, Debug)]
enum Raw {
    /// `in0 = rel < lim` (`lim = len - 3`, saturating): dword 0 is in;
    /// `rem = lim - rel` when another dword asks.
    Dyn { rel: Id, len: Len, in0: Id, rem: Option<Id> },
    Const { rel: u32, len: Len },
}

/// A load's range condition: `all` for the whole access, `raw` per byte range.
#[derive(Debug)]
pub(super) struct Bound {
    all: Option<Id>,
    raw: Option<Raw>,
    /// A table view whose stamped stride is a structure size (> a dword), reached by `offen`
    /// alone: the console checks only the index there (`OOB_SELECT` 1), so every byte offset is in.
    loose: Option<Id>,
}

impl<'a> Emitter<'a> {
    /// Whether this module checks load ranges.
    pub(super) fn load_bounds_on(&self) -> bool {
        self.bounds.on
    }

    /// How this module checks `s_buffer_load_*` ranges: `VICTORY_LOAD_BOUNDS` is the exact
    /// per-dword rule, else `VICTORY_SMEM_BOUNDS` says.
    pub(super) fn smem_bounds(&self) -> SmemMode {
        if self.bounds.on {
            // `VICTORY_SMEM_WHOLE=1`: the whole-access condition (`smem_bounds.rs`) under `VICTORY_LOAD_BOUNDS`
            // too: 1-3 ops per load instead of ~12 (per-dword compares, selects, masks). Differs only for
            // a multi-dword load straddling the view end.
            if super::smem_bounds::whole_under_bounds() { SmemMode::Whole } else { SmemMode::Exact }
        } else {
            self.bounds.smem
        }
    }

    /// The view the table slot at `table_addr` holds: one helper call per
    /// block. `default_stride` is the stride when the slot stamps none; `None`
    /// when the access does not use the stride (any call for the slot will do).
    pub(super) fn table_view(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        table_addr: Address,
        default_stride: Option<Id>,
    ) -> Result<TableView, Error> {
        let cur = b.current_label();
        self.bounds.sync(cur);
        let cacheable = cur.is_some() && table_addr.dynamic.is_none() && table_addr.register.is_none();
        let found = self.bounds.views.iter().find(|((a, d), _)| *a == table_addr && default_stride.is_none_or(|s| s == *d));
        if cacheable && let Some(&(_, v)) = found {
            return Ok(v);
        }
        let u64_ = b.int(64, false);
        let u32_ = self.types.u32_;
        let ret_ty = self.bounds_ret_ty(b);
        let stride = default_stride.unwrap_or_else(|| b.constant_u32(DWORD));
        let table_off = self.byte_offset(b, table_addr)?;
        let slot = if root_enabled() && self.view_direct() && self.parameters.is_some() && Self::bounded_root(table_addr) {
            self.parameter_slot(table_addr.param).ok()
        } else {
            None
        };
        let call = if let Some(slot) = slot {
            let fn_id = *self.helpers.resolve_bounds_root.get_or_insert_with(|| b.id());
            let slot_id = b.constant_u32(slot);
            if self.table_reach_on() {
                let reach = self.root_reach(b, slot);
                b.call(ret_ty, fn_id, &[slot_id, table_off, stride, reach])
            } else {
                b.call(ret_ty, fn_id, &[slot_id, table_off, stride])
            }
        } else {
            let table_u64 = self.base_address(b, inst, table_addr)?;
            let fn_id = *self.helpers.resolve_bounds.get_or_insert_with(|| b.id());
            b.call(ret_ty, fn_id, &[table_u64, table_off, stride])
        };
        let addr = b.composite_extract(u64_, call, 0);
        let view = TableView { addr, call };
        if cacheable {
            self.bounds.views.push(((table_addr, stride), view));
        }
        Ok(view)
    }

    /// `resolve_table_bounds`' result type: the six fields, plus the reach under
    /// `VICTORY_VIEW_DIRECT`.
    fn bounds_ret_ty(&mut self, b: &mut Builder) -> Id {
        let u64_ = b.int(64, false);
        let u32_ = self.types.u32_;
        let mut fields = vec![u64_, u32_, u32_, u32_, u32_, u32_];
        if self.view_direct() {
            fields.push(u32_);
        }
        b.struct_of(&fields)
    }

    /// The bound of a load through `view` under `VICTORY_VIEW_DIRECT`: the reach, or 0 when
    /// `ok` (the descriptor's own range check) is false, so the inline access reads zero.
    pub(super) fn bind_bounded_view(&mut self, b: &mut Builder, view: TableView, ok: Option<Id>) {
        let reach = self.view_field(b, view, FIELD_REACH);
        let len = match ok {
            Some(ok) => {
                let zero = b.constant_u32(0);
                b.select(self.types.u32_, ok, reach, zero)
            }
            None => reach,
        };
        self.view_bound = Some(super::view_direct::ViewBound { base: view.addr, len });
    }

    /// Field `k` of the view's helper result, extracted once per block.
    pub(super) fn view_field(&mut self, b: &mut Builder, view: TableView, k: u32) -> Id {
        if let Some(&(_, v)) = self.bounds.fields.iter().find(|(key, _)| *key == (view.call, k)) {
            return v;
        }
        let v = b.composite_extract(self.types.u32_, view.call, k);
        self.bounds.fields.push(((view.call, k), v));
        v
    }

    /// The view's element stride: the stamped one, else the access's default.
    pub(super) fn view_stride(&mut self, b: &mut Builder, view: TableView) -> Id {
        self.view_field(b, view, FIELD_STRIDE)
    }

    fn len_of(&mut self, b: &mut Builder, len: Len) -> Id {
        match len {
            Len::View(view) | Len::Dwords(view) => self.view_field(b, view, FIELD_LEN),
            Len::Known(n) => b.constant_u32(n),
        }
    }

    /// `len - 3`, saturating: the bound a dword's first byte has (`len & !3`
    /// for an offset whose low two bits do not count).
    fn lim_of(&mut self, b: &mut Builder, len: Len) -> Id {
        match len {
            Len::View(view) => self.view_field(b, view, FIELD_LIM),
            Len::Dwords(view) => self.view_field(b, view, FIELD_LIM4),
            Len::Known(n) => b.constant_u32(n.saturating_sub(3)),
        }
    }

    /// The range condition of a buffer load, or `None` when nothing bounds it.
    pub(super) fn load_bound(
        &mut self,
        b: &mut Builder,
        base: AccessBase,
        inputs: &BoundInputs,
    ) -> Option<Bound> {
        if !self.bounds.on {
            return None;
        }
        let bool_ = self.types.bool_;
        match base {
            AccessBase::Table(_) => {
                let view = inputs.view?;
                if let Some(index) = inputs.index {
                    let elems = self.view_field(b, view, FIELD_ELEMS);
                    let all = b.ult(bool_, index, elems);
                    return Some(Bound { all: Some(all), raw: None, loose: None });
                }
                let raw = self.raw_of(b, inputs.rel, inputs.rel_const, Len::View(view));
                let loose = structured_offen().then(|| {
                    let stride = self.view_stride(b, view);
                    let dword = b.constant_u32(DWORD);
                    b.ugt(bool_, stride, dword)
                });
                Some(Bound { all: None, raw: Some(raw), loose })
            }
            AccessBase::Direct(_) => {
                let (stride, records, word3) = self.built_vsharp()?;
                let records_id = b.constant_u32(records);
                let index_in = inputs.index.map(|i| b.ult(bool_, i, records_id));
                match word3 >> 28 & 3 {
                    0 => {
                        let raw = self.raw_of(b, inputs.rel, inputs.rel_const, Len::Known(stride));
                        Some(Bound { all: index_in, raw: Some(raw), loose: None })
                    }
                    1 => index_in.map(|all| Bound { all: Some(all), raw: None, loose: None }),
                    2 => None,
                    _ => {
                        let (rel, rel_const) = match inputs.scaled {
                            Some(s) => (b.iadd(self.types.u32_, s, inputs.rel), None),
                            None => (inputs.rel, inputs.rel_const),
                        };
                        let raw = self.raw_of(b, rel, rel_const, Len::Known(records));
                        Some(Bound { all: None, raw: Some(raw), loose: None })
                    }
                }
            }
        }
    }

    /// `(stride, NUM_RECORDS, dword 3)` of the V# this access builds, when it
    /// is one built V# with a real record count and plain addressing.
    fn built_vsharp(&self) -> Option<(u32, u32, u32)> {
        let d = self.res.descriptors.iter().find(|d| d.site == self.site)?;
        let Source::Built { address, bits, words } = &d.source else {
            return None;
        };
        let (records, word3) = (words[0], words[1]);
        let plain = bits >> 31 == 0 && word3 >> 23 & 1 == 0;
        (address.register.is_none() && address.param != REGISTER && plain && records != 0 && records != UNBOUNDED)
            .then_some((bits >> 16 & 0x3fff, records, word3))
    }

    /// The raw bound of `rel` against `len` bytes.
    fn raw_of(&mut self, b: &mut Builder, rel: Id, rel_const: Option<u32>, len: Len) -> Raw {
        if let Some(rel) = rel_const {
            return Raw::Const { rel, len };
        }
        let lim = self.lim_of(b, len);
        let in0 = b.ult(self.types.bool_, rel, lim);
        Raw::Dyn { rel, len, in0, rem: None }
    }

    /// `lim - rel`: the bytes left past the first dword (only meaningful when
    /// dword 0 is in, where it does not wrap).
    fn raw_rem(&mut self, b: &mut Builder, raw: &mut Raw) -> Option<Id> {
        let Raw::Dyn { rel, len, rem, .. } = raw else { return None };
        if rem.is_none() {
            let lim = self.lim_of(b, *len);
            *rem = Some(b.isub(self.types.u32_, lim, *rel));
        }
        *rem
    }

    /// Whether the `bytes` from `rel` all lie below the bound.
    fn raw_ok(&mut self, b: &mut Builder, raw: &mut Raw, bytes: u32) -> Id {
        let bool_ = self.types.bool_;
        match *raw {
            Raw::Const { rel, len } => match rel.checked_add(bytes) {
                Some(end) => {
                    let end = b.constant_u32(end);
                    let len = self.len_of(b, len);
                    b.ule(bool_, end, len)
                }
                None => b.constant_bool(false),
            },
            Raw::Dyn { in0, .. } if bytes == DWORD => in0,
            Raw::Dyn { rel, len, .. } if bytes == 1 => {
                let len = self.len_of(b, len);
                b.ult(bool_, rel, len)
            }
            Raw::Dyn { rel, len, .. } if bytes < DWORD => {
                let len = self.len_of(b, len);
                let below = b.ult(bool_, rel, len);
                let left = b.isub(self.types.u32_, len, rel);
                let need = b.constant_u32(bytes);
                let fits = b.uge(bool_, left, need);
                b.logical_and(bool_, below, fits)
            }
            Raw::Dyn { in0, .. } => {
                let rem = self.raw_rem(b, raw).expect("dynamic bound");
                let more = b.constant_u32(bytes - DWORD);
                let fits = b.ugt(bool_, rem, more);
                b.logical_and(bool_, in0, fits)
            }
        }
    }

    /// Whether dword `k` of the load is in range (`None`: always). Dword 0's
    /// condition becomes the base ([`Self::bound_base`]); a further dword only
    /// needs what dword 0's does not already decide: a null base zeroes the whole
    /// load, so its own bytes fitting is enough (`rem` is only read when dword 0
    /// is in range, where `lim - rel` does not wrap).
    pub(super) fn dword_ok(&mut self, b: &mut Builder, bound: &mut Bound, k: u8) -> Option<Id> {
        let ok = self.dword_ok_strict(b, bound, k)?;
        Some(self.or_loose(b, bound.loose, ok))
    }

    /// `ok`, or always when the view is a structured one reached by `offen`.
    fn or_loose(&mut self, b: &mut Builder, loose: Option<Id>, ok: Id) -> Id {
        match loose {
            Some(l) => b.logical_or(self.types.bool_, l, ok),
            None => ok,
        }
    }

    fn dword_ok_strict(&mut self, b: &mut Builder, bound: &mut Bound, k: u8) -> Option<Id> {
        if k == 0 {
            let raw = match bound.raw.as_mut() {
                Some(raw) => Some(self.raw_ok(b, raw, DWORD)),
                None => None,
            };
            return self.join(b, bound.all, raw);
        }
        let raw = bound.raw.as_mut()?;
        match raw {
            Raw::Const { .. } => Some(self.raw_ok(b, raw, DWORD * (u32::from(k) + 1))),
            Raw::Dyn { .. } => {
                let rem = self.raw_rem(b, raw)?;
                let more = b.constant_u32(DWORD * u32::from(k));
                Some(b.ugt(self.types.bool_, rem, more))
            }
        }
    }

    /// Whether the whole `bytes`-byte access is in range (`None`: always).
    pub(super) fn whole_ok(&mut self, b: &mut Builder, bound: &mut Bound, bytes: u32) -> Option<Id> {
        let ok = self.whole_ok_strict(b, bound, bytes)?;
        Some(self.or_loose(b, bound.loose, ok))
    }

    fn whole_ok_strict(&mut self, b: &mut Builder, bound: &mut Bound, bytes: u32) -> Option<Id> {
        let raw = match bound.raw.as_mut() {
            Some(raw) => {
                let mut r = *raw;
                let ok = self.raw_ok(b, &mut r, bytes.max(1));
                *raw = r;
                Some(ok)
            }
            None => None,
        };
        self.join(b, bound.all, raw)
    }

    fn join(&mut self, b: &mut Builder, a: Option<Id>, c: Option<Id>) -> Option<Id> {
        match (a, c) {
            (Some(a), Some(c)) => Some(b.logical_and(self.types.bool_, a, c)),
            (a, c) => a.or(c),
        }
    }

    /// `base` when `ok`, else null (the null guard then reads zero).
    pub(super) fn bound_base(&mut self, b: &mut Builder, base: Id, ok: Option<Id>) -> Id {
        let Some(ok) = ok else { return base };
        let u64_ = b.int(64, false);
        let null = b.constant_u64(0);
        b.select(u64_, ok, base, null)
    }

    /// Zeroes the loaded dwords whose condition is false.
    pub(super) fn mask_loaded(&mut self, b: &mut Builder, masks: &[(u8, Option<Id>)], reg: impl Fn(u8) -> Reg) {
        let zero = b.constant_i32(0);
        for &(k, ok) in masks {
            let Some(ok) = ok else { continue };
            let value = self.load_reg_i32(b, reg(k));
            let kept = b.select(self.types.i32_, ok, value, zero);
            self.store_i32(b, reg(k), kept);
        }
    }

    /// `s_buffer_load_*` of `n` dwords through a table view at byte `offset`
    /// (`offset_const` when it is a constant), into `s[code..]`.
    pub(super) fn smem_table_bounded(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        table_addr: Address,
        at: (Id, Option<u32>),
        n: u8,
        code: u8,
    ) -> Result<(), Error> {
        let (offset, offset_const) = at;
        let view = self.table_view(b, inst, table_addr, None)?;
        if self.smem_bounds() == SmemMode::Whole {
            let ok = self.smem_whole_ok(b, view, at, n);
            let base = if self.view_direct() {
                self.bind_bounded_view(b, view, Some(ok));
                view.addr
            } else {
                self.bound_base(b, view.addr, Some(ok))
            };
            return self.guarded_load_u64(b, base, offset, n, |k| Reg::S(code.wrapping_add(k)));
        }
        // The hardware reads whole dwords: the offset's low two bits do not
        // count. Dynamic offsets are compared with `len & !3` instead of being
        // masked: `(o & !3) + 4 <= len` exactly when `o < len & !3`.
        let raw = match offset_const {
            Some(c) => Raw::Const { rel: c & !3, len: Len::View(view) },
            None => {
                let lim = self.view_field(b, view, FIELD_LIM4);
                let in0 = b.ult(self.types.bool_, offset, lim);
                Raw::Dyn { rel: offset, len: Len::Dwords(view), in0, rem: None }
            }
        };
        let mut bound = Bound { all: None, raw: Some(raw), loose: None };
        let first = self.dword_ok(b, &mut bound, 0);
        let base = if self.view_direct() {
            // One bound for both: the descriptor's range and the guard range (no guard call).
            self.bind_bounded_view(b, view, first);
            view.addr
        } else {
            self.bound_base(b, view.addr, first)
        };
        let masks: Vec<_> = (1..n).map(|k| (k, self.dword_ok(b, &mut bound, k))).collect();
        self.guarded_load_u64(b, base, offset, n, |k| Reg::S(code.wrapping_add(k)))?;
        self.mask_loaded(b, &masks, |k| Reg::S(code.wrapping_add(k)));
        Ok(())
    }

    /// Emits `resolve_table_bounds(table, offset, default stride) -> {address,
    /// stride, byte length, byte length - 3, byte length & !3, elements}`: the
    /// view's device address (the table's own bytes when the slot carries no
    /// view tag), its stride (the default when none is stamped), its byte length
    /// (`u32::MAX` when not bounded), the bounds of a dword's first byte
    /// (saturating; and for an offset whose low bits do not count) and the
    /// element count, so a call site pays for none of them.
    pub(super) fn emit_resolve_bounds_fn(&mut self, b: &mut Builder, fn_id: Id, by_slot: bool) {
        let u64_ = b.int(64, false);
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let ret_ty = self.bounds_ret_ty(b);
        let (name, first) = if by_slot { ("resolve_table_bounds_root", u32_) } else { ("resolve_table_bounds", u64_) };
        let with_reach = by_slot && self.table_reach_on();
        let sig: &[Id] = if with_reach { &[first, u32_, u32_, u32_] } else { &[first, u32_, u32_] };
        let (function, params) = b.function_with_params_at(fn_id, name, ret_ty, sig, self.helper_control());
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [table, table_off, default_stride] = [params[0], params[1], params[2]];
        let table_u64 = if by_slot { self.root_table_value(b, table) } else { table };
        let zero64 = b.constant_u64(0);
        let zero32 = b.constant_u32(0);
        let unb = b.constant_u32(UNBOUNDED);
        let unb_lim = b.constant_u32(UNBOUNDED - 3);
        let unb4 = b.constant_u32(UNBOUNDED & !3);
        let direct = self.view_direct();
        let mut default_fields = vec![zero64, default_stride, unb, unb_lim, unb4, unb];
        if direct {
            default_fields.push(zero32);
        }
        let default_ret = b.composite_construct(ret_ty, &default_fields);
        let out_var = self.new_variable(b, ret_ty);
        b.store(out_var, default_ret);
        let min_addr = b.constant_u64(MIN_DEVICE_ADDRESS);
        let live = b.uge(bool_, table_u64, min_addr);
        let ok = match self.ptr_check {
            None => live,
            Some(check) => {
                // Tag (+0), byte length (+12), address (+16..+24), stride (+24..+28).
                let inside = if with_reach {
                    self.table_slot_fits(b, table_off, params[3])
                } else {
                    self.ptr_check_admits(b, check, table_u64, table_off, 28)
                };
                b.logical_and(bool_, live, inside)
            }
        };
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, then_block, merge_block);

        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let base = self.direct_ptr(b, ptr_ty, table_u64);
        let word = |s: &mut Self, b: &mut Builder, at: u32| {
            let off = b.constant_u32(at);
            let at = if at == 0 { table_off } else { b.iadd(u32_, table_off, off) };
            let ptr = s.dword_pointer(b, base, at, 0);
            b.load_aligned(u32_, ptr, DWORD)
        };
        let tag = word(self, b, 0);
        let want = b.constant_u32(VIEW_TAG);
        let is_view = b.iequal(bool_, tag, want);
        let byte_len = word(self, b, SLOT_BYTE_LEN_OFFSET);
        let lo = word(self, b, SLOT_DEV_ADDR_OFFSET);
        let hi = word(self, b, SLOT_DEV_ADDR_OFFSET + 4);
        let stamped = word(self, b, SLOT_STRIDE_OFFSET);
        let stamped = self.strip(b, stamped);
        let lo64 = b.uconvert(u64_, lo);
        let hi64 = b.uconvert(u64_, hi);
        let shift = b.constant_u64(32);
        let hi_shifted = b.shift_left(u64_, hi64, shift);
        let dev_addr = b.bitwise_or(u64_, lo64, hi_shifted);
        let untagged = self.untagged_base(b, base, table_off, table_u64);
        let addr = b.select(u64_, is_view, dev_addr, untagged);
        let has_stride = b.inotequal(bool_, stamped, zero32);
        let stamped_view = b.logical_and(bool_, is_view, has_stride);
        let stride = b.select(u32_, stamped_view, stamped, default_stride);
        let has_len = b.inotequal(bool_, byte_len, zero32);
        // A length of 4 GiB - 1 is the console's `NUM_RECORDS` all ones (and the stamp's cap for a
        // bigger buffer): never out of range, so `len / stride` must not become an element bound.
        let capped = b.inotequal(bool_, byte_len, unb);
        let has_len = b.logical_and(bool_, has_len, capped);
        let bounded = b.logical_and(bool_, is_view, has_len);
        let len = b.select(u32_, bounded, byte_len, unb);
        let three = b.constant_u32(3);
        let over = b.ugt(bool_, len, three);
        let less = b.isub(u32_, len, three);
        let lim = b.select(u32_, over, less, zero32);
        let keep = b.constant_u32(!3);
        let lim4 = b.bitwise_and(u32_, len, keep);
        let per = b.udiv(u32_, len, stride);
        let elems = b.select(u32_, bounded, per, unb);
        let mut out = vec![addr, stride, len, lim, lim4, elems];
        if direct {
            out.push(self.ptr_check_reach(b, addr));
        }
        let fields = b.composite_construct(ret_ty, &out);
        b.store(out_var, fields);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        let result = b.load(ret_ty, out_var);
        b.return_value(result);
        b.end_function(function);
    }
}

/// `VICTORY_BOUNDS_ROOT` (default on, `0` = the call takes the table's loaded address): a load
/// through a table that is a root parameter resolves it with `resolve_table_bounds_root(slot, ..)`.
/// Under `VICTORY_VIEW_DIRECT` + `VICTORY_LOAD_BOUNDS` (both default since 2026-12-13) every load
/// block called `resolve_table_bounds(loaded address, ..)`, whose operand is a fresh load per block
/// that `gvn` cannot number, so `ptfx_CS_lightAtlas_Sprite` made 182 resolves (42 in loops) where
/// the by-slot form of the stores, `resolve_table_view_root(slot, ..)`, made 56 (5 in loops).
pub(crate) fn root_enabled() -> bool {
    FORCE_ROOT.with(Cell::get).unwrap_or_else(|| std::env::var_os("VICTORY_BOUNDS_ROOT").is_none_or(|v| v != "0"))
}

thread_local! {
    static FORCE_ROOT: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn force_root(on: Option<bool>) {
    FORCE_ROOT.with(|f| f.set(on));
}

impl Emitter<'_> {
    /// The 64-bit table address stored at parameter block slot `slot` (a `u32` id).
    pub(super) fn root_table_value(&mut self, b: &mut Builder, slot: Id) -> Id {
        let u64_ = b.int(64, false);
        let Some(block) = self.parameters else { return b.constant_u64(0) };
        let ptr_ty = b.pointer(StorageClass::StorageBuffer, u64_);
        let array = b.runtime_array(u64_);
        let array_ty = b.pointer(StorageClass::StorageBuffer, array);
        let member = b.constant_u32(0);
        let array = b.access_chain(array_ty, block, &[member]);
        let at = b.access_chain(ptr_ty, array, &[slot]);
        b.load(u64_, at)
    }
}
