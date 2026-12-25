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

use super::Emitter;
use super::memory::AccessBase;
use super::smem_bounds::SmemMode;
use super::memory_guard::DWORD;
#[cfg(test)]
pub(crate) use super::load_bounds_emit::force_root;
pub(crate) use super::load_bounds_emit::root_enabled;
use crate::Error;

/// The byte length that means "not bounded".
pub(super) const UNBOUNDED: u32 = u32::MAX;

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

/// `VICTORY_ELEMS_DIV=1`: an indexed load is checked against `len / stride`, divided at run time (the old form; keyed).
fn elems_by_division() -> bool {
    std::env::var_os("VICTORY_ELEMS_DIV").is_some_and(|v| v == "1")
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
/// Decoded 7-bit typed-format code from word `+24` (`0` when untagged or off).
pub(super) const FIELD_FORMAT: u32 = 6;
/// `VICTORY_VIEW_DIRECT` only: how many bytes from the view's address stay inside one guard range
/// (`ptr_check_reach`), so a load takes its inline bound from the same call.
pub(super) const FIELD_REACH: u32 = 7;

/// Not a field of the helper: the key [`Emitter::element_starts`] is cached under.
const ELEMENT_STARTS: u32 = u32::MAX;

/// Where a raw bound's byte length comes from.
#[derive(Clone, Copy, Debug)]
pub(super) enum Len {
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
    /// Some access of the module reads the element count (not reset at a block).
    pub(super) elems_used: bool,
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
pub(super) enum Raw {
    /// `in0 = rel < lim` (`lim = len - 3`, saturating): dword 0 is in;
    /// `rem = lim - rel` when another dword asks.
    Dyn { rel: Id, len: Len, in0: Id, rem: Option<Id> },
    Const { rel: u32, len: Len },
}

/// A load's range condition: `all` for the whole access, `raw` per byte range.
#[derive(Debug)]
pub(super) struct Bound {
    pub all: Option<Id>,
    pub raw: Option<Raw>,
    /// A table view whose stamped stride is a structure size (> a dword), reached by `offen`
    /// alone: the console checks only the index there (`OOB_SELECT` 1), so every byte offset is in.
    pub loose: Option<Id>,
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

    /// `resolve_table_bounds`' result type: the seven fields (including format code), plus the
    /// reach under `VICTORY_VIEW_DIRECT`.
    pub(super) fn bounds_ret_ty(&mut self, b: &mut Builder) -> Id {
        let u64_ = b.int(64, false);
        let u32_ = self.types.u32_;
        let mut fields = vec![u64_, u32_, u32_, u32_, u32_, u32_, u32_];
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
        self.view_bound = Some(super::view_direct::ViewBound { base: view.addr, len, row: None });
    }

    /// Field `k` of the view's helper result, extracted once per block.
    pub(super) fn view_field(&mut self, b: &mut Builder, view: TableView, k: u32) -> Id {
        self.bounds.elems_used |= k == FIELD_ELEMS;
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

    /// Whether element `index` lies whole in the view: `(index + 1) * stride <= len` in 64 bits, or no length to
    /// check. The same as `index < len / stride`, whose division is ~20 machine instructions a view.
    fn index_in(&mut self, b: &mut Builder, view: TableView, index: Id) -> Id {
        let bool_ = self.types.bool_;
        if elems_by_division() {
            let elems = self.view_field(b, view, FIELD_ELEMS);
            return b.ult(bool_, index, elems);
        }
        if super::guard_spv::cheap_bounds() {
            let starts = self.element_starts(b, view);
            let stride = self.view_stride(b, view);
            let u32_ = self.types.u32_;
            let wide = b.umul_extended(self.types.u32_pair, index, stride);
            let (start, over) = (b.composite_extract(u32_, wide, 0), b.composite_extract(u32_, wide, 1));
            let zero = b.constant_u32(0);
            let fits = b.iequal(bool_, over, zero);
            let inside = b.ult(bool_, start, starts);
            return b.logical_and(bool_, fits, inside);
        }
        let u64_ = b.int(64, false);
        let stride = self.view_stride(b, view);
        let len = self.view_field(b, view, FIELD_LEN);
        let none = b.constant_u32(UNBOUNDED);
        let free = b.iequal(bool_, len, none);
        let [index, stride, len] = [index, stride, len].map(|v| b.uconvert(u64_, v));
        let start = b.imul(u64_, index, stride);
        let end = b.iadd(u64_, start, stride);
        let inside = b.ule(bool_, end, len);
        b.logical_or(bool_, free, inside)
    }

    /// `max(len - cut, 0)` of a view's length, for a comparison with a byte offset. Under the flat guard an offset past
    /// `i32::MAX` is refused by the guard whatever the view says, so the length is cut there and subtracted signed
    /// ([`super::guard_spv::cheap_bounds`]).
    pub(super) fn less_or_zero(&mut self, b: &mut Builder, len: Id, cut: Id) -> Id {
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let zero = b.constant_u32(0);
        if !super::guard_spv::signed_bounds() {
            let over = b.ugt(bool_, len, cut);
            let less = b.isub(u32_, len, cut);
            return b.select(u32_, over, less, zero);
        }
        let most = b.constant_u32(i32::MAX as u32);
        let long = b.ugt(bool_, len, most);
        let len = b.select(u32_, long, most, len);
        let less = b.isub(u32_, len, cut);
        let some = b.sgt(bool_, less, zero);
        b.select(u32_, some, less, zero)
    }

    /// How many byte offsets of the view a whole element can start at: `max(len - (stride - 1), 0)`, once a block. A view
    /// without a length has nearly all of what the guard admits ([`Self::less_or_zero`]).
    fn element_starts(&mut self, b: &mut Builder, view: TableView) -> Id {
        if let Some(&(_, v)) = self.bounds.fields.iter().find(|(key, _)| *key == (view.call, ELEMENT_STARTS)) {
            return v;
        }
        let u32_ = self.types.u32_;
        let stride = self.view_stride(b, view);
        let len = self.view_field(b, view, FIELD_LEN);
        let one = b.constant_u32(1);
        let tail = b.isub(u32_, stride, one);
        let starts = self.less_or_zero(b, len, tail);
        self.bounds.fields.push(((view.call, ELEMENT_STARTS), starts));
        starts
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
                    let all = self.index_in(b, view, index);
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

}

#[cfg(test)]
mod element_tests {
    /// `index_in`'s arithmetic, as emitted, against `(index + 1) * stride <= len` in 64 bits.
    #[test]
    fn the_element_check_says_what_the_64_bit_one_does() {
        let signed = |len: u32, tail: u32| (len.min(i32::MAX as u32).wrapping_sub(tail) as i32).max(0) as u32;
        let unsigned = |len: u32, tail: u32| len.saturating_sub(tail);
        let lens = [0u32, 1, 3, 4, 15, 16, 17, 47, 48, 64, 65_540, 172_800, 0x3fff_ffff, 0x7fff_fff0, 0x7fff_ffff];
        let strides = [1u32, 2, 4, 12, 16, 48, 64, 255, 2048, 0x00ff_ffff];
        for len in lens {
            for stride in strides {
                let last: u32 = len / stride;
                let far = [0, 1, 2, last.saturating_sub(1), last, last + 1, u32::MAX / stride, (u32::MAX / stride).saturating_add(1), 1 << 31, u32::MAX];
                for index in far {
                    let want = (u64::from(index) + 1) * u64::from(stride) <= u64::from(len);
                    let wide = u64::from(index) * u64::from(stride);
                    for starts in [signed(len, stride - 1), unsigned(len, stride - 1)] {
                        let got = wide >> 32 == 0 && (wide as u32) < starts;
                        assert_eq!(got, want, "len {len} stride {stride} index {index}");
                    }
                }
            }
        }
    }
}
