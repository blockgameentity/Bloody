//! Helper emission and SMEM table range checks for [`super::load_bounds`].

use std::cell::Cell;

use victory_shader::guard_flat::{ZEROS_AT, ZEROS_BYTES};
use victory_shader::ir::{Inst, Reg};
use victory_shader::resource::Address;
use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::Emitter;
use super::load_bounds::{Bound, FIELD_LIM4, Len, Raw, UNBOUNDED};
use super::memory_guard::{MIN_DEVICE_ADDRESS, VIEW_TAG};
use super::smem_bounds::SmemMode;
use super::untagged::Mode as UntaggedMode;
use super::view_direct::SlotRecord;
use crate::Error;

const _: () = assert!(ZEROS_AT.is_multiple_of(16) && ZEROS_BYTES >= 32);

impl<'a> Emitter<'a> {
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
                let row = self.smem_row(inst, table_addr, offset_const, n);
                if let Some(bound) = &mut self.view_bound {
                    bound.row = row;
                }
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
        // A dword of a granule the view cannot end inside is in range when the granule's first dword is.
        let leaders = self.smem_leaders(inst, table_addr, offset_const, n);
        let mut own = vec![None; usize::from(n)];
        let mut masks = Vec::new();
        for (k, &leader) in (0..n).zip(&leaders).filter(|(_, l)| **l != 0) {
            if leader == k {
                own[usize::from(k)] = self.dword_ok(b, &mut bound, k);
            }
            masks.push((k, own[usize::from(leader)]));
        }
        let row = self.smem_row(inst, table_addr, offset_const, n);
        if let Some(bound) = &mut self.view_bound {
            bound.row = row;
        }
        self.guarded_load_u64(b, base, offset, n, |k| Reg::S(code.wrapping_add(k)))?;
        self.mask_loaded(b, &masks, |k| Reg::S(code.wrapping_add(k)));
        Ok(())
    }

    /// Emits `resolve_table_bounds(table, offset, default stride) -> {address,
    /// stride, byte length, byte length - 3, byte length & !3, elements, format[, reach]}`.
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
        let mut default_fields = vec![zero64, default_stride, unb, unb_lim, unb4, unb, zero32];
        if direct {
            default_fields.push(zero32);
        }
        let default_ret = b.composite_construct(ret_ty, &default_fields);
        let out_var = self.new_variable(b, ret_ty);
        b.store(out_var, default_ret);
        let min_addr = b.constant_u64(MIN_DEVICE_ADDRESS);
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        let redirect_regs = self.resolve_redirect_on().then_some(self.guard_regs).flatten();
        let (ok, zeros) = if let Some(regs) = redirect_regs {
            // A zero or low guard header has no zero page at `header + ZEROS_AT`: skip the redirect and
            // return defaults instead of dereferencing `0 + ZEROS_AT`.
            let header = b.load(u64_, regs.header);
            let has_header = b.uge(bool_, header, min_addr);
            b.selection_merge(merge_block, 0);
            b.branch_conditional(has_header, then_block, merge_block);

            b.label(then_label);
            self.block = then_label;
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
            let zeros_off = b.constant_u64(ZEROS_AT as u64);
            let zeros = b.iadd(u64_, header, zeros_off);
            (ok, Some(zeros))
        } else {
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
            b.selection_merge(merge_block, 0);
            b.branch_conditional(ok, then_block, merge_block);

            b.label(then_label);
            self.block = then_label;
            (ok, None)
        };
        let (record, base) = match zeros {
            Some(zeros) => (self.slot_halves_redirect(b, table_u64, table_off, ok, zeros), None),
            None => {
                let array = self.physical_array(b);
                let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, array);
                let base = self.direct_ptr(b, ptr_ty, table_u64);
                (self.slot_record(b, base, table_u64, table_off), Some(base))
            }
        };
        let SlotRecord { tag, byte_len, lo, hi, stride: raw_stride } = record;
        let want = b.constant_u32(VIEW_TAG);
        let is_view = b.iequal(bool_, tag, want);
        let fmt_code = self.format_code_from_word(b, is_view, raw_stride);
        let stamped = self.strip(b, raw_stride);
        let lo64 = b.uconvert(u64_, lo);
        let hi64 = b.uconvert(u64_, hi);
        let shift = b.constant_u64(32);
        let hi_shifted = b.shift_left(u64_, hi64, shift);
        let dev_addr = b.bitwise_or(u64_, lo64, hi_shifted);
        let dev_addr = self.title_address(b, dev_addr);
        // `resolve_redirect_on` guarantees `untagged_mode() == UntaggedMode::Zero`.
        let untagged = match base {
            Some(base) => self.untagged_base(b, base, table_off, table_u64),
            None => zero64,
        };
        let addr = b.select(u64_, is_view, dev_addr, untagged);
        let has_stride = b.inotequal(bool_, stamped, zero32);
        let stamped_view = b.logical_and(bool_, is_view, has_stride);
        let stride = b.select(u32_, stamped_view, stamped, default_stride);
        let has_len = b.inotequal(bool_, byte_len, zero32);
        let capped = b.inotequal(bool_, byte_len, unb);
        let has_len = b.logical_and(bool_, has_len, capped);
        let bounded = b.logical_and(bool_, is_view, has_len);
        let len = b.select(u32_, bounded, byte_len, unb);
        let three = b.constant_u32(3);
        let lim = self.less_or_zero(b, len, three);
        // Under signed bounds, `less_or_zero(UNBOUNDED, 3)` is `0x7fff_fffc` while refusal returns
        // `UNBOUNDED - 3` (`0xffff_fffc`): keep field 3 exact on `!ok`.
        let lim = if zeros.is_some() { b.select(u32_, ok, lim, unb_lim) } else { lim };
        let keep = b.constant_u32(!3);
        let lim4 = b.bitwise_and(u32_, len, keep);
        // This body is emitted after `main`, so whether any call site reads the element count is
        // known: only an `idxen` load does, and a runtime division is not worth paying for none.
        let elems = if self.bounds.elems_used {
            let per = b.udiv(u32_, len, stride);
            b.select(u32_, bounded, per, unb)
        } else {
            unb
        };
        let mut out = vec![addr, stride, len, lim, lim4, elems, fmt_code];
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

    fn resolve_redirect_on(&self) -> bool {
        resolve_redirect_enabled()
            && super::zero_redirect::enabled()
            && self.guard_flat()
            && super::wide_loads::enabled()
            && self.untagged_mode() == UntaggedMode::Zero
    }
}

/// `VICTORY_RESOLVE_REDIRECT=1` (opt-in, off by default): `resolve_table_bounds{_root}` redirects
/// refused slot reads to `header + ZEROS_AT` instead of branching on `ok`.
pub(crate) fn resolve_redirect_enabled() -> bool {
    FORCE_RESOLVE_REDIRECT.with(Cell::get).unwrap_or_else(|| std::env::var_os("VICTORY_RESOLVE_REDIRECT").is_some_and(|v| v == "1"))
}

/// `VICTORY_BOUNDS_ROOT` (default on, `0` = the call takes the table's loaded address): a load
/// through a table that is a root parameter resolves it with `resolve_table_bounds_root(slot, ..)`.
pub(crate) fn root_enabled() -> bool {
    FORCE_ROOT.with(Cell::get).unwrap_or_else(|| std::env::var_os("VICTORY_BOUNDS_ROOT").is_none_or(|v| v != "0"))
}

thread_local! {
    static FORCE_ROOT: Cell<Option<bool>> = const { Cell::new(None) };
    static FORCE_RESOLVE_REDIRECT: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn force_root(on: Option<bool>) {
    FORCE_ROOT.with(|f| f.set(on));
}

#[cfg(test)]
pub(crate) fn force_resolve_redirect(on: Option<bool>) {
    FORCE_RESOLVE_REDIRECT.with(|f| f.set(on));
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

#[cfg(test)]
mod tests {
    use victory_spirv::ops::Op;

    use super::super::tests_view_direct::module;

    /// Every `OpLoad` result type's component count, for loads marked `Aligned`.
    fn aligned_loads(m: &[u8]) -> Vec<(u32, u32)> {
        let list = victory_spirv::parse::parse(m).expect("it parses");
        let lanes = |ty: u32| {
            list.iter()
                .find(|i| i.op == Op::TypeVector as u32 && i.operands[0] == ty)
                .map_or(1, |i| i.operands[2])
        };
        list.iter()
            .filter(|i| i.op == Op::Load as u32 && i.operands.len() == 5 && i.operands[3] == 2)
            .map(|i| (lanes(i.operands[0]), i.operands[4]))
            .collect()
    }

    /// The slot record is two `uvec4`s on 16 bytes, and the module is valid.
    #[test]
    fn a_descriptor_record_is_two_loads() {
        for load in [1, 2] {
            let m = module(true, 0, load, 0);
            let loads = aligned_loads(&m);
            assert_eq!(loads.iter().filter(|l| **l == (4, 16)).count(), 2, "{loads:?}");
            assert_eq!(crate::validate::validate(&m).reason(), None);
        }
    }
}

#[cfg(test)]
#[path = "tests_resolve_redirect.rs"]
mod redirect_tests;
