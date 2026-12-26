//! MUBUF/MTBUF: a typed buffer access through a descriptor's address.
//!
//! The console's descriptors hold the base address of the memory they
//! describe, and the tracer resolves which root parameter that came from, so
//! the access is the same `OpLoad`/`OpStore` through a physical pointer a flat
//! access is. `buffer_load_dwordx3` reads three dwords the way
//! `global_load_dwordx3` does, which is why only the field shape differs.
//! A load's range check against the descriptor (`VICTORY_LOAD_BOUNDS`) is
//! [`super::load_bounds`].

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_shader::resource::CODE;
use victory_spirv::builder::Builder;

use super::buffer_atomic::Rmw;
use super::d16::d16_channels;
use super::load_bounds::BoundInputs;
use super::memory::AccessBase;
use super::names::{ReadValue, WHOLE_DWORD, dwords, typed_dwords};
use super::typed::Packed;
use super::{Emitter, unsupported};
use crate::Error;

/// The bytes in one dword, the unit both offsets and indices count in.
const DWORD: u32 = 4;

impl<'a> Emitter<'a> {
    /// One MUBUF/MTBUF access.
    pub(super) fn buffer(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Buffer {
            data,
            addr,
            soffset,
            offset: constant,
            offen,
            idxen,
            format,
            cache,
            ..
        } = &inst.fields
        else {
            return Err(unsupported(inst));
        };
        let name = inst.name();
        let storing = name.starts_with("buffer_store_");
        let d16 = if format.is_none() {
            d16_channels(name)
        } else {
            None
        };
        let rmw = if name.starts_with("buffer_atomic_") {
            Some(Rmw::of(name).ok_or_else(|| unsupported(inst))?)
        } else {
            None
        };
        // A typed access reads its channels through the descriptor's data
        // format, which the instruction names by number. A format whose
        // channels share one dword is converted channel by channel out of that
        // dword ([`super::typed`]); one whose channels are whole dwords needs
        // no conversion and is the plain dword access; anything else is
        // refused naming the format, so the tally says what is left.
        // A `d16` form returns half pairs, which the conversion below does not make.
        let packed = format
            .and_then(Packed::of)
            .filter(|_| !storing && !name.contains("_d16"));
        let n = match (packed, *format) {
            _ if rmw.is_some() => 1,
            _ if d16.is_some() => d16.unwrap_or(1),
            // A packed format's value is `words()` dwords wide, and every
            // channel comes out of them.
            (Some(packed), _) => packed.words(),
            (None, Some(format)) => match typed_dwords(name, format) {
                Some(n) => n,
                None => {
                    return Err(Error::Unsupported {
                        offset: inst.machine.offset,
                        what: super::body::static_name(&format!("{name}, format {format}")),
                    });
                }
            },
            // MUBUF names the register count. The descriptor supplies the
            // element format and byte stride independently.
            (None, None) if name.contains("format_") => {
                typed_dwords(name, WHOLE_DWORD).ok_or_else(|| unsupported(inst))?
            }
            (None, None) => dwords(name).ok_or_else(|| unsupported(inst))?,
        };
        let is_mubuf_format = format.is_none() && d16.is_none() && name.contains("format_");
        let access_base = self.access_base(inst)?;
        let default_stride = b.constant_u32(u32::from(n) * DWORD);
        let allow_fallback = !storing && rmw.is_none();
        let in_code = matches!(access_base, AccessBase::Direct(a) if a.param == CODE);
        let texbuf = super::texbuf::wants(self.stage(), name);
        // `VICTORY_TYPED_FORMAT`: a MUBUF format access through a table view converts by the view's stamped format
        // code ([`super::typed_format`]); the tail below branches on it once the address and bounds are done.
        let typed_fmt = super::typed_format::enabled()
            && format.is_none()
            && rmw.is_none()
            && name.contains("format_")
            && matches!(access_base, AccessBase::Table(_));
        // `VICTORY_LOAD_BOUNDS`: a load through a stamped table view reads the
        // view's address, stride and byte length in one helper call.
        let bounded_view = match access_base {
            AccessBase::Table(table_addr) if allow_fallback && self.load_bounds_on() => {
                let stride_used = *idxen || is_mubuf_format;
                Some(self.table_view(b, inst, table_addr, stride_used.then_some(default_stride))?)
            }
            _ => None,
        };
        // `VICTORY_VIEW_DIRECT`: base, bound and stride from one resolve (`view_direct`); a load
        // `VICTORY_LOAD_BOUNDS` already bounds keeps that path.
        let view = match access_base {
            AccessBase::Table(t) if bounded_view.is_none() && self.view_direct() => {
                Some(self.resolve_table_view(b, inst, t, allow_fallback, default_stride)?)
            }
            _ => None,
        };
        // `VICTORY_VIEW_BOUNDED_LOADS` (the coarser whole-access check), when
        // `VICTORY_LOAD_BOUNDS` / `VICTORY_VIEW_DIRECT` do not already bound the load.
        let bounded_load = allow_fallback && bounded_view.is_none() && view.is_none() && super::view_bounds::enabled();
        // Resolve the view's element stride once when `idxen` or MUBUF
        // `buffer_{load,store}_format_*` needs it (e.g. `buffer_store_format_xyzw`
        // targeting a 4-byte `R32_UINT` counter has stride 4, not 16).
        // For loads, combine address + stride into one `ptr_check_admits` call.
        let mut resolved_table_base = bounded_view.map(|v| v.addr).or(view.map(|v| v.base));
        // A descriptor built around a root pointer carries its stride in its own dword 1.
        let built = if *idxen && matches!(access_base, AccessBase::Direct(_)) { self.built_stride() } else { None };
        let built = built.map(|s| b.constant_u32(s));
        let table_stride = if built.is_some() {
            built
        } else if let Some(view) = bounded_view {
            (*idxen || is_mubuf_format).then(|| self.view_stride(b, view))
        } else if let Some(v) = view {
            (*idxen || is_mubuf_format).then_some(v.stride)
        } else if (*idxen || is_mubuf_format)
            && let AccessBase::Table(table_addr) = access_base
        {
            if allow_fallback && !bounded_load {
                let (base, stride) =
                    self.resolve_table_load_and_stride(b, inst, table_addr, default_stride)?;
                resolved_table_base = Some(base);
                Some(stride)
            } else {
                Some(self.resolve_table_stride(b, inst, table_addr, default_stride)?)
            }
        } else {
            None
        };
        let format_span = if is_mubuf_format
            && let Some(stride) = table_stride
        {
            let narrower = b.ult(self.types.bool_, stride, default_stride);
            Some(b.select(self.types.u32_, narrower, stride, default_stride))
        } else {
            None
        };
        let mut soffset_add = None;
        let mut offset = match access_base {
            AccessBase::Direct(address) => self.byte_offset(b, address)?,
            AccessBase::Table(_) => b.constant_u32(0),
        };
        if !matches!(
            soffset,
            Operand::Scalar { code: 125, .. } | Operand::Const(128)
        ) {
            let bits = self.bits_of(b, inst, *soffset);
            let add = b.bitcast(self.types.u32_, bits);
            soffset_add = Some(add);
            offset = b.iadd(self.types.u32_, offset, add);
        }
        let mut index = None;
        let mut scaled = None;
        if *idxen {
            let Operand::Vector { reg, .. } = *addr else {
                return Err(unsupported(inst));
            };
            let Some(value) = self.load_i32(b, self.read_value(inst, Reg::V(reg))) else {
                return Err(unsupported(inst));
            };
            let idx = b.bitcast(self.types.u32_, value);
            // Indexed MUBUF (`idxen=true`): `vaddr` is an element index, scaled
            // by the descriptor's `StructureByteStride` / typed element size
            // (stamped at `+24` for table views, falling back to `n * 4`).
            let stride = table_stride.unwrap_or(default_stride);
            let product = b.imul(self.types.u32_, idx, stride);
            offset = b.iadd(self.types.u32_, offset, product);
            (index, scaled) = (Some(idx), Some(product));
        }
        // The range-checked offset: the instruction's constant plus the
        // `offen` VGPR (never `soffset`, never the index).
        let mut rel = b.constant_u32(u32::from(*constant));
        let rel_const = (!*offen).then_some(u32::from(*constant));
        if *offen {
            let Operand::Vector { reg, .. } = *addr else {
                return Err(unsupported(inst));
            };
            let off_reg = if *idxen { reg.wrapping_add(1) } else { reg };
            let Some(value) = self.load_i32(b, self.read_value(inst, Reg::V(off_reg))) else {
                return Err(unsupported(inst));
            };
            let bits = b.bitcast(self.types.u32_, value);
            rel = if *constant == 0 { bits } else { b.iadd(self.types.u32_, rel, bits) };
        }
        if *offen || *constant != 0 {
            offset = b.iadd(self.types.u32_, offset, rel);
        }
        let mut base_u64 = match access_base {
            AccessBase::Direct(address) => {
                if in_code {
                    b.constant_u64(0)
                } else {
                    self.base_address(b, inst, address)?
                }
            }
            AccessBase::Table(table_addr) => {
                if let Some(base) = resolved_table_base {
                    base
                } else if bounded_load {
                    let span = match super::subdword::sub_kind(name) {
                        Some(sub) => b.constant_u32(sub.bits / 8),
                        None => format_span.unwrap_or(default_stride),
                    };
                    let end = self.access_end(b, offset, span);
                    self.resolve_table_bounded(b, inst, table_addr, end)?
                } else {
                    let access_end = if allow_fallback {
                        b.constant_u32(0)
                    } else {
                        let span = format_span.unwrap_or(default_stride);
                        let end = b.iadd(self.types.u32_, offset, span);
                        // Guard against 32-bit wraparound: if `end < offset`, pass 0 so
                        // `resolve_table_address` discards the write.
                        let wrapped = b.ult(self.types.bool_, end, offset);
                        let zero32 = b.constant_u32(0);
                        b.select(self.types.u32_, wrapped, zero32, end)
                    };
                    self.resolve_store_base(b, inst, table_addr, allow_fallback, access_end)?
                }
            }
        };
        // RDNA2 leaves `soffset` out of the range check (`victory_isa_ref::buffer`): the stamped length
        // bounds `rel + span`, the guard range still bounds the whole address.
        // Likewise an access with no index through a structured view is bounded by the index alone.
        let view = match view {
            Some(v) => Some(self.view_console_bound(b, v, soffset_add, *idxen)),
            None => None,
        };
        if self.view_direct() && !in_code && bounded_view.is_none() {
            let root = match access_base {
                AccessBase::Direct(address) => Some(address),
                AccessBase::Table(_) => None,
            };
            self.bind_view(b, view, root, base_u64);
        }
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err(unsupported(inst));
        };
        if in_code {
            if storing || rmw.is_some() || d16.is_some() || packed.is_some() {
                return Err(Error::Unsupported {
                    offset: inst.machine.offset,
                    what: "a typed or atomic access to the program's own code",
                });
            }
            return self.code_read(b, offset, n, |k| Reg::V(reg.wrapping_add(k)));
        }
        // The load's range check: a whole-access condition folds into the
        // base (a null base reads zero on every path below), the per-dword
        // tail of a plain `dwordxN` masks the registers after the load.
        let bound = if !allow_fallback {
            None
        } else {
            let inputs = BoundInputs { rel, rel_const, index, scaled, view: bounded_view };
            self.load_bound(b, access_base, &inputs)
        };
        let sub = super::subdword::sub_kind(name);
        let whole_bytes = match (packed, sub) {
            // The element is all or nothing: `8_*` single 1 byte, `16_*` and `8_8_*` 2.
            (Some(p), _) if p.narrow() => Some(if matches!(*format, Some(1 | 2 | 5 | 6)) { 1 } else { 2 }),
            (Some(p), _) => Some(u32::from(p.words()) * DWORD),
            (None, Some(s)) => Some(s.bits / 8),
            _ if d16.is_some() => Some(u32::from(n) * 2),
            // A typed view's element may be narrower than a dword: the range check is on its first byte.
            _ if is_mubuf_format => Some(if typed_fmt { 1 } else { DWORD }),
            _ => None,
        };
        let mut tail_masks = Vec::new();
        if let Some(mut bound) = bound {
            let first = match whole_bytes {
                Some(bytes) => self.whole_ok(b, &mut bound, bytes),
                None => self.dword_ok(b, &mut bound, 0),
            };
            base_u64 = match bounded_view {
                // `VICTORY_VIEW_DIRECT`: the descriptor's range and the guard's reach as one inline bound.
                Some(view) if self.view_direct() => {
                    self.bind_bounded_view(b, view, first);
                    base_u64
                }
                _ => self.bound_base(b, base_u64, first),
            };
            if whole_bytes.is_none() && format_span.is_none() {
                tail_masks = (1..n).map(|k| (k, self.dword_ok(b, &mut bound, k))).collect();
            }
        }
        if let Some(view) = bounded_view
            && self.view_direct()
            && self.view_bound.is_none()
        {
            self.bind_bounded_view(b, view, None);
        }
        // `VICTORY_WIDE_STRUCTS`: dwords of one element, the element known to start on a row.
        if let (AccessBase::Table(table), Some(_), Some(at)) = (access_base, bounded_view, rel_const)
            && soffset_add.is_none()
            && whole_bytes.is_none()
            && format_span.is_none()
        {
            let row = self.struct_row(table, at, n);
            if let Some(bound) = &mut self.view_bound {
                bound.row = row;
            }
        }
        if let Some(sub) = sub {
            return if storing {
                self.sub_store(b, inst, sub, (base_u64, offset), reg)
            } else {
                self.sub_load(b, sub, (base_u64, offset), reg)
            };
        }
        let pre_format = typed_fmt
            .then(|| {
                bounded_view
                    .map(|v| self.view_field(b, v, super::load_bounds::FIELD_FORMAT))
                    .or_else(|| view.map(|v| v.format))
            })
            .flatten();
        if let Some(channels) = d16 {
            if typed_fmt && let AccessBase::Table(table_addr) = access_base {
                let a = super::typed_format::Access { base_u64, offset, reg, storing, named: channels, d16: true };
                return self.buffer_tail_typed(b, inst, table_addr, &a, pre_format, &mut |s, b| {
                    s.buffer_d16(b, inst, (base_u64, offset), reg, channels, storing)
                });
            }
            return self.buffer_d16(b, inst, (base_u64, offset), reg, channels, storing);
        }
        if let Some(rmw) = rmw {
            return self.buffer_atomic(b, inst, rmw, (base_u64, offset), reg, cache.glc.then_some(reg));
        }
        // A packed format: the dword is read once and each channel converted
        // out of it, which is the console's per-channel conversion.
        if let Some(packed) = packed {
            return self.packed_load(b, inst, packed, (base_u64, offset), reg);
        }
        let tail = super::texbuf::Tail {
            storing,
            n,
            reg,
            format_span,
            base_u64,
            offset,
        };
        match access_base {
            AccessBase::Table(table_addr) if texbuf || typed_fmt => {
                let memory = |s: &mut Self, b: &mut Builder| {
                    if !typed_fmt {
                        return s.buffer_plain_tail(b, inst, &tail);
                    }
                    let a = super::typed_format::Access { base_u64, offset, reg, storing, named: n, d16: false };
                    s.buffer_tail_typed(b, inst, table_addr, &a, pre_format, &mut |s, b| s.buffer_plain_tail(b, inst, &tail))
                };
                if texbuf {
                    self.buffer_tail_texbuf(b, inst, table_addr, &tail, memory)?;
                } else {
                    memory(self, b)?;
                }
            }
            _ => self.buffer_plain_tail(b, inst, &tail)?,
        }
        self.mask_loaded(b, &tail_masks, |k| Reg::V(reg.wrapping_add(k)));
        Ok(())
    }

    /// `tbuffer_load_format_*` of a format whose channels share dwords.
    fn packed_load(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        packed: Packed,
        at: (victory_spirv::Id, victory_spirv::Id),
        reg: u8,
    ) -> Result<(), Error> {
        let (base_u64, offset) = at;
        let name = inst.name();
        // An element narrower than a dword sits at a byte address: read the
        // dword that holds it and shift it down.
        let (offset, shift) = if packed.narrow() {
            let (aligned, shift) = self.dword_field(b, offset);
            (aligned, Some(shift))
        } else {
            (offset, None)
        };
        // The hardware writes only the channels the opcode names
        // (`_x` .. `_xyzw`): neither the staged dwords nor a channel the
        // format has beyond them may land in the registers after those.
        let named = name.rsplit_once("format_").map_or(0, |(_, c)| c.len() as u8);
        let words = packed.words_for(named);
        self.guarded_load_u64(b, base_u64, offset, words, |k| Reg::V(reg.wrapping_add(k)))?;
        let mut raw = Vec::with_capacity(usize::from(words));
        for k in 0..words {
            let value = self.read_value(inst, Reg::V(reg.wrapping_add(k)));
            let bits = self.load_i32(b, value).ok_or_else(|| unsupported(inst))?;
            let mut bits = b.bitcast(self.types.u32_, bits);
            if let (0, Some(shift)) = (k, shift) {
                bits = b.shift_right_logical(self.types.u32_, bits, shift);
            }
            raw.push(bits);
        }
        for k in 0..packed.count().min(named) {
            let channel = self.packed_channel(b, &raw, &packed, k);
            self.store_i32(b, Reg::V(reg.wrapping_add(k)), channel);
        }
        // The channels the instruction names and the format lacks.
        for k in packed.count()..named.min(4) {
            let value = self.missing_channel(b, &packed, k);
            self.store_i32(b, Reg::V(reg.wrapping_add(k)), value);
        }
        Ok(())
    }
}
