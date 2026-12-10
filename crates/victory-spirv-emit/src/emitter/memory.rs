//! Memory: the console's scalar, global, buffer and image accesses.
//!
//! Uses `PhysicalStorageBuffer` buffer device addresses from the root parameter
//! storage buffer (set 0) and combined image samplers from set 1.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg, Value};
use victory_shader::resource::{Address, CODE, REGISTER, Site, Source};
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::buffer_atomic::Rmw;
use super::d16::d16_channels;
use super::names::{ReadValue, WHOLE_DWORD, dwords, typed_dwords};
use super::typed::Packed;
use super::{Emitter, unsupported};
use crate::Error;

/// The bytes in one dword, the unit both offsets and indices count in.
const DWORD: u32 = 4;

/// The largest range a title's pages are ever imported over
/// (`victory-gpu`'s `resource::import_at`): the largest byte offset a
/// dereference can name and still land somewhere the device has memory.
const IMPORT_SPAN: u64 = 64 << 20;

/// The console's LDS, in dwords: 64 KiB of scratch per workgroup. A fixed
/// length because Vulkan does not allow a variable of a runtime array.
pub(crate) const LDS_DWORDS: u32 = 16_384;

/// Dwords a push constant block may hold: Vulkan's guaranteed 128 bytes.
pub(crate) const PUSH_CONSTANT_DWORDS: u32 = 32;

impl<'a> Emitter<'a> {
    /// One memory instruction, dispatched by its encoding.
    pub(crate) fn memory(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        match &inst.fields {
            Fields::Smem { .. } => self.smem(b, inst),
            Fields::Flat { .. } => self.flat(b, inst),
            Fields::Ds { .. } => self.ds(b, inst),
            // A descriptor-built buffer (MUBUF/MTBUF) names its resource by
            // four dwords the program assembles; which descriptor that is
            // belongs to the tracer (`Resources::descriptors`), and
            // [`Emitter::address`] already answers with the address of that
            // descriptor's own root parameter. So a typed buffer access is a
            // flat one over the traced address, which is what the console's
            // unified memory makes it.
            Fields::Buffer { .. } => self.buffer(b, inst),
            // An image access needs a descriptor, a sampler and a format,
            // none of which this emitter can state yet; refusing is the only
            // honest answer.
            Fields::Image { .. }
                if super::bvh_node::node_test_on() && super::bvh::is_node_test(inst.name()) =>
            {
                self.node_test(b, inst)
            }
            Fields::Image { .. } if super::bvh::is_node_test(inst.name()) => {
                self.image_bvh(b, inst)
            }
            Fields::Image { .. } if inst.name().starts_with("image_store") => {
                self.image_store(b, inst)
            }
            Fields::Image { .. } if inst.name() == "image_get_resinfo" => {
                self.image_get_resinfo(b, inst)
            }
            Fields::Image { .. } if inst.name().starts_with("image_load") => {
                self.image_load(b, inst)
            }
            Fields::Image { .. } => self.image_sample(b, inst),
            _ => Err(unsupported(inst)),
        }
    }

    /// A scalar load: `s_load_dword*` through a root parameter.
    ///
    /// Every dword of the result is one `OpLoad` of one `u32`, in register
    /// order, so the arm does not depend on the shape of the load.
    fn smem(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        if self.heap_skips_load() {
            return Ok(());
        }
        if self.heap_buffer_load(b, inst)? {
            return Ok(());
        }
        let Fields::Smem {
            data,
            offset: smem_off,
            soffset,
            ..
        } = &inst.fields
        else {
            return Err(unsupported(inst));
        };
        let Some(Operand::Scalar { code, .. }) = *data else {
            return Err(unsupported(inst));
        };
        let n = dwords(inst.name()).ok_or_else(|| unsupported(inst))?;
        let (base_u64, offset) = match self.access_base(inst)? {
            AccessBase::Direct(address) => {
                // The constant table after the program's own code is read from
                // the code itself.
                if address.param == CODE {
                    let mut offset = self.byte_offset(b, address)?;
                    if inst.name().starts_with("s_buffer_") {
                        offset = self.add_smem_offset(b, inst, offset, *smem_off, *soffset);
                    }
                    return self.code_read(b, offset, n, |k| Reg::S(code.wrapping_add(k)));
                }
                let base_u64 = self.base_address(b, inst, address)?;
                let mut offset = self.byte_offset(b, address)?;
                if inst.name().starts_with("s_buffer_") {
                    offset = self.add_smem_offset(b, inst, offset, *smem_off, *soffset);
                }
                (base_u64, offset)
            }
            AccessBase::Table(table_addr) => {
                let zero = b.constant_u32(0);
                let base_u64 = self.resolve_table_address(b, inst, table_addr, true, zero)?;
                let offset = self.add_smem_offset_from_zero(b, inst, *smem_off, *soffset);
                (base_u64, offset)
            }
        };
        self.guarded_load_u64(b, base_u64, offset, n, |k| Reg::S(code.wrapping_add(k)))
    }

    /// MUBUF/MTBUF: a typed buffer access through a descriptor's address.
    ///
    /// The console's descriptors hold the base address of the memory they
    /// describe, and the tracer resolves which root parameter that came
    /// from, so the access is the same `OpLoad`/`OpStore` through a physical
    /// pointer a flat access is. `buffer_load_dwordx3` reads three dwords
    /// the way `global_load_dwordx3` does, which is why only the field
    /// shape differs.
    fn buffer(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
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
            // MUBUF's typed loads carry no format at all: the descriptor's
            // data format converts them, and every `Buffer<T>` this title
            // declares is a buffer of 32-bit elements, so the register holds
            // the buffer's own dword and the access is the dword one. A
            // `T` that is not a dword would need the conversion the MTBUF
            // forms are refused for, and this path cannot tell the two apart.
            (None, None) if name.contains("format_") => {
                typed_dwords(name, WHOLE_DWORD).ok_or_else(|| unsupported(inst))?
            }
            (None, None) => dwords(name).ok_or_else(|| unsupported(inst))?,
        };
        let is_mubuf_format = format.is_none() && d16.is_none() && name.contains("format_");
        let mut in_code = false;
        let access_base = self.access_base(inst)?;
        let default_stride = b.constant_u32(u32::from(n) * DWORD);
        let allow_fallback = !storing && rmw.is_none();
        // Resolve the view's element stride once when `idxen` or MUBUF
        // `buffer_{load,store}_format_*` needs it (e.g. `buffer_store_format_xyzw`
        // targeting a 4-byte `R32_UINT` counter has stride 4, not 16).
        // For loads, combine address + stride into one `ptr_check_admits` call.
        let mut resolved_table_base: Option<Id> = None;
        let table_stride = if (*idxen || is_mubuf_format)
            && let AccessBase::Table(table_addr) = access_base
        {
            if allow_fallback {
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
        let mut offset = match access_base {
            AccessBase::Direct(address) => {
                in_code = address.param == CODE;
                self.byte_offset(b, address)?
            }
            AccessBase::Table(_) => b.constant_u32(0),
        };
        if *constant != 0 {
            let add = b.constant_u32(u32::from(*constant));
            offset = b.iadd(self.types.u32_, offset, add);
        }
        if !matches!(
            soffset,
            Operand::Scalar { code: 125, .. } | Operand::Const(128)
        ) {
            let bits = self.bits_of(b, inst, *soffset);
            let add = b.bitcast(self.types.u32_, bits);
            offset = b.iadd(self.types.u32_, offset, add);
        }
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
            let scaled = b.imul(self.types.u32_, idx, stride);
            offset = b.iadd(self.types.u32_, offset, scaled);
        }
        if *offen {
            let Operand::Vector { reg, .. } = *addr else {
                return Err(unsupported(inst));
            };
            let off_reg = if *idxen { reg.wrapping_add(1) } else { reg };
            let Some(value) = self.load_i32(b, self.read_value(inst, Reg::V(off_reg))) else {
                return Err(unsupported(inst));
            };
            let bits = b.bitcast(self.types.u32_, value);
            offset = b.iadd(self.types.u32_, offset, bits);
        }
        let base_u64 = match access_base {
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
                    self.resolve_table_address(b, inst, table_addr, allow_fallback, access_end)?
                }
            }
        };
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
        if let Some(sub) = super::subdword::sub_kind(name) {
            return if storing {
                self.sub_store(b, inst, sub, (base_u64, offset), reg)
            } else {
                self.sub_load(b, sub, (base_u64, offset), reg)
            };
        }
        if let Some(channels) = d16 {
            return self.buffer_d16(b, inst, (base_u64, offset), reg, channels, storing);
        }
        if let Some(rmw) = rmw {
            return self.buffer_atomic(b, inst, rmw, (base_u64, offset), reg, cache.glc.then_some(reg));
        }
        // A packed format: the dword is read once and each channel converted
        // out of it, which is the console's per-channel conversion.
        if let Some(packed) = packed {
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
            return Ok(());
        }
        if storing {
            let mut vals = Vec::with_capacity(usize::from(n));
            for k in 0..n {
                let value = self.load_i32(b, self.read_value(inst, Reg::V(reg.wrapping_add(k))));
                let Some(value) = value else {
                    return Err(unsupported(inst));
                };
                vals.push(b.bitcast(self.types.u32_, value));
            }
            if let Some(span) = format_span
                && n > 1
            {
                for (k, &val) in vals.iter().enumerate() {
                    let byte_pos = b.constant_u32((k as u32) * DWORD);
                    let in_stride = b.ult(self.types.bool_, byte_pos, span);
                    let then_blk = b.reserve_label();
                    let merge_blk = b.reserve_label();
                    b.selection_merge(merge_blk, 0);
                    b.branch_conditional(in_stride, then_blk, merge_blk);
                    b.label(then_blk.label);
                    let dw_off = if k == 0 {
                        offset
                    } else {
                        b.iadd(self.types.u32_, offset, byte_pos)
                    };
                    self.guarded_store_u64(b, base_u64, dw_off, &[val])?;
                    b.branch(merge_blk);
                    b.label(merge_blk.label);
                }
                return Ok(());
            }
            self.guarded_store_u64(b, base_u64, offset, &vals)
        } else {
            if let Some(span) = format_span
                && n > 1
            {
                let zero_i = b.constant_i32(0);
                for k in 0..n {
                    let dst_reg = Reg::V(reg.wrapping_add(k));
                    self.store_i32(b, dst_reg, zero_i);
                    let byte_pos = b.constant_u32(u32::from(k) * DWORD);
                    let in_stride = b.ult(self.types.bool_, byte_pos, span);
                    self.flush_and_clear_ssa(b);
                    let then_blk = b.reserve_label();
                    let merge_blk = b.reserve_label();
                    b.selection_merge(merge_blk, 0);
                    b.branch_conditional(in_stride, then_blk, merge_blk);
                    b.label(then_blk.label);
                    let dw_off = if k == 0 {
                        offset
                    } else {
                        b.iadd(self.types.u32_, offset, byte_pos)
                    };
                    self.guarded_load_u64(b, base_u64, dw_off, 1, |_| dst_reg)?;
                    self.flush_and_clear_ssa(b);
                    b.branch(merge_blk);
                    b.label(merge_blk.label);
                }
                return Ok(());
            }
            self.guarded_load_u64(b, base_u64, offset, n, |k| Reg::V(reg.wrapping_add(k)))
        }
    }

    /// The address the tracer found for the instruction being emitted.
    pub(super) fn address(&self, inst: &Inst) -> Result<Address, Error> {
        match self.access_base(inst)? {
            AccessBase::Direct(a) | AccessBase::Table(a) => Ok(a),
        }
    }

    /// Whether this access reads directly from a root parameter or indirectly
    /// through a descriptor loaded out of a descriptor table.
    fn access_base(&self, inst: &Inst) -> Result<AccessBase, Error> {
        let site = self.site;
        if let Some((_, address)) = self.res.scalar.iter().find(|(at, _)| *at == site) {
            return Ok(AccessBase::Direct(*address));
        }
        if let Some(d) = self.res.descriptors.iter().find(|d| d.site == site) {
            if let Some(base) = first_access_base(&d.source, &self.res.scalar) {
                return Ok(base);
            }
        }
        Err(Error::Unsupported {
            offset: inst.machine.offset,
            what: "an access with no address the tracer found",
        })
    }

    /// The physical pointer a root parameter's address starts at.
    ///
    /// The pointer designates a runtime array of dwords, not one dword: the
    /// byte offset is an index into memory, so the chain has to walk into
    /// something. Pointing at the element made every access "OpAccessChain
    /// reached non-composite type while indexes still remain to be
    /// traversed".
    /// The 64-bit device address of `address`'s root parameter, before
    /// converting to a physical pointer.
    pub(crate) fn base_address(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        address: Address,
    ) -> Result<Id, Error> {
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            let at = SAID.fetch_add(1, Ordering::Relaxed) + 1;
            let dynamic = address.dynamic.is_some();
            if (dynamic && at <= 16) || (!dynamic && at <= 4) {
                tracing::warn!(
                    n = at,
                    param = address.param,
                    offset = format_args!("{:#x}", address.offset),
                    dynamic,
                    term = ?address.dynamic,
                    "a physical base a shader builds"
                );
            }
        }
        if address.param == CODE {
            return Err(Error::Unsupported {
                offset: 0,
                what: "the program's own constant table",
            });
        }
        // A register address names a place in title memory rather than a
        // Vulkan binding: its 64-bit value is built from the registers the
        // program computed, exactly as `flat.rs` builds one for a `global_*`
        // access. A console title's memory is one address space, so a typed or
        // scalar access through such a descriptor reads the same memory.
        if address.param == REGISTER {
            if let Some(base) = self.register_base_of(b, inst, address)? {
                return Ok(base);
            }
        }
        self.parameter_value(b, address.param)
    }

    /// The byte offset of `address` within its parameter, as a `u32`.
    ///
    /// When the device does **not** carry `robustBufferAccess2`, the offset
    /// is clamped to [`victory_shader::emit::RAW_OFFSET_MAX`] before it is
    /// used. That is the console's own rule spelled out: an access past the
    /// end of a buffer answers zero rather than faulting, and a pointer
    /// built from an offset no buffer has is the fault. The clamp is two
    /// instructions and the driver keeps them; a device that carries the
    /// rule skips both, which is why the switch is part of the cache key and
    /// not a runtime decision.
    pub(crate) fn byte_offset(&mut self, b: &mut Builder, address: Address) -> Result<Id, Error> {
        let Some(d) = address.dynamic else {
            return Ok(b.constant_u32(address.offset.min(IMPORT_SPAN as u32)));
        };
        let base = b.constant_u32(address.offset);
        let Some(value) = self.load_addr_term(b, d) else {
            return Err(Error::Unsupported {
                offset: 0,
                what: "an untracked dynamic address term",
            });
        };
        let bits = b.bitcast(self.types.u32_, value);
        let offset = b.iadd(self.types.u32_, base, bits);
        // Always clamped, and the exemption `robustBufferAccess2` used to give
        // is gone. That feature clamps to the *physical device's* address
        // space, not to a buffer's range, so a shader's computed address that
        // lands outside every one of our imports -- a descriptor slot, a
        // register the tracer could not follow, an index past the buffer -- is
        // still dereferenced as device memory, and the GPU faults and loses the
        // device with no validation message. Measured: this title's frame-3
        // draws, with 0 VUIDs and a device lost four seconds later on
        // `device_wait_idle`. Keeping the console's own rule (an access past a
        // buffer reads zero) inside the shader is the only version of it that
        // holds for a *physical* pointer.
        // The ceiling is the largest range this backend ever imports
        // (`resource::import_at` caps a range at 64 MiB), not the 2 GiB
        // `RAW_OFFSET_MAX`: an address that is wrong-but-plausible must land
        // inside some import, because anything past the import is unmapped
        // device memory and the GPU faults with no validation message at all.
        let ceiling = b.constant_u32(IMPORT_SPAN as u32);
        // `offset > RAW_OFFSET_MAX ? RAW_OFFSET_MAX : offset`: `OpSelect`
        // needs a scalar condition, which `UGreaterThan` is.
        let over = b.ugt(self.types.bool_, offset, ceiling);
        Ok(b.select(self.types.u32_, over, ceiling, offset))
    }
    /// The physical memory of a buffer, as a runtime array of dwords: the
    /// element type every `OpLoad`/`OpStore` here reads and writes. Made and
    /// laid out once in `Emitter::declare`, because the physical storage
    /// class requires an `ArrayStride` and decorating a cached type twice is
    /// "decorated with ArrayStride multiple times".
    pub(crate) fn physical_array(&self, _b: &mut Builder) -> Id {
        self.types.u32_array
    }

    /// The dword index for byte `offset`: `offset >> 2`.
    pub(crate) fn dword_index(&self, b: &mut Builder, offset: Id) -> Id {
        let two = b.constant_u32(2);
        b.shift_right_logical(self.types.u32_, offset, two)
    }

    /// The pointer to dword `k` from a precomputed dword `base_index`.
    pub(crate) fn dword_pointer_at(&self, b: &mut Builder, base: Id, base_index: Id, k: u8) -> Id {
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, self.types.u32_);
        let index = if k == 0 {
            base_index
        } else {
            let step = b.constant_u32(u32::from(k));
            b.iadd(self.types.u32_, base_index, step)
        };
        b.access_chain(ptr_ty, base, &[index])
    }

    /// The pointer to dword `k` of the buffer `base` at byte `offset`.
    pub(crate) fn dword_pointer(&self, b: &mut Builder, base: Id, offset: Id, k: u8) -> Id {
        let at = if k == 0 {
            offset
        } else {
            let step = b.constant_u32(u32::from(k) * DWORD);
            b.iadd(self.types.u32_, offset, step)
        };
        // The console's address is a byte address, so the dword index is
        // `at >> 2`, avoiding an integer division per dword.
        let index = self.dword_index(b, at);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, self.types.u32_);
        b.access_chain(ptr_ty, base, &[index])
    }

    /// The 64-bit device address that holds root parameter `param`'s value.
    fn parameter_value(&mut self, b: &mut Builder, param: usize) -> Result<Id, Error> {
        let Some(block) = self.parameters else {
            return Err(Error::Unsupported {
                offset: 0,
                what: "a root parameter with no parameter block",
            });
        };
        // `param` is an index into `program.layout`, whose entries are root
        // parameter / table ranges; `entry.slot` is the D3D12 root-signature
        // slot index that `SetGraphicsRoot*` writes into the block. Indexing
        // by `param` instead of `entry.slot` read unset slots (e.g. 22) as 0.
        let layout_entry = self.program.layout.get(param);
        let slot = match layout_entry {
            // The heap has no root-signature slot: its base has one of its own.
            Some(entry) if entry.root == victory_shader::RootType::ResourceHeap => {
                victory_shader::emit::RESOURCE_HEAP_SLOT
            }
            Some(entry) => u32::from(entry.slot),
            None => u32::try_from(param).map_err(|_| Error::Unsupported {
                offset: 0,
                what: "a root parameter beyond the parameter block",
            })?,
        };
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            if let Some(entry) = layout_entry
                && usize::from(entry.slot) != param
                && SAID.fetch_add(1, Ordering::Relaxed) < 8
            {
                tracing::info!(
                    param,
                    slot = entry.slot,
                    root = ?entry.root,
                    table_offset_dwords = entry.table_offset_dwords,
                    "mapped layout param index to root signature slot"
                );
            }
        }
        // A *table* read as a buffer base is a mismatch worth naming.
        //
        // `block[slot]` holds the table's base address; the descriptor a
        // buffer load wants is at `table + offset`, inside it. So a program
        // that says `root=Table` here and then does a `buffer_load` off the
        // value reads the table's own bytes as data, which is a plausible
        // shape of garbage and not a crash -- exactly the kind of wrong that
        // survives to a black frame. Printed once per (param, slot), because
        // the fix is at the layout, not per instruction.
        //
        // The value is *right* when `resolve_table_address` finds the view tag
        // in the slot it names (`s[code] == VIEW_TAG`), which is why this is a
        // warning and not a refusal: the emitter's own null-and-tag guarded
        // indirection is what makes a table a legitimate base here.
        if let Some(entry) = layout_entry
            && entry.root == victory_shader::RootType::Table
        {
            use std::collections::HashSet;
            use std::sync::OnceLock;
            static SAID: OnceLock<std::sync::Mutex<HashSet<(usize, u32)>>> = OnceLock::new();
            let seen = SAID.get_or_init(|| std::sync::Mutex::new(HashSet::new()));
            let first = seen
                .lock()
                .map(|mut seen| seen.insert((param, slot)))
                .unwrap_or(false);
            if first {
                tracing::warn!(
                    param,
                    slot,
                    table_offset_dwords = entry.table_offset_dwords,
                    "a descriptor table is a buffer base here: the slot's stamped \
                     device address is used when it carries the view tag, and the \
                     table's own bytes otherwise"
                );
            }
        }
        let cur_block = b.current_label();
        if let Some(cached) = self.addr_cache.get_param(cur_block, slot) {
            return Ok(cached);
        }
        // `block` is `struct { u64[] }`, so the chain is member 0, then the
        // element.
        let index = b.constant_u32(slot);
        // The block holds one 64-bit device address per root parameter, which
        // is what `OpConvertUToPtr` takes under the physical addressing model
        // this module declares.
        let u64_ = b.int(64, false);
        let ptr_ty = b.pointer(StorageClass::StorageBuffer, u64_);
        let array = b.runtime_array(u64_);
        let array_ty = b.pointer(StorageClass::StorageBuffer, array);
        let member = b.constant_u32(0);
        let array = b.access_chain(array_ty, block, &[member]);
        let at = b.access_chain(ptr_ty, array, &[index]);
        let value = b.load(u64_, at);
        // In the *shader*, this is the descriptor an `s_buffer_load` reads: a
        // device address the Vulkan side publishes into the block. A zero here
        // is a read of nothing, which is a black frame with no validation error
        // to say so -- so the value is named, and a disassembly of the module
        // (`spirv-dis` names OpName) can point at it.
        b.name(value, "root_parameter");
        self.addr_cache.put_param(cur_block, slot, value);
        Ok(value)
    }

    /// `block[slot]` as the shader loads it, for a probe.
    ///
    /// A root parameter that reads zero is a frame with no data and no
    /// validation message, so the one thing worth being able to see from
    /// outside is whether the value the shader *loads* is the address the host
    /// published. `VICTORY_VERTEX_TEST=root` exports its two dwords as colour
    /// channels, which turns "the block is bound and holds X" into a pixel.
    pub(crate) fn block_word(&mut self, b: &mut Builder, slot: u32) -> Option<Id> {
        let block = self.parameters?;
        let u64_ = b.int(64, false);
        let ptr_ty = b.pointer(StorageClass::StorageBuffer, u64_);
        let array = b.runtime_array(u64_);
        let array_ty = b.pointer(StorageClass::StorageBuffer, array);
        let member = b.constant_u32(0);
        let array = b.access_chain(array_ty, block, &[member]);
        let index = b.constant_u32(slot);
        let at = b.access_chain(ptr_ty, array, &[index]);
        Some(b.load(u64_, at))
    }

    /// The workgroup's shared memory, made once.
    ///
    /// A fixed array, not a runtime one: Vulkan allows `OpTypeRuntimeArray`
    /// only as the last member of a struct, so a variable of it is refused
    /// (VUID-StandaloneSpirv-OpTypeRuntimeArray-04680) and every compute
    /// shader that used LDS was one `spirv-val` error away from translating.
    /// The console's LDS is 64 KiB, which is [`LDS_DWORDS`] dwords; an access
    /// past the end is the title's own bug and reads whatever the host's
    /// array has there, as the console would read its own scratch.
    pub(crate) fn shared_memory(&mut self, b: &mut Builder) -> Id {
        if let Some(id) = self.shared {
            return id;
        }
        let array = b.array(self.types.u32_, super::lds_size::lds_dwords_for(self.program));
        let id = b.variable(array, StorageClass::Workgroup, None);
        self.shared = Some(id);
        id
    }
}

/// Whether a buffer access uses a root parameter directly or through a
/// descriptor table slot.
enum AccessBase {
    Direct(Address),
    Table(Address),
}

/// Resolves a descriptor's source to a direct root-parameter address or a
/// descriptor-table slot address.
fn first_access_base(source: &Source, scalar: &[(Site, Address)]) -> Option<AccessBase> {
    source.leaves().into_iter().find_map(|leaf| match leaf {
        Source::Built { address, .. } => Some(AccessBase::Direct(*address)),
        Source::Loaded { load, .. } => scalar
            .iter()
            .find(|(at, _)| at == load)
            .map(|(_, address)| AccessBase::Table(*address)),
        _ => None,
    })
}
