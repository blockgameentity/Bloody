//! Memory: the console's scalar, global, buffer and image accesses.
//!
//! Uses `PhysicalStorageBuffer` buffer device addresses from the root parameter
//! storage buffer (set 0) and combined image samplers from set 1.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_shader::resource::{Address, CODE, REGISTER, Site, Source};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::names::dwords;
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
            Fields::Smem { .. } => self.scoped_view(|e| e.smem(b, inst)),
            Fields::Flat { .. } => self.flat(b, inst),
            Fields::Ds { .. } => self.ds(b, inst),
            // A descriptor-built buffer (MUBUF/MTBUF) names its resource by
            // four dwords the program assembles; which descriptor that is
            // belongs to the tracer (`Resources::descriptors`), and
            // [`Emitter::address`] already answers with the address of that
            // descriptor's own root parameter. So a typed buffer access is a
            // flat one over the traced address, which is what the console's
            // unified memory makes it.
            Fields::Buffer { .. } => self.scoped_view(|e| e.buffer(b, inst)),
            // An image access needs a descriptor, a sampler and a format,
            // none of which this emitter can state yet; refusing is the only
            // honest answer.
            // The miss first: with no BVH built by us the node bytes are not a structure
            // (`victory_shader::bvh_miss`); else the real test, which refuses when it is off.
            Fields::Image { .. } if super::bvh::is_node_test(inst.name()) => {
                if super::bvh::miss_on() {
                    self.image_bvh(b, inst)
                } else {
                    self.node_test(b, inst)
                }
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
            Fields::Image { .. }
                if inst.name().starts_with("image_atomic_") && super::image_atomic::on() =>
            {
                self.image_atomic(b, inst)
            }
            Fields::Image { .. }
                if inst.name() == "image_get_lod" && super::image_lod::on() =>
            {
                self.image_get_lod(b, inst)
            }
            Fields::Image { .. } => self.image_sample(b, inst),
            _ => Err(unsupported(inst)),
        }
    }

    /// A scalar load, then the T# fields a program reads as numbers (`tsharp.rs`).
    fn smem(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        self.smem_load(b, inst)?;
        self.leave_merged_slots(b, inst)?;
        if let Fields::Smem { data: Some(Operand::Scalar { code, .. }), .. } = &inst.fields
            && let Some(dim) = dwords(inst.name()).and_then(|n| self.tsharp_site(inst, n))
            && !self.heap_skips_load()
        {
            self.synthesize_tsharp(b, *code, dim)?;
        }
        Ok(())
    }

    /// A scalar load: `s_load_dword*` through a root parameter.
    ///
    /// Every dword of the result is one `OpLoad` of one `u32`, in register
    /// order, so the arm does not depend on the shape of the load.
    fn smem_load(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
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
                if self.view_direct() {
                    self.bind_view(b, None, Some(address), base_u64);
                }
                let mut offset = self.byte_offset(b, address)?;
                if inst.name().starts_with("s_buffer_") {
                    offset = self.add_smem_offset(b, inst, offset, *smem_off, *soffset);
                } else if self.reads_counted_view(n, address) {
                    let lo = b.module().bound();
                    let out = self.load_counted_view(b, inst, base_u64, offset, code);
                    self.smem_ids.push((lo, b.module().bound()));
                    return out;
                }
                (base_u64, offset)
            }
            // `VICTORY_VIEW_DIRECT` under `VICTORY_SMEM_BOUNDS=whole`: one resolve bounds the view
            // by `min(stamped length, reach)` and the whole access `(o & !3) + 4n` must fit under
            // it (`smem_whole_ok`'s rule, `view_fits` at the load), no guard call.
            AccessBase::Table(table_addr)
                if self.view_direct() && self.smem_bounds() == super::smem_bounds::SmemMode::Whole =>
            {
                let stride = b.constant_u32(DWORD);
                let view = self.resolve_table_view_with(b, inst, table_addr, true, true, stride)?;
                self.bind_view(b, Some(view), None, view.base);
                let no_soff = matches!(soffset, Operand::Scalar { code: 125, .. } | Operand::Const(128));
                let offset = if no_soff {
                    let imm = *smem_off as u32;
                    let imm = if self.offsets_unclamped() { imm } else { imm.min(IMPORT_SPAN as u32) };
                    b.constant_u32(imm & !3)
                } else {
                    let offset = self.add_smem_offset_from_zero(b, inst, *smem_off, *soffset);
                    let mask = b.constant_u32(!3);
                    b.bitwise_and(self.types.u32_, offset, mask)
                };
                (view.base, offset)
            }
            // `VICTORY_SMEM_BOUNDS` / `VICTORY_LOAD_BOUNDS`: the hardware's per-dword rule (`load_bounds.rs`).
            AccessBase::Table(table_addr) if self.smem_bounds() != super::smem_bounds::SmemMode::Off => {
                let offset = self.add_smem_offset_from_zero(b, inst, *smem_off, *soffset);
                let no_soff = matches!(soffset, Operand::Scalar { code: 125, .. } | Operand::Const(128));
                let imm = *smem_off as u32;
                let imm = if self.offsets_unclamped() { imm } else { imm.min(IMPORT_SPAN as u32) };
                let at = (offset, no_soff.then_some(imm));
                let lo = b.module().bound();
                let out = self.smem_table_bounded(b, inst, table_addr, at, n, code);
                self.smem_ids.push((lo, b.module().bound()));
                return out;
            }
            // `VICTORY_VIEW_DIRECT`: one resolve, then the access under the view's bound.
            AccessBase::Table(table_addr) if self.view_direct() => {
                let stride = b.constant_u32(u32::from(n) * DWORD);
                let view = self.resolve_table_view(b, inst, table_addr, true, stride)?;
                self.bind_view(b, Some(view), None, view.base);
                (view.base, self.add_smem_offset_from_zero(b, inst, *smem_off, *soffset))
            }
            // `VICTORY_VIEW_BOUNDED_LOADS`: zero past the view's stamped byte length.
            AccessBase::Table(table_addr) if super::view_bounds::enabled() => {
                let offset = self.add_smem_offset_from_zero(b, inst, *smem_off, *soffset);
                let span = b.constant_u32(u32::from(n) * DWORD);
                let end = self.access_end(b, offset, span);
                (self.resolve_table_bounded(b, inst, table_addr, end)?, offset)
            }
            AccessBase::Table(table_addr) => {
                let zero = b.constant_u32(0);
                let base_u64 = self.resolve_table_address(b, inst, table_addr, true, zero)?;
                let offset = self.add_smem_offset_from_zero(b, inst, *smem_off, *soffset);
                (base_u64, offset)
            }
        };
        let lo = b.module().bound();
        let out = self.guarded_load_u64(b, base_u64, offset, n, |k| Reg::S(code.wrapping_add(k)));
        self.smem_ids.push((lo, b.module().bound()));
        out
    }

    /// The address the tracer found for the instruction being emitted.
    pub(super) fn address(&self, inst: &Inst) -> Result<Address, Error> {
        match self.access_base(inst)? {
            AccessBase::Direct(a) | AccessBase::Table(a) => Ok(a),
        }
    }

    /// Whether this access reads directly from a root parameter or indirectly
    /// through a descriptor loaded out of a descriptor table.
    pub(super) fn access_base(&self, inst: &Inst) -> Result<AccessBase, Error> {
        let site = self.site;
        if let Some((_, address)) = self.res.scalar.iter().find(|(at, _)| *at == site) {
            return Ok(AccessBase::Direct(*address));
        }
        if let Some(slot) = self.merged_slots.access(site) {
            return Ok(AccessBase::Table(slot));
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
            let o = address.offset;
            return Ok(b.constant_u32(if self.offsets_unclamped() { o } else { o.min(IMPORT_SPAN as u32) }));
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
        if self.offsets_unclamped() {
            return Ok(offset);
        }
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
}

/// Whether a buffer access uses a root parameter directly or through a
/// descriptor table slot.
#[derive(Clone, Copy)]
pub(super) enum AccessBase {
    Direct(Address),
    Table(Address),
}

/// Resolves a descriptor's source to a direct root-parameter address or a
/// descriptor-table slot address.
pub(super) fn first_access_base(source: &Source, scalar: &[(Site, Address)]) -> Option<AccessBase> {
    source.leaves().into_iter().find_map(|leaf| match leaf {
        Source::Built { address, .. } => Some(AccessBase::Direct(*address)),
        Source::Loaded { load, .. } => scalar
            .iter()
            .find(|(at, _)| at == load)
            .map(|(_, address)| AccessBase::Table(*address)),
        _ => None,
    })
}
