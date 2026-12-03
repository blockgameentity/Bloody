//! Memory: the console's scalar, global, buffer and image accesses.
//!
//! Uses `PhysicalStorageBuffer` buffer device addresses from the root parameter
//! storage buffer (set 0) and combined image samplers from set 1.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg, Value};
use victory_shader::resource::{Address, CODE, Site, Source};
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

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
const LDS_DWORDS: u32 = 16_384;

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
            Fields::Image { .. } => self.image_sample(b, inst),
            _ => Err(unsupported(inst)),
        }
    }

    /// A scalar load: `s_load_dword*` through a root parameter.
    ///
    /// Every dword of the result is one `OpLoad` of one `u32`, in register
    /// order, so the arm does not depend on the shape of the load.
    fn smem(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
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
                let base_u64 = self.base_address(b, address)?;
                let mut offset = self.byte_offset(b, address)?;
                if inst.name().starts_with("s_buffer_") {
                    offset = self.add_smem_offset(b, inst, offset, *smem_off, *soffset);
                }
                (base_u64, offset)
            }
            AccessBase::Table(table_addr) => {
                let base_u64 = self.resolve_table_address(b, table_addr)?;
                let zero = b.constant_u32(0);
                let offset = self.add_smem_offset(b, inst, zero, *smem_off, *soffset);
                (base_u64, offset)
            }
        };
        self.guarded_load_u64(b, base_u64, offset, n, |k| Reg::S(code.wrapping_add(k)))
    }

    /// A global (FLAT/GLOBAL) load or store, each lane at its own address:
    /// `global_load_dword*` and its stores.
    fn flat(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Flat { dst, data, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let name = inst.name();
        let storing = name.starts_with("global_store_") || name.starts_with("flat_store_");
        let n = dwords(name).ok_or_else(|| unsupported(inst))?;
        let address = self.address(inst)?;
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            let at = SAID.fetch_add(1, Ordering::Relaxed) + 1;
            if at <= 8 {
                tracing::warn!(
                    name,
                    at = format_args!("{:#x}", inst.machine.offset),
                    param = address.param,
                    offset = format_args!("{:#x}", address.offset),
                    dynamic = address.dynamic.is_some(),
                    "a buffer access's base"
                );
            }
        }
        let offset = self.byte_offset(b, address)?;
        if storing {
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err(unsupported(inst));
            };
            let mut vals = Vec::with_capacity(usize::from(n));
            for k in 0..n {
                let value = self.load_i32(b, self.read_value(inst, Reg::V(reg.wrapping_add(k))));
                let Some(value) = value else {
                    return Err(unsupported(inst));
                };
                vals.push(b.bitcast(self.types.u32_, value));
            }
            self.guarded_store(b, address, offset, &vals)
        } else {
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err(unsupported(inst));
            };
            self.guarded_load(b, address, offset, n, |k| Reg::V(reg.wrapping_add(k)))
        }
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
            offset: constant,
            offen,
            idxen,
            format,
            ..
        } = &inst.fields
        else {
            return Err(unsupported(inst));
        };
        let name = inst.name();
        let storing = name.starts_with("buffer_store_");
        // A typed access reads its channels through the descriptor's data
        // format, which the instruction names by number. A format whose
        // channels share one dword is converted channel by channel out of that
        // dword ([`super::typed`]); one whose channels are whole dwords needs
        // no conversion and is the plain dword access; anything else is
        // refused naming the format, so the tally says what is left.
        let packed = format.and_then(Packed::of).filter(|_| !storing);
        let n = match (packed, *format) {
            // One dword holds every channel of a packed format, so the access
            // reads one and the channels come out of it.
            (Some(_), _) => 1,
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
        let (base_u64, mut offset) = match self.access_base(inst)? {
            AccessBase::Direct(address) => {
                let base_u64 = self.base_address(b, address)?;
                let offset = self.byte_offset(b, address)?;
                (base_u64, offset)
            }
            AccessBase::Table(table_addr) => {
                let base_u64 = self.resolve_table_address(b, table_addr)?;
                (base_u64, b.constant_u32(0))
            }
        };
        if *constant != 0 {
            let add = b.constant_u32(u32::from(*constant));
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
            // Indexed MUBUF (`idxen=true`): `vaddr` is an element index, not a
            // byte offset (e.g. vec4 CBV rows of 16 bytes for `dwordx4`), so
            // it is scaled by the element's own size — one dword for a packed
            // format.
            let stride = b.constant_u32(u32::from(n) * DWORD);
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
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err(unsupported(inst));
        };
        // A packed format: the dword is read once and each channel converted
        // out of it, which is the console's per-channel conversion.
        if let Some(packed) = packed {
            self.guarded_load_u64(b, base_u64, offset, 1, |_| Reg::V(reg))?;
            let raw = {
                let value = self.read_value(inst, Reg::V(reg));
                self.load_i32(b, value).ok_or_else(|| unsupported(inst))?
            };
            for k in 0..packed.count() {
                let channel = self.packed_channel(b, raw, &packed, k);
                self.store_i32(b, Reg::V(reg.wrapping_add(k)), channel);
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
            self.guarded_store_u64(b, base_u64, offset, &vals)
        } else {
            self.guarded_load_u64(b, base_u64, offset, n, |k| Reg::V(reg.wrapping_add(k)))
        }
    }

    /// LDS: the workgroup's shared memory, one `Workgroup` variable.
    ///
    /// The console's LDS is a byte-addressed scratch space per workgroup.
    /// Vulkan's `Workgroup` storage class is exactly that, so the variable is
    /// a runtime array of dwords and an access indexes it by the address's
    /// dword index.
    fn ds(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            ..
        } = &inst.fields
        else {
            return Err(unsupported(inst));
        };
        let name = inst.name();
        let storing = name.starts_with("ds_write")
            || name.starts_with("ds_add")
            || name.starts_with("ds_sub");
        let n = dwords(name).ok_or_else(|| unsupported(inst))?;
        let shared = self.shared_memory(b);
        // The address is a dword offset: `offset0` plus what the lane
        // computed.
        let mut at = b.constant_i32(i32::from(*offset0));
        if let Some(Operand::Vector { reg, .. }) = *addr {
            let value = self.load_i32(b, self.read_value(inst, Reg::V(reg)));
            let Some(value) = value else {
                return Err(unsupported(inst));
            };
            at = b.iadd(self.types.i32_, value, at);
        }
        let at = b.uconvert(self.types.u32_, at);
        let ptr_ty = b.pointer(StorageClass::Workgroup, self.types.u32_);
        for k in 0..n {
            let index = if k == 0 {
                at
            } else {
                let step = b.constant_u32(u32::from(k));
                b.iadd(self.types.u32_, at, step)
            };
            let ptr = b.access_chain(ptr_ty, shared, &[index]);
            if storing {
                let Some(Operand::Vector { reg, .. }) = data.first().copied() else {
                    return Err(unsupported(inst));
                };
                let value = self.load_i32(b, self.read_value(inst, Reg::V(reg.wrapping_add(k))));
                let Some(value) = value else {
                    return Err(unsupported(inst));
                };
                let bits = b.bitcast(self.types.u32_, value);
                b.store(ptr, bits);
            } else {
                let Some(Operand::Vector { reg, .. }) = *dst else {
                    return Err(unsupported(inst));
                };
                let value = b.load(self.types.u32_, ptr);
                let bits = b.bitcast(self.types.i32_, value);
                self.store_i32(b, Reg::V(reg.wrapping_add(k)), bits);
            }
        }
        Ok(())
    }

    /// The address the tracer found for the instruction being emitted.
    fn address(&self, inst: &Inst) -> Result<Address, Error> {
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
    pub(crate) fn base_address(&mut self, b: &mut Builder, address: Address) -> Result<Id, Error> {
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
        let base = b.constant_u32(address.offset);
        let offset = match address.dynamic {
            None => base,
            Some(d) => {
                let Some(value) = self.load_i32(b, d) else {
                    return Err(Error::Unsupported {
                        offset: 0,
                        what: "an untracked dynamic address term",
                    });
                };
                let bits = b.bitcast(self.types.u32_, value);
                b.iadd(self.types.u32_, base, bits)
            }
        };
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

    /// The pointer to dword `k` of the buffer `base` at `offset`.
    pub(crate) fn dword_pointer(&self, b: &mut Builder, base: Id, offset: Id, k: u8) -> Id {
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, self.types.u32_);
        let at = if k == 0 {
            offset
        } else {
            let step = b.constant_u32(u32::from(k) * DWORD);
            b.iadd(self.types.u32_, offset, step)
        };
        // The console's address is a byte address, so the byte offset is the
        // index into a byte array; a `u32` element is what is read or
        // written, so the index is the byte offset over four.
        let four = b.constant_u32(DWORD);
        let index = b.udiv(self.types.u32_, at, four);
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
            static SAID: OnceLock<std::sync::Mutex<HashSet<(usize, u32)>>> =
                OnceLock::new();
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
    fn shared_memory(&mut self, b: &mut Builder) -> Id {
        if let Some(id) = self.shared {
            return id;
        }
        let array = b.array(self.types.u32_, LDS_DWORDS);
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

/// The dwords a typed (`*_format_*`) access reads, when its format needs no
/// conversion.
///
/// MTBUF's `format` field selects a per-channel conversion, and carries the
/// descriptor's data format as a number. Three formats are a whole dword wide
/// (`32_UINT`, `32_SINT`, `32_FLOAT`) and for those the register holds exactly
/// the bits the buffer holds, so the access is the plain dword one and what
/// the shader then treats the dword as is its own business. Every other format
/// converts (sign extension, unorm scaling, half packing), which is not
/// implemented, so this answers `None` and the caller refuses naming the
/// format.
/// `32_UINT`, `32_SINT` and `32_FLOAT` in GFX10's buffer data formats — the
/// one family a channel of which is a whole dword.
const WHOLE_DWORD: u8 = 20;

fn typed_dwords(name: &str, format: u8) -> Option<u8> {
    // The table's `32_*` families, whose indices `sp3::buffer_format` names.
    // An 8-, 16- or packed format converts (unorm scaling, sign extension, a
    // dword holding four bytes), which is not implemented.
    const DWORD_FORMATS: [u8; 12] = [
        20, 21, 22, // 32_UINT, 32_SINT, 32_FLOAT
        62, 63, 64, // 32_32_*
        72, 73, 74, // 32_32_32_*
        75, 76, 77, // 32_32_32_32_*
    ];
    // `format` here is a *format index* from the encoding, not a class: the
    // MUBUF case passes one of the whole-dword ones because it has none.
    if !DWORD_FORMATS.contains(&format) {
        return None;
    }
    let (_, channels) = name.rsplit_once("format_")?;
    // A `d16` form packs two halves into a dword, which a whole-dword format
    // is not.
    if channels.starts_with("d16") {
        return None;
    }
    match channels {
        "x" => Some(1),
        "xy" => Some(2),
        "xyz" => Some(3),
        "xyzw" => Some(4),
        _ => None,
    }
}

/// The dwords a load or store reads or writes, from its mnemonic.
///
/// The suffix is the hardware's own vocabulary (`dword`, `dwordx4`,
/// `ubyte`, `short`), so the count is a property of the name and not of the
/// encoding.
fn dwords(name: &str) -> Option<u8> {
    let rest = name
        .strip_prefix("s_load_")
        .or_else(|| name.strip_prefix("s_buffer_load_"))
        .or_else(|| name.strip_prefix("s_store_"))
        .or_else(|| name.strip_prefix("s_buffer_store_"))
        .or_else(|| name.strip_prefix("global_load_"))
        .or_else(|| name.strip_prefix("global_store_"))
        .or_else(|| name.strip_prefix("flat_load_"))
        .or_else(|| name.strip_prefix("flat_store_"))
        // A typed buffer read is the same dword count by the same suffix:
        // `buffer_load_dwordx3` reads the three dwords `s_buffer_load_dwordx3`
        // does, and refusing it left every shader that loads a struct through
        // a descriptor untranslated.
        .or_else(|| name.strip_prefix("buffer_load_"))
        .or_else(|| name.strip_prefix("buffer_store_"))
        .or_else(|| name.strip_prefix("ds_read_"))
        .or_else(|| name.strip_prefix("ds_write_"))?;

    Some(match rest {
        "dword" | "ubyte" | "sbyte" | "ushort" | "sshort" | "u8" | "i8" | "b32" => 1,
        "dwordx2" | "b64" => 2,
        "dwordx3" | "b96" => 3,
        "dwordx4" | "b128" => 4,
        "dwordx8" | "b256" => 8,
        "dwordx16" | "b512" => 16,
        _ => return None,
    })
}

/// The value `inst` reads from `reg`.
trait ReadValue {
    fn read_value(&self, inst: &Inst, reg: Reg) -> Value;
}

impl ReadValue for Emitter<'_> {
    fn read_value(&self, inst: &Inst, reg: Reg) -> Value {
        inst.read(reg).unwrap_or(Value(u32::MAX))
    }
}
