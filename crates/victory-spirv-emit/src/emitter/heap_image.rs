//! `VICTORY_DESC_HEAP=1`: sampled images and samplers read from the Vulkan
//! descriptor heap by index, instead of through a guarded read of the title's
//! T#/S# words (`docs/design/descheap.md`).
//!
//! Today a descriptor reaches `image_sample` as eight SGPRs that an
//! `s_load_dwordx8` read out of the title's table through the pointer guard
//! (`resolve_table_address` + `guarded_load_8`), then `s[rsrc+6]` is tested
//! for the view tag, masked into a Set 1 slot, dimension-checked and used to
//! index a bindless array. With the heap the host has already written a real
//! descriptor at the title's own heap index, so the shader needs only the
//! index: `table_index[slot] + offset / 32`. No load of descriptor bytes, no
//! guard, no tag, no dimension select (a descriptor the host could not make is
//! its stand-in of the right type).
//!
//! The slice that converts (the rest of the program is untouched and keeps
//! its Set 1 / guarded form): a plain `image_sample*` whose resource is a T#
//! loaded from a root **table** at a constant offset (`Source::Loaded`, no
//! dynamic term), and whose sampler is an immediate S# or a table S# at a
//! constant offset. A `s_load` whose every reader is a converted access is not
//! emitted at all.
//!
//! Host contract (`block` = the parameter block `parameter_value` reads):
//! - `block[TABLE_INDEX_BASE + slot]` = heap index (in descriptors) of the
//!   table the root argument `slot` points to, as a `u64` (low 32 bits used);
//!   resource tables count 32-byte descriptors in the resource heap, sampler
//!   tables 16-byte S# in the sampler heap (index `i` lives at `i * 32` bytes
//!   of ours, G4's single stride).
//! - sampler heap index [`IMMEDIATE_SAMPLER_BASE`] `+ n` is immediate sampler
//!   `n` of the translation (`Translation::samplers[n]`); `n` is a
//!   specialization constant (`SpecId n`) so a pipeline may relocate it.

use std::collections::{HashMap, HashSet};

use victory_shader::emit::{IMMEDIATE_SAMPLER_BASE, TABLE_INDEX_BASE};
use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Program, Reg, Value};
use victory_shader::native::{NativeProgram, RootType};
use victory_shader::resource::{Address, Resources, Role, Site, Source};
use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::{BuiltIn, StorageClass};

use super::image_sample::parse_sample_mods;
use super::{Emitter, ImageDim, ImageOp};
use crate::Error;

/// Table root slots whose heap index the host publishes: `TABLE_INDEX_BASE +
/// slot` must stay below the heap-base slots (59, 60).
const MAX_TABLE_SLOT: u8 = 20;

/// Whether the heap form carries the S# of a sample: under
/// `VICTORY_SAMPLER_STATE` each sample takes its sampler from the sampler heap
/// ([`Emitter::heap_sampler_slot`]). Without it, heap form uses one shared
/// sampler at heap slot 0.
pub const SAMPLER_STATE_IN_HEAP_FORM: bool = true;

/// Whether `VICTORY_SAMPLER_STATE` (default on; `0`/`off`/`false` disables) asked for the S# to be honoured.
fn sampler_state_requested() -> bool {
    super::switch::default_on("VICTORY_SAMPLER_STATE")
}

/// Whether heap form may be used, given the two switches.
pub fn form_allowed(heap: bool, sampler_state: bool) -> bool {
    heap && (!sampler_state || SAMPLER_STATE_IN_HEAP_FORM)
}

/// Whether a program of `stage` may take the heap form. Compute always (with
/// `VICTORY_DESC_HEAP=1`); pixel, vertex and mesh stages only with
/// `VICTORY_DESC_HEAP_GFX=1`, which is **static analysis only** until the graphics host
/// exists: a heap-form graphics module in a layout-ful pipeline is invalid.
pub(crate) fn enabled_for(stage: victory_shader::native::HwStage) -> bool {
    enabled()
        && (stage == victory_shader::native::HwStage::Cs
            || std::env::var_os("VICTORY_DESC_HEAP_GFX").is_some_and(|v| v == "1"))
}

/// Whether `VICTORY_DESC_HEAP=1` asked for heap descriptors ([`form_allowed`]).
pub(crate) fn enabled() -> bool {
    form_allowed(
        std::env::var_os("VICTORY_DESC_HEAP").is_some_and(|v| v == "1"),
        sampler_state_requested(),
    )
}

/// The device gate: a heap-form module needs `VK_EXT_descriptor_heap` (absent
/// on Pascal, or hidden by `VICTORY_CAPS_MASK=descriptor_heap`) and can never
/// run without it, so the host refuses to build one rather than bind a
/// layout-less pipeline the driver cannot make. Heap form is therefore opt-in
/// per run for a device that has the extension, never a default for all.
pub fn device_can_run_heap_form(extension: bool, uses_heap: bool) -> bool {
    extension || !uses_heap
}

/// Whether a finished module declares the descriptor-heap capability, i.e. its
/// pipeline must be created with the heap flag and bound to the heaps.
pub fn module_uses_descriptor_heap(spirv: &[u8]) -> bool {
    const OP_CAPABILITY: u32 = 17;
    const DESCRIPTOR_HEAP_EXT: u32 = 5128;
    let words = spirv.chunks_exact(4).skip(5);
    let words: Vec<u32> = words.map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut at = 0;
    while at < words.len() {
        let (n, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if n == 0 {
            break;
        }
        if op == OP_CAPABILITY && words.get(at + 1) == Some(&DESCRIPTOR_HEAP_EXT) {
            return true;
        }
        at += n;
    }
    false
}

/// Where a converted access finds its sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Samp {
    /// Immediate sampler `n` of the translation.
    Immediate(u32),
    /// Root table `slot`, `offset` descriptors (16-byte S#) from its start.
    Table { slot: u8, offset: u32 },
}

/// One converted `image_sample*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sample {
    /// Root slot of the T#'s table, and the descriptors from its start.
    slot: u8,
    offset: u32,
    sampler: Samp,
}

/// One converted `s_buffer_load_dword*`: a CBV/SRV from a root table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cbv {
    slot: u8,
    offset: u32,
}

/// Which accesses go through the heap, decided before emission.
#[derive(Debug, Default)]
pub(crate) struct HeapPlan {
    samples: HashMap<Site, Sample>,
    buffers: HashMap<Site, Cbv>,
    /// Converted samples that still read their S# words, with its first SGPR.
    sharp_read: HashMap<Site, u16>,
    /// `s_load`s nothing but converted accesses reads: not emitted.
    skip: HashSet<Site>,
    /// The immediate samplers, `s<n>` at position `n`.
    pub(crate) immediate: Vec<[u32; 4]>,
}

/// The heap variables and array types a module declared, made on first use.
pub(crate) struct HeapImg {
    /// Buffer descriptors of the resource heap, and the block `{ u32[] }` they are read through.
    chain: Option<super::heap_chain::HeapChain>,
    data: Id,
    resource_heap: Id,
    sampler_heap: Id,
    pointer: Id,
    stride: Id,
    arrays: HashMap<u32, Id>,
    sampler_array: Id,
    sampler_ty: Id,
    immediates: Vec<Id>,
}

impl HeapPlan {
    pub(crate) fn is_empty(&self) -> bool {
        self.samples.is_empty() && self.buffers.is_empty()
    }

    /// Whether the access at `site` is converted.
    pub(crate) fn converts(&self, site: Site) -> bool {
        self.samples.contains_key(&site) || self.buffers.contains_key(&site)
    }

    pub(crate) fn skips(&self, site: Site) -> bool {
        self.skip.contains(&site)
    }

    /// The scalar load `source` is a whole `first..` slice of, with the
    /// table address it reads when that is a plain root table.
    fn table_of<'a>(
        res: &'a Resources,
        program: &NativeProgram,
        source: &Source,
    ) -> Option<(Site, &'a Address, u32, u8)> {
        let Source::Loaded { load, first } = source else {
            return None;
        };
        let (_, a) = res.scalar.iter().find(|(at, _)| at == load)?;
        let param = program.layout.get(a.param)?;
        if param.root != RootType::Table
            || a.dynamic.is_some()
            || a.register.is_some()
            || param.slot > MAX_TABLE_SLOT
        {
            return None;
        }
        Some((*load, a, u32::from(*first), param.slot))
    }

    /// Decides the conversions of `ir`.
    pub(crate) fn build(program: &NativeProgram, ir: &Program, res: &Resources) -> HeapPlan {
        let mut plan = HeapPlan::default();
        let ss = super::sampler_pick::sampler_state_on();
        let mut loads: HashSet<Site> = HashSet::new();
        for (b, block) in ir.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if let Fields::Smem { data: Some(Operand::Scalar { .. }), base: Operand::Scalar { dwords: 4, .. }, .. } = &inst.fields
                    && inst.name().starts_with("s_buffer_load_dword")
                    && crate::emitter::names::dwords(inst.name()).is_some()
                {
                    let site = (b, i);
                    let d = res.descriptors.iter().find(|d| d.site == site && d.role == Role::Resource);
                    if let Some(d) = d
                        && let Some((load, a, first, slot)) = Self::table_of(res, program, &d.source)
                        && (a.offset + first * 4) % 32 == 0
                        && (a.offset + first * 4) / 32 < victory_shader::emit::HEAP_USER_SLOTS
                    {
                        loads.insert(load);
                        plan.buffers.insert(site, Cbv { slot, offset: (a.offset + first * 4) / 32 });
                    }
                    continue;
                }
                let Fields::Image { rsrc, sampler, dim, .. } = &inst.fields else {
                    continue;
                };
                let name = inst.name();
                if !name.starts_with("image_sample") {
                    continue;
                }
                let mods = parse_sample_mods(name);
                let (Operand::Scalar { .. }, Some(Operand::Scalar { code, dwords: 4 }), false) =
                    (*rsrc, sampler.as_ref(), mods.clamp)
                else {
                    continue;
                };
                let img_dim = ImageDim::for_op(*dim, ImageOp::Sample);
                if img_dim.is_ms() {
                    continue;
                }
                // A comparison converts only where `image_sample` compares every texel and
                // filters the results (`pcf`): a level-0 footprint that can be gathered. One
                // filtered depth compared afterwards is no filter, so the rest keep Set 1.
                let footprint = mods.lod_zero
                    && !(mods.derivs || mods.lod || mods.bias)
                    && super::gather::fits(img_dim)
                    && super::pcf::on()
                    && *code < 100;
                if mods.compare && !footprint {
                    continue;
                }
                let site = (b, i);
                let of = |role| res.descriptors.iter().find(|d| d.site == site && d.role == role);
                let (Some(img), Some(smp)) = (of(Role::Resource), of(Role::Sampler)) else {
                    continue;
                };
                // Phis and selects are several descriptors; a single leaf only.
                let Some((load, a, first, slot)) = Self::table_of(res, program, &img.source)
                else {
                    continue;
                };
                let bytes = a.offset + first * 4;
                if bytes % 32 != 0 || bytes / 32 >= victory_shader::emit::HEAP_USER_SLOTS {
                    continue;
                }
                let sampler = if ss {
                    // The S# is honoured by `heap_sampler_slot` from its own registers:
                    // a literal is a spec constant, anything else a run-time hash.
                    let _ = smp;
                    Samp::Immediate(0)
                } else { match &smp.source {
                    Source::Constant(words) if words.len() == 4 => {
                        let w = [words[0], words[1], words[2], words[3]];
                        let n = plan.immediate.iter().position(|s| *s == w).unwrap_or_else(|| {
                            plan.immediate.push(w);
                            plan.immediate.len() - 1
                        });
                        Samp::Immediate(n as u32)
                    }
                    other => {
                        let Some((sload, sa, sfirst, sslot)) = Self::table_of(res, program, other)
                        else {
                            continue;
                        };
                        let sbytes = sa.offset + sfirst * 4;
                        if sbytes % 16 != 0 || sbytes / 16 >= victory_shader::emit::SAMPLER_USER_SLOTS {
                            continue;
                        }
                        // A comparison reads the S#'s function and filter from its SGPRs.
                        if !mods.compare {
                            loads.insert(sload);
                        }
                        Samp::Table { slot: sslot, offset: sbytes / 16 }
                    }
                } };
                loads.insert(load);
                if ss || mods.compare {
                    plan.sharp_read.insert(site, u16::from(*code));
                }
                plan.samples.insert(site, Sample { slot, offset: bytes / 32, sampler });
            }
        }
        if ss && (plan.is_empty() || plan.leaves_a_sample(ir)) {
            // A sample left on Set 1 would need the S# array (set 1 binding 1), which a
            // heap pipeline does not map (a comparison would return raw depth): the module
            // stays legacy.
            return HeapPlan::default();
        }
        plan.skip = Self::dead_loads(ir, &plan, &loads);
        plan
    }

    /// Whether some sample or gather does not take its S# from the sampler heap: one
    /// that is not converted, or whose sampler operand is not four SGPRs.
    fn leaves_a_sample(&self, ir: &Program) -> bool {
        ir.blocks.iter().enumerate().any(|(b, blk)| {
            blk.insts.iter().enumerate().any(|(i, inst)| {
                let n = inst.name();
                matches!(inst.fields, Fields::Image { .. })
                    && !super::bvh::is_node_test(n)
                    && (n.starts_with("image_sample") || n.starts_with("image_gather4"))
                    && !self.sharp_read.get(&(b, i)).is_some_and(|code| *code < 100)
            })
        })
    }

    /// The loads among `loads` whose written values are read only by
    /// converted accesses (and by no phi).
    fn dead_loads(ir: &Program, plan: &HeapPlan, loads: &HashSet<Site>) -> HashSet<Site> {
        let mut written: HashMap<Value, Site> = HashMap::new();
        for &(b, i) in loads {
            for &(reg, v) in &ir.blocks[b].insts[i].writes {
                if matches!(reg, Reg::S(_)) {
                    written.insert(v, (b, i));
                }
            }
        }
        let mut live: HashSet<Site> = HashSet::new();
        for (b, block) in ir.blocks.iter().enumerate() {
            for phi in &block.phis {
                for v in &phi.args {
                    live.extend(written.get(v));
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                // A converted sample still reads its S#'s four SGPRs when it compares or
                // picks its sampler; its other reads are what the heap replaces.
                let sharp = plan.sharp_read.get(&(b, i));
                for &(reg, v) in &inst.reads {
                    let kept = !plan.converts((b, i))
                        || matches!((reg, sharp), (Reg::S(r), Some(&code)) if (code..code + 4).contains(&u16::from(r)));
                    if kept {
                        live.extend(written.get(&v));
                    }
                }
            }
        }
        loads.iter().copied().filter(|l| !live.contains(l)).collect()
    }
}

impl HeapImg {
    /// Declares what a module with converted accesses needs: the capability
    /// and extensions, the two heap variables, the stride and the sampler
    /// array.
    pub(crate) fn declare(b: &mut Builder, plan: &HeapPlan, words: Id) -> HeapImg {
        b.require_version(0x0001_0600);
        b.extension("SPV_KHR_untyped_pointers");
        b.extension("SPV_EXT_descriptor_heap");
        b.capability(victory_spirv::ops::Capability::UntypedPointersKHR);
        b.capability(victory_spirv::ops::Capability::DescriptorHeapEXT);
        let resource_heap = b.untyped_variable(StorageClass::UniformConstant, None);
        b.decorate_builtin(resource_heap, BuiltIn::ResourceHeapEXT);
        let sampler_heap = b.untyped_variable(StorageClass::UniformConstant, None);
        b.decorate_builtin(sampler_heap, BuiltIn::SamplerHeapEXT);
        let stride = b.constant_u32(32);
        let sampler_ty = b.sampler();
        let sampler_array = b.heap_array(sampler_ty, stride);
        let pointer = b.untyped_pointer(StorageClass::UniformConstant);
        // One specialization constant per immediate sampler: its heap index.
        // With `VICTORY_SAMPLER_STATE=1` each is named like the legacy path's (`sampler_spec`),
        // so the host sets it at pipeline creation to the *sampler heap slot* it wrote
        // that S# at (`desc_heap::sampler_slots`); default 0 = the stand-in sampler.
        let named = false; // heap sampler slots are named lazily by `heap_sampler_slot`
        let immediates = plan
            .immediate
            .iter()
            .enumerate()
            .map(|(n, w)| {
                let id = b.spec_constant_u32(IMMEDIATE_SAMPLER_BASE + n as u32, 0);
                if named {
                    let key = victory_shader::sampler_state::canonical(*w, false);
                    b.name(id, &victory_shader::sampler_spec::name(IMMEDIATE_SAMPLER_BASE + n as u32, false, key));
                }
                id
            })
            .collect();
        let chain = (!plan.buffers.is_empty()).then(|| super::heap_chain::HeapChain::declare(b, resource_heap));
        let data = if chain.is_some() {
            let t = b.struct_of(&[words]);
            b.decorate(t, victory_spirv::enums::Decoration::Block, &[]);
            b.member_decorate(t, 0, victory_spirv::enums::Decoration::Offset, &[0]);
            t
        } else {
            Id(0)
        };
        HeapImg {
            chain,
            data,
            resource_heap,
            sampler_heap,
            pointer,
            stride,
            arrays: HashMap::new(),
            sampler_array,
            sampler_ty,
            immediates,
        }
    }

    fn image_array(&mut self, b: &mut Builder, image_ty: Id) -> Id {
        let stride = self.stride;
        *self.arrays.entry(image_ty.0).or_insert_with(|| b.heap_array(image_ty, stride))
    }
}

impl<'a> Emitter<'a> {
    /// The converted form of the `image_sample*` at the current site, if any.
    pub(super) fn heap_sample(&self) -> Option<()> {
        self.heap_plan.samples.contains_key(&self.site).then_some(())
    }

    /// `block[slot]` as a `u32`: a table's heap index, cached per block.
    fn table_heap_index(&mut self, b: &mut Builder, root_slot: u8) -> Result<Id, Error> {
        let slot = TABLE_INDEX_BASE + u32::from(root_slot);
        let cur = b.current_label();
        let u32_ = self.types.u32_;
        if let Some(cached) = self.addr_cache.get_param(cur, slot) {
            return Ok(cached);
        }
        let Some(word) = self.block_word(b, slot) else {
            return Err(Error::Unsupported {
                offset: 0,
                what: "a heap table index with no parameter block",
            });
        };
        let index = b.uconvert(u32_, word);
        self.addr_cache.put_param(cur, slot, index);
        Ok(index)
    }

    /// `index` held inside the user range of the heap: a published index of
    /// `NO_INDEX` (a table outside the heap or past the cap) or an offset that
    /// would pass the end reads the last slot, never the reserved range.
    fn clamp_heap_index(&mut self, b: &mut Builder, index: Id) -> Id {
        let u32_ = self.types.u32_;
        let last = b.constant_u32(victory_shader::emit::HEAP_USER_SLOTS - 1);
        let over = b.ugt(self.types.bool_, index, last);
        b.select(u32_, over, last, index)
    }

    /// The heap-sampled `texel` of the access at the current site: loads the
    /// image and the sampler by index and runs `sample` on their combination.
    pub(super) fn heap_sampled(
        &mut self,
        b: &mut Builder,
        img_dim: ImageDim,
        sampler_slot: Option<Id>,
    ) -> Result<Id, Error> {
        let Some(&s) = self.heap_plan.samples.get(&self.site) else {
            return Err(Error::Unsupported { offset: 0, what: "a heap sample that was not planned" });
        };
        let u32_ = self.types.u32_;
        let table = self.table_heap_index(b, s.slot)?;
        let image_index = if s.offset == 0 {
            table
        } else {
            let k = b.constant_u32(s.offset);
            b.iadd(u32_, table, k)
        };
        let image_index = self.clamp_heap_index(b, image_index);
        // The legacy path ignores the S# and bakes one sampler into every view;
        // the heap form does the same: sampler heap slot 0 is that sampler.
        let sampler_index = match sampler_slot {
            Some(slot) => slot,
            None => b.constant_u32(0),
        };
        let _ = s.sampler;
        let binding = self.types.sampled_binding(img_dim, false);
        let Some(h) = self.heap_img.as_mut() else {
            return Err(Error::Unsupported { offset: 0, what: "a heap sample with no heap declared" });
        };
        let (heap, sheap, ptr) = (h.resource_heap, h.sampler_heap, h.pointer);
        let array = h.image_array(b, binding.image);
        let (sarray, sty) = (h.sampler_array, h.sampler_ty);
        let at = b.untyped_access_chain(ptr, array, heap, &[image_index]);
        let image = b.load(binding.image, at);
        let sat = b.untyped_access_chain(ptr, sarray, sheap, &[sampler_index]);
        let sampler = b.load(sty, sat);
        let combined = b.sampled_image(binding.sampled, image, sampler);
        Ok(combined)
    }

    /// Whether the `s_load` at the current site is not emitted.
    pub(super) fn heap_skips_load(&self) -> bool {
        self.heap_plan.skips(self.site)
    }
}


impl<'a> Emitter<'a> {
    /// `s_buffer_load_dword*` through the heap's buffer descriptor: no guarded
    /// descriptor read, no resolve, no stamp. Returns whether it was emitted.
    ///
    /// The descriptor's range bounds the access (the device's robust buffer
    /// access answers an out-of-range dword with 0, the console's rule).
    pub(super) fn heap_buffer_load(&mut self, b: &mut Builder, inst: &victory_shader::ir::Inst) -> Result<bool, Error> {
        let Some(&c) = self.heap_plan.buffers.get(&self.site) else {
            return Ok(false);
        };
        let Fields::Smem { data: Some(Operand::Scalar { code, .. }), offset, soffset, .. } = &inst.fields else {
            return Ok(false);
        };
        let Some(n) = crate::emitter::names::dwords(inst.name()) else {
            return Ok(false);
        };
        let u32_ = self.types.u32_;
        let table = self.table_heap_index(b, c.slot)?;
        let index = if c.offset == 0 {
            table
        } else {
            let k = b.constant_u32(c.offset);
            b.iadd(u32_, table, k)
        };
        let index = self.clamp_heap_index(b, index);
        let byte = self.add_smem_offset_from_zero(b, inst, *offset, *soffset);
        let first = self.dword_index(b, byte);
        let Some(h) = self.heap_img.as_ref() else {
            return Err(Error::Unsupported { offset: 0, what: "a heap buffer with no heap declared" });
        };
        let (chain, data) = (h.chain, h.data);
        let Some(chain) = chain else {
            return Err(Error::Unsupported { offset: 0, what: "a heap buffer with no buffer array" });
        };
        let buffer = chain.load_buffer(b, index);
        let ptr = chain.storage_pointer();
        let zero = b.constant_u32(0);
        for k in 0..n {
            let at = if k == 0 {
                first
            } else {
                let step = b.constant_u32(u32::from(k));
                b.iadd(u32_, first, step)
            };
            let p = b.untyped_access_chain(ptr, data, buffer, &[zero, at]);
            let word = b.load(u32_, p);
            let bits = b.bitcast(self.types.i32_, word);
            self.store_i32(b, Reg::S(code.wrapping_add(k)), bits);
        }
        Ok(true)
    }
}

/// Sampler heap slots below this are literal S# (`desc_heap::sampler_slots`); from here
/// up a run-time hash of the S# words picks `FIRST_HASHED + bucket % HASHED`.
pub const FIRST_HASHED_SLOT: u32 = victory_shader::emit::SAMPLER_FIRST_HASHED;
/// Slots of the hashed range: `SAMPLER_USER_SLOTS - FIRST_HASHED_SLOT - 1` (4,080 - 257 + 1).
pub const HASHED_SLOTS: u32 = victory_shader::emit::SAMPLER_HASHED_SLOTS;

impl<'a> Emitter<'a> {
    /// Whether this module is heap form under `VICTORY_SAMPLER_STATE=1`: every sample
    /// takes its sampler from the sampler heap.
    pub(super) fn heap_sampler_state(&self) -> bool {
        !self.heap_plan.is_empty() && super::sampler_pick::sampler_state_on()
    }

    /// The sampler heap slot (`u32`) of the S# in `sampler`'s four SGPRs: a literal is
    /// a specialization constant (named like the legacy path's, the host sets the slot
    /// it wrote that S# at), anything else `FIRST_HASHED_SLOT + bucket % HASHED_SLOTS`
    /// of the same run-time hash the legacy array index uses (the host writes the
    /// sampler there when it learns the words).
    pub(super) fn heap_sampler_slot(
        &mut self,
        b: &mut Builder,
        inst: &victory_shader::ir::Inst,
        sampler: Option<Operand>,
    ) -> Option<Id> {
        let Some(Operand::Scalar { code, .. }) = sampler else {
            return None;
        };
        if code >= 100 {
            return None;
        }
        if let Some(w) = self.literal_sharp_words(inst, code) {
            let key = (victory_shader::sampler_state::canonical(w, false), false);
            let spec = match self.sampler_specs.get(&key) {
                Some(id) => *id,
                None => {
                    let n = self.sampler_specs.len() as u32;
                    let id = b.spec_constant_u32(n, 0);
                    b.name(id, &victory_shader::sampler_spec::name(n, false, key.0));
                    self.sampler_specs.insert(key, id);
                    id
                }
            };
            return Some(spec);
        }
        let bucket = self.runtime_bucket(b, inst, code);
        let u32_ = self.types.u32_;
        let bucket = b.bitcast(u32_, bucket);
        let n = b.constant_u32(HASHED_SLOTS);
        let m = b.umod(u32_, bucket, n);
        let base = b.constant_u32(FIRST_HASHED_SLOT);
        Some(b.iadd(u32_, base, m))
    }

    /// `sampled` (a combined image sampler of Set 1) with the heap sampler `slot` in
    /// place of its own.
    pub(super) fn heap_with_sampler(&mut self, b: &mut Builder, image: Id, sampled_ty: Id, sampled: Id, slot: Id) -> Id {
        let Some(h) = self.heap_img.as_ref() else {
            return sampled;
        };
        let (sheap, ptr, sarray, sty) = (h.sampler_heap, h.pointer, h.sampler_array, h.sampler_ty);
        let img = b.image_from_sampled(image, sampled);
        let at = b.untyped_access_chain(ptr, sarray, sheap, &[slot]);
        let sampler = b.load(sty, at);
        b.sampled_image(sampled_ty, img, sampler)
    }
}
