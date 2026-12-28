//! Typed-buffer access (`buffer_{load,store}_format_*`) to a UAV that is really a *texture*
//! (`VICTORY_UAV_TEX_BUFFER`: default = pixel-program stores only, `=1` every typed access of compute
//! and pixel programs, `=0` none). The wide form was reverted from default-on after a GPU A/B showed
//! `at-92` ped-clothing destruction in `pass-6` and +17-30% compute SPIR-V growth; the default
//! never touches a compute program.
//!
//! The title makes buffer-form views (a four-dword descriptor, `buffer_store_format_xyzw`)
//! over small linear texture resources (`R32G32B32A32_FLOAT` 5x1, layout 258: the exposure
//! parameters `PS_ResetExposure` writes and `PS_CompositeNMBNoise` reads with `image_load`).
//! A texture has no host address of its own, so the stamp used to write address 0 and the
//! guarded store was dropped silently. With the switch on, the stamp ([`victory_gpu`'s `list/texbuf.rs`])
//! tags such a slot: word `+24` carries the Set 2 storage-image slot with [`TEXBUF_BIT`] (and the
//! texel size in bits 24..26), word `+12` the image width. A shader built with the switch
//! branches on that tag: tagged accesses become `OpImageWrite`/`OpImageRead` of texel
//! `(i % w, i / w)` of the very `VkImage` the title's SRV of the same resource names (both
//! views come from one `Target`); untagged accesses are the guarded memory access as before.
//!
//! Limits: 2D, one layer, mip 0, any uncompressed colour format of 1..16 bytes per texel (the
//! storage image converts the channels: R8, R16G16, R8G8B8A8, R11G11B10, R16G16B16A16, R32...); an access
//! naming fewer channels than the texel has writes zero in the rest.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_shader::resource::Address;
use victory_spirv::builder::{Builder, ImageOperands};
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;
use victory_spirv::ops::Capability;

use super::memory_guard::{MIN_DEVICE_ADDRESS, SLOT_BYTE_LEN_OFFSET, SLOT_STRIDE_OFFSET, VIEW_TAG};
use super::names::ReadValue;
use super::view_direct::ViewBound;
use super::{Emitter, ImageDim, SAMPLED_COUNT, Stage, UINT_IMAGE_BIT, unsupported};
use crate::Error;

const DWORD: u32 = 4;

/// Word `+24` flag: this slot is a buffer-form view of a texture. Must match
/// `victory_vulkan::pipeline::TEXBUF_BIT`.
pub(crate) const TEXBUF_BIT: u32 = 1 << 27;
/// log2 of the texel bytes lives here (bits 24..26): 1 to 16 bytes. Must match
/// `victory_vulkan::pipeline::TEXBUF_DWORDS_SHIFT`.
pub(crate) const TEXBUF_DWORDS_SHIFT: u32 = 24;

/// Which accesses `VICTORY_UAV_TEX_BUFFER` branches to an image access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// `=0`: none (a buffer-form access through a texture UAV is dropped by the guard).
    Off,
    /// Default (`=exposure`, or unset): the typed *stores* of `PS_ResetExposure` / `PS_CalculateExposure` /
    /// `PS_SetExposurePrevious` ([`EXPOSURE_FAMILY`]) only. They store the exposure and grade vectors into a 5x1
    /// `R32G32B32A32_FLOAT` texture through a buffer view (`docs/vodka-rules.md`, "Dark scene"). Every other
    /// program, the 651 pixel programs with a typed store included (`PS_PedAlphaPrepass_*`, `PS_AlphaPrepass_*`,
    /// `PS_ShadowRender*`: the ped-clothing programs of the first default-on run) and every compute program
    /// (the ped skinning kernels), gets neither the branch nor the storage-image declarations: its SPIR-V is
    /// byte-identical to `=0`.
    Exposure,
    /// `=1`: every typed load and store of compute and pixel programs (the first, wider opt-in).
    All,
}

impl Mode {
    /// The mode a value of `VICTORY_UAV_TEX_BUFFER` names; the stamp (`victory-gpu`
    /// `list/texbuf.rs`) applies the same rule. An unknown value is the default.
    pub(crate) fn from_value(value: Option<&std::ffi::OsStr>) -> Mode {
        match value.and_then(std::ffi::OsStr::to_str) {
            Some("0") => Mode::Off,
            Some("1") => Mode::All,
            _ => Mode::Exposure,
        }
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static FORCE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}

/// The mode in force (`VICTORY_UAV_TEX_BUFFER`).
pub(crate) fn mode() -> Mode {
    #[cfg(test)]
    if let Some(mode) = FORCE.with(std::cell::Cell::get) {
        return mode;
    }
    Mode::from_value(std::env::var_os("VICTORY_UAV_TEX_BUFFER").as_deref())
}

/// The pixel programs that store the exposure and grade vectors into the 5x1 texture
/// (`PS_ResetExposure`, `PS_CalculateExposure`, `PS_SetExposurePrevious`: the only
/// non-alpha-prepass, non-shadow pixel programs of the archive with a typed store;
/// `archdiff::tests_texbuf_archive::texbuf_census`).
pub(crate) const EXPOSURE_FAMILY: &[&str] = &["11fb74ca366b6960", "60024d156277265a", "a3b2751267226505"];

/// Whether the program being translated is one of [`EXPOSURE_FAMILY`]. A translation that names no program
/// (the unit tests; every title translation names its hash, `fast_cache`) counts as one, so the narrow default
/// is testable without the archive.
fn in_family() -> bool {
    let program = victory_shader::emit::program();
    program.is_empty() || EXPOSURE_FAMILY.iter().any(|h| program.starts_with(h))
}

/// Whether the instruction `name` of a `stage` program takes the tagged-texture branch: the
/// typed `*_format_*` forms only (the image bindings are declared from a scan for exactly these
/// names, `emitter/mod.rs`, so a plain `buffer_load_dword` through a table, a structured buffer
/// and never a texture, must keep the memory path: branching it would name an undeclared storage
/// image and refuse the whole program), narrowed by [`Mode`].
pub(crate) fn wants(stage: Stage, name: &str) -> bool {
    let store = name.starts_with("buffer_store_format");
    let typed = store || name.starts_with("buffer_load_format");
    match mode() {
        Mode::Off => false,
        Mode::Exposure => stage == Stage::Pixel && store && in_family(),
        Mode::All => matches!(stage, Stage::Compute | Stage::Pixel) && typed,
    }
}

/// What the plain tail of a MUBUF/MTBUF access needs, computed before it.
pub(super) struct Tail {
    pub storing: bool,
    pub n: u8,
    pub reg: u8,
    pub format_span: Option<Id>,
    pub base_u64: Id,
    pub offset: Id,
}

impl<'a> Emitter<'a> {
    /// The plain (untagged) access: the guarded dword loads/stores through the resolved address.
    pub(super) fn buffer_plain_tail(&mut self, b: &mut Builder, inst: &Inst, t: &Tail) -> Result<(), Error> {
        let Tail { storing, n, reg, format_span, base_u64, offset } = *t;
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
                let need = b.constant_u32(u32::from(n) * DWORD);
                let all_fit = b.uge(self.types.bool_, span, need);
                self.flush_and_clear_ssa(b);
                let (fast_lbl, slow_lbl, done_lbl) =
                    (b.reserve_label().label, b.reserve_label().label, b.reserve_label().label);
                let (fast_blk, slow_blk, done_blk) = (b.at(fast_lbl), b.at(slow_lbl), b.at(done_lbl));
                b.selection_merge(done_blk, 0);
                b.branch_conditional(all_fit, fast_blk, slow_blk);

                b.label(fast_lbl);
                self.block = fast_lbl;
                self.guarded_store_u64(b, base_u64, offset, &vals)?;
                self.flush_and_clear_ssa(b);
                b.branch(done_blk);

                b.label(slow_lbl);
                self.block = slow_lbl;
                let bounded = self.bound_for(base_u64).is_some();
                for (k, &val) in vals.iter().enumerate() {
                    if bounded {
                        let (saved, at) = self.gate_dword(b, base_u64, offset, k as u8, span);
                        let stored = self.guarded_store_u64(b, base_u64, at, &[val]);
                        self.view_bound = saved;
                        stored?;
                        continue;
                    }
                    let byte_pos = b.constant_u32((k as u32) * DWORD);
                    let in_stride = b.ult(self.types.bool_, byte_pos, span);
                    self.flush_and_clear_ssa(b);
                    let then_blk = b.reserve_label();
                    let merge_blk = b.reserve_label();
                    b.selection_merge(merge_blk, 0);
                    b.branch_conditional(in_stride, then_blk, merge_blk);
                    b.label(then_blk.label);
                    self.block = then_blk.label;
                    let dw_off = if k == 0 {
                        offset
                    } else {
                        b.iadd(self.types.u32_, offset, byte_pos)
                    };
                    self.guarded_store_u64(b, base_u64, dw_off, &[val])?;
                    self.flush_and_clear_ssa(b);
                    b.branch(merge_blk);
                    b.label(merge_blk.label);
                    self.block = merge_blk.label;
                }
                b.branch(done_blk);

                b.label(done_lbl);
                self.block = done_lbl;
                return Ok(());
            }
            self.guarded_store_u64(b, base_u64, offset, &vals)
        } else {
            if let Some(span) = format_span
                && n > 1
            {
                let need = b.constant_u32(u32::from(n) * DWORD);
                let all_fit = b.uge(self.types.bool_, span, need);
                self.flush_and_clear_ssa(b);
                let (fast_lbl, slow_lbl, done_lbl) =
                    (b.reserve_label().label, b.reserve_label().label, b.reserve_label().label);
                let (fast_blk, slow_blk, done_blk) = (b.at(fast_lbl), b.at(slow_lbl), b.at(done_lbl));
                b.selection_merge(done_blk, 0);
                b.branch_conditional(all_fit, fast_blk, slow_blk);

                b.label(fast_lbl);
                self.block = fast_lbl;
                self.guarded_load_u64(b, base_u64, offset, n, |k| Reg::V(reg.wrapping_add(k)))?;
                self.flush_and_clear_ssa(b);
                b.branch(done_blk);

                b.label(slow_lbl);
                self.block = slow_lbl;
                if self.bound_for(base_u64).is_some() {
                    for k in 0..n {
                        let dst = Reg::V(reg.wrapping_add(k));
                        let (saved, at) = self.gate_dword(b, base_u64, offset, k, span);
                        self.view_load(b, base_u64, at, 1, |_| dst);
                        self.view_bound = saved;
                    }
                    self.flush_and_clear_ssa(b);
                    b.branch(done_blk);
                    b.label(done_lbl);
                    self.block = done_lbl;
                    return Ok(());
                }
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
                    self.block = then_blk.label;
                    let dw_off = if k == 0 {
                        offset
                    } else {
                        b.iadd(self.types.u32_, offset, byte_pos)
                    };
                    self.guarded_load_u64(b, base_u64, dw_off, 1, |_| dst_reg)?;
                    self.flush_and_clear_ssa(b);
                    b.branch(merge_blk);
                    b.label(merge_blk.label);
                    self.block = merge_blk.label;
                }
                b.branch(done_blk);

                b.label(done_lbl);
                self.block = done_lbl;
                return Ok(());
            }
            self.guarded_load_u64(b, base_u64, offset, n, |k| Reg::V(reg.wrapping_add(k)))
        }
    }

    /// Dword `k` of an access through a view whose element (`span` bytes) may end inside it, under the
    /// inline bound of `base` (the caller restores the returned bound): the access's offset, with the
    /// bound empty when the element does not reach the dword. An empty bound admits nothing, so the
    /// load reads zero and the store is dropped, as the skipped access of the branching form does,
    /// without its second branch.
    fn gate_dword(&mut self, b: &mut Builder, base: Id, offset: Id, k: u8, span: Id) -> (Option<ViewBound>, Id) {
        let saved = self.view_bound;
        let Some(len) = self.bound_for(base) else { return (saved, offset) };
        let byte_pos = b.constant_u32(u32::from(k) * DWORD);
        let in_stride = b.ult(self.types.bool_, byte_pos, span);
        let zero = b.constant_u32(0);
        let len = b.select(self.types.u32_, in_stride, len, zero);
        self.view_bound = Some(ViewBound { base, len, row: None });
        let at = if k == 0 { offset } else { b.iadd(self.types.u32_, offset, byte_pos) };
        (saved, at)
    }

    /// The slot's tag selects a storage image or the usual buffer conversion.
    pub(super) fn buffer_tail_texbuf(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        table_addr: Address,
        t: &Tail,
        memory: impl FnOnce(&mut Self, &mut Builder) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let table_u64 = self.base_address(b, inst, table_addr)?;
        let table_off = self.byte_offset(b, table_addr)?;
        let pair_ty = b.struct_of(&[u32_, u32_]);
        let fn_id = *self.helpers.texbuf.get_or_insert_with(|| b.id());
        let pair = b.call(pair_ty, fn_id, &[table_u64, table_off]);
        let w6 = b.composite_extract(u32_, pair, 0);
        let width = b.composite_extract(u32_, pair, 1);
        let zero = b.constant_u32(0);
        let flag = b.constant_u32(TEXBUF_BIT);
        let flagged = b.bitwise_and(u32_, w6, flag);
        let has_flag = b.inotequal(bool_, flagged, zero);
        let has_width = b.inotequal(bool_, width, zero);
        let tagged = b.logical_and(bool_, has_flag, has_width);
        self.flush_and_clear_ssa(b);
        let (tex_lbl, plain_lbl, merge_lbl) = (b.reserve_label().label, b.reserve_label().label, b.reserve_label().label);
        let (tex_at, plain_at, merge_at) = (b.at(tex_lbl), b.at(plain_lbl), b.at(merge_lbl));
        b.selection_merge(merge_at, 0);
        b.branch_conditional(tagged, tex_at, plain_at);

        b.label(tex_lbl);
        self.block = tex_lbl;
        self.texbuf_access(b, inst, t, w6, width)?;
        self.flush_and_clear_ssa(b);
        b.branch(merge_at);

        b.label(plain_lbl);
        self.block = plain_lbl;
        // A non-image slot may still carry a typed buffer format.
        memory(self, b)?;
        self.flush_and_clear_ssa(b);
        b.branch(merge_at);

        b.label(merge_lbl);
        self.block = merge_lbl;
        Ok(())
    }

    /// The tagged access: texel `(i % w, i / w)` of Set 2's storage image named by `w6`.
    fn texbuf_access(&mut self, b: &mut Builder, inst: &Inst, t: &Tail, w6: Id, width: Id) -> Result<(), Error> {
        let Fields::Buffer { addr, soffset, offset: constant, offen, idxen, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let (u32_, i32_, bool_) = (self.types.u32_, self.types.i32_, self.types.bool_);
        // The element index (`idxen`) and the byte offset (constant, `soffset`, `offen`).
        let mut idx = b.constant_u32(0);
        let mut byte_off = b.constant_u32(u32::from(*constant));
        let reg_u32 = |s: &mut Self, b: &mut Builder, r: u8| -> Result<Id, Error> {
            let v = s.load_i32(b, s.read_value(inst, Reg::V(r))).ok_or_else(|| unsupported(inst))?;
            Ok(b.bitcast(u32_, v))
        };
        if !matches!(soffset, Operand::Scalar { code: 125, .. } | Operand::Const(128)) {
            let bits = self.bits_of(b, inst, *soffset);
            let add = b.bitcast(u32_, bits);
            byte_off = b.iadd(u32_, byte_off, add);
        }
        if *idxen || *offen {
            let Operand::Vector { reg, .. } = *addr else {
                return Err(unsupported(inst));
            };
            if *idxen {
                idx = reg_u32(self, b, reg)?;
            }
            if *offen {
                let r = if *idxen { reg.wrapping_add(1) } else { reg };
                let add = reg_u32(self, b, r)?;
                byte_off = b.iadd(u32_, byte_off, add);
            }
        }
        // The byte shift is the tag's log2 of the texel size (bits 24..26).
        let sh = b.constant_u32(TEXBUF_DWORDS_SHIFT);
        let seven = b.constant_u32(7);
        let shifted = b.shift_right_logical(u32_, w6, sh);
        let shift = b.bitwise_and(u32_, shifted, seven);
        let step = b.shift_right_logical(u32_, byte_off, shift);
        let texel = b.iadd(u32_, idx, step);
        let x = b.umod(u32_, texel, width);
        let y = b.udiv(u32_, texel, width);
        let (xi, yi) = (b.bitcast(i32_, x), b.bitcast(i32_, y));
        let coord_ty = b.vector(i32_, 2);
        let coord = b.composite_construct(coord_ty, &[xi, yi]);
        let mask = b.constant_u32(SAMPLED_COUNT - 1);
        let slot = b.bitwise_and(u32_, w6, mask);
        let zero = b.constant_u32(0);
        let bound = b.inotequal(bool_, slot, zero);
        let slot_i = b.bitcast(i32_, slot);
        let uint_bit = b.constant_u32(UINT_IMAGE_BIT);
        let uint_flag = b.bitwise_and(u32_, w6, uint_bit);
        let is_uint = b.inotequal(bool_, uint_flag, zero);
        // Data registers, read before the branches (stores).
        let mut raw = [zero; 4];
        if t.storing {
            for k in 0..t.n.min(4) {
                let v = reg_u32(self, b, t.reg.wrapping_add(k))?;
                raw[usize::from(k)] = v;
            }
        } else {
            b.capability(Capability::StorageImageReadWithoutFormat);
        }
        self.flush_and_clear_ssa(b);
        let (go, skip) = (b.reserve_label().label, b.reserve_label().label);
        let (go_at, skip_at) = (b.at(go), b.at(skip));
        b.selection_merge(skip_at, 0);
        b.branch_conditional(bound, go_at, skip_at);
        b.label(go);
        self.block = go;
        let (u_lbl, f_lbl, in_merge) = (b.reserve_label().label, b.reserve_label().label, b.reserve_label().label);
        let (u_at, f_at, in_at) = (b.at(u_lbl), b.at(f_lbl), b.at(in_merge));
        b.selection_merge(in_at, 0);
        b.branch_conditional(is_uint, u_at, f_at);
        for (lbl, uint) in [(u_lbl, true), (f_lbl, false)] {
            b.label(lbl);
            self.block = lbl;
            let bind = self.types.storage_binding(ImageDim::TwoD, uint);
            if bind.image.0 == 0 {
                return Err(unsupported(inst));
            }
            let ptr = b.pointer(StorageClass::UniformConstant, bind.image);
            let at = b.access_chain(ptr, bind.block, &[slot_i]);
            let image = b.load(bind.image, at);
            let (scalar, vec4) = if uint { (u32_, self.types.u32_4) } else { (self.types.f32_, self.types.f32_4) };
            if t.storing {
                let zero_s = if uint { zero } else { b.constant_f32(0.0) };
                let mut parts = [zero_s; 4];
                for k in 0..usize::from(t.n.min(4)) {
                    parts[k] = if uint { raw[k] } else { b.bitcast(scalar, raw[k]) };
                }
                let texel_v = b.composite_construct(vec4, &parts);
                b.image_write(image, coord, texel_v);
            } else {
                let texel_v = b.image_read(vec4, image, coord, ImageOperands::None);
                for k in 0..t.n.min(4) {
                    let c = b.composite_extract(scalar, texel_v, u32::from(k));
                    self.store_i32(b, Reg::V(t.reg.wrapping_add(k)), c);
                }
            }
            self.flush_and_clear_ssa(b);
            b.branch(in_at);
        }
        b.label(in_merge);
        self.block = in_merge;
        b.branch(skip_at);
        b.label(skip);
        self.block = skip;
        Ok(())
    }

    /// Emits `resolve_table_texbuf(table_u64, table_off) -> { word6, width }`: the slot's `+24`
    /// and `+12` words when it carries the view tag and [`TEXBUF_BIT`], else `{ 0, 0 }`.
    pub(super) fn emit_texbuf_fn(&mut self, b: &mut Builder, fn_id: Id) {
        let u64_ = b.int(64, false);
        let u32_ = self.types.u32_;
        let pair_ty = b.struct_of(&[u32_, u32_]);
        let (function, params) = b.function_with_params_at(
            fn_id,
            "resolve_table_texbuf",
            pair_ty,
            &[u64_, u32_],
            self.helper_control(),
        );
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [table_u64, table_off] = [params[0], params[1]];
        let min_addr = b.constant_u64(MIN_DEVICE_ADDRESS);
        let zero = b.constant_u32(0);
        let out_w6 = self.new_variable(b, u32_);
        let out_w = self.new_variable(b, u32_);
        b.store(out_w6, zero);
        b.store(out_w, zero);
        let live = b.uge(self.types.bool_, table_u64, min_addr);
        let ok = match self.ptr_check {
            None => live,
            Some(check) => {
                let inside = self.ptr_check_admits(b, check, table_u64, table_off, 28);
                b.logical_and(self.types.bool_, live, inside)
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
        let tag_ptr = self.dword_pointer(b, base, table_off, 0);
        let tag = b.load_aligned(u32_, tag_ptr, DWORD);
        let want = b.constant_u32(VIEW_TAG);
        let is_view = b.iequal(self.types.bool_, tag, want);
        let off_w = b.constant_u32(SLOT_BYTE_LEN_OFFSET);
        let at_w = b.iadd(u32_, table_off, off_w);
        let w_ptr = self.dword_pointer(b, base, at_w, 0);
        let width = b.load_aligned(u32_, w_ptr, DWORD);
        let off6 = b.constant_u32(SLOT_STRIDE_OFFSET);
        let at6 = b.iadd(u32_, table_off, off6);
        let w6_ptr = self.dword_pointer(b, base, at6, 0);
        let w6 = b.load_aligned(u32_, w6_ptr, DWORD);
        let flag = b.constant_u32(TEXBUF_BIT);
        let flagged = b.bitwise_and(u32_, w6, flag);
        let has_flag = b.inotequal(self.types.bool_, flagged, zero);
        let tagged = b.logical_and(self.types.bool_, is_view, has_flag);
        let w6_out = b.select(u32_, tagged, w6, zero);
        let w_out = b.select(u32_, tagged, width, zero);
        b.store(out_w6, w6_out);
        b.store(out_w, w_out);
        b.branch(merge_block);
        b.label(merge_label);
        self.block = merge_label;
        let a = b.load(u32_, out_w6);
        let c = b.load(u32_, out_w);
        let pair = b.composite_construct(pair_ty, &[a, c]);
        b.return_value(pair);
        b.end_function(function);
    }
}

#[cfg(test)]
mod switch_tests {
    use std::ffi::OsStr;

    use super::Mode;

    #[test]
    fn the_switch_selects_a_mode() {
        assert_eq!(Mode::from_value(None), Mode::Exposure, "unset: the narrow default");
        assert_eq!(Mode::from_value(Some(OsStr::new("exposure"))), Mode::Exposure);
        assert_eq!(Mode::from_value(Some(OsStr::new("1"))), Mode::All);
        assert_eq!(Mode::from_value(Some(OsStr::new("0"))), Mode::Off);
        assert_eq!(Mode::from_value(Some(OsStr::new(""))), Mode::Exposure);
    }
}
