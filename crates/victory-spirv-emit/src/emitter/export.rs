//! Exports: what the program writes to the pipeline's outputs.
//!
//! A pixel shader's export of `exp mrt<n>` becomes a store into the output
//! variable at location `n`; a vertex shader's position export goes to
//! `gl_Position` and its parameters to the output locations the interface
//! numbered. The store is a store into an `Output` variable, the same in
//! every stage, so the arm only has to find which row the export names.
//!
//! The tracer already resolved the target (`Io::exports`), because which
//! `exp` target means which MRT or parameter is a property of the
//! container's signature, not of the instruction.

use victory_shader::gfx10::Fields;
use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    /// One export instruction.
    pub(crate) fn export(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Exp { .. } = inst.fields else {
            return Err(unsupported(inst));
        };
        let export = self
            .io
            .exports
            .iter()
            .find(|e| e.site == self.site)
            .cloned()
            .ok_or_else(|| Error::Unsupported {
                offset: inst.machine.offset,
                what: "an export the tracer did not name",
            })?;
        // A `null` or unread target is a discard of the values, not a store:
        // the console writes it where it has nothing to pass on. A
        // *position* export that resolves to nothing is not a discard, though:
        // it is a vertex with no clip position, which rasterises nothing at
        // all. Said out loud rather than dropped, because the silence was a
        // whole black frame.
        let Some(row) = self.interface.output(&export.target).cloned() else {
            if matches!(export.target, victory_shader::io::Target::Position(_)) {
                return Err(Error::Unsupported {
                    offset: inst.machine.offset,
                    what: "a position export with no gl_Position to write",
                });
            }
            return Ok(());
        };
        if self.stage() == crate::module::Stage::Mesh {
            return self.export_mesh(b, &export, &row);
        }
        let n = u32::try_from(row.components).unwrap_or(1).clamp(1, 4);
        // What the export writes and where: the position's four components
        // are the whole of whether a vertex rasterises, and a wrong fourth
        // (`w`) is a vertex clipped away with no validation error.
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            let at = SAID.fetch_add(1, Ordering::Relaxed) + 1;
            if at <= 8 {
                tracing::warn!(
                    at = format_args!("{:#x}", inst.machine.offset),
                    target = ?export.target,
                    n,
                    values = ?export.values,
                    "an export writes"
                );
            }
        }
        let f32_ = self.types.f32_;

        // `VICTORY_VERTEX_TEST=triangle` overrides `gl_Position` with a
        // fullscreen triangle from `gl_VertexIndex` (`(-1,-1)`, `(3,-1)`,
        // `(-1,3)` at `z=0.5, w=1.0`). Paired with `VICTORY_FRAGMENT_TEST`,
        // this separates "vertex positions miss the viewport" from "pass /
        // target / draw state drops the pixels".
        if matches!(export.target, victory_shader::io::Target::Position(0))
            && std::env::var_os("VICTORY_VERTEX_TEST").is_some_and(|v| v == "triangle")
            && let Some(vi) = self
                .interface
                .builtin(victory_spirv::enums::BuiltIn::VertexIndex)
                .copied()
        {
            let idx = b.load(self.types.u32_, vi.variable.id);
            let one_u = b.constant_u32(1);
            let two_u = b.constant_u32(2);
            let is_1 = b.iequal(self.types.bool_, idx, one_u);
            let is_2 = b.iequal(self.types.bool_, idx, two_u);
            let neg1 = b.constant_f32(-1.0);
            let pos3 = b.constant_f32(3.0);
            let half = b.constant_f32(0.5);
            let one_f = b.constant_f32(1.0);
            let x = b.select(f32_, is_1, pos3, neg1);
            let y = b.select(f32_, is_2, pos3, neg1);
            let vec4 = b.vector(f32_, 4);
            let pos = b.composite_construct(vec4, &[x, y, half, one_f]);
            b.store(row.variable.id, pos);
            return Ok(());
        }

        // `VICTORY_FRAGMENT_TEST=r,g,b,a` exports that colour from every pixel
        // shader, whatever the program computed. The question it answers is
        // the one `VICTORY_CLEAR_TEST` cannot: the pass, the pipeline and the
        // draw all work -- the frame is red -- and the pixel shader's own
        // values are zero, or it is not and the raster path is at fault.
        // `VICTORY_FRAGMENT_TEST_ONLY=<hash>[,<hash>]`: paint only those
        // programs, so a draw that adds nothing to a frame whose last pass is a
        // full-screen blit (red everywhere) shows where its own fragments land.
        let only = std::env::var("VICTORY_FRAGMENT_TEST_ONLY")
            .ok()
            .filter(|v| !v.is_empty());
        let chosen = only.as_deref().is_none_or(|list| {
            let program = victory_shader::emit::program();
            !program.is_empty() && list.split(',').any(|h| program.starts_with(h.trim()))
        });
        let painted: Option<[f32; 4]> = if chosen
            && row.builtin.is_none()
            && matches!(export.target, victory_shader::io::Target::Color(0))
        {
            std::env::var("VICTORY_FRAGMENT_TEST").ok().and_then(|v| {
                let parts: Vec<f32> = v
                    .split(',')
                    .filter_map(|p| p.trim().parse::<f32>().ok())
                    .collect();
                (parts.len() == 4).then(|| [parts[0], parts[1], parts[2], parts[3]])
            })
        } else {
            None
        };
        // `VICTORY_VERTEX_TEST=colour` exports a known colour from every
        // *vertex* parameter, whatever the program computed. Paired with a
        // pixel program that passes its input straight through, it separates
        // "the parameter the fragment reads is black" from "the fragment's
        // output never reaches the target" -- the second is already ruled out
        // by `VICTORY_FRAGMENT_TEST`, so this one is about the value on the
        // wire between the stages.
        let vertex_test = std::env::var("VICTORY_VERTEX_TEST").unwrap_or_default();
        // `VICTORY_VERTEX_TEST=slots`: which of block[0..3] are non-zero, as
        // four channels. Distinguishes "the block is bound but slot 0 holds
        // zero" from "no slot holds anything" from "the block is not bound".
        if vertex_test == "slots"
            && self.stage() == crate::module::Stage::Vertex
            && matches!(export.target, victory_shader::io::Target::Param { .. })
        {
            if let Some(block) = self.parameters {
                let u64_ = b.int(64, false);
                let zero64 = b.constant_u64(0);
                let one = b.constant_f32(1.0);
                let none = b.constant_f32(0.0);
                let runtime = b.runtime_array(u64_);
                let array_ty =
                    b.pointer(victory_spirv::enums::StorageClass::StorageBuffer, runtime);
                let ptr_ty = b.pointer(victory_spirv::enums::StorageClass::StorageBuffer, u64_);
                let member = b.constant_u32(0);
                let mut parts = Vec::with_capacity(4);
                for slot in 0..4u32 {
                    let index = b.constant_u32(slot);
                    let array = b.access_chain(array_ty, block, &[member]);
                    let at = b.access_chain(ptr_ty, array, &[index]);
                    let v = b.load(u64_, at);
                    let nz = b.inotequal(self.types.bool_, v, zero64);
                    parts.push(b.select(self.types.f32_, nz, one, none));
                }
                let vec = b.composite_construct(self.types.f32_4, &parts);
                b.store(row.variable.id, vec);
                return Ok(());
            }
        }
        // `VICTORY_VERTEX_TEST=slice`: three states in one pixel.
        //
        // red   = 1 whenever this probe ran at all, so a black frame is "the
        //         probe is not in the shader that paints" and never "the block
        //         read zero";
        // green = this program declares the root-argument block and slot 0 of
        //         the slice the draw read is non-zero, which is the address the
        //         host publishes there;
        // blue+alpha = the serial of the publish that wrote the slice this draw
        //         read, 16 bits low-then-high (`VICTORY_SLICE_STAMP=1`). The
        //         host logs every publish's serial, so the pixel decodes to one
        //         of its numbers and the distance to the last is the staleness.
        if vertex_test == "slice"
            && self.stage() == crate::module::Stage::Vertex
            && matches!(export.target, victory_shader::io::Target::Param { .. })
        {
            let one = b.constant_f32(1.0);
            let none = b.constant_f32(0.0);
            let declared = self.parameters.is_some();
            let mut green = none;
            let mut blue = none;
            let mut alpha = one;
            if declared {
                let zero64 = b.constant_u64(0);
                let u32_ = self.types.u32_;
                if let Some(slot0) = self.block_word(b, 0) {
                    let anything = b.inotequal(self.types.bool_, slot0, zero64);
                    green = b.select(self.types.f32_, anything, one, none);
                }
                // Slot 63 is `victory_vulkan::pipeline::SLICE_STAMP_SLOT`; the
                // emit crate does not depend on the back end, so the number is
                // written here and asserted there.
                // Blue and alpha carry the *serial* of the publish that wrote
                // this slice, 16 bits over two channels: the host logs the
                // serial of every publish it makes, so the pixel decodes to
                // one of those numbers and the distance to the last is how far
                // behind the draw's binding is, with nothing sampled or
                // inferred.
                if let Some(serial) = self.block_word(b, 61) {
                    let u32_ = self.types.u32_;
                    let mask = b.constant_u32(255);
                    let eight = b.constant_u32(8);
                    let scale = b.constant_f32(1.0 / 255.0);
                    let low = b.uconvert(u32_, serial);
                    let lo_bits = b.bitwise_and(u32_, low, mask);
                    let shifted = b.shift_right_logical(u32_, low, eight);
                    let hi_bits = b.bitwise_and(u32_, shifted, mask);
                    let lo_f = b.convert_u_to_f(self.types.f32_, lo_bits);
                    let hi_f = b.convert_u_to_f(self.types.f32_, hi_bits);
                    blue = b.fmul(self.types.f32_, lo_f, scale);
                    alpha = b.fmul(self.types.f32_, hi_f, scale);
                }
            }
            let red = one;
            let vec = b.composite_construct(self.types.f32_4, &[red, green, blue, alpha]);
            b.store(row.variable.id, vec);
            return Ok(());
        }
        // `VICTORY_VERTEX_TEST=gate`: block[0] != 0 as a colour, so the fetch's
        // own gate is the measurement rather than a reading of the registers it
        // would fill.
        if vertex_test == "gate"
            && self.stage() == crate::module::Stage::Vertex
            && matches!(export.target, victory_shader::io::Target::Param { .. })
        {
            if let Some(word) = self.block_word(b, 0) {
                let u64_ = b.int(64, false);
                let zero64 = b.constant_u64(0);
                let open = b.inotequal(self.types.bool_, word, zero64);
                let one = b.constant_f32(1.0);
                let none = b.constant_f32(0.0);
                let v = b.select(self.types.f32_, open, one, none);
                let vec = b.composite_construct(self.types.f32_4, &[v, v, v, one]);
                b.store(row.variable.id, vec);
                return Ok(());
            }
        }
        // `VICTORY_VERTEX_TEST=regs`: the parameter export's four values, each
        // `min(|v|, 1)` -- so a register the program never filled reads black and
        // one it did reads something. Types are never crossed: the value is read
        // through `load_i32` and compared, not bitcast to a float.
        if vertex_test == "regs"
            && self.stage() == crate::module::Stage::Vertex
            && matches!(export.target, victory_shader::io::Target::Param { .. })
            && n >= 3
        {
            {
                use std::sync::atomic::{AtomicU64, Ordering};
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
                    let mapped: Vec<(String, Option<String>)> = export
                        .values
                        .iter()
                        .take(n as usize)
                        .map(|v| {
                            let name = v.map(|v| format!("{v:?}")).unwrap_or_default();
                            let reg = v.and_then(|v| self.reg_of(v)).map(|r| format!("{r:?}"));
                            (name, reg)
                        })
                        .collect();
                    tracing::warn!(
                        at = format_args!("{:#x}", inst.machine.offset),
                        mapped = ?mapped,
                        "the regs probe's values and the registers they live in"
                    );
                }
            }
            let f32_ = self.types.f32_;
            let zero = b.constant_i32(0);
            let mut parts = Vec::with_capacity(n as usize);
            for k in 0..n {
                let present = export.values[k as usize].and_then(|value| self.load_i32(b, value));
                let id = match present {
                    Some(bits) => {
                        // `bits != 0` as 0.0 or 1.0: no float interpretation.
                        let nonzero = b.inotequal(self.types.bool_, bits, zero);
                        let one = b.constant_f32(1.0);
                        let mut none = b.constant_f32(0.0);
                        let _ = &mut none;
                        b.select(f32_, nonzero, one, none)
                    }
                    None => b.constant_f32(0.0),
                };
                parts.push(id);
            }
            let vec = match n {
                1 | 2 => self.types.f32_2,
                3 => self.types.f32_3,
                _ => self.types.f32_4,
            };
            let constructed = b.composite_construct(vec, &parts);
            b.store(row.variable.id, constructed);
            return Ok(());
        }
        let as_colour: Option<[f32; 4]> = if self.stage() == crate::module::Stage::Vertex
            && matches!(export.target, victory_shader::io::Target::Param { .. })
            && vertex_test == "colour"
        {
            Some([1.0, 0.0, 1.0, 1.0])
        } else {
            None
        };
        // `VICTORY_VERTEX_TEST=root`: the block's slot 0, as colour.
        //
        // dword 0 of the published address becomes red's low byte, dword 1
        // green's. A shader that loads zero exports black, one that loads the
        // address the host published exports something else -- which is the
        // question "is the parameter block bound" answered with a pixel
        // instead of with an inference.
        if vertex_test == "root"
            && self.stage() == crate::module::Stage::Vertex
            && matches!(export.target, victory_shader::io::Target::Param { .. })
            && n >= 3
        {
            if let Some(word) = self.block_word(b, 0) {
                // The low half of the address, as red: an address the host
                // published is a host pointer, so its low 32 bits are large
                // and its top bits are the region -- both are non-zero when
                // the block is bound and hold the value when it is.
                let u64_ = b.int(64, false);
                let u32_ = self.types.u32_;
                let thirty_two = b.constant_u64(32);
                let lo = b.uconvert(u32_, word);
                let high = b.shift_right_logical(u64_, word, thirty_two);
                let hi = b.uconvert(u32_, high);
                // The *nibbles* of the address, so a specific value can be
                // recognised instead of saturating: red is bits 0-7 of the low
                // half, green bits 8-15, blue bits 16-23, each as 0..1. Two
                // dwords of a published pointer are then a colour somebody can
                // compare with `the block a frame reads`.
                let two_fifty_five = b.constant_u32(255);
                let eight = b.constant_u32(8);
                let sixteen = b.constant_u32(16);
                let r_bits = b.bitwise_and(self.types.u32_, lo, two_fifty_five);
                let g_shifted = b.shift_right_logical(self.types.u32_, lo, eight);
                let g_bits = b.bitwise_and(self.types.u32_, g_shifted, two_fifty_five);
                let b_shifted = b.shift_right_logical(self.types.u32_, lo, sixteen);
                let b_bits = b.bitwise_and(self.types.u32_, b_shifted, two_fifty_five);
                // All four bytes of the *low* dword go out: red bits 0-7, green
                // 8-15, blue 16-23, and alpha 24-31 -- the whole 32 bits in one
                // pixel, so a value can be recognised exactly rather than
                // guessed from three bytes.
                let twenty_four = b.constant_u32(24);
                let a_shifted = b.shift_right_logical(self.types.u32_, lo, twenty_four);
                let a_bits = b.bitwise_and(self.types.u32_, a_shifted, two_fifty_five);
                let _ = hi;
                let scale = b.constant_f32(1.0 / 255.0);
                let f32_ = self.types.f32_;
                let r_f = b.convert_u_to_f(f32_, r_bits);
                let g_f = b.convert_u_to_f(f32_, g_bits);
                let b_f = b.convert_u_to_f(f32_, b_bits);
                let a_f = b.convert_u_to_f(f32_, a_bits);
                let r = b.fmul(f32_, r_f, scale);
                let g = b.fmul(f32_, g_f, scale);
                let blue = b.fmul(f32_, b_f, scale);
                let alpha = b.fmul(f32_, a_f, scale);
                let vec = b.composite_construct(self.types.f32_4, &[r, g, blue, alpha]);
                b.store(row.variable.id, vec);
                return Ok(());
            }
        }
        let mut parts: Vec<Id> = Vec::with_capacity(n as usize);
        if let Some(colour) = as_colour {
            for k in 0..n {
                parts.push(b.constant_f32(colour[k as usize]));
            }
            let pointer = row.variable.id;
            if n == 1 {
                let one = parts.pop().unwrap_or_else(|| b.undef(f32_));
                b.store(pointer, one);
                return Ok(());
            }
            let vec = match n {
                2 => self.types.f32_2,
                3 => self.types.f32_3,
                _ => self.types.f32_4,
            };
            let value = b.composite_construct(vec, &parts);
            b.store(pointer, value);
            return Ok(());
        }
        if let Some((true, pack2, param_row)) = self.fp16_param_output(&export.target) {
            let (lo_val, hi_val) = self.unpack_fp16_export(b, &export);
            b.store(row.variable.id, lo_val);
            if pack2 && let Some(hi_row) = self.param_output_row(param_row.saturating_add(1)) {
                b.store(hi_row.variable.id, hi_val);
            }
            return Ok(());
        }
        for k in 0..n {
            if let Some(colour) = painted {
                parts.push(b.constant_f32(colour[k as usize]));
                continue;
            }
            let value = export.values[k as usize];
            let id = match value {
                Some(value) => {
                    let Some(bits) = self.load_i32(b, value) else {
                        // A channel the program never wrote is undefined in
                        // SPIR-V, which is exactly what it is on the console.
                        parts.push(b.undef(f32_));
                        continue;
                    };
                    b.bitcast(f32_, bits)
                }
                None => b.undef(f32_),
            };
            parts.push(id);
        }
        let pointer = row.variable.id;
        let value = if n == 1 {
            let one = parts.pop().unwrap_or_else(|| b.undef(f32_));
            b.store(pointer, one);
            return Ok(());
        } else {
            let vec = match n {
                2 => self.types.f32_2,
                3 => self.types.f32_3,
                _ => self.types.f32_4,
            };
            b.composite_construct(vec, &parts)
        };
        b.store(pointer, value);
        Ok(())
    }

    /// Mesh-stage export: indexes `gl_MeshVerticesEXT[idx].Position`,
    /// `out_param[idx]`, or `gl_PrimitiveTriangleIndicesEXT[idx]` guarded by
    /// `LocalInvocationIndex < limit`.
    fn export_mesh(
        &mut self,
        b: &mut Builder,
        export: &victory_shader::io::Export,
        row: &crate::interface::Row,
    ) -> Result<(), Error> {
        let Some(idx_row) = self
            .interface
            .builtin(victory_spirv::enums::BuiltIn::LocalInvocationIndex)
            .copied()
        else {
            return Ok(());
        };
        let u32_ = self.types.u32_;
        let f32_ = self.types.f32_;
        let bool_ = self.types.bool_;
        let local_idx = b.load(u32_, idx_row.variable.id);
        let (max_v, max_p) = self.mesh_limits;
        let is_prim = matches!(export.target, victory_shader::io::Target::Primitive);
        let (in_bounds, last_v) = if let (Some(_), Some(sync)) = (self.machine, self.mesh_sync) {
            // Guard against writing any mesh output before `OpSetMeshOutputsEXT`
            // has executed (`mesh_sync[2] == 2`) or past the actual allocated
            // `(verts, prims)` counts (`mesh_sync[0]`, `mesh_sync[1]`): on
            // NVIDIA hardware, writing out-of-bounds meshlet slots or triangle
            // vertex indices >= `verts` corrupts the mesh output buffer (Xid 32).
            let wg_ptr = b.pointer(victory_spirv::enums::StorageClass::Workgroup, u32_);
            let c0 = b.constant_u32(0);
            let c1 = b.constant_u32(1);
            let c2 = b.constant_u32(2);
            let p_verts = b.access_chain(wg_ptr, sync, &[c0]);
            let p_prims = b.access_chain(wg_ptr, sync, &[c1]);
            let p_state = b.access_chain(wg_ptr, sync, &[c2]);
            let actual_v = b.load(u32_, p_verts);
            let actual_p = b.load(u32_, p_prims);
            let alloc_state = b.load(u32_, p_state);
            let allocated = b.iequal(bool_, alloc_state, c2);
            let limit = if is_prim { actual_p } else { actual_v };
            let idx_ok = b.ult(bool_, local_idx, limit);
            let mut ok = b.logical_and(bool_, allocated, idx_ok);
            if is_prim {
                let has_verts = b.ugt(bool_, actual_v, c0);
                ok = b.logical_and(bool_, ok, has_verts);
            }
            let v_minus_1 = b.isub(u32_, actual_v, c1);
            (ok, v_minus_1)
        } else {
            let limit = b.constant_u32(if is_prim { max_p } else { max_v });
            (
                b.ult(bool_, local_idx, limit),
                b.constant_u32(max_v.saturating_sub(1)),
            )
        };
        self.flush_and_clear_ssa(b);
        let write_blk = b.reserve_label();
        let merge_blk = b.reserve_label();
        b.selection_merge(merge_blk, 0);
        b.branch_conditional(in_bounds, write_blk, merge_blk);
        b.label(write_blk.label);
        if is_prim {
            let raw = match export.values[0].and_then(|v| self.load_i32(b, v)) {
                Some(v) => b.bitcast(u32_, v),
                None => b.constant_u32(0),
            };
            let mask10 = b.constant_u32(0x3ff);
            let sh10 = b.constant_u32(10);
            let sh20 = b.constant_u32(20);
            let clamp_v = |b: &mut Builder, x: Id| {
                let over = b.ugt(bool_, x, last_v);
                b.select(u32_, over, last_v, x)
            };
            let i0 = b.bitwise_and(u32_, raw, mask10);
            let i0 = clamp_v(b, i0);
            let t1 = b.shift_right_logical(u32_, raw, sh10);
            let i1 = b.bitwise_and(u32_, t1, mask10);
            let i1 = clamp_v(b, i1);
            let t2 = b.shift_right_logical(u32_, raw, sh20);
            let i2 = b.bitwise_and(u32_, t2, mask10);
            let i2 = clamp_v(b, i2);
            let uvec3 = b.vector(u32_, 3);
            let tri = b.composite_construct(uvec3, &[i0, i1, i2]);
            let ptr_ty = b.pointer(victory_spirv::enums::StorageClass::Output, uvec3);
            let at = b.access_chain(ptr_ty, row.variable.id, &[local_idx]);
            b.store(at, tri);
        } else if let Some((true, pack2, param_row)) = self.fp16_param_output(&export.target) {
            let (lo_val, hi_val) = self.unpack_fp16_export(b, export);
            let ptr_ty = b.pointer(victory_spirv::enums::StorageClass::Output, self.types.f32_4);
            let at = b.access_chain(ptr_ty, row.variable.id, &[local_idx]);
            b.store(at, lo_val);
            if pack2 && let Some(hi_row) = self.param_output_row(param_row.saturating_add(1)) {
                let hi_at = b.access_chain(ptr_ty, hi_row.variable.id, &[local_idx]);
                b.store(hi_at, hi_val);
            }
        } else {
            let mut parts = Vec::with_capacity(4);
            for k in 0..4usize {
                let id = match export.values[k].and_then(|v| self.load_i32(b, v)) {
                    Some(bits) => b.bitcast(f32_, bits),
                    None => b.undef(f32_),
                };
                parts.push(id);
            }
            let val = b.composite_construct(self.types.f32_4, &parts);
            let ptr_ty = b.pointer(victory_spirv::enums::StorageClass::Output, self.types.f32_4);
            let at = if matches!(export.target, victory_shader::io::Target::Position(_)) {
                let zero = b.constant_u32(0);
                b.access_chain(ptr_ty, row.variable.id, &[local_idx, zero])
            } else {
                b.access_chain(ptr_ty, row.variable.id, &[local_idx])
            };
            b.store(at, val);
        }
        self.flush_and_clear_ssa(b);
        b.branch(merge_blk);
        b.label(merge_blk.label);
        Ok(())
    }

    /// Returns `(fp16, pack2, row)` when `target` is a VS/MS parameter export
    /// declared as 16-bit (`VsOutput.fp16`).
    fn fp16_param_output(&self, target: &victory_shader::io::Target) -> Option<(bool, bool, u8)> {
        let victory_shader::io::Target::Param { row, .. } = *target else {
            return None;
        };
        let outputs: &[victory_shader::native::VsOutput] = match &self.program.io {
            victory_shader::native::StageIo::Vs { outputs, .. } => outputs,
            victory_shader::native::StageIo::Ms(ms) => &ms.outputs,
            _ => return None,
        };
        outputs
            .iter()
            .find(|o| o.row == row && o.fp16)
            .map(|o| (o.fp16, o.pack2, row))
    }

    fn param_output_row(&self, row: u8) -> Option<crate::interface::Row> {
        self.interface
            .output(&victory_shader::io::Target::Param {
                usage: victory_shader::native::Usage::Generic,
                row,
            })
            .copied()
    }

    /// Unpacks 4 packed-f16 dwords into `(lo_vec4, hi_vec4)` using `UnpackHalf2x16`.
    fn unpack_fp16_export(
        &mut self,
        b: &mut Builder,
        export: &victory_shader::io::Export,
    ) -> (Id, Id) {
        let f32_ = self.types.f32_;
        let u32_ = self.types.u32_;
        let mut lo_parts = Vec::with_capacity(4);
        let mut hi_parts = Vec::with_capacity(4);
        for k in 0..4usize {
            if let Some(bits) = export.values[k].and_then(|v| self.load_i32(b, v)) {
                let u = b.bitcast(u32_, bits);
                let pair = self.glsl(
                    b,
                    self.types.f32_2,
                    super::trans::Glsl::UnpackHalf2x16,
                    &[u],
                );
                lo_parts.push(b.composite_extract(f32_, pair, 0));
                hi_parts.push(b.composite_extract(f32_, pair, 1));
            } else {
                lo_parts.push(b.undef(f32_));
                hi_parts.push(b.undef(f32_));
            }
        }
        (
            b.composite_construct(self.types.f32_4, &lo_parts),
            b.composite_construct(self.types.f32_4, &hi_parts),
        )
    }
}
