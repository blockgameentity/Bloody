//! A mesh shader's exports: the per-vertex and per-primitive outputs of the
//! mesh stage that stands in for a vertex shader.

use victory_spirv::builder::Builder;

use super::super::Emitter;
use crate::Error;

impl<'a> Emitter<'a> {
    /// Mesh-stage export: indexes `gl_MeshVerticesEXT[idx].Position`,
    /// `out_param[idx]`, or `gl_PrimitiveTriangleIndicesEXT[idx]` guarded by
    /// `LocalInvocationIndex < limit`.
    pub(super) fn export_mesh(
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
        let (in_bounds, last_v) = if let (true, Some(sync)) = (
            self.machine.is_some() || self.mesh_alloc.is_some(),
            self.mesh_sync,
        ) {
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
            // Structured: the alloc point precedes every export, so the counts
            // read here are the allocated ones (zero if never sent).
            let allocated = if self.machine.is_some() {
                b.iequal(bool_, alloc_state, c2)
            } else {
                b.constant_bool(true)
            };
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
        let compute = self.mesh_compute();
        let in_bounds = if compute {
            // Also inside the slot the host reserved, and only with the area addresses published.
            let ok = self.mesh_out.map(|o| o.ok);
            let cap = b.constant_u32(if is_prim { max_p } else { max_v });
            let under = b.ult(bool_, local_idx, cap);
            let both = b.logical_and(bool_, in_bounds, under);
            match ok {
                Some(ok) => b.logical_and(bool_, both, ok),
                None => b.constant_bool(false),
            }
        } else {
            in_bounds
        };
        if !compute && (is_prim || matches!(export.target, victory_shader::io::Target::Position(0))) {
            self.mesh_probe_reached(b, is_prim);
        }
        self.flush_and_clear_ssa(b);
        let write_blk = b.reserve_label();
        let merge_blk = b.reserve_label();
        b.selection_merge(merge_blk, 0);
        b.branch_conditional(in_bounds, write_blk, merge_blk);
        b.label(write_blk.label);
        if is_prim {
            let raw = match self.export_value(b, export, 0) {
                Some(v) => b.bitcast(u32_, v),
                None => b.constant_u32(0),
            };
            // GFX10/11 NGG primitive export: index i in bits [10i, 10i+9),
            // its edge flag at bit 10i+9, the null-primitive flag at bit 31
            // (`ac_nir_pack_ngg_prim_exp_arg`). An edge flag read as an index
            // bit, or a culled (null) primitive drawn with whatever indices it
            // carries, is a stray triangle; a null one becomes degenerate.
            let mask10 = b.constant_u32(0x1ff);
            let sh10 = b.constant_u32(10);
            let sh20 = b.constant_u32(20);
            let null_bit = b.constant_u32(0x8000_0000);
            let null_and = b.bitwise_and(u32_, raw, null_bit);
            let zero = b.constant_u32(0);
            let is_null = b.inotequal(bool_, null_and, zero);
            let t1 = b.shift_right_logical(u32_, raw, sh10);
            let t2 = b.shift_right_logical(u32_, raw, sh20);
            // Clamping one invalid corner to the last vertex invents a triangle.
            // Degenerate the whole primitive instead, including when a declared
            // vertex has no invocation to write it (one vertex per mesh lane).
            let writers = match &self.program.io {
                victory_shader::native::StageIo::Ms(ms) => ms.threads.clamp(1, 128),
                _ => max_v,
            };
            let last_writer = b.constant_u32(writers - 1);
            let mut reject = is_null;
            let indices = [raw, t1, t2].map(|word| {
                let x = b.bitwise_and(u32_, word, mask10);
                let over = b.ugt(bool_, x, last_v);
                reject = b.logical_or(bool_, reject, over);
                if writers < max_v {
                    let unwritten = b.ugt(bool_, x, last_writer);
                    reject = b.logical_or(bool_, reject, unwritten);
                }
                // Keep the per-index bound independently provable by mesh_verify.
                b.select(u32_, over, last_v, x)
            });
            let [i0, i1, i2] = indices.map(|x| b.select(u32_, reject, zero, x));
            let uvec3 = b.vector(u32_, 3);
            let tri = b.composite_construct(uvec3, &[i0, i1, i2]);
            if compute {
                self.mesh_store_triangle(b, local_idx, [i0, i1, i2]);
            } else {
                let ptr_ty = b.pointer(victory_spirv::enums::StorageClass::Output, uvec3);
                let at = b.access_chain(ptr_ty, row.variable.id, &[local_idx]);
                b.store(at, tri);
                self.mesh_probe_primitive(b);
            }
        } else if let victory_shader::io::Target::Position(n @ 1..) = export.target {
            // shortcut: a mesh program made as compute has no room for distances, so it is not clipped.
            if !compute {
                self.export_distances(b, export, n, Some(local_idx));
            }
        } else if let Some((true, pack2, param_row)) = self.fp16_param_output(&export.target) {
            let (lo_val, hi_val) = self.unpack_fp16_export(b, export);
            if compute {
                if let Some(k) = row.location.and_then(|l| self.mesh_record_of(l)) {
                    self.mesh_store_vec4(b, local_idx, k, lo_val);
                }
                if pack2
                    && let Some(hi_row) = self.param_output_row(param_row.saturating_add(1))
                    && let Some(k) = hi_row.location.and_then(|l| self.mesh_record_of(l))
                {
                    self.mesh_store_vec4(b, local_idx, k, hi_val);
                }
            } else {
                let ptr_ty = b.pointer(victory_spirv::enums::StorageClass::Output, self.types.f32_4);
                let at = b.access_chain(ptr_ty, row.variable.id, &[local_idx]);
                b.store(at, lo_val);
                if pack2 && let Some(hi_row) = self.param_output_row(param_row.saturating_add(1)) {
                    let hi_at = b.access_chain(ptr_ty, hi_row.variable.id, &[local_idx]);
                    b.store(hi_at, hi_val);
                }
            }
        } else {
            let mut parts = Vec::with_capacity(4);
            for k in 0..4usize {
                let id = match self.export_value(b, export, k) {
                    Some(bits) => b.bitcast(f32_, bits),
                    None => b.undef(f32_),
                };
                parts.push(id);
            }
            let val = b.composite_construct(self.types.f32_4, &parts);
            let val = if !compute && matches!(export.target, victory_shader::io::Target::Position(0)) {
                self.mesh_probe_position(b, val, &parts)
            } else {
                val
            };
            if compute {
                let k = if matches!(export.target, victory_shader::io::Target::Position(_)) {
                    Some(0)
                } else {
                    row.location.and_then(|l| self.mesh_record_of(l))
                };
                if let Some(k) = k {
                    self.mesh_store_vec4(b, local_idx, k, val);
                }
            } else {
                let ptr_ty = b.pointer(victory_spirv::enums::StorageClass::Output, self.types.f32_4);
                let at = if matches!(export.target, victory_shader::io::Target::Position(_)) {
                    let zero = b.constant_u32(0);
                    b.access_chain(ptr_ty, row.variable.id, &[local_idx, zero])
                } else {
                    b.access_chain(ptr_ty, row.variable.id, &[local_idx])
                };
                b.store(at, val);
            }
        }
        self.flush_and_clear_ssa(b);
        b.branch(merge_blk);
        b.label(merge_blk.label);
        Ok(())
    }
}
