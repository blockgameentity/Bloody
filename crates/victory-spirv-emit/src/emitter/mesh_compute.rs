//! The compute form of a mesh program (`VICTORY_MESH_FALLBACK=compute`), for
//! GPUs with no mesh stage. See `docs/design/pascal.md` and
//! [`crate::mesh_pull`].
//!
//! The program is the same (same thread group, LDS, barriers, alloc point);
//! only where its outputs go changes. A mesh workgroup `slot` (its flattened
//! workgroup id) writes through the addresses the host publishes at parameter
//! block slots [`MESH_CMD_SLOT`], [`MESH_INDEX_SLOT`] and [`MESH_VERTEX_SLOT`] (the
//! device addresses of the command, index and vertex areas):
//!
//! * vertex `i`, record `k` (`0` = position, `1 + rank` = the output at the
//!   `rank`-th smallest Location): `vtx + (slot * max_v + i) * stride + 16 k`
//! * primitive `i`: three `u32` at `idx + (slot * max_p + i) * 12`
//! * a `VkDrawIndexedIndirectCommand` at `cmd + slot * 20`, written by thread 0
//!   at the allocation point from the counts the program allocates
//!   (`indexCount = 3 * prims`, `firstIndex = slot * max_p * 3`,
//!   `vertexOffset = slot * max_v`; `instanceCount` 0 when nothing is drawn).
//!
//! A workgroup that never allocates leaves its command as the host zeroed it.
//! Nothing is stored when any of the three slots is zero or `slot >= block[MESH_CAP_SLOT]`.

use victory_spirv::builder::Builder;
use victory_spirv::enums::{BuiltIn, StorageClass};
use victory_spirv::module::Id;

use super::Emitter;

/// Parameter block slots (below 60 resource heap, 61 stamps, 62 pointer guard)
/// holding the device addresses of the draw-command, index and vertex areas.
pub const MESH_CMD_SLOT: u32 = 57;
pub const MESH_INDEX_SLOT: u32 = 58;
pub const MESH_VERTEX_SLOT: u32 = 59;
/// Slot holding how many workgroups the areas hold (`slot < cap` or nothing is stored: the scratch is
/// finite and an indirect draw's group count is the GPU's).
pub const MESH_CAP_SLOT: u32 = 56;

/// Bytes of one `VkDrawIndexedIndirectCommand`.
pub const COMMAND_BYTES: u64 = 20;
/// Bytes of one primitive's three `u32` indices.
pub const PRIMITIVE_BYTES: u64 = 12;

/// The values every store of the compute form needs, made once in the entry block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MeshOut {
    /// The header slot is non-zero.
    pub ok: Id,
    /// The flattened workgroup id.
    pub slot: Id,
    pub cmd: Id,
    pub idx: Id,
    pub vtx: Id,
}

impl<'a> Emitter<'a> {
    /// Whether this program is made as a compute shader.
    pub(crate) fn mesh_compute(&self) -> bool {
        self.stage() == crate::module::Stage::Mesh && victory_shader::emit::mesh_fallback()
    }

    /// Reads the header and flattens the workgroup id (entry block).
    pub(crate) fn mesh_out_setup(&mut self, b: &mut Builder) {
        let u32_ = self.types.u32_;
        let bool_ = self.types.bool_;
        let u64_ = b.int(64, false);
        let uvec3 = b.vector(u32_, 3);
        let zero64 = b.constant_u64(0);
        let cmd = self.block_word(b, MESH_CMD_SLOT).unwrap_or(zero64);
        let idx = self.block_word(b, MESH_INDEX_SLOT).unwrap_or(zero64);
        let vtx = self.block_word(b, MESH_VERTEX_SLOT).unwrap_or(zero64);
        let cap = self.block_word(b, MESH_CAP_SLOT).unwrap_or(zero64);
        let c_ok = b.inotequal(bool_, cmd, zero64);
        let i_ok = b.inotequal(bool_, idx, zero64);
        let v_ok = b.inotequal(bool_, vtx, zero64);
        let ci = b.logical_and(bool_, c_ok, i_ok);
        let ok = b.logical_and(bool_, ci, v_ok);
        let wg = self
            .interface
            .builtin(BuiltIn::WorkgroupId)
            .copied()
            .map(|r| b.load(uvec3, r.variable.id));
        let num = self
            .interface
            .builtin(BuiltIn::NumWorkgroups)
            .copied()
            .map(|r| b.load(uvec3, r.variable.id));
        let slot = match (wg, num) {
            (Some(wg), Some(num)) => {
                let x = b.composite_extract(u32_, wg, 0);
                let y = b.composite_extract(u32_, wg, 1);
                let z = b.composite_extract(u32_, wg, 2);
                let nx = b.composite_extract(u32_, num, 0);
                let ny = b.composite_extract(u32_, num, 1);
                let zy = b.imul(u32_, z, ny);
                let row = b.iadd(u32_, y, zy);
                let rn = b.imul(u32_, row, nx);
                b.iadd(u32_, x, rn)
            }
            _ => b.constant_u32(0),
        };
        let slot64 = b.uconvert(u64_, slot);
        let fits = b.ult(bool_, slot64, cap);
        let ok = b.logical_and(bool_, ok, fits);
        self.mesh_out = Some(MeshOut { ok, slot, cmd, idx, vtx });
    }

    fn mesh_u64(&mut self, b: &mut Builder, value: Id) -> Id {
        let u64_ = b.int(64, false);
        b.uconvert(u64_, value)
    }

    /// Address of vertex record `k` of vertex `local_idx`.
    fn mesh_vertex_address(&mut self, b: &mut Builder, out: MeshOut, local_idx: Id, k: u32) -> Id {
        let u32_ = self.types.u32_;
        let u64_ = b.int(64, false);
        let (max_v, _) = self.mesh_limits;
        let stride = (1 + self.interface.output_locations().len() as u64) * 16;
        let per_slot = b.constant_u32(max_v);
        let base = b.imul(u32_, out.slot, per_slot);
        let at = b.iadd(u32_, base, local_idx);
        let at64 = self.mesh_u64(b, at);
        let stride = b.constant_u64(stride);
        let off = b.imul(u64_, at64, stride);
        let rec = b.iadd(u64_, out.vtx, off);
        let k = b.constant_u64(16 * u64::from(k));
        b.iadd(u64_, rec, k)
    }

    /// The record number of the output at `location` (1-based; 0 is the position).
    pub(crate) fn mesh_record_of(&self, location: u32) -> Option<u32> {
        self.interface
            .output_locations()
            .iter()
            .position(|l| *l == location)
            .map(|p| p as u32 + 1)
    }

    /// Stores a `vec4<f32>` as record `k` of vertex `local_idx`.
    pub(crate) fn mesh_store_vec4(&mut self, b: &mut Builder, local_idx: Id, k: u32, value: Id) {
        let Some(out) = self.mesh_out else { return };
        let addr = self.mesh_vertex_address(b, out, local_idx, k);
        let ty = b.pointer(StorageClass::PhysicalStorageBuffer, self.types.f32_4);
        let ptr = b.convert_u_to_ptr(ty, addr);
        b.store_aligned(ptr, value, 16);
    }

    /// Stores primitive `local_idx`'s three indices.
    pub(crate) fn mesh_store_triangle(&mut self, b: &mut Builder, local_idx: Id, i: [Id; 3]) {
        let Some(out) = self.mesh_out else { return };
        let u32_ = self.types.u32_;
        let u64_ = b.int(64, false);
        let (_, max_p) = self.mesh_limits;
        let per_slot = b.constant_u32(max_p);
        let base = b.imul(u32_, out.slot, per_slot);
        let at = b.iadd(u32_, base, local_idx);
        let at64 = self.mesh_u64(b, at);
        let size = b.constant_u64(PRIMITIVE_BYTES);
        let off = b.imul(u64_, at64, size);
        let rec = b.iadd(u64_, out.idx, off);
        let ty = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
        for (k, v) in i.into_iter().enumerate() {
            let step = b.constant_u64(4 * k as u64);
            let a = b.iadd(u64_, rec, step);
            let p = b.convert_u_to_ptr(ty, a);
            b.store_aligned(p, v, 4);
        }
    }

    /// `OpSetMeshOutputsEXT`, or in the compute form thread 0's draw command.
    pub(crate) fn set_mesh_outputs(&mut self, b: &mut Builder, verts: Id, prims: Id) {
        if self.mesh_compute() {
            let Some(out) = self.mesh_out else { return };
            self.mesh_draw_command(b, out, verts, prims);
        } else {
            b.set_mesh_outputs(verts, prims);
            self.mesh_naninit(b, verts, prims);
        }
        self.mesh_pre_cull(b, verts, prims);
    }

    /// The host draws every allocated triangle, even if its lane skips exp prim.
    /// Each lane initializes its own slot before export, plus slots beyond the
    /// workgroup in local-size steps. No other lane writes these indices.
    fn mesh_pre_cull(&mut self, b: &mut Builder, verts: Id, prims: Id) {
        let Some(idx_row) = self.interface.builtin(BuiltIn::LocalInvocationIndex).copied() else { return };
        let victory_shader::native::StageIo::Ms(ms) = &self.program.io else { return };
        let threads = ms.threads.clamp(1, 128);
        let (max_v, max_p) = self.mesh_limits;
        let (u32_, bool_) = (self.types.u32_, self.types.bool_);
        let compute = self.mesh_compute();
        let row = self.interface.output(&victory_shader::io::Target::Primitive).copied();
        if !compute && row.is_none() {
            return;
        }
        self.flush_and_clear_ssa(b);
        let lid = b.load(u32_, idx_row.variable.id);
        // Index 0, in the shape the export clamps its indices to (the
        // last vertex, zero when null): `mesh_verify` holds every
        // primitive store to it. Only with a vertex allocated, as the
        // export: an index past the allocated vertices is Xid 32.
        // (The builder folds a constant condition, so the terms are not.)
        let uvec3 = b.vector(u32_, 3);
        let zero = b.constant_u32(0);
        let last = match self.mesh_sync {
            Some(sync) => {
                let wg = b.pointer(StorageClass::Workgroup, u32_);
                let p = b.access_chain(wg, sync, &[zero]);
                let v = b.load(u32_, p);
                let one = b.constant_u32(1);
                b.isub(u32_, v, one)
            }
            None => b.constant_u32(max_v.saturating_sub(1)),
        };
        let over = b.ugt(bool_, zero, last);
        let clamped = b.select(u32_, over, last, zero);
        let all = b.constant_u32(u32::MAX);
        let never = b.ugt(bool_, lid, all);
        let index = b.select(u32_, never, zero, clamped);
        let tri = b.composite_construct(uvec3, &[index, index, index]);
        let ptr = b.pointer(StorageClass::Output, uvec3);
        let has_verts = b.ugt(bool_, verts, zero);
        for k in 0..max_p.div_ceil(threads) {
            let off = b.constant_u32(k * threads);
            let slot = b.iadd(u32_, lid, off);
            let below = b.ult(bool_, slot, prims);
            let mut ok = b.logical_and(bool_, below, has_verts);
            if compute {
                let Some(out) = self.mesh_out else { return };
                let limit = b.constant_u32(max_p);
                let fits = b.ult(bool_, slot, limit);
                let valid = b.logical_and(bool_, fits, out.ok);
                ok = b.logical_and(bool_, ok, valid);
            }
            self.mesh_probe_if(b, ok, |b, e| {
                if compute {
                    e.mesh_store_triangle(b, slot, [zero; 3]);
                } else if let Some(row) = row {
                    let at = b.access_chain(ptr, row.variable.id, &[slot]);
                    b.store(at, tri);
                }
            });
        }
    }

    fn mesh_draw_command(&mut self, b: &mut Builder, out: MeshOut, verts: Id, prims: Id) {
        let u32_ = self.types.u32_;
        let bool_ = self.types.bool_;
        let u64_ = b.int(64, false);
        let (max_v, max_p) = self.mesh_limits;
        let Some(idx_row) = self.interface.builtin(BuiltIn::LocalInvocationIndex).copied() else {
            return;
        };
        let local = b.load(u32_, idx_row.variable.id);
        let zero = b.constant_u32(0);
        let one = b.constant_u32(1);
        let first = b.iequal(bool_, local, zero);
        let go = b.logical_and(bool_, first, out.ok);
        self.flush_and_clear_ssa(b);
        let write = b.reserve_label();
        let merge = b.reserve_label();
        b.selection_merge(merge, 0);
        b.branch_conditional(go, write, merge);
        b.label(write.label);
        let (cv, cp) = (b.constant_u32(max_v), b.constant_u32(max_p));
        let over_v = b.ugt(bool_, verts, cv);
        let v = b.select(u32_, over_v, cv, verts);
        let over_p = b.ugt(bool_, prims, cp);
        let p = b.select(u32_, over_p, cp, prims);
        let some_v = b.ugt(bool_, v, zero);
        let some_p = b.ugt(bool_, p, zero);
        let draw = b.logical_and(bool_, some_v, some_p);
        let three = b.constant_u32(3);
        let tri = b.imul(u32_, p, three);
        let index_count = b.select(u32_, draw, tri, zero);
        let instances = b.select(u32_, draw, one, zero);
        let per_p = b.constant_u32(max_p * 3);
        let first_index = b.imul(u32_, out.slot, per_p);
        let vtx_off = b.imul(u32_, out.slot, cv);
        let slot64 = self.mesh_u64(b, out.slot);
        let size = b.constant_u64(COMMAND_BYTES);
        let off = b.imul(u64_, slot64, size);
        let at = b.iadd(u64_, out.cmd, off);
        let ty = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
        for (k, value) in [index_count, instances, first_index, vtx_off, zero].into_iter().enumerate() {
            let step = b.constant_u64(4 * k as u64);
            let a = b.iadd(u64_, at, step);
            let ptr = b.convert_u_to_ptr(ty, a);
            b.store_aligned(ptr, value, 4);
        }
        self.flush_and_clear_ssa(b);
        b.branch(merge);
        b.label(merge.label);
    }
}
