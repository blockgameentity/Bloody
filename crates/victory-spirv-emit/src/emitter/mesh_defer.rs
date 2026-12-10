//! The mesh allocation's emission side: seeding `mesh_sync`, the alloc point's
//! `OpSetMeshOutputsEXT`, and the exports that wait for it (see
//! [`super::mesh_alloc`] for the plan and why).

use victory_shader::io::Export;
use victory_shader::resource::Site;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use super::mesh_alloc::{AllocKind, plan};

/// An export that waits for the alloc point: its flag and its four dwords.
#[derive(Clone, Debug)]
pub(crate) struct Deferred {
    pub site: Site,
    pub flag: Id,
    pub values: [Id; 4],
}

impl<'a> Emitter<'a> {
    /// Plans the allocation (structured mode only) and seeds `mesh_sync`.
    ///
    /// A program with no alloc point is a gap that the driver turns into the
    /// state machine (the same retry a CFG with no legal merge gets).
    pub(crate) fn plan_mesh_alloc(&mut self, b: &mut Builder) {
        match plan(self.ir, self.st) {
            Ok(None) => {}
            Ok(Some(alloc)) => {
                if alloc.kind == AllocKind::Barrier {
                    // Zero the counts behind a barrier, in the entry block,
                    // before any wave can have sent its message.
                    self.mesh_sync_init(b);
                }
                let f = b.constant_bool(false);
                let zero = b.constant_i32(0);
                for &site in &alloc.deferred {
                    let flag = self.new_variable(b, self.types.bool_);
                    b.store(flag, f);
                    let values = [(); 4].map(|()| {
                        let v = self.new_variable(b, self.types.i32_);
                        b.store(v, zero);
                        v
                    });
                    self.mesh_deferred.push(Deferred { site, flag, values });
                }
                self.mesh_alloc = Some(alloc);
            }
            Err(_) => {
                if self.gap.is_none() {
                    self.gap = Some(crate::Error::Unsupported {
                        offset: 0,
                        what: "a mesh allocation point with no legal merge point",
                    });
                }
            }
        }
    }

    /// `OpSetMeshOutputsEXT` with the counts the message recorded in
    /// `mesh_sync`, then the exports that were waiting for it.
    pub(crate) fn mesh_alloc_point(&mut self, b: &mut Builder) {
        let Some(sync) = self.mesh_sync else { return };
        let u32_ = self.types.u32_;
        let ptr = b.pointer(victory_spirv::enums::StorageClass::Workgroup, u32_);
        let c0 = b.constant_u32(0);
        let c1 = b.constant_u32(1);
        let p0 = b.access_chain(ptr, sync, &[c0]);
        let p1 = b.access_chain(ptr, sync, &[c1]);
        let verts = b.load(u32_, p0);
        let prims = b.load(u32_, p1);
        self.set_mesh_outputs(b, verts, prims);
        self.mesh_naninit(b, verts, prims);
        self.mesh_probe_compare_sites(b);
        for d in self.mesh_deferred.clone() {
            self.flush_and_clear_ssa(b);
            let set = b.load(self.types.bool_, d.flag);
            let run = b.reserve_label();
            let done = b.reserve_label();
            b.selection_merge(done, 0);
            b.branch_conditional(set, run, done);
            b.label(run.label);
            let saved = (self.site, self.export_snapshot.take());
            self.site = d.site;
            self.export_snapshot = Some(d.values.map(|v| Some(b.load(self.types.i32_, v))));
            let inst = self.ir.blocks[d.site.0].insts[d.site.1].clone();
            if let Err(e) = self.export(b, &inst)
                && self.gap.is_none()
            {
                self.gap = Some(e);
            }
            self.site = saved.0;
            self.export_snapshot = saved.1;
            self.flush_and_clear_ssa(b);
            b.branch(done);
            b.label(done.label);
        }
    }

    /// Records a deferred export's dwords and marks it taken; `false` when
    /// the export is not deferred (or is the replay itself).
    pub(crate) fn defer_mesh_export(&mut self, b: &mut Builder, export: &Export) -> bool {
        if self.export_snapshot.is_some() {
            return false;
        }
        let Some(d) = self
            .mesh_deferred
            .iter()
            .find(|d| d.site == self.site)
            .cloned()
        else {
            return false;
        };
        for (k, var) in d.values.iter().enumerate() {
            if let Some(bits) = export.values[k].and_then(|v| self.load_i32(b, v)) {
                b.store(*var, bits);
            }
        }
        let t = b.constant_bool(true);
        b.store(d.flag, t);
        true
    }

    /// One dword an export writes: the recorded one while a deferred export
    /// is performed, else the register's.
    pub(crate) fn export_value(
        &mut self,
        b: &mut Builder,
        export: &Export,
        k: usize,
    ) -> Option<Id> {
        if let Some(snapshot) = &self.export_snapshot {
            return export.values[k].and(snapshot[k]);
        }
        export.values[k].and_then(|v| self.load_i32(b, v))
    }
}
