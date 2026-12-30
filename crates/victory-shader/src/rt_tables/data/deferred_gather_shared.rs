//! `indirect_diffuse_lighting:CS_DeferredGather_Shared_21653e30`: derived from the proven tables of its siblings by matching code
//! (opcodes and constants aligned, offsets and registers mapped); the check decides. The
//! outputs' meanings are the sibling's: the check does not tell one output from another.
use super::super::Entry;
use super::super::types::{Ends, Field, Meaning, Site, Tmin};
use super::super::flags::{CULL_BACK_FACING_TRIANGLES, FORCE_OPAQUE};

#[rustfmt::skip]
pub static ENTRY: Entry = Entry {
    ours: 0x3e54d9b3c89aef72,
    theirs: 0,
    name: "indirect_diffuse_lighting:CS_DeferredGather_Shared_21653e30",
    sites: &[
        // deferred_gather_mixed32 site 1, 0.97 of its walk matched.
        Site {
            entry: 0x710,
            exit: 0xeb0,
            test: 0x988,
            bottom: None,
            ray: [17, 28, 29, 30, 31, 32, 33],
            view: 0x610,
            roots: &[0x6b4],
            flags: FORCE_OPAQUE | CULL_BACK_FACING_TRIANGLES,
            mask: 0xc0, mask_reg: None,
            tmin: Tmin::Const(0.0),
            outputs: &[(21, Meaning::Hit), (23, Meaning::Instance), (17, Meaning::CommittedTOrEntry), (18, Meaning::HitKind), (19, Meaning::BaryI), (20, Meaning::BaryJ), (37, Meaning::Zero), ],
            loads: &[(0xf4c, Field::Base), (0xf7c, Field::Geometry), (0xfc4, Field::InstanceIndex), (0xff0, Field::Base), (0x103c, Field::Primitive), ],
            body: None,
            pair: None,
            ends: Ends::Proven,
            limits: &[],
        },
    ],
};
