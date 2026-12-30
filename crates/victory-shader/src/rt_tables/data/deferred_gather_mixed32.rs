//! `indirect_diffuse_lighting:CS_DeferredGather_Mixed_Wave32_668928d8`: the site of vodka's HLSL replacement's header comment (GPL-3.0).
use super::super::Entry;
use super::super::types::{Ends, Field, Meaning, Site, Tmin};
use super::super::flags::{CULL_BACK_FACING_TRIANGLES, FORCE_OPAQUE};

#[rustfmt::skip]
pub static ENTRY: Entry = Entry {
    ours: 0x85ee1ebe7d661c9c,
    theirs: 0x645f920002a6a43f,
    name: "indirect_diffuse_lighting:CS_DeferredGather_Mixed_Wave32_668928d8",
    sites: &[
        // Per pixel one closest-hit ray: opaque, back faces culled, no candidate body.
        Site {
            entry: 0x708,
            exit: 0xea8,
            test: 0x984,
            bottom: None,
            ray: [17, 28, 29, 30, 31, 32, 33],
            view: 0x610,
            roots: &[0x6b4],
            flags: FORCE_OPAQUE | CULL_BACK_FACING_TRIANGLES,
            mask: 0xc0, mask_reg: None,
            tmin: Tmin::Const(0.0),
            outputs: &[(21, Meaning::Hit), (22, Meaning::Instance), (17, Meaning::CommittedTOrEntry), (18, Meaning::HitKind), (19, Meaning::BaryI), (20, Meaning::BaryJ), (37, Meaning::Zero)],
            loads: &[(0xf44, Field::Base), (0xf74, Field::Geometry), (0xfbc, Field::InstanceIndex), (0xfe8, Field::Base), (0x1034, Field::Primitive)],
            body: None,
            pair: None,
            ends: Ends::Proven,
            limits: &[],
        },
    ],
};
