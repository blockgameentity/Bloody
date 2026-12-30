//! `indirect_diffuse_lighting:CS_DeferredGather_Shared_Wave32_93b27ba0`: the site of vodka's HLSL replacement's header comment (GPL-3.0).
use super::super::Entry;
use super::super::Limit;
use super::super::types::{Ends, Field, Meaning, Site, Tmin};
use super::super::flags::{CULL_BACK_FACING_TRIANGLES, FORCE_OPAQUE};

#[rustfmt::skip]
pub static ENTRY: Entry = Entry {
    ours: 0xb47b61cb1b4c8e68,
    theirs: 0x47c46db387f30d7e,
    name: "indirect_diffuse_lighting:CS_DeferredGather_Shared_Wave32_93b27ba0",
    sites: &[
        // Per pixel one closest-hit ray: opaque, back faces culled, no candidate body.
        Site {
            entry: 0x6f8,
            exit: 0x1290,
            test: 0x750,
            bottom: Some(0xdf8),
            ray: [12, 21, 23, 24, 2, 4, 3],
            view: 0x608,
            roots: &[0x664],
            flags: FORCE_OPAQUE | CULL_BACK_FACING_TRIANGLES,
            mask: 0xc0, mask_reg: None,
            tmin: Tmin::Const(0.0),
            outputs: &[(19, Meaning::Hit), (22, Meaning::Instance), (12, Meaning::CommittedTOrEntry), (15, Meaning::HitKind), (14, Meaning::BaryI), (16, Meaning::BaryJ), (20, Meaning::Zero)],
            loads: &[(0x1334, Field::Base), (0x1364, Field::Geometry), (0x13ac, Field::InstanceIndex), (0x13d0, Field::Base), (0x1420, Field::Primitive)],
            body: None,
            pair: None,
            ends: Ends::Proven,
            limits: &[Limit::Depth(0x818), Limit::Depth(0x870), Limit::Depth(0x8c8)],
        },
    ],
};
