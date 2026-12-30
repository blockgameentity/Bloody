//! `indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_BVH_Shared_ShaderBinning_1b4df702`: derived from the proven tables of its siblings by matching code
//! (opcodes and constants aligned, offsets and registers mapped); the check decides. The
//! outputs' meanings are the sibling's: the check does not tell one output from another.
use super::super::Entry;
use super::super::types::{Ends, Body, Commit, Field, Meaning, Site, Tmin};
use super::super::flags::{CULL_BACK_FACING_TRIANGLES, FORCE_NON_OPAQUE};

#[rustfmt::skip]
pub static ENTRY: Entry = Entry {
    ours: 0x89590f78dc0951e7,
    theirs: 0,
    name: "indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_BVH_Shared_ShaderBinning_1b4df702",
    sites: &[
        // trace_rays_binned_far site 2, 0.97 of its walk matched.
        Site {
            entry: 0x868,
            exit: 0x12f0,
            test: 0xad0,
            bottom: None,
            ray: [25, 23, 24, 37, 39, 41, 42],
            view: 0x744,
            roots: &[0x7ec],
            flags: CULL_BACK_FACING_TRIANGLES,
            mask: 0xda, mask_reg: None,
            tmin: Tmin::Const(0.0),
            outputs: &[(28, Meaning::Hit), (32, Meaning::Instance), (25, Meaning::CommittedTOrEntry), (26, Meaning::HitKind), (27, Meaning::BaryI), (31, Meaning::BaryJ), (44, Meaning::Zero)],
            loads: &[
                (0x13a0, Field::Contribution),
                (0x13cc, Field::Base),
                (0x13fc, Field::Geometry),
                (0x1448, Field::Base),
                (0x1478, Field::Geometry),
                (0x14cc, Field::InstanceIndex),
                (0x14f8, Field::Base),
                (0x153c, Field::Primitive),
            ],
            body: Some(Body {
                c: 0xea4,
                j: 0x117c,
                decision: 62,
                commit: Commit::Eq(u32::MAX),
                candidates: &[
                    (46, Meaning::T), 
                    (17, Meaning::Hit), 
                    (18, Meaning::Instance), 
                ],
                loads: &[
                    (0xedc, Field::Contribution), 
                    (0xf08, Field::Base), 
                    (0xf38, Field::Geometry), 
                    (0xfd4, Field::InstanceId), 
                    (0x1054, Field::Base), 
                    (0x10a0, Field::Primitive), 
                    (0x111c, Field::InstanceId), 
                ],
            }),
            pair: None,
            ends: Ends::Proven,
            limits: &[],
        },
        // trace_rays_binned site 3, 0.99 of its walk matched.
        Site {
            entry: 0x1678,
            exit: 0x1e00,
            test: 0x18ec,
            bottom: None,
            ray: [24, 31, 33, 40, 30, 32, 35],
            view: 0x108,
            roots: &[0x15e4],
            flags: FORCE_NON_OPAQUE,
            mask: 0xff, mask_reg: None,
            tmin: Tmin::Const(0.0),
            outputs: &[(28, Meaning::Hit), (24, Meaning::CommittedTOrEntry), (46, Meaning::Zero)],
            loads: &[],
            body: Some(Body {
                c: 0x1c9c,
                j: 0x1cb0,
                decision: 47,
                commit: Commit::Ne(0xfe),
                candidates: &[(43, Meaning::T), (47, Meaning::HitKind), (49, Meaning::Zero), (26, Meaning::Hit)],
                loads: &[],
            }),
            pair: None,
            ends: Ends::Proven,
            limits: &[],
        },
        // trace_rays_binned site 3, 0.99 of its walk matched.
        Site {
            entry: 0x1fc8,
            exit: 0x2750,
            test: 0x223c,
            bottom: None,
            ray: [26, 33, 35, 42, 32, 34, 37],
            view: 0x108,
            roots: &[0x1f34],
            flags: FORCE_NON_OPAQUE,
            mask: 0xff, mask_reg: None,
            tmin: Tmin::Const(0.0),
            outputs: &[(30, Meaning::Hit), (26, Meaning::CommittedTOrEntry), (48, Meaning::Zero), ],
            loads: &[],
            body: Some(Body {
                c: 0x25ec,
                j: 0x2600,
                decision: 49,
                commit: Commit::Ne(0xfe),
                candidates: &[
                    (45, Meaning::T), 
                    (49, Meaning::HitKind), 
                    (51, Meaning::Zero), 
                    (28, Meaning::Hit), 
                ],
                loads: &[],
            }),
            pair: None,
            ends: Ends::Proven,
            limits: &[],
        },
    ],
};
