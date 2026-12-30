//! `indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_43a82a92`: derived from the proven tables of its siblings by matching code
//! (opcodes and constants aligned, offsets and registers mapped), then views, roots, the cap
//! flag and the field loads taken from vodka's HLSL header (9ac4b1d124bf5473, GPL-3.0).
use super::super::Entry;
use super::super::types::{Ends, Body, Commit, Field, Meaning, Site, Tmin};
use super::super::flags::{CULL_BACK_FACING_TRIANGLES, FORCE_NON_OPAQUE};

#[rustfmt::skip]
pub static ENTRY: Entry = Entry {
    ours: 0x255698e5040c2a83,
    theirs: 0x9ac4b1d124bf5473,
    name: "indirect_diffuse_lighting:CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_43a82a92",
    sites: &[
        // trace_rays_binned_far site 2, 0.96 of its walk matched.
        Site {
            entry: 0x8d0,
            exit: 0x1430,
            test: 0xb7c,
            bottom: None,
            ray: [27, 36, 38, 45, 26, 35, 39],
            view: 0x7b4,
            roots: &[0x84c],
            flags: CULL_BACK_FACING_TRIANGLES,
            mask: 0xda, mask_reg: None,
            tmin: Tmin::Const(0.0),
            outputs: &[
                (33, Meaning::Hit), 
                (34, Meaning::Instance), 
                (27, Meaning::CommittedTOrEntry), 
                (32, Meaning::HitKind), 
                (28, Meaning::BaryI), 
                (29, Meaning::BaryJ),
                (46, Meaning::Zero),
            ],
            loads: &[
                (0x1508, Field::Contribution),
                (0x1534, Field::Base),
                (0x1568, Field::Geometry),
                (0x15b8, Field::Base), 
                (0x15ec, Field::Geometry), 
                (0x1648, Field::InstanceIndex), 
                (0x167c, Field::Base), 
                (0x16c8, Field::Primitive), 
            ],
            body: Some(Body {
                c: 0xf8c,
                j: 0x128c,
                decision: 65,
                commit: Commit::Eq(u32::MAX),
                candidates: &[
                    (48, Meaning::T), 
                    (18, Meaning::Hit), 
                    (24, Meaning::Instance), 
                ],
                loads: &[
                    (0xfcc, Field::Contribution), 
                    (0xff8, Field::Base), 
                    (0x102c, Field::Geometry), 
                    (0x10d0, Field::InstanceId),
                    (0x1154, Field::Base), 
                    (0x11b0, Field::Primitive), 
                    (0x122c, Field::InstanceId), 
                ],
            }),
            pair: None,
            ends: Ends::Proven,
            limits: &[],
        },
        // irradiance_gather_far site 7, 0.98 of its walk matched.
        Site {
            entry: 0x1818,
            exit: 0x2030,
            test: 0x1ab8,
            bottom: None,
            ray: [26, 33, 35, 42, 32, 34, 37],
            view: 0x1714,
            roots: &[0x1790],
            flags: FORCE_NON_OPAQUE,
            mask: 0xff, mask_reg: None,
            tmin: Tmin::Const(0.0),
            outputs: &[(30, Meaning::Hit), (26, Meaning::CommittedTOrEntry), (48, Meaning::Zero), ],
            loads: &[],
            body: Some(Body {
                c: 0x1eac,
                j: 0x1ec8,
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
        // primary_gather_far site 7, 0.99 of its walk matched.
        Site {
            entry: 0x2200,
            exit: 0x2980,
            test: 0x246c,
            bottom: None,
            ray: [28, 35, 37, 44, 34, 36, 39],
            view: 0x1714,
            roots: &[0x2178],
            flags: FORCE_NON_OPAQUE,
            mask: 0xff, mask_reg: None,
            tmin: Tmin::Const(0.0),
            outputs: &[(32, Meaning::Hit), (28, Meaning::CommittedTOrEntry), (50, Meaning::Zero), ],
            loads: &[],
            body: Some(Body {
                c: 0x281c,
                j: 0x2830,
                decision: 51,
                commit: Commit::Ne(0xfe),
                candidates: &[
                    (47, Meaning::T), 
                    (51, Meaning::HitKind), 
                    (53, Meaning::Zero), 
                    (30, Meaning::Hit), 
                ],
                loads: &[],
            }),
            pair: None,
            ends: Ends::Proven,
            limits: &[],
        },
    ],
};
