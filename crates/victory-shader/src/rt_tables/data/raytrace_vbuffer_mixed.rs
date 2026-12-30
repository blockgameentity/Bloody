//! `sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed`: proven table (3 walks).
//!
//! Lowered with `VICTORY_RT_REFLECTIONS_V2=1` (default OFF) and `VK_KHR_ray_tracing_position_fetch`.
//! Walks 0..1 are closest-hit alpha-tested walks with a dynamic instance mask in `s40`,
//! DXC descriptor-indexing waterfalls and bare per-lane `Op::OwnLane` reads in their candidate
//! bodies, and post-walk object-space triangle vertex / `WorldToObject` loads for geometric normal
//! reconstruction. Walk 2 is a non-opaque back-face-committing walk with constant mask `0xff`.
use super::super::Entry;
use super::super::flags::{CULL_BACK_FACING_TRIANGLES, FORCE_NON_OPAQUE};
use super::super::types::{Body, Commit, Ends, Field, Meaning, Site, Tmin};

#[rustfmt::skip]
pub static ENTRY: Entry = Entry {
    ours: 0x3af6_7474_2c91_2c95,
    theirs: 0,
    name: "sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed",
    sites: &[
        Site {
            entry: 0xb30, exit: 0x1d10, test: 0xd9c, bottom: None,
            ray: [31, 35, 36, 44, 45, 47, 53], view: 0x600, roots: &[0x81c],
            flags: CULL_BACK_FACING_TRIANGLES, mask: 0, mask_reg: Some(40), tmin: Tmin::Const(0.0),
            outputs: &[
                (33, Meaning::BaryJ), (32, Meaning::BaryI), (43, Meaning::Instance),
                (40, Meaning::Hit), (39, Meaning::HitKind), (31, Meaning::CommittedTOrEntry),
                (42, Meaning::Zero),
            ],
            loads: &[
                (0x1dc8, Field::Contribution),
                (0x1df8, Field::Base), (0x1e28, Field::Geometry),
                (0x1e74, Field::Base), (0x1ea4, Field::Geometry),
                (0x1ef0, Field::Base),
                (0x1f34, Field::Zero), (0x1f3c, Field::Zero),
                (0x2000, Field::VertexPos(1)), (0x2008, Field::VertexPos(0)), (0x2018, Field::VertexPos(2)),
                (0x2224, Field::WorldToObjectCol(0)), (0x2238, Field::WorldToObjectCol(1)), (0x2244, Field::WorldToObjectCol(2)),
                (0x22c8, Field::InstanceIndex),
            ],
            body: Some(Body {
                c: 0x1164, j: 0x1b9c, decision: 69, commit: Commit::Eq(u32::MAX),
                candidates: &[
                    (65, Meaning::BaryJ), (64, Meaning::BaryI), (34, Meaning::Instance),
                    (24, Meaning::Hit), (56, Meaning::T),
                ],
                loads: &[
                    (0x119c, Field::Contribution), (0x11c8, Field::Base), (0x11f8, Field::Geometry),
                    (0x1294, Field::InstanceId),
                    (0x131c, Field::Base), (0x1364, Field::Primitive),
                    (0x13e4, Field::InstanceId), (0x1480, Field::InstanceId),
                    (0x14d0, Field::Base), (0x1500, Field::Geometry),
                    (0x155c, Field::Base), (0x15a8, Field::Primitive),
                ],
            }),
            pair: None, ends: Ends::Proven, limits: &[],
        },
        Site {
            entry: 0x22f0, exit: 0x33c8, test: 0x255c, bottom: None,
            ray: [31, 34, 35, 43, 44, 45, 52], view: 0x600, roots: &[0xa68],
            flags: CULL_BACK_FACING_TRIANGLES, mask: 0, mask_reg: Some(40), tmin: Tmin::Const(0.0),
            outputs: &[
                (33, Meaning::BaryJ), (32, Meaning::BaryI), (42, Meaning::Instance),
                (40, Meaning::Hit), (39, Meaning::HitKind), (31, Meaning::CommittedTOrEntry),
                (41, Meaning::Zero),
            ],
            loads: &[
                (0x3484, Field::Contribution),
                (0x34b4, Field::Base), (0x34e4, Field::Geometry),
                (0x3530, Field::Base), (0x3560, Field::Geometry),
                (0x35ac, Field::Base),
                (0x35f0, Field::Zero), (0x35f8, Field::Zero),
                (0x36bc, Field::VertexPos(1)), (0x36c4, Field::VertexPos(0)), (0x36d4, Field::VertexPos(2)),
                (0x38e4, Field::WorldToObjectCol(0)), (0x38f8, Field::WorldToObjectCol(1)), (0x3904, Field::WorldToObjectCol(2)),
                (0x3988, Field::InstanceIndex),
                (0x39b8, Field::Base), (0x3a00, Field::Primitive),
            ],
            body: Some(Body {
                c: 0x2924, j: 0x3254, decision: 69, commit: Commit::Eq(u32::MAX),
                candidates: &[
                    (63, Meaning::BaryJ), (62, Meaning::BaryI), (29, Meaning::Instance),
                    (24, Meaning::Hit), (54, Meaning::T),
                ],
                loads: &[
                    (0x295c, Field::Contribution), (0x2988, Field::Base), (0x29b8, Field::Geometry),
                    (0x2a8c, Field::Base), (0x2ad4, Field::Primitive),
                    (0x3104, Field::Base), (0x314c, Field::Primitive),
                    (0x31cc, Field::InstanceId), (0x3234, Field::InstanceId),
                ],
            }),
            pair: None, ends: Ends::Proven, limits: &[],
        },
        Site {
            entry: 0x4d20, exit: 0x54a0, test: 0x4f8c, bottom: None,
            ray: [12, 36, 38, 45, 33, 37, 40], view: 0x4c5c, roots: &[0x4cdc],
            flags: FORCE_NON_OPAQUE, mask: 0xff, mask_reg: None, tmin: Tmin::Const(0.0),
            outputs: &[(23, Meaning::Hit), (12, Meaning::CommittedTOrEntry), (51, Meaning::Zero)],
            loads: &[],
            body: Some(Body {
                c: 0x533c, j: 0x5350, decision: 52, commit: Commit::Ne(0xfe),
                candidates: &[
                    (48, Meaning::T), (52, Meaning::HitKind),
                    (54, Meaning::Zero), (16, Meaning::Hit),
                ],
                loads: &[],
            }),
            pair: None, ends: Ends::Proven, limits: &[],
        },
    ],
};
