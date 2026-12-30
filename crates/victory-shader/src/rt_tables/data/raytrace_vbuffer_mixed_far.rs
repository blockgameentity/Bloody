//! `sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar`: proven table (7 walks).
//!
//! Lowered with `VICTORY_RT_REFLECTIONS_V2=1` (default OFF) and `VK_KHR_ray_tracing_position_fetch`.
//! Walks 1..6 are closest-hit alpha-tested walks with a dynamic instance mask in `s52`,
//! DXC descriptor-indexing waterfalls in their candidate bodies, and post-walk object-space
//! triangle vertex / `WorldToObject` loads (after walks 1, 3, 5, 6) for geometric normal reconstruction.
//! Walk 7 is a non-opaque back-face-committing walk with constant mask `0xff`.
use super::super::Entry;
use super::super::flags::{CULL_BACK_FACING_TRIANGLES, FORCE_NON_OPAQUE};
use super::super::types::{Body, Commit, Ends, Field, Meaning, Site, Tmin};

#[rustfmt::skip]
pub static ENTRY: Entry = Entry {
    ours: 0x0f82_c700_98f4_c4df,
    theirs: 0,
    name: "sr_tracing:CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar",
    sites: &[
        Site {
            entry: 0xb88, exit: 0x1c00, test: 0xdf4, bottom: None,
            ray: [22, 38, 39, 41, 42, 43, 49], view: 0x5fc, roots: &[0x834],
            flags: CULL_BACK_FACING_TRIANGLES, mask: 0, mask_reg: Some(52), tmin: Tmin::Const(0.0),
            outputs: &[
                (30, Meaning::BaryJ), (29, Meaning::BaryI), (37, Meaning::Instance),
                (32, Meaning::Hit), (31, Meaning::HitKind), (22, Meaning::CommittedTOrEntry),
                (33, Meaning::Zero),
            ],
            loads: &[
                (0x1ca8, Field::Contribution),
                (0x1cd8, Field::Base), (0x1d08, Field::Geometry),
                (0x1d54, Field::Base), (0x1d84, Field::Geometry),
                (0x1dd0, Field::Base),
                (0x1e04, Field::Zero), (0x1ea0, Field::Zero),
                (0x1ee0, Field::VertexPos(1)), (0x1ee8, Field::VertexPos(0)), (0x1ef0, Field::VertexPos(2)),
                (0x210c, Field::WorldToObjectCol(0)), (0x2120, Field::WorldToObjectCol(1)), (0x212c, Field::WorldToObjectCol(2)),
                (0x21ac, Field::InstanceIndex),
                (0x21d8, Field::Base), (0x2220, Field::Primitive),
            ],
            body: Some(Body {
                c: 0x11bc, j: 0x1a8c, decision: 64, commit: Commit::Eq(u32::MAX),
                candidates: &[
                    (61, Meaning::BaryJ), (60, Meaning::BaryI), (35, Meaning::Instance),
                    (25, Meaning::Hit), (52, Meaning::T),
                ],
                loads: &[
                    (0x11f4, Field::Contribution), (0x1220, Field::Base), (0x1250, Field::Geometry),
                    (0x12f4, Field::InstanceId), (0x13b0, Field::InstanceId),
                    (0x1400, Field::Base), (0x1430, Field::Geometry),
                    (0x1490, Field::Base), (0x14d8, Field::Primitive),
                ],
            }),
            pair: None, ends: Ends::Proven, limits: &[],
        },
        Site {
            entry: 0x2530, exit: 0x36d0, test: 0x278c, bottom: None,
            ray: [39, 43, 44, 46, 47, 48, 55], view: 0x604, roots: &[0x2458],
            flags: CULL_BACK_FACING_TRIANGLES, mask: 0, mask_reg: Some(52), tmin: Tmin::Const(0.0),
            outputs: &[
                (29, Meaning::BaryJ), (28, Meaning::BaryI), (37, Meaning::Instance),
                (33, Meaning::Hit), (32, Meaning::HitKind), (39, Meaning::CommittedTOrEntry),
                (38, Meaning::Zero),
            ],
            loads: &[],
            body: Some(Body {
                c: 0x2b54, j: 0x355c, decision: 70, commit: Commit::Eq(u32::MAX),
                candidates: &[
                    (66, Meaning::BaryJ), (65, Meaning::BaryI), (41, Meaning::Instance),
                    (21, Meaning::Hit), (57, Meaning::T),
                ],
                loads: &[
                    (0x2b8c, Field::Contribution), (0x2bb8, Field::Base), (0x2be8, Field::Geometry),
                    (0x2c84, Field::InstanceId), (0x2d0c, Field::Base), (0x2d54, Field::Primitive),
                    (0x2dd4, Field::InstanceId), (0x2e70, Field::InstanceId),
                    (0x2ec0, Field::Base), (0x2ef0, Field::Geometry),
                    (0x2f4c, Field::Base), (0x2f98, Field::Primitive),
                ],
            }),
            pair: None, ends: Ends::Proven, limits: &[],
        },
        Site {
            entry: 0x3818, exit: 0x47a0, test: 0x3a84, bottom: None,
            ray: [22, 37, 39, 40, 41, 42, 48], view: 0x5fc, roots: &[0xab8],
            flags: CULL_BACK_FACING_TRIANGLES, mask: 0, mask_reg: Some(52), tmin: Tmin::Const(0.0),
            outputs: &[
                (29, Meaning::BaryJ), (28, Meaning::BaryI), (33, Meaning::Instance),
                (31, Meaning::Hit), (30, Meaning::HitKind), (22, Meaning::CommittedTOrEntry),
                (32, Meaning::Zero),
            ],
            loads: &[
                (0x4848, Field::Contribution),
                (0x4878, Field::Base), (0x48a8, Field::Geometry),
                (0x48f4, Field::Base), (0x4924, Field::Geometry),
                (0x4970, Field::Base),
                (0x49a4, Field::Zero), (0x49ac, Field::Zero),
                (0x4a80, Field::VertexPos(1)), (0x4a88, Field::VertexPos(0)), (0x4a98, Field::VertexPos(2)),
                (0x4ca8, Field::WorldToObjectCol(0)), (0x4cbc, Field::WorldToObjectCol(1)), (0x4cc8, Field::WorldToObjectCol(2)),
                (0x4d48, Field::InstanceIndex),
                (0x4d74, Field::Base), (0x4dbc, Field::Primitive),
            ],
            body: Some(Body {
                c: 0x3e4c, j: 0x462c, decision: 64, commit: Commit::Eq(u32::MAX),
                candidates: &[
                    (60, Meaning::BaryJ), (59, Meaning::BaryI), (35, Meaning::Instance),
                    (25, Meaning::Hit), (51, Meaning::T),
                ],
                loads: &[
                    (0x3e84, Field::Contribution), (0x3eb0, Field::Base), (0x3ee0, Field::Geometry),
                    (0x3fb0, Field::Base), (0x3ff8, Field::Primitive),
                    (0x460c, Field::InstanceId),
                ],
            }),
            pair: None, ends: Ends::Proven, limits: &[],
        },
        Site {
            entry: 0x50c8, exit: 0x6160, test: 0x5324, bottom: None,
            ray: [38, 42, 44, 45, 46, 48, 53], view: 0x604, roots: &[0x4ff4],
            flags: CULL_BACK_FACING_TRIANGLES, mask: 0, mask_reg: Some(52), tmin: Tmin::Const(0.0),
            outputs: &[
                (29, Meaning::BaryJ), (28, Meaning::BaryI), (37, Meaning::Instance),
                (33, Meaning::Hit), (32, Meaning::HitKind), (38, Meaning::CommittedTOrEntry),
                (36, Meaning::Zero),
            ],
            loads: &[],
            body: Some(Body {
                c: 0x56ec, j: 0x5fec, decision: 71, commit: Commit::Eq(u32::MAX),
                candidates: &[
                    (65, Meaning::BaryJ), (64, Meaning::BaryI), (40, Meaning::Instance),
                    (21, Meaning::Hit), (56, Meaning::T),
                ],
                loads: &[
                    (0x5724, Field::Contribution), (0x5750, Field::Base), (0x5780, Field::Geometry),
                    (0x5854, Field::Base), (0x589c, Field::Primitive),
                    (0x5e9c, Field::Base), (0x5ee4, Field::Primitive),
                    (0x5f64, Field::InstanceId), (0x5fcc, Field::InstanceId),
                ],
            }),
            pair: None, ends: Ends::Proven, limits: &[],
        },
        Site {
            entry: 0x62a8, exit: 0x7320, test: 0x6504, bottom: None,
            ray: [40, 42, 43, 49, 50, 51, 52], view: 0x5fc, roots: &[0x37a8],
            flags: CULL_BACK_FACING_TRIANGLES, mask: 0, mask_reg: Some(52), tmin: Tmin::Const(0.0),
            outputs: &[
                (29, Meaning::BaryJ), (28, Meaning::BaryI), (37, Meaning::Instance),
                (33, Meaning::Hit), (32, Meaning::HitKind), (40, Meaning::CommittedTOrEntry),
                (38, Meaning::Zero),
            ],
            loads: &[
                (0x73fc, Field::Contribution),
                (0x742c, Field::Base), (0x7460, Field::Geometry),
                (0x74a8, Field::Base), (0x74dc, Field::Geometry),
                (0x7520, Field::Base),
                (0x7560, Field::Zero), (0x7568, Field::Zero),
                (0x7640, Field::VertexPos(1)), (0x765c, Field::VertexPos(0)), (0x7664, Field::VertexPos(2)),
                (0x7874, Field::WorldToObjectCol(0)), (0x788c, Field::WorldToObjectCol(1)), (0x7898, Field::WorldToObjectCol(2)),
                (0x7918, Field::InstanceIndex),
                (0x7944, Field::Base), (0x798c, Field::Primitive),
            ],
            body: Some(Body {
                c: 0x68cc, j: 0x71ac, decision: 67, commit: Commit::Eq(u32::MAX),
                candidates: &[
                    (64, Meaning::BaryJ), (63, Meaning::BaryI), (41, Meaning::Instance),
                    (39, Meaning::Hit), (55, Meaning::T),
                ],
                loads: &[
                    (0x6904, Field::Contribution), (0x6930, Field::Base), (0x6960, Field::Geometry),
                    (0x6a3c, Field::InstanceId), (0x6ac0, Field::InstanceId),
                    (0x6b10, Field::Base), (0x6b40, Field::Geometry),
                    (0x6ba0, Field::Base), (0x6be8, Field::Primitive),
                ],
            }),
            pair: None, ends: Ends::Proven, limits: &[],
        },
        Site {
            entry: 0x79d8, exit: 0x8970, test: 0x7c34, bottom: None,
            ray: [40, 46, 47, 48, 49, 50, 51], view: 0x5fc, roots: &[0x6238],
            flags: CULL_BACK_FACING_TRIANGLES, mask: 0, mask_reg: Some(52), tmin: Tmin::Const(0.0),
            outputs: &[
                (29, Meaning::BaryJ), (28, Meaning::BaryI), (37, Meaning::Instance),
                (33, Meaning::Hit), (32, Meaning::HitKind), (40, Meaning::CommittedTOrEntry),
                (36, Meaning::Zero),
            ],
            loads: &[
                (0x8a50, Field::Contribution),
                (0x8a80, Field::Base), (0x8ab4, Field::Geometry),
                (0x8afc, Field::Base), (0x8b30, Field::Geometry),
                (0x8b7c, Field::Base),
                (0x8bc0, Field::Zero), (0x8bc8, Field::Zero),
                (0x8c9c, Field::VertexPos(1)), (0x8ca4, Field::VertexPos(0)), (0x8cb8, Field::VertexPos(2)),
                (0x8ec8, Field::WorldToObjectCol(0)), (0x8ee0, Field::WorldToObjectCol(1)), (0x8eec, Field::WorldToObjectCol(2)),
                (0x8f6c, Field::InstanceIndex),
                (0x8f98, Field::Base), (0x8fe0, Field::Primitive),
            ],
            body: Some(Body {
                c: 0x7ffc, j: 0x87fc, decision: 67, commit: Commit::Eq(u32::MAX),
                candidates: &[
                    (63, Meaning::BaryJ), (62, Meaning::BaryI), (41, Meaning::Instance),
                    (38, Meaning::Hit), (54, Meaning::T),
                ],
                loads: &[
                    (0x8034, Field::Contribution), (0x8060, Field::Base), (0x8090, Field::Geometry),
                    (0x8160, Field::Base), (0x81a8, Field::Primitive),
                    (0x87ac, Field::InstanceId),
                ],
            }),
            pair: None, ends: Ends::Proven, limits: &[],
        },
        Site {
            entry: 0xa338, exit: 0xaab8, test: 0xa5a4, bottom: None,
            ray: [12, 31, 33, 39, 30, 32, 38], view: 0xa274, roots: &[0xa2f4],
            flags: FORCE_NON_OPAQUE, mask: 0xff, mask_reg: None, tmin: Tmin::Const(0.0),
            outputs: &[(20, Meaning::Hit), (12, Meaning::CommittedTOrEntry), (52, Meaning::Zero)],
            loads: &[],
            body: Some(Body {
                c: 0xa954, j: 0xa968, decision: 53, commit: Commit::Ne(0xfe),
                candidates: &[
                    (49, Meaning::T), (53, Meaning::HitKind),
                    (55, Meaning::Zero), (16, Meaning::Hit),
                ],
                loads: &[],
            }),
            pair: None, ends: Ends::Proven, limits: &[],
        },
    ],
};
