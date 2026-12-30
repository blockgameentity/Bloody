//! `indirect_light_probes:CS_GatherAlphaVBuffer_e491b82f`: the site tables of vodka's HLSL header (3d121c93c7f9a057, GPL-3.0), read by script.
use super::super::Entry;
use super::super::Limit;
use super::super::types::{Ends, Body, Commit, Field, Meaning, Site, Tmin};
use super::super::flags::{CULL_BACK_FACING_TRIANGLES, FORCE_NON_OPAQUE};

#[rustfmt::skip]
pub static ENTRY: Entry = Entry {
    ours: 0x00b3ee0fa98c633d,
    theirs: 0x3d121c93c7f9a057,
    name: "indirect_light_probes:CS_GatherAlphaVBuffer_e491b82f",
    sites: &[
        Site {
            entry: 0x520,
            exit: 0x1000,
            test: 0x788,
            bottom: None,
            ray: [7, 28, 31, 34, 27, 30, 32],
            view: 0xd4,
            roots: &[0x468],
            flags: FORCE_NON_OPAQUE,
            mask: 0x48, mask_reg: None,
            tmin: Tmin::Const(0.0),
            outputs: &[
                (18, Meaning::Hit),
                (13, Meaning::Instance),
                (7, Meaning::CommittedTOrEntry),
                (17, Meaning::HitKind),
                (6, Meaning::BaryI),
                (5, Meaning::BaryJ),
                (43, Meaning::Zero),
            ],
            loads: &[
                (0x1098, Field::Contribution),
                (0x10d8, Field::Base),
                (0x1108, Field::Geometry),
                (0x1150, Field::Base),
                (0x1180, Field::Geometry),
                (0x11d0, Field::InstanceIndex),
                (0x11f0, Field::Base),
                (0x1238, Field::Primitive),
            ],
            body: Some(Body {
                c: 0xb54,
                j: 0xe8c,
                decision: 59,
                commit: Commit::Eq(u32::MAX),
                candidates: &[
                    (41, Meaning::T),
                    (52, Meaning::HitKind),
                    (12, Meaning::Hit),
                    (26, Meaning::Instance),
                ],
                loads: &[
                    (0xb8c, Field::Contribution),
                    (0xbb8, Field::Base),
                    (0xbe8, Field::Geometry),
                    (0xcec, Field::InstanceId),
                    (0xd6c, Field::Base),
                    (0xdb8, Field::Primitive),
                    (0xe24, Field::InstanceId),
                ],
            }),
            pair: None,
            ends: Ends::Proven,
            limits: &[Limit::Passes(0x6e4)],
        },
        Site {
            entry: 0x2058,
            exit: 0x2948,
            test: 0x22b8,
            bottom: None,
            ray: [4, 25, 26, 28, 20, 9, 27],
            view: 0xd4,
            roots: &[0x1fcc],
            flags: CULL_BACK_FACING_TRIANGLES,
            mask: 0x58, mask_reg: None,
            tmin: Tmin::Const(0.0),
            outputs: &[
                (21, Meaning::Hit),
                (4, Meaning::CommittedTOrEntry),
            ],
            loads: &[
            ],
            body: Some(Body {
                c: 0x2640,
                j: 0x27f4,
                decision: 47,
                commit: Commit::Eq(u32::MAX),
                candidates: &[
                    (36, Meaning::T),
                    (8, Meaning::Hit),
                    (19, Meaning::Instance),
                ],
                loads: &[
                    (0x2674, Field::Contribution),
                    (0x26a0, Field::Base),
                    (0x26d0, Field::Geometry),
                    (0x276c, Field::InstanceId),
                ],
            }),
            pair: None,
            ends: Ends::Proven,
            limits: &[],
        },
    ],
};
