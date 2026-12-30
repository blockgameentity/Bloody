//! `indirect_diffuse_lighting:CS_PPR_Raytrace_20903719`: the site tables of vodka's HLSL header (be59cd593738e557, GPL-3.0), read by script.
use super::super::Entry;
use super::super::types::{Ends, Body, Commit, Field, Meaning, Site, Tmin};
use super::super::flags::{CULL_BACK_FACING_TRIANGLES};

#[rustfmt::skip]
pub static ENTRY: Entry = Entry {
    ours: 0xf5af2ebda10653e9,
    theirs: 0xbe59cd593738e557,
    name: "indirect_diffuse_lighting:CS_PPR_Raytrace_20903719",
    sites: &[
        Site {
            entry: 0xb98,
            exit: 0x1468,
            test: 0xe00,
            bottom: None,
            ray: [15, 20, 22, 23, 24, 25, 32],
            view: 0x948,
            roots: &[0xafc],
            flags: CULL_BACK_FACING_TRIANGLES,
            mask: 0xd8, mask_reg: None,
            tmin: Tmin::Const(0.0),
            outputs: &[
                (16, Meaning::Hit),
                (18, Meaning::Instance),
                (15, Meaning::CommittedTOrEntry),
                (37, Meaning::Zero),
            ],
            loads: &[
                (0x14f0, Field::Base),
                (0x1520, Field::Geometry),
            ],
            body: Some(Body {
                c: 0x11ac,
                j: 0x130c,
                decision: 45,
                commit: Commit::Eq(u32::MAX),
                candidates: &[
                    (35, Meaning::T),
                    (17, Meaning::Hit),
                    (19, Meaning::Instance),
                ],
                loads: &[
                    (0x11e0, Field::Contribution),
                    (0x1208, Field::Base),
                    (0x123c, Field::Geometry),
                ],
            }),
            pair: None,
            ends: Ends::Proven,
            limits: &[],
        },
        Site {
            entry: 0x1728,
            exit: 0x1fe8,
            test: 0x1980,
            bottom: None,
            ray: [23, 25, 27, 28, 29, 30, 32],
            view: 0x163c,
            roots: &[0x16e0],
            flags: CULL_BACK_FACING_TRIANGLES,
            mask: 0xd8, mask_reg: None,
            tmin: Tmin::Const(0.0),
            outputs: &[
                (16, Meaning::Hit),
                (19, Meaning::Instance),
                (23, Meaning::CommittedTOrEntry),
                (21, Meaning::Zero),
            ],
            loads: &[
                (0x2a68, Field::Base),
                (0x2a9c, Field::Geometry),
            ],
            body: Some(Body {
                c: 0x1d2c,
                j: 0x1e8c,
                decision: 48,
                commit: Commit::Eq(u32::MAX),
                candidates: &[
                    (39, Meaning::T),
                    (22, Meaning::Hit),
                    (24, Meaning::Instance),
                ],
                loads: &[
                    (0x1d60, Field::Contribution),
                    (0x1d88, Field::Base),
                    (0x1dbc, Field::Geometry),
                ],
            }),
            pair: Some(2),
            ends: Ends::Proven,
            limits: &[],
        },
        Site {
            entry: 0x2108,
            exit: 0x29c8,
            test: 0x2360,
            bottom: None,
            ray: [15, 25, 26, 27, 28, 29, 30],
            view: 0x948,
            roots: &[0x208c],
            flags: CULL_BACK_FACING_TRIANGLES,
            mask: 0xd8, mask_reg: None,
            tmin: Tmin::Const(0.0),
            outputs: &[
                (16, Meaning::Hit),
                (19, Meaning::Instance),
                (15, Meaning::CommittedTOrEntry),
                (21, Meaning::Zero),
            ],
            loads: &[
            ],
            body: Some(Body {
                c: 0x270c,
                j: 0x286c,
                decision: 46,
                commit: Commit::Eq(u32::MAX),
                candidates: &[
                    (37, Meaning::T),
                    (23, Meaning::Hit),
                    (24, Meaning::Instance),
                ],
                loads: &[
                    (0x2740, Field::Contribution),
                    (0x2768, Field::Base),
                    (0x279c, Field::Geometry),
                ],
            }),
            pair: Some(1),
            ends: Ends::Proven,
            limits: &[],
        },
    ],
};
