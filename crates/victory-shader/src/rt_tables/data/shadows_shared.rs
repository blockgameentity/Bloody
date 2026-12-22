//! sr_tracing RaytraceShadows_Shared, from the header of vodka's replacement
//! (`shaders/replace/51ada146938b49a2.compute.hlsl`, GPL-3.0).

use super::super::flags::*;
use super::super::types::{Meaning, Site, Tmin};

pub static ENTRY: super::super::Entry = super::super::Entry {
    ours: 0x5443919da57d24fd,
    theirs: 0x51ada146938b49a2,
    name: "sr_tracing:CS_RaytraceShadows_Shared_9fc54f22",
    sites: &[
        // First structure: view at table +0x80, loaded at 0x620. Mask +48 < 0 (0x90c); no
        // culling (0xd40); a commit ends the lane's walk. v7 <= t (0x1040).
        Site {
            entry: 0x6c0,
            exit: 0x1218,
            test: 0x718,
            bottom: Some(0xdc8),
            ray: [22, 4, 5, 6, 8, 9, 10],
            view: 0x620,
            roots: &[0x66c],
            flags: FORCE_OPAQUE | ACCEPT_FIRST_HIT_AND_END_SEARCH,
            mask: 0x80,
            tmin: Tmin::Reg { reg: 7, test: 0x1040 },
            outputs: &[(14, Meaning::Hit)],
            loads: &[],
            body: None,
            pair: None,
        },
        // Second structure after the first: view at table +0x20, loaded at 0x5dc. Mask bit
        // 30 (0x150c); back faces culled (0x1948). v7 <= t (0x1c48).
        Site {
            entry: 0x12c0,
            exit: 0x1e20,
            test: 0x1318,
            bottom: Some(0x19d0),
            ray: [11, 4, 5, 6, 8, 9, 10],
            view: 0x5dc,
            roots: &[0x1250],
            flags: FORCE_OPAQUE | ACCEPT_FIRST_HIT_AND_END_SEARCH | CULL_BACK_FACING_TRIANGLES,
            mask: 0x40,
            tmin: Tmin::Reg { reg: 7, test: 0x1c48 },
            outputs: &[(13, Meaning::Hit)],
            loads: &[],
            body: None,
            pair: None,
        },
        // Second structure, alone: the same view load. v7 <= t (0x28f8).
        Site {
            entry: 0x1f70,
            exit: 0x2ad0,
            test: 0x1fc8,
            bottom: Some(0x2680),
            ray: [11, 4, 5, 6, 8, 9, 10],
            view: 0x5dc,
            roots: &[0x1efc],
            flags: FORCE_OPAQUE | ACCEPT_FIRST_HIT_AND_END_SEARCH | CULL_BACK_FACING_TRIANGLES,
            mask: 0x40,
            tmin: Tmin::Reg { reg: 7, test: 0x28f8 },
            outputs: &[(12, Meaning::Hit)],
            loads: &[],
            body: None,
            pair: None,
        },
    ],
};
