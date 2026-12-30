//! IrradianceCache_ShadowTrace, from the header of vodka's replacement
//! (`shaders/replace/5f13c9550dc4ab39.compute.hlsl`, GPL-3.0).

use super::super::flags::*;
use super::super::Limit;
use super::super::types::{Ends, Meaning, Site, Tmin};

pub static ENTRY: super::super::Entry = super::super::Entry {
    ours: 0xb758a019905d347c,
    theirs: 0x5f13c9550dc4ab39,
    name: "indirect_light_probes:CS_IrradianceCache_ShadowTrace_ad5ad774",
    sites: &[
        // Structure view at table +0x80 (s[16:19], loaded at 0x5c); the root pointer loaded
        // from header +48 at 0x17c. Entered at 0x3c8, left to 0xad0; node test 0x618.
        // Instance mask bit 30 of +48: 0x40. No culling (multiplier 0 at 0x8d8), no opaque
        // test: force opaque; a commit ends the lane's walk (0xac0): accept the first hit.
        // A triangle is taken at 0 <= t < t max (0x970, 0x988); it sets v10 to its pointer.
        Site {
            entry: 0x3c8,
            exit: 0xad0,
            test: 0x618,
            bottom: None,
            ray: [12, 16, 41, 46, 24, 40, 23],
            view: 0x5c,
            roots: &[0x17c],
            flags: FORCE_OPAQUE | ACCEPT_FIRST_HIT_AND_END_SEARCH,
            mask: 0x40, mask_reg: None,
            tmin: Tmin::Const(0.0),
            outputs: &[(10, Meaning::Hit)],
            loads: &[],
            body: None,
            pair: None,
            ends: Ends::Proven,
            limits: &[Limit::Passes(0x58c)],
        },
    ],
};
