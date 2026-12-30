//! A proven site in the terms a lowering of the walk takes: the region, the ray the query
//! traces and where the structure's view comes from. The outputs, the candidate body and
//! the field loads are the [`Site`]'s own.

use super::types::{Site, Tmin};
use crate::gfx10::{Fields, Operand};
use crate::ir::Program;

/// One walk a lowering may replace.
#[derive(Debug, Clone, Copy)]
pub struct Walk {
    pub site: &'static Site,
    /// Console byte offsets of the walk's entry E and exit X.
    pub entry: u32,
    pub exit: u32,
    /// VGPRs at E.
    pub origin: [u8; 3],
    pub direction: [u8; 3],
    pub tmax: u8,
    /// A constant, or a VGPR at E.
    pub tmin: Tmin,
    /// D3D12 ray flags and the instance inclusion mask, constants of the walk's code.
    pub flags: u32,
    pub mask: u32,
    /// Optional SGPR holding the dynamic instance mask (bits 0..7) at E.
    pub mask_reg: Option<u8>,
    /// The `s_load_dwordx4` of the structure view: its base SGPR pair and byte offset.
    pub view_base: u8,
    pub view_offset: u32,
}

fn walk(site: &'static Site, p: &Program) -> Option<Walk> {
    let load = p.blocks.iter().flat_map(|b| &b.insts).find(|i| i.machine.offset == site.view)?;
    let Fields::Smem { base: Operand::Scalar { code: view_base, .. }, offset, .. } = load.fields else {
        return None;
    };
    let [tmax, ox, oy, oz, dx, dy, dz] = site.ray;
    Some(Walk {
        site,
        entry: u32::try_from(site.entry).ok()?,
        exit: u32::try_from(site.exit).ok()?,
        origin: [ox, oy, oz],
        direction: [dx, dy, dz],
        tmax,
        tmin: site.tmin,
        flags: site.flags,
        mask: site.mask,
        mask_reg: site.mask_reg,
        view_base,
        view_offset: u32::try_from(offset).ok()?,
    })
}

/// The walks of the program with our hash `ours`: all of them, only where
/// [`super::proven`] answers.
pub fn walks(ours: u64, p: &Program) -> Option<Vec<Walk>> {
    super::proven(ours, p)?.sites.iter().map(|s| walk(s, p)).collect()
}

/// The walks of a program of the [`super::Ends::Approximate`] class; their flags ask for a
/// closest hit where the end is not proven.
pub fn approximate_walks(ours: u64, p: &Program) -> Option<Vec<Walk>> {
    super::approximate(ours, p)?.sites.iter().map(|s| walk(s, p)).collect()
}
