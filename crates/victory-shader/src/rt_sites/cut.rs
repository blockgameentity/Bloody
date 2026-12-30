//! A walk site rewritten into the code of a ray-query loop, for the emitter to
//! lower (`VICTORY_BVH_RAY_QUERY`). Inside [E, X) the walk is replaced by
//! machine code that keeps the title's candidate body where it is:
//!
//! ```text
//!        mask of tracing lanes; load the structure view's slot
//!        BEGIN
//! LOOP:  PROCEED; leave lanes with no triangle candidate
//!        set the registers the body reads from the walk (t, node pointers)
//!   C:   the title's candidate body, its node loads answered by the query
//!   J:   the title's compare; CONFIRM
//!        branch LOOP
//! OUT:   every register read after X, by meaning; COMMIT
//! ```
//!
//! BEGIN, PROCEED, ... are carrier instructions ([`asm::carrier`]) whose
//! offset is in [`Cut::ops`]; everything else is ordinary code, so EXEC,
//! structuring and resource tracking treat the loop as any other. A site that
//! does not match exactly keeps its walk (which misses) and is in
//! [`Cut::refused`].

pub mod asm;
mod flow;
pub mod input;
mod layout;
pub mod listed;
mod listed_extra;
mod live;
mod matcher;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use super::{Meaning, SiteFlags};
use crate::native::NativeProgram;

/// What the stamp of a structure view holds at +12, the byte size of a buffer
/// view (no buffer view is that close to 4 GiB): its +16 is then the device
/// address of a host acceleration structure.
pub const STRUCTURE_MARK: u32 = 0xFFFF_AC51;

/// Walks cut into queries and walks left as the title has them, over the
/// programs translated in this process.
pub static WIRED: AtomicU64 = AtomicU64::new(0);
pub static REFUSED: AtomicU64 = AtomicU64::new(0);

/// The cut a translation of `native` uses: only under `VICTORY_BVH_RAY_QUERY`,
/// for a device with ray queries, and only where at least one walk matched.
/// A module made without it has every walk as the title has it, which misses
/// for a host structure: the fallback of a device without the feature.
pub fn wanted(native: &NativeProgram) -> Option<Arc<Cut>> {
    if !crate::emit::bvh_ray_query() || crate::spv_features::features() & crate::spv_features::support::RAY_QUERY == 0 {
        return None;
    }
    let Some(index) = table(native) else {
        return listed::wanted(native);
    };
    static MADE: [OnceLock<Option<Arc<Cut>>>; 20] = [const { OnceLock::new() }; 20];
    MADE[index]
        .get_or_init(|| {
            let name = super::SHADOW32[index].name;
            let cut = match of_table(native, index) {
                Ok(cut) => cut,
                Err(why) => {
                    REFUSED.fetch_add(super::SHADOW32[index].sites.len() as u64, Ordering::Relaxed);
                    eprintln!("rt_cut: {name}: no walk cut: {why}");
                    return None;
                }
            };
            WIRED.fetch_add(cut.wired.len() as u64, Ordering::Relaxed);
            REFUSED.fetch_add(cut.refused.len() as u64, Ordering::Relaxed);
            eprintln!("rt_cut: {name}: {} walks cut, {} left", cut.wired.len(), cut.refused.len());
            for (site, why) in &cut.refused {
                eprintln!("rt_cut: {name} walk {site} left: {why}");
            }
            (!cut.wired.is_empty()).then(|| Arc::new(cut))
        })
        .clone()
}

/// The byte offset of that word in a view's slot.
pub const SLOT_SIZE_WORD: u32 = 12;

/// The ray a BEGIN traces, as registers at E.
/// The ray flags the query is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flags {
    Fixed(u32),
    /// The flags a VGPR holds at E.
    Reg(u8),
}

/// One walk as the cut takes it: the input type, for a caller with its own
/// table ([`of_walks`]); [`of_table`] makes them from `SHADOW32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Walk {
    /// What `rt_sites::check_site` holds the code to: E, X, the stop compare
    /// and pass-count register, the view (an index of `views`), t min's VGPR,
    /// t max and the registers read after X. `site.flags` is what the check
    /// reads; `site.form` is not read.
    pub site: super::Site,
    /// The candidate body: its first instruction, and the
    /// `v_cmp_eq_u32 -1, vD` the walk takes over at.
    pub body: (u32, u32),
    /// Given to the query as they are.
    pub flags: Flags,
    pub mask: u32,
    /// Refused unless the view is loaded through this SGPR pair.
    pub view_base: Option<u8>,
}

impl Walk {
    /// A `SHADOW32` site: the near flags are constant, the mask is the form's.
    pub fn shadow(site: super::Site, body: (u32, u32)) -> Self {
        let flags = match site.flags {
            SiteFlags::Const => Flags::Fixed(super::Site::NEAR_FLAGS),
            SiteFlags::Reg(r) => Flags::Reg(r),
        };
        Self { site, body, flags, mask: site.mask(), view_base: None }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ray {
    pub origin: [u8; 3],
    pub direction: [u8; 3],
    pub tmin: input::Bound,
    pub tmax: input::Bound,
    pub flags: Flags,
    pub mask: u32,
    /// Optional SGPR holding a dynamic instance mask (bits 0..7) at E.
    /// When `Some(s)`, `mask` is unused and the query reads `s`.
    pub mask_reg: Option<u8>,
    /// First of the four SGPRs holding the structure view's slot from +12:
    /// the mark, the device address.
    pub slot: u8,
    /// Instead of `slot`: the root table (an index of the layout) and the
    /// view's byte offset in it, read by the lowering itself.
    pub table: Option<(u16, u32)>,
}

/// A committed or candidate node field, as the console's node word holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Word {
    /// Instance +48.
    CustomIndex,
    /// Instance +52.
    Contribution,
    /// Instance +60, the geometry table's base: nothing of it is read once
    /// the geometry and primitive loads are answered here.
    Zero,
    /// Triangle +48: the geometry index in bits 8 and up.
    Geometry,
    /// Triangle +52 or +56.
    Primitive,
    /// Instance +112.
    InstanceIndex,
    /// Committed triangle object-space vertex position (`0`, `1`, or `2`; 3 dwords).
    VertexPos(u8),
    /// Column `0`, `1`, or `2` of committed `WorldToObject` (`mat4x3`) as `(col.xyz, 0.0)` (4 dwords).
    WorldToObjectCol(u8),
}

/// What the emitter does at a carrier (or a replaced load).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    Begin(Ray),
    /// Next non-opaque triangle candidate: the destination is 1, else 0.
    /// `capped`: the loop gives up after 0xffff candidates, as a counted walk.
    Proceed { capped: bool },
    /// The candidate's t.
    CandidateT,
    /// The candidate's D3D12 hit kind.
    CandidateHitKind,
    /// The candidate's barycentric `0` or `1`.
    CandidateBary(u8),
    /// Commit the candidate where VGPR `decision` passes `commit`, and with
    /// `terminate` end the query there.
    Confirm { decision: u8, commit: input::Commit, terminate: bool },
    /// A node load of the candidate body.
    Candidate(Word),
    /// `v_readfirstlane_b32` of the body: each lane has its own candidate.
    OwnLane { source: u8 },
    /// The destination's value after the walk; it holds the value at E.
    Output(Meaning),
    /// Keep the committed instance and triangle fields for later loads.
    Commit,
    /// A node load after the walk.
    Committed(Word),
}

/// A program with its matched walks replaced.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cut {
    pub code: Vec<u8>,
    /// By byte offset in `code`.
    pub ops: BTreeMap<usize, Op>,
    /// Candidate bodies: there a descriptor index differs between lanes.
    pub bodies: Vec<(usize, usize)>,
    /// Indices into the program's sites.
    pub wired: Vec<usize>,
    pub refused: Vec<(usize, String)>,
}

/// The key a program's table is found by: its code's length and FNV-1a.
pub fn key(code: &[u8]) -> (usize, u64) {
    let fnv = code.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
    (code.len(), fnv)
}

/// The sites of `native`, if its code is in a table.
pub fn table(native: &NativeProgram) -> Option<usize> {
    let key = key(&native.code);
    super::CODE_KEYS.iter().position(|&k| k == key)
}

/// `native`'s code with the walks of table `index` replaced.
pub fn of_table(native: &NativeProgram, index: usize) -> Result<Cut, String> {
    let (table, bodies) = (&super::SHADOW32[index], super::BODIES[index]);
    if bodies.len() != table.sites.len() {
        return Err("the body table does not match the site table".into());
    }
    let walks: Vec<Walk> = table.sites.iter().zip(bodies).map(|(&s, &b)| Walk::shadow(s, b)).collect();
    of_walks(native, table.views, &walks)
}

/// The cut of `walks`, which must be every walk of the program. `views` is, per
/// view, the dword of root parameter 1 its address is read from. A walk of
/// another shape than the shadow programs' is refused, with the reason.
pub fn of_walks(native: &NativeProgram, views: &[u8], walks: &[Walk]) -> Result<Cut, String> {
    let found = matcher::program(native, views, walks)?;
    let cut = layout::write(&native.code, &found)?;
    matcher::verify(native, &cut)?;
    Ok(cut)
}

/// [`of_table`] for a program with a table, else `None`.
pub fn of(native: &NativeProgram) -> Option<Result<Cut, String>> {
    table(native).map(|i| of_table(native, i))
}

#[cfg(test)]
#[path = "cut_tests.rs"]
mod tests;

/// The scalar pair the cut's view load is based on.
pub fn view_table_sgpr(cut: &Cut) -> Option<usize> {
    let list = crate::gfx10::decode(&cut.code).ok()?;
    list.iter().find_map(|i| match i.fields(false) {
        crate::gfx10::Fields::Smem {
            data: Some(crate::gfx10::Operand::Scalar { code: data, .. }),
            base: crate::gfx10::Operand::Scalar { code, .. },
            ..
        } if i.name() == Some("s_load_dwordx4") && cut.ops.values().any(|o| matches!(o, Op::Begin(r) if r.slot == data)) => {
            Some(code as usize)
        }
        _ => None,
    })
}
