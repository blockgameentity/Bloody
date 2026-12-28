//! Translate a checked console walk using register values at its entry.
//! The caller supplies the original candidate decision and the stamped TLAS.
//! No address derived from a console node is dereferenced by this lowering.
use crate::rt_walk::{self, Body, Meaning, Traced, Walk, flags};
use victory_shader::rt_sites::{Checked, Site, SiteFlags};
use victory_spirv::{builder::Builder, module::Id};

/// Register numbers needed from the original node instruction. The narrow
/// and wide pointer forms have the same ten floating-point operands.
#[derive(Clone, Copy, Debug)]
pub struct Binding<'a> {
    site: &'a Site,
    pub view_dword: u8,
    pub origin: [u8; 3],
    pub direction: [u8; 3],
}

impl<'a> Binding<'a> {
    pub fn new(site: &'a Site, views: &[u8], checked: &Checked) -> Option<Self> {
        if !(site.entry as usize..site.exit as usize).contains(&checked.test) {
            return None;
        }
        let at = match checked.ray.len() {
            11 => 2,
            12 => 3,
            _ => return None,
        };
        Some(Self {
            site,
            view_dword: *views.get(site.view as usize)?,
            origin: checked.ray[at..at + 3].try_into().ok()?,
            direction: checked.ray[at + 3..at + 6].try_into().ok()?,
        })
    }

    pub fn meaning(&self, reg: u8) -> Option<Meaning> {
        self.site.outputs.iter().find(|(r, _)| *r == reg).map(|p| p.1)
    }

    /// The emitter holds VGPRs as signed 32-bit words. Snapshot all reads
    /// before returning writes, including aliased interval and output VGPRs.
    pub fn lower(
        &self,
        b: &mut Builder,
        query: Id,
        structure: Id,
        mut read: impl FnMut(&mut Builder, u8) -> Id,
        body: Body<'_>,
    ) -> (Traced, Vec<(u8, Id)>) {
        let site = self.site;
        let f = b.float(32);
        let _u = b.int(32, false);
        let i = b.int(32, true);
        let mut float = |r| {
            let v = read(b, r);
            b.bitcast(f, v)
        };
        let origin = self.origin.map(&mut float);
        let direction = self.direction.map(&mut float);
        let tmin = float(site.tmin);
        let tmax = b.constant_f32(f32::from_bits(site.tmax));
        let flags = match site.flags {
            SiteFlags::Const => b.constant_u32(Site::NEAR_FLAGS),
            SiteFlags::Reg(r) => {
                let bits = read(b, r);
                register_flags(b, bits)
            }
        };
        let walk = Walk {
            query,
            structure,
            origin,
            direction,
            tmin,
            tmax,
            flags,
            mask: b.constant_u32(site.mask()),
            cap: Some(0xffff),
            accept_first: true,
        };
        let entries: Vec<_> = site
            .outputs
            .iter()
            .map(|&(r, m)| match m {
                Meaning::Hit | Meaning::Instance | Meaning::Count => b.constant_i32(0),
                Meaning::CommittedTOrEntry => b.bitcast(i, tmax),
                _ => read(b, r),
            })
            .collect();
        let traced = rt_walk::trace(b, &walk, Some(body));
        let writes = site
            .outputs
            .iter()
            .zip(entries)
            .map(|(&(r, m), entry)| (r, rt_walk::output(b, i, m, &traced, entry)))
            .collect();
        (traced, writes)
    }
}

/// The ray flags of a far site, from the integer register holding the console's.
/// The console sets SKIP_AABBS: procedural candidates are dropped in the loop
/// instead, without requiring `rayTraversalPrimitiveCulling`.
pub fn register_flags(b: &mut Builder, bits: Id) -> Id {
    let u = b.int(32, false);
    let bits = b.bitcast(u, bits);
    let allowed = b.constant_u32(
        flags::CULL_BACK_FACING_TRIANGLES | flags::CULL_FRONT_FACING_TRIANGLES | flags::CULL_NO_OPAQUE,
    );
    let cull = b.bitwise_and(u, bits, allowed);
    let first = b.constant_u32(flags::ACCEPT_FIRST_HIT_AND_END_SEARCH);
    b.bitwise_or(u, cull, first)
}

/// Values used by post-walk node field loads, in the console's packed form.
/// A continuation miss must preserve the preceding site's committed fields.
#[derive(Clone, Copy)]
pub struct Fields {
    pub contribution: Id,
    pub geometry: Id,
    pub primitive: Id,
}
impl Fields {
    pub fn empty(b: &mut Builder) -> Self {
        let z = b.constant_u32(0);
        Self {
            contribution: z,
            geometry: z,
            primitive: z,
        }
    }
    pub fn commit(self, b: &mut Builder, hit: &Traced) -> Self {
        let u = b.int(32, false);
        let eight = b.constant_u32(8);
        let packed = b.shift_left(u, hit.geometry, eight);
        Self {
            contribution: b.select(u, hit.hit, hit.contribution, self.contribution),
            geometry: b.select(u, hit.hit, packed, self.geometry),
            primitive: b.select(u, hit.hit, hit.primitive, self.primitive),
        }
    }
}

/// Only valid inside a triangle-candidate callback. The console's node
/// pointers encode field addresses. The query already supplies the selected
/// primitive, including which triangle of a packed pair was intersected.
#[derive(Clone, Copy)]
pub struct Candidate(pub Id);

#[derive(Clone, Copy)]
pub enum Node {
    Instance,
    Triangle,
}

impl Candidate {
    pub fn t(self, b: &mut Builder) -> Id {
        use victory_spirv::{builder::ray_query::Intersection, ops::Op};
        let f = b.float(32);
        b.ray_query_get(Op::RayQueryGetIntersectionTKHR, f, self.0, Intersection::Candidate)
    }
    /// Return the unsigned word the original raw load would have read.
    /// Unsupported fields must prevent substitution of the walk.
    pub fn word(self, b: &mut Builder, node: Node, offset: u32) -> Option<Id> {
        use victory_spirv::{builder::ray_query::Intersection, ops::Op};
        let u = b.int(32, false);
        let op = match (node, offset) {
            (Node::Instance, 48) => Op::RayQueryGetIntersectionInstanceCustomIndexKHR,
            (Node::Instance, 52) => Op::RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR,
            (Node::Instance, 60) => return Some(b.constant_u32(0)),
            (Node::Triangle, 48) => Op::RayQueryGetIntersectionGeometryIndexKHR,
            (Node::Triangle, 52 | 56) => Op::RayQueryGetIntersectionPrimitiveIndexKHR,
            _ => return None,
        };
        let value = b.ray_query_get(op, u, self.0, Intersection::Candidate);
        Some(if matches!((node, offset), (Node::Triangle, 48)) {
            let eight = b.constant_u32(8);
            b.shift_left(u, value, eight)
        } else {
            value
        })
    }
}
