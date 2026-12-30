//! Ported from vodka (<https://github.com/skuza-oss/vodka>, GPL-3.0 like this project),
//! `crates/larp-shader/src/emit/sites.rs` at e71f45a.
//! What one site of a table says.
use super::limits::Limit;
use crate::ir::Reg;

/// What a register holds: after X, of the committed hit; at a candidate body's first
/// instruction, of the candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Meaning {
    /// The walk's committed node pointer, 0 when it enters the walk and a triangle's pointer
    /// after a commit (never 0, its type bit 2 clear): the query gives 1 on a hit, 0 on a
    /// miss. Read only by the committed-status test ([`status_test`]), which gives the same
    /// for both, and, where the site lists field loads, as an operand of address arithmetic
    /// that ends in listed loads ([`memory_check`]). A candidate's triangle pointer: 1.
    Hit,
    /// The instance's pointer: as [`Meaning::Hit`].
    Instance,
    /// The walk's iteration count, 0 when it enters the walk: 0 (the query has no cap). A
    /// candidate's: the instance's front-counter-clockwise bit, which a body XORs into a
    /// hit kind it is given before that bit ([`Meaning::HitKind`]): 0, since the query's
    /// front face already holds the instance's winding.
    Zero,
    /// The walk's t max, which each commit shortens to the committed t: the committed t on
    /// a hit, else the register's value at E.
    CommittedTOrEntry,
    /// A candidate's t.
    T,
    /// D3D12's hit kind, 0xFE for a front face and 0xFF for a back face (the console computes
    /// it from the denominator's sign and the instance's counter-clockwise flag, which the
    /// host's front face holds). Committed: the register's value at E on a miss. A
    /// candidate's may be the kind from the denominator's sign alone, where the body XORs
    /// the instance's flag in itself from a register that then has [`Meaning::Zero`].
    HitKind,
    /// The barycentrics, the console's I and J over the denominator: bary.x, bary.y.
    /// Committed: the register's value at E on a miss.
    BaryI,
    BaryJ,
}

impl Meaning {
    /// Whether the query reads the register's value at E (the value it keeps on a miss).
    fn reads_entry(self) -> bool {
        matches!(self, Meaning::CommittedTOrEntry | Meaning::HitKind | Meaning::BaryI | Meaning::BaryJ)
    }

    /// A node pointer: read only by the status test and address arithmetic.
    pub(super) fn pointer(self) -> bool {
        matches!(self, Meaning::Hit | Meaning::Instance)
    }
}

/// A field of the console's structure a listed load reads, and what the query
/// gives for it: of the candidate inside a body, of the committed hit after X.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Field {
    /// Instance +48: InstanceID in bits 0-23. The mask in bits 24-31 has no ray-query
    /// getter: those bits are 0, and every use of the load must clear them.
    InstanceId,
    /// Instance +52: the contribution to the hit group index in bits 0-23. The instance
    /// flags in bits 24-31 likewise.
    Contribution,
    /// Instance +56 or +60: only a base for further listed loads; 0.
    Base,
    /// Triangle/geometry metadata word read only by replaced dequant/rotation/permutation code: 0, no address taint.
    Zero,
    /// Instance +112: InstanceIndex.
    InstanceIndex,
    /// Triangle +48: GeometryIndex << 8. Bit 0 (the geometry's opaque flag on the console)
    /// is 0, and every use must clear it.
    Geometry,
    /// Triangle +52 or +56, chosen by the node pointer's kind (`& 7`): PrimitiveIndex (the
    /// query's hit is one triangle, whichever of a node's two the console's pointer named).
    Primitive,
    /// Object-space vertex position `0`, `1`, or `2` of the committed triangle (`global_load_dwordx3`).
    /// Lowered via `OpRayQueryGetIntersectionTriangleVertexPositionsKHR` (`VK_KHR_ray_tracing_position_fetch`).
    VertexPos(u8),
    /// Column `0`, `1`, or `2` of committed `WorldToObject` (`mat4x3`) as `(col.xyz, 0.0)` (`global_load_dwordx4`).
    /// Dot product with an object-space normal yields the world-space normal (`transpose(WorldToObject) * n`).
    WorldToObjectCol(u8),
}

impl Field {
    /// Its register among a query's field registers; `None`: a constant.
    pub fn slot(self) -> Option<u8> {
        match self {
            Field::InstanceId => Some(0),
            Field::Contribution => Some(1),
            Field::InstanceIndex => Some(2),
            Field::Geometry => Some(3),
            Field::Primitive => Some(4),
            Field::Base | Field::Zero | Field::VertexPos(_) | Field::WorldToObjectCol(_) => None,
        }
    }

    /// Number of dwords this field load writes.
    pub fn dwords(self) -> usize {
        match self {
            Field::VertexPos(_) => 3,
            Field::WorldToObjectCol(_) => 4,
            _ => 1,
        }
    }

    /// The bits the query does not give, which no use of the load may keep.
    pub(super) fn unknown(self) -> u32 {
        match self {
            Field::InstanceId | Field::Contribution => 0xFF00_0000,
            Field::Geometry => 1,
            _ => 0,
        }
    }
}

/// A candidate body: the title code the walk runs for a non-opaque candidate,
/// kept as it is inside a per-lane `Proceed` loop. Offsets are of instructions; a block is
/// split where one falls inside it.
#[derive(Debug, Clone)]
pub struct Body {
    /// The body's first instruction.
    pub c: usize,
    /// The instruction where the walk takes over again: the select that copies the
    /// candidate into the committed registers where the decision register holds the commit
    /// value. It and the walk after it go; a `CommitNonOpaqueTriangleHit` takes its place.
    pub j: usize,
    /// The decision register (a VGPR) and the values of it that commit.
    pub decision: u8,
    pub commit: Commit,
    /// The candidate registers the body reads, with their meanings.
    pub candidates: &'static [(u8, Meaning)],
    /// The loads through the candidate pointers inside the body.
    pub loads: &'static [(usize, Field)],
}

/// Which values of a body's decision register commit the candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Commit {
    /// This value.
    Eq(u32),
    /// Any value but this one.
    Ne(u32),
}

/// The query's t min.
#[derive(Debug, Clone, Copy)]
pub enum Tmin {
    Const(f32),
    /// A VGPR the walk does not write, which the walk's triangle test (the instruction at
    /// `test`, in W) compares t against: its value at E.
    Reg { reg: u8, test: usize },
}

/// How the walk ends at a commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ends {
    /// As the flags say, proven: accept-first-hit ends the lane at its commit
    /// ([`super::stop`]), without it the walk goes on ([`super::goes_on`]).
    Proven,
    /// Neither can be proven, and the query is a closest hit: exact where the console goes
    /// on, and where it stops at its first commit one of that walk's allowed answers. The
    /// walk ends a lane only by an empty stack, its commit or a [`Limit`] (the exit rule,
    /// [`super::exits`]); **not proven** is that it visits every child each lane hit. Never
    /// part of [`super::proven`] or [`super::walks`]: it takes its own opt-in and a picture
    /// comparison.
    Approximate(HitRead),
}

/// What the kept code reads of the hit of an [`Ends::Approximate`] site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HitRead {
    /// Hit or miss only: which occluder a query reports changes nothing.
    HitOrMiss,
    /// The record of the hit instance: the picture depends on which occluder is reported.
    InstanceRecord,
}

/// One query site of a program.
#[derive(Debug)]
pub struct Site {
    pub entry: usize,
    pub exit: usize,
    /// The node test inside W the walk starts at (the top level's in the 32-bit form).
    pub test: usize,
    /// The 32-bit form: the bottom level's node test inside W. `None`: the 64-bit form, one
    /// node test for both levels.
    pub bottom: Option<usize>,
    /// The ray as the node test names it: t max, origin x y z, direction x y z (VGPRs).
    pub ray: [u8; 7],
    /// The `s_load_dwordx4` of the structure view.
    pub view: usize,
    /// The loads of the structure's root pointer outside W.
    pub roots: &'static [usize],
    pub flags: u32,
    pub mask: u32,
    /// Optional SGPR holding a dynamic instance mask (bits 0..7) at E.
    /// When `Some(s)`, `mask` must be `0` and the walk tests `(s << 24) & instance_word`.
    pub mask_reg: Option<u8>,
    pub tmin: Tmin,
    pub outputs: &'static [(u8, Meaning)],
    /// The loads of committed fields after X. For a pair, those after both
    /// sites, listed with the first.
    pub loads: &'static [(usize, Field)],
    pub body: Option<Body>,
    /// The other site of a pair (its place in the program): the two write the same field
    /// registers, each under its own lanes.
    pub pair: Option<usize>,
    pub ends: Ends,
    /// The walk's limits, all of them ([`super::limits`]).
    pub limits: &'static [Limit],
}

impl Site {
    /// Whether `r` is one of the listed outputs.
    pub(super) fn output(&self, r: Reg) -> bool {
        self.meaning(r).is_some()
    }

    pub(super) fn meaning(&self, r: Reg) -> Option<Meaning> {
        match r {
            Reg::V(v) => self.outputs.iter().find(|o| o.0 == v).map(|o| o.1),
            _ => None,
        }
    }

    /// Whether `r` is one of the body's candidate registers.
    pub(super) fn candidate(&self, r: Reg) -> bool {
        match (r, &self.body) {
            (Reg::V(v), Some(body)) => body.candidates.iter().any(|c| c.0 == v),
            _ => false,
        }
    }

    /// The registers the query's trace reads besides EXEC: the ray and t min's register.
    fn ray_inputs(&self) -> Vec<Reg> {
        let mut regs: Vec<Reg> = self.ray.iter().map(|&r| Reg::V(r)).collect();
        if let Tmin::Reg { reg, .. } = self.tmin {
            regs.push(Reg::V(reg));
        }
        dedup(regs)
    }

    /// The outputs whose value at E the query keeps on a miss.
    fn entry_outputs(&self) -> Vec<Reg> {
        self.outputs.iter().filter(|o| o.1.reads_entry()).map(|o| Reg::V(o.0)).collect()
    }

    /// Whether the query's committed t is an output.
    pub fn needs_t(&self) -> bool {
        self.outputs.iter().any(|o| o.1 == Meaning::CommittedTOrEntry)
    }

    /// The registers the query reads besides EXEC: the ray, t min's register,
    /// the dynamic instance mask register (if any), and the outputs whose value
    /// at E it gives on a miss.
    pub(super) fn inputs(&self) -> Vec<Reg> {
        let mut regs = self.ray_inputs();
        if let Some(s) = self.mask_reg {
            regs.push(Reg::S(s));
        }
        regs.extend(self.entry_outputs());
        dedup(regs)
    }
}

/// `regs` without repeats, in order.
fn dedup(regs: Vec<Reg>) -> Vec<Reg> {
    let mut out: Vec<Reg> = Vec::with_capacity(regs.len());
    for r in regs {
        if !out.contains(&r) {
            out.push(r);
        }
    }
    out
}
