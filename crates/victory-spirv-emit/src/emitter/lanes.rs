//! Lane conditions: structurisation's boolean decision diagrams as SPIR-V
//! booleans.
//!
//! `victory_shader::structure` reduces every per-lane condition of a
//! program to a BDD over [`Atom`]s: a compare's result, a bit of EXEC, an
//! opaque mask, a constant. Each node is `atom ? high : low`, which is
//! exactly an `OpSelect` on the atom's boolean, so a diagram of any size
//! becomes one expression per node. Nodes are memoised, so a condition two
//! instructions share is emitted once.

use victory_spirv::det::HashMap;

use victory_shader::structure::{Atom, Bool as Diagram};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;

impl<'a> Emitter<'a> {
    /// The SPIR-V boolean a diagram denotes, or `None` for one whose atoms
    /// have no lane value.
    pub(crate) fn lane_bit(&mut self, b: &mut Builder, diagram: Diagram) -> Option<Id> {
        self.diagrams.entry(diagram).or_insert(None);
        self.lane_bit_inner(b, diagram)
    }

    fn lane_bit_inner(&mut self, b: &mut Builder, diagram: Diagram) -> Option<Id> {
        if let Some(&known) = self.diagrams.get(&diagram) {
            if known.is_some() {
                return known;
            }
        }
        let atom_at = self.st.bools.node(diagram);
        let result = match atom_at {
            // A constant: SPIR-V has a boolean constant for it. `Bool`
            // indexes the diagram's constants as 0 (false) and 1 (true).
            None => {
                let value = diagram == Diagram::TRUE;
                Some(b.constant_bool(value))
            }
            Some((atom, low, high)) => {
                let condition = self.atom(b, atom)?;
                let when_true = self.lane_bit_inner(b, high)?;
                let when_false = self.lane_bit_inner(b, low)?;
                let bool_ = self.types.bool_;
                Some(if exec_ssa() {
                    logical_select(b, bool_, condition, when_true, when_false)
                } else {
                    b.select(bool_, condition, when_true, when_false)
                })
            }
        };
        self.diagrams.insert(diagram, result);
        result
    }

    /// A bool variable's value; under `VICTORY_EXEC_SSA` one load per variable and block (the diagrams of a
    /// block share their atoms: ~8 reloads of the same path predicates per selection block before).
    fn load_bool_var(&mut self, b: &mut Builder, var: Id) -> Id {
        if !exec_ssa() {
            return b.load(self.types.bool_, var);
        }
        if let Some(&loaded) = self.bool_loads.get(&var) {
            return loaded;
        }
        let loaded = b.load(self.types.bool_, var);
        self.bool_loads.insert(var, loaded);
        loaded
    }

    /// The SPIR-V boolean an atom is.
    pub(super) fn atom(&mut self, b: &mut Builder, atom: Atom) -> Option<Id> {
        match atom {
            // A compare's or a carry's lane bit: the compare wrote its
            // per-lane condition to the mask, and the dword the IR recorded
            // holds that condition as 0 or 1, so a nonzero test is the bit.
            // Read from the value's own variable once its maker ran: the
            // register may hold a later value by now ([`super::guard`]).
            Atom::Lane(value) | Atom::Phi(value) | Atom::Opaque(value)
                if let Some(var) = self.atom_var(value) =>
            {
                Some(self.load_bool_var(b, var))
            }
            Atom::Uniform(value) if let Some(var) = self.atom_var(value) => {
                Some(self.load_bool_var(b, var))
            }
            Atom::Lane(value) | Atom::Phi(value) | Atom::Opaque(value) => self.load_bit(b, value),
            // A uniform value: SCC is a bool already; any other dword is
            // uniform, so its nonzero test is too.
            Atom::Uniform(value) => self.load_bit(b, value),
            // `s_wqm` widens to whole quads, which only a pixel shader has;
            // treating it as its source is right per lane and wrong only at
            // a quad's boundary, so it is refused rather than approximated.
            Atom::Quad(_) => None,
            // The whole wave outside EXEC at a block's branch, made there (`whole_wave.rs`).
            Atom::WaveNone(block) => {
                let var = self.wave_none_var(b, block as usize);
                Some(self.load_bool_var(b, var))
            }
            // Some lane of the quad live at a kill, asked at its branch (`quad_kill.rs`).
            Atom::QuadLive(live) => {
                let var = self.quad_live_var(b, live);
                Some(self.load_bool_var(b, var))
            }
            // A constant lane set (`s_mov_b32 exec_lo, 0xffff0000`): the
            // console lane's own bit of it.
            Atom::Constant(mask) => {
                let mask = if self.ir.wave64 { mask } else { mask & 0xFFFF_FFFF };
                if mask == 0 || mask == if self.ir.wave64 { u64::MAX } else { 0xFFFF_FFFF } {
                    return Some(b.constant_bool(mask != 0));
                }
                let u32_ = self.types.u32_;
                let lane = self.console_lane(b)?;
                let c32 = b.constant_u32(32);
                let c31 = b.constant_u32(31);
                let one = b.constant_u32(1);
                let zero = b.constant_u32(0);
                let bool_ = self.types.bool_;
                let lo = b.constant_u32(mask as u32);
                let hi = b.constant_u32((mask >> 32) as u32);
                let in_lo = b.ult(bool_, lane, c32);
                let word = b.select(u32_, in_lo, lo, hi);
                let at = b.bitwise_and(u32_, lane, c31);
                let bit = b.shift_right_logical(u32_, word, at);
                let bit = b.bitwise_and(u32_, bit, one);
                Some(b.inotequal(bool_, bit, zero))
            }
        }
    }

    /// One physical subgroup can contain two independent wave32s. A
    /// compute group of at most 32 threads cannot have a second half.
    pub(super) fn packed_wave32(&self) -> bool {
        !self.ir.wave64 && self.host_lanes > 32
            && !matches!(&self.program.io, victory_shader::native::StageIo::Cs(cs)
                if cs.threads.iter().map(|n| (*n).max(1)).product::<u32>() <= 32)
    }

    /// The physical base of this wave32 (0 or 32) and its ballot word.
    pub(super) fn wave32_ballot(&mut self, b: &mut Builder, ballot: Id) -> (Id, Id) {
        let u = self.types.u32_;
        let zero = b.constant_u32(0);
        let low = b.composite_extract(u, ballot, 0);
        if self.packed_wave32() && let Ok(id) = self.lane_index(b) {
            let lane = b.bitcast(u, id);
            let half = b.constant_u32(32);
            let base = b.bitwise_and(u, lane, half);
            let lower = b.iequal(self.types.bool_, base, zero);
            let high = b.composite_extract(u, ballot, 1);
            (base, b.select(u, lower, low, high))
        } else {
            (zero, low)
        }
    }

    /// The invocation's lane in its console wave (`u32`, 0-63 for a wave64
    /// program): `LocalInvocationIndex & 63` where a compute or mesh wave64
    /// may be two host subgroups (as `v_mbcnt_*(-1)` counts it), the subgroup
    /// lane otherwise.
    pub(crate) fn console_lane(&mut self, b: &mut Builder) -> Option<Id> {
        let u32_ = self.types.u32_;
        if self.ir.wave64
            && let Some(row) =
                self.interface.builtin(victory_spirv::enums::BuiltIn::LocalInvocationIndex).copied()
        {
            let idx = b.load(u32_, row.variable.id);
            let mask63 = b.constant_u32(63);
            return Some(b.bitwise_and(u32_, idx, mask63));
        }
        let id = self.lane_index(b).ok()?;
        let lane = b.bitcast(u32_, id);
        if !self.ir.wave64 && self.host_lanes > 32 {
            let mask = b.constant_u32(31);
            return Some(b.bitwise_and(u32_, lane, mask));
        }
        Some(lane)
    }
}

/// The memo table's type, named here so the emitter's field reads plainly.
pub(crate) type Diagrams = HashMap<Diagram, Option<Id>>;

/// `VICTORY_EXEC_SSA` (default on, `=0` the old chains): a diagram node is `OpLogicalAnd/Or/Not` where one
/// branch is a constant (`select(c, x, false)` = `c && x`), and the atom loads of a block are shared.
pub(crate) fn exec_ssa() -> bool {
    std::env::var_os("VICTORY_EXEC_SSA").is_none_or(|v| v != "0")
}

/// `c ? t : f` over bools without an `OpSelect` when either arm is a constant or both are one value.
fn logical_select(b: &mut Builder, ty: Id, c: Id, t: Id, f: Id) -> Id {
    if t == f {
        return t;
    }
    match (b.bool_of(t), b.bool_of(f)) {
        (Some(true), Some(false)) => c,
        (Some(false), Some(true)) => b.logical_not(ty, c),
        (None, Some(false)) => b.logical_and(ty, c, t),
        (Some(true), None) => b.logical_or(ty, c, f),
        (None, Some(true)) => {
            let n = b.logical_not(ty, c);
            b.logical_or(ty, n, t)
        }
        (Some(false), None) => {
            let n = b.logical_not(ty, c);
            b.logical_and(ty, n, f)
        }
        _ => b.select(ty, c, t, f),
    }
}
