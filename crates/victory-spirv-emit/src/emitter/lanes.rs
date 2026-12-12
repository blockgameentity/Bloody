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
                Some(b.select(bool_, condition, when_true, when_false))
            }
        };
        self.diagrams.insert(diagram, result);
        result
    }

    /// The SPIR-V boolean an atom is.
    fn atom(&mut self, b: &mut Builder, atom: Atom) -> Option<Id> {
        match atom {
            // A compare's or a carry's lane bit: the compare wrote its
            // per-lane condition to the mask, and the dword the IR recorded
            // holds that condition as 0 or 1, so a nonzero test is the bit.
            // Read from the value's own variable once its maker ran: the
            // register may hold a later value by now ([`super::guard`]).
            Atom::Lane(value) | Atom::Phi(value) | Atom::Opaque(value)
                if let Some(var) = self.atom_var(value) =>
            {
                Some(b.load(self.types.bool_, var))
            }
            Atom::Uniform(value) if let Some(var) = self.atom_var(value) => {
                Some(b.load(self.types.bool_, var))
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
                Some(b.load(self.types.bool_, var))
            }
            // A constant lane set (`s_mov_b32 exec_lo, 0xffff0000`): the
            // console lane's own bit of it.
            Atom::Constant(mask) => self.constant_lane_bit(b, mask),
        }
    }

    /// The console lane's own bit of a constant lane set, as a `bool`.
    pub(crate) fn constant_lane_bit(&mut self, b: &mut Builder, mask: u64) -> Option<Id> {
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
        Some(b.bitcast(u32_, id))
    }
}

/// The memo table's type, named here so the emitter's field reads plainly.
pub(crate) type Diagrams = HashMap<Diagram, Option<Id>>;
