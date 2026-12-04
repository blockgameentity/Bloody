//! `run_one`: one instruction, its operand values in, its outputs out.
//!
//! The per-op fuzz harness needs no instruction encoding and no register file:
//! it hands an opcode, its source values and a lane mask, and gets back the
//! words the opcode writes. That keeps the oracle's surface small enough to
//! check against the emitter's SPIR-V one opcode at a time.

use crate::alu;
use crate::op::{Dest, Op};
use crate::reg::{ALL_LANES, Lanes, Mask, WAVE_LANES};

/// Which lane the scalar (uniform) source name reads its value from.
///
/// Every source is a plain 32-bit word here, scalar and vector alike: the
/// instruction itself decides whether a word names one value or one value per
/// lane. For the scalar instructions the value is simply `sources[0]`, so the
/// field position does not matter; for the vector ones it is
/// `sources[i].lanes[lane]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Field {
    /// The lane the instruction executes at.
    pub lane: usize,
}

impl Field {
    /// The instruction executes at `lane`.
    pub fn at(lane: usize) -> Field {
        Field { lane }
    }
}

impl Default for Field {
    fn default() -> Self {
        Field { lane: 0 }
    }
}

/// A source operand's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    /// The value, when the source is a uniform one (an SGPR, a literal, VCC or
    /// EXEC). A vector source reads `lanes[field.lane]` instead.
    pub scalar: u32,
    /// One value per lane, for a vector source: the low word of a pair.
    pub lanes: Lanes,
    /// The high word of a 64-bit source, per lane. A single-word source leaves
    /// it zero, so [`Source::of`] and [`Source::pair`] both read back whole.
    pub high: Lanes,
}

impl Source {
    /// A uniform source: the same word at every lane.
    pub fn of(word: u32) -> Source {
        Source { scalar: word, lanes: [word; WAVE_LANES], high: [0; WAVE_LANES] }
    }

    /// A 64-bit source, as the pair an SGPR or VGPR pair names: the low word in
    /// `lanes`, the high in `high`, the same at every lane.
    pub fn pair(word: u64) -> Source {
        let mut source = Source::of(word as u32);
        source.high = [(word >> 32) as u32; WAVE_LANES];
        source
    }

    /// A lane-varying source whose upper words are a second vector, as a VGPR
    /// pair is: `low` is one register, `high` the next.
    pub fn pair_of(low: &Lanes, high: &Lanes) -> Source {
        Source { scalar: low[0], lanes: *low, high: *high }
    }

    /// A lane-varying source, as a VGPR is.
    pub fn lane(&self, lane: usize) -> u32 {
        self.lanes.get(lane).copied().unwrap_or(self.scalar)
    }

    /// A per-lane mask source, as VCC or EXEC is: the word at the field's lane.
    pub fn bit(&self, lane: usize) -> bool {
        self.lane(lane) >> (lane % 32) & 1 != 0
    }
}

impl From<u32> for Source {
    fn from(word: u32) -> Source {
        Source::of(word)
    }
}

/// The operands of one instruction, in the order the mnemonic spells them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Operands {
    /// The sources, at most three (the widest VOP3 form here).
    pub sources: [Source; 3],
    /// How many of `sources` the instruction reads.
    pub count: usize,
    /// The wave's EXEC at the start of the instruction.
    pub exec: Mask,
    /// The scalar condition code the instruction reads (`s_addc_u32` and
    /// `s_subb_u32` take it as a carry/borrow in).
    pub scc: bool,
    /// The wave's VCC at the start of the instruction: `v_cndmask_b32` reads it
    /// and the `v_add_co_*` carries update one lane's bit of it.
    pub vcc: Mask,
    /// The immediate of an `s_cmpk_*`, which compares a scalar against it.
    pub literal: u32,
    /// The lane window, for the instructions whose operand is lane-varying.
    pub field: Field,
    /// The VOP3 `clamp` bit: whether a float result is limited to `0.0..=1.0`.
    /// No operand of any other kind reads it.
    pub clamp: bool,
}

impl Default for Operands {
    fn default() -> Self {
        Operands {
            sources: [Source::of(0); 3],
            count: 0,
            exec: ALL_LANES,
            scc: false,
            vcc: 0,
            literal: 0,
            field: Field::default(),
            clamp: false,
        }
    }
}

impl Operands {
    /// No sources, every lane executing.
    pub fn new() -> Operands {
        Operands::default()
    }

    /// An instruction reading `sources` in order.
    pub fn with(sources: &[Source]) -> Operands {
        let mut ops = Operands::new();
        ops.count = sources.len().min(3);
        for (slot, src) in ops.sources.iter_mut().zip(sources) {
            *slot = *src;
        }
        ops
    }

    /// The same operands with this EXEC mask.
    pub fn exec(mut self, mask: Mask) -> Operands {
        self.exec = mask;
        self
    }

    /// The same operands with this carry/borrow in.
    pub fn scc(mut self, scc: bool) -> Operands {
        self.scc = scc;
        self
    }

    /// The same operands with this VCC (the mask `v_cndmask_b32` reads).
    pub fn vcc(mut self, mask: Mask) -> Operands {
        self.vcc = mask;
        self
    }

    /// The same operands with this immediate (`s_cmpk_*`).
    pub fn literal(mut self, literal: u32) -> Operands {
        self.literal = literal;
        self
    }

    /// The same operands at this lane.
    pub fn lane(mut self, lane: usize) -> Operands {
        self.field = Field::at(lane);
        self
    }

    /// The same operands with the VOP3 clamp bit set (or cleared).
    pub fn with_clamp(mut self, clamp: bool) -> Operands {
        self.clamp = clamp;
        self
    }

    /// The VOP3 clamp bit, which a float result applies before it is stored.
    pub(crate) fn clamp(&self) -> bool {
        self.clamp
    }

    /// Source `i`, as the instruction reads it at the field's lane.
    pub(crate) fn word(&self, i: usize) -> u32 {
        self.sources[i].lane(self.field.lane)
    }

    /// Source `i` read as a 64-bit pair: the low word at this lane, the high
    /// word at the next one. A uniform source built by [`Source::pair`] gives
    /// the whole 64-bit value at every lane.
    pub(crate) fn qword(&self, i: usize) -> u64 {
        let lane = self.field.lane;
        let low = u64::from(self.sources[i].lane(lane));
        let high = u64::from(self.sources[i].high.get(lane).copied().unwrap_or(0));
        high << 32 | low
    }

    /// The VCC bit at the field's lane.
    pub(crate) fn vcc_bit(&self) -> bool {
        self.vcc >> self.field.lane & 1 != 0
    }
}

/// What an instruction wrote.
///
/// Only the field belonging to the instruction's [`Dest`] is meaningful; the
/// rest keep their initial value, so a caller compares just that one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outputs {
    /// The scalar result word (a `Dest::Sgpr` instruction).
    pub scalar: u32,
    /// The per-lane result (a `Dest::Vgpr` instruction); lanes outside EXEC keep
    /// their input value, unreachable because the result *field* is what
    /// carries the mask.
    pub vector: Lanes,
    /// The new SCC (a `Dest::Scc` instruction).
    pub scc: bool,
    /// The new VCC (a `Dest::Vcc` instruction, and the `v_add_co_*` carries).
    pub vcc: Mask,
    /// The new EXEC (a `Dest::Exec` instruction).
    pub exec: Mask,
    /// The second word of an SGPR pair result (the `_b64`/`_i64` scalar
    /// forms); `scalar` is the first.
    pub pair: u64,
}

impl Default for Outputs {
    fn default() -> Self {
        Outputs { scalar: 0, vector: [0; WAVE_LANES], scc: false, vcc: 0, exec: ALL_LANES, pair: 0 }
    }
}

impl Outputs {
    /// The words the instruction wrote, per lane, with lanes outside `exec`
    /// left at `before` — the shape a comparison with a vector register file
    /// wants.
    pub fn masked(&self, dest: Dest, exec: Mask, before: &Lanes) -> Lanes {
        match dest {
            Dest::Vgpr => {
                let mut out = *before;
                for lane in 0..WAVE_LANES {
                    if exec >> lane & 1 != 0 {
                        out[lane] = self.vector[lane];
                    }
                }
                out
            }
            _ => *before,
        }
    }
}

/// Run one instruction at one field position.
///
/// `op` decides which of the [`Outputs`] fields is written, `operands` supplies
/// the source values and the EXEC mask. The result is exactly what the manual
/// defines for that opcode: wrapping arithmetic, shift counts of 32 or more,
/// lane masking under a partial EXEC.
///
/// ```
/// use victory_isa_ref::{Op, Operands, run_one};
///
/// // 0xffff_ffff + 1 wraps to zero.
/// let out = run_one(Op::SAddU32, &Operands::with(&[0xffff_ffff.into(), 1.into()]));
/// assert_eq!(out.scalar, 0);
/// assert!(out.scc);
/// ```
pub fn run_one(op: Op, operands: &Operands) -> Outputs {
    alu::eval(op, operands, operands.field)
}
