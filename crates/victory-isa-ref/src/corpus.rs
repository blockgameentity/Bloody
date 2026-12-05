//! The input corpus a per-op fuzz harness draws from, and the line it reports a
//! disagreement through.
//!
//! PLAN §24 R5's fuzzer compares the oracle in this crate with the SPIR-V our
//! emitter produces for the same opcode. That comparison only means something
//! if both sides are fed the inputs an emitter gets *wrong*: a denormal, a NaN,
//! both zeroes, an infinity, a half at the edge of its grid, a shift count of
//! 32 or more, an EXEC with no lanes set. A uniform random word lands on none
//! of those, so [`Lcg::word`] draws from [`edge_words`] three times in four.
//!
//! **The generator is the corpus, and the corpus is deterministic.** [`Lcg`] is
//! a 64-bit linear congruential step seeded from [`SEED`]: no OS entropy, no
//! clock, so a case index means the same inputs on every host, in every run,
//! and on the card as in this crate. A failure is therefore a number, and
//! [`Mismatch`] is what prints it.
//!
//! ```
//! use victory_isa_ref::corpus::{Lcg, SEED, cases};
//!
//! let first = cases(Lcg::new(SEED), 4);
//! assert_eq!(cases(Lcg::new(SEED), 4), first);
//! ```
//!
//! What the card run calls, exactly: one tiny compute shader per opcode whose
//! body is the emitter's own translation of that opcode; a storage buffer
//! holding `cases(Lcg::new(SEED), N)` — each case's three source words, their
//! high words, `scc` and `vcc`, one byte offset per case; a workgroup per case;
//! and a comparison of every lane's word, SCC, VCC and EXEC against
//! `run_wave(op, &operands, 32)` with `operands` built from
//! [`Case::sources`]. A disagreement is a [`Mismatch`], and the shader is a
//! handful of ALU instructions with no pointer and no memory beyond its own
//! buffer, so it cannot fault. That harness runs on the card through
//! `scripts/gpu` and does not live here: what lives here is the input list it
//! reads and the shape of its answer.

use crate::reg::{Mask, WAVE_LANES};
use crate::run::Source;

/// The generator's seed. A fixed number, so a reported case index reproduces.
pub const SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// A 64-bit linear congruential generator (the PCG step's constants).
///
/// Chosen over anything in `rand` for one property: it is eight lines of
/// arithmetic with no state beyond one word, so the sequence is fixed by this
/// source and a card run months later replays the same cases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lcg {
    state: u64,
}

impl Lcg {
    /// The generator at one state.
    pub fn new(seed: u64) -> Lcg {
        Lcg { state: seed }
    }

    /// The generator at [`SEED`], which is what a harness uses.
    pub fn seeded() -> Lcg {
        Lcg::new(SEED)
    }

    /// The next state, 64 bits.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state
    }

    /// The top 32 bits of the next state: an LCG's low bits are the weak ones.
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// A value below `n`, and zero when `n` is zero.
    pub fn below(&mut self, n: u32) -> u32 {
        if n == 0 { 0 } else { self.next_u32() % n }
    }

    /// One source word: an edge value unless the third bit of the state says
    /// otherwise, so a case list is mostly edges and still wanders.
    pub fn word(&mut self) -> u32 {
        let pick = self.next_u32();
        if pick & 3 != 3 {
            let edges = edge_words();
            edges[(pick >> 2) as usize % edges.len()]
        } else {
            self.next_u32()
        }
    }
}

/// The 32-bit words a case is built from. Written as bits, because `-0.0` and
/// `+0.0` are different answers and a NaN's payload is part of its bits.
pub fn edge_words() -> &'static [u32] {
    &[
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // the smallest subnormal
        0x007f_ffff, // the largest subnormal
        0x0080_0000, // the smallest normal
        0x3f80_0000, // 1.0
        0xbf80_0000, // -1.0
        0x3f80_0001, // 1.0 + one ulp
        0x4000_0000, // 2.0
        0x7f7f_ffff, // the largest finite
        0xff7f_ffff, // its negative
        0x7f80_0000, // +Inf
        0xff80_0000, // -Inf
        0x7fc0_0000, // a quiet NaN
        0x7f80_0001, // a signaling NaN
        0xffc0_0001, // a negative NaN with a payload
        0x7fff_ffff, // INT_MAX
        0x8000_0001, // INT_MIN + 1
        0xffff_ffff, // all ones, and -1 as i32
        0xdead_beef, // a word with no meaning at all
        0xfc00_7c00, // {+Inf, -Inf} as a packed pair
        0x7e00_fe00, // two NaN forms, packed
        0x03ff_0001, // two subnormal halves
        0x0020_0010, // half shift counts of 16 and 32
        0xffff_8000, // {-0.0, all ones}
    ]
}

/// The 16-bit values a packed op's lanes are built from: the f16 edges.
pub fn edge_halves() -> &'static [u16] {
    &[
        0x0000, // +0.0
        0x8000, // -0.0
        0x3c00, // 1.0
        0x3800, // 0.5
        0x0001, // the smallest subnormal
        0x03ff, // the largest subnormal
        0x0400, // the smallest normal
        0x7bff, // the largest finite
        0x7c00, // +Inf
        0xfc00, // -Inf
        0xfe00, // the hardware's canonical NaN
        0x7e00, // the other NaN form
        0x0010, // 16: half the packed-integer width
        0x0020, // 32: past it
        0xffff, // -1 as i16, all ones as u16
        0x8000, // INT16_MIN, duplicated above as -0.0 and kept for its integer sense
    ]
}

/// Shift counts, including the ones no host `<<` gives: 32, 64 and all ones.
pub fn shift_counts() -> &'static [u32] {
    &[0, 1, 15, 16, 30, 31, 32, 33, 63, 64, 0xffff_ffff]
}

/// EXEC masks, including the two no lane executes a vector instruction in.
pub fn exec_masks() -> &'static [Mask] {
    &[
        0,
        1,
        0b10,
        0xff,
        0x0000_0000_ffff_ffff,
        0xffff_0000_0000_0000,
        0x5555_5555_5555_5555,
        Mask::MAX,
    ]
}

/// One case: three source words, their upper words for a 64-bit source, the
/// wave's EXEC and VCC, and the carry/borrow flag in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Case {
    /// The three sources' low words.
    pub sources: [u32; 3],
    /// The same sources' high words, which only a pair form reads.
    pub high: [u32; 3],
    /// The wave's EXEC at the instruction.
    pub exec: Mask,
    /// The wave's VCC at the instruction.
    pub vcc: Mask,
    /// SCC, the carry/borrow in of the `*c_u32` forms.
    pub scc: bool,
}

impl Case {
    /// The case as the oracle reads it: source 0 and source 2 uniform, source 1
    /// varying per lane (`word ^ lane`), so a compare or a select is exercised
    /// with lanes that disagree as well as lanes that agree.
    pub fn sources(&self) -> [Source; 3] {
        let mut varied = [0u32; WAVE_LANES];
        for (lane, slot) in varied.iter_mut().enumerate() {
            *slot = self.sources[1] ^ lane as u32;
        }
        let mut out = [Source::of(0); 3];
        for (i, src) in out.iter_mut().enumerate() {
            let mut lanes = [self.sources[i]; WAVE_LANES];
            if i == 1 {
                lanes = varied;
            }
            *src = Source {
                scalar: self.sources[i],
                lanes,
                high: [self.high[i]; WAVE_LANES],
            };
        }
        out
    }
}

/// `count` cases from `lcg`, the list both sides of a comparison run.
pub fn cases(mut lcg: Lcg, count: usize) -> Vec<Case> {
    let masks = exec_masks();
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        // Every fourth case takes its mask from the edge list, so a long run
        // cannot drift off the empty mask or the full one.
        let exec = if i % 4 == 0 {
            masks[lcg.below(masks.len() as u32) as usize]
        } else {
            let (a, b) = (lcg.next_u64(), lcg.next_u64());
            a & b
        };
        let sources = [lcg.word(), lcg.word(), lcg.word()];
        let high = [lcg.word(), lcg.word(), lcg.word()];
        out.push(Case {
            sources,
            high,
            exec,
            vcc: lcg.next_u64(),
            scc: lcg.next_u32() & 1 == 1,
        });
    }
    out
}

/// One disagreement between the oracle and the card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mismatch {
    /// The mnemonic.
    pub op: &'static str,
    /// Which case of the generated list.
    pub case: usize,
    /// Which lane.
    pub lane: usize,
    /// The oracle's word, from this crate.
    pub oracle: u32,
    /// The card's word, read back from the shader's output.
    pub card: u32,
}

impl Mismatch {
    /// The line a harness prints, and the line a failing test quotes: the case
    /// index is what reproduces it.
    pub fn line(&self) -> String {
        format!(
            "{} case {} lane {}: oracle {:#010x}, card {:#010x}",
            self.op, self.case, self.lane, self.oracle, self.card
        )
    }
}

/// A run's tally, so a harness reports one line per opcode and one at the end.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// Cases compared.
    pub cases: u64,
    /// Lane words compared (cases times the lanes a case has).
    pub lanes: u64,
    /// Lanes that disagreed.
    pub mismatches: u64,
}

impl Tally {
    /// Count one case of `lanes` lanes, with `bad` of them disagreeing.
    pub fn record(&mut self, lanes: u64, bad: u64) {
        self.cases += 1;
        self.lanes += lanes;
        self.mismatches += bad;
    }

    /// The summary line.
    pub fn summary(&self) -> String {
        format!(
            "{} cases, {} lane words, {} mismatches",
            self.cases, self.lanes, self.mismatches
        )
    }
}
