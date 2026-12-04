//! `Program`: several instructions, replayed in order over one wave.
//!
//! [`crate::run_one`] answers one instruction from operand values. The
//! differential test this crate exists for needs the step above that: a short
//! sequence whose second instruction reads what the first wrote, because that
//! is where an emitter's register choice, its EXEC handling and the VCC/EXEC
//! interaction show up, and a single-op comparison cannot see any of them.
//!
//! The state lives in a [`Wave`] between instructions, so a replay is
//! [`Program::run`] over the fixture and an assertion on the wave: the VGPRs,
//! VCC, EXEC and SCC the last instruction left.

use crate::op::{Dest, Op};
use crate::reg::{Mask, WAVE_LANES, Wave};
use crate::run::{Operands, Source, run_one};

/// A register an instruction names: a file and an index, one of the special
/// registers, or an immediate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reg {
    /// One SGPR, by index.
    Sgpr(usize),
    /// One VGPR, by index: one value per lane.
    Vgpr(usize),
    /// The scalar condition code.
    Scc,
    /// The per-lane compare mask.
    Vcc,
    /// The wave's execute mask.
    Exec,
    /// A literal the instruction carries rather than reads.
    Imm(u32),
}

/// One instruction of a [`Program`]: an opcode and the registers it names.
///
/// `src` is read in mnemonic order, as [`Operands`] expects: the `_rev` shifts
/// take their count first, and `v_cndmask_b32` takes its two values, reading
/// VCC as the operand the manual spells last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inst {
    /// The opcode.
    pub op: Op,
    /// Where the result goes.
    pub dst: Reg,
    /// What it reads, in mnemonic order; unused slots are `Reg::Imm(0)`.
    pub src: [Reg; 3],
    /// The immediate of an `s_cmpk_*`, which compares against it.
    pub literal: u32,
}

impl Inst {
    /// An instruction on `op`, writing `dst` and reading `src` in order.
    pub fn new(op: Op, dst: Reg, src: &[Reg]) -> Inst {
        let mut slots = [Reg::Imm(0); 3];
        for (slot, reg) in slots.iter_mut().zip(src) {
            *slot = *reg;
        }
        Inst {
            op,
            dst,
            src: slots,
            literal: 0,
        }
    }

    /// The same instruction with an immediate, for an `s_cmpk_*`.
    pub fn literal(mut self, literal: u32) -> Inst {
        self.literal = literal;
        self
    }
}

/// A sequence of instructions replayed over one wave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    /// The instructions, in the order they run.
    pub ops: Vec<Inst>,
    /// How many lanes the wave is: 32 or 64. A lane above it never executes,
    /// whatever EXEC says, because it does not exist.
    pub lanes: u32,
    /// The instruction the next [`Program::step`] runs.
    pc: usize,
}

impl Program {
    /// A program of `ops` over a wave `lanes` wide (clamped to `1..=64`).
    pub fn new(ops: Vec<Inst>, lanes: u32) -> Program {
        Program {
            ops,
            lanes: lanes.clamp(1, WAVE_LANES as u32),
            pc: 0,
        }
    }

    /// A mask of the lanes this program runs; all of them for a wave64.
    pub fn mask(&self) -> Mask {
        if self.lanes >= WAVE_LANES as u32 {
            Mask::MAX
        } else {
            (1u64 << self.lanes) - 1
        }
    }

    /// Whether every instruction has run.
    pub fn done(&self) -> bool {
        self.pc >= self.ops.len()
    }

    /// Back to the first instruction, with the wave left as it is.
    pub fn reset(&mut self) {
        self.pc = 0;
    }

    /// Run the instruction at the program counter and advance it; `false` when
    /// there is none left. A `while program.step(&mut wave) {}` is
    /// [`Program::run`].
    pub fn step(&mut self, wave: &mut Wave) -> bool {
        let inst = match self.ops.get(self.pc) {
            Some(inst) => *inst,
            None => return false,
        };
        self.pc += 1;
        self.execute(inst, wave);
        true
    }

    /// Run every remaining instruction, in order.
    pub fn run(&mut self, wave: &mut Wave) {
        while self.step(wave) {}
    }

    /// One instruction: gather its operands from the wave, evaluate, write back.
    fn execute(&self, inst: Inst, wave: &mut Wave) {
        let info = inst.op.info();
        let exec = wave.exec & self.mask();
        // A scalar instruction reads one word per source; a vector one reads
        // the whole register, one value per lane.
        let uniform = info.dest.is_scalar();
        let count = (info.sources as usize).min(3);
        let mut sources = [Source::of(0); 3];
        for (i, reg) in inst.src.iter().take(count).enumerate() {
            sources[i] = source(*reg, wave, uniform);
        }
        let args = (count, exec, inst.literal);
        match info.dest {
            Dest::Vgpr => {
                let mut carry = wave.vcc;
                for lane in 0..WAVE_LANES {
                    if exec >> lane & 1 == 0 {
                        continue;
                    }
                    // Only the carry forms read and rewrite VCC per lane; for
                    // every other op `Outputs::vcc` is the untouched default.
                    let mask = if info.writes_vcc { carry } else { wave.vcc };
                    let operands = operands(&sources, args, mask, wave.scc, lane);
                    let out = run_one(inst.op, &operands);
                    if let Reg::Vgpr(reg) = inst.dst {
                        wave.vgpr[reg][lane] = out.vector[lane];
                    }
                    // A carry out lands in this lane's VCC bit alone, so each
                    // lane's result is the next lane's carry in.
                    carry = out.vcc;
                }
                if info.writes_vcc {
                    wave.vcc = carry;
                }
            }
            Dest::Sgpr | Dest::Scc => {
                let out = run_one(inst.op, &operands(&sources, args, wave.vcc, wave.scc, 0));
                if info.dest == Dest::Sgpr {
                    if let Reg::Sgpr(reg) = inst.dst {
                        wave.sgpr[reg] = out.scalar;
                        if info.pair {
                            wave.sgpr[reg + 1] = (out.pair >> 32) as u32;
                        }
                    }
                }
                if info.writes_scc || info.dest == Dest::Scc {
                    wave.scc = out.scc;
                }
            }
            // The compares answer for the whole wave at once, so they run once.
            Dest::Vcc => {
                let out = run_one(inst.op, &operands(&sources, args, wave.vcc, wave.scc, 0));
                wave.vcc = out.vcc;
            }
            Dest::Exec => {
                let out = run_one(inst.op, &operands(&sources, args, wave.vcc, wave.scc, 0));
                wave.exec = out.exec & self.mask();
            }
        }
    }
}

/// The operands of one instruction at one lane.
fn operands(
    sources: &[Source; 3],
    args: (usize, Mask, u32),
    vcc: Mask,
    scc: bool,
    lane: usize,
) -> Operands {
    let (count, exec, literal) = args;
    Operands::with(&sources[..count])
        .exec(exec)
        .vcc(vcc)
        .scc(scc)
        .literal(literal)
        .lane(lane)
}

/// A register's value as an operand: one word for a uniform instruction, one
/// word per lane for a vector one.
fn source(reg: Reg, wave: &Wave, uniform: bool) -> Source {
    if uniform {
        return Source::of(word(reg, wave, 0));
    }
    let mut src = Source::of(0);
    for lane in 0..WAVE_LANES {
        src.lanes[lane] = word(reg, wave, lane);
    }
    src.scalar = src.lanes[0];
    src
}

/// One lane's 32-bit word of a register. A mask register reads as the half of
/// the 64-bit mask that holds this lane's bit, which is the shape
/// [`Source::bit`] reads.
fn word(reg: Reg, wave: &Wave, lane: usize) -> u32 {
    match reg {
        Reg::Sgpr(index) => wave.sgpr[index],
        Reg::Vgpr(index) => wave.vgpr[index][lane],
        Reg::Scc => u32::from(wave.scc),
        Reg::Vcc => (wave.vcc >> (lane / 32 * 32)) as u32,
        Reg::Exec => (wave.exec >> (lane / 32 * 32)) as u32,
        Reg::Imm(value) => value,
    }
}
