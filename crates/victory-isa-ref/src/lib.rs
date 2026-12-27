//! A CPU reference interpreter for the console GPU's GFX10 (RDNA2) integer
//! instructions.
//!
//! This crate is the **oracle**: `victory-spirv-emit` turns console GFX10 code
//! into SPIR-V, and the only way to know the translation is right is to run the
//! same instruction on the GPU's documented rules, on the CPU, with no GPU, no
//! title data and no driver. The future per-op fuzz harness encodes an
//! instruction, runs it here, runs the translated SPIR-V on a host Vulkan
//! device (or a second interpreter), and compares the two.
//!
//! **It must never be derived from `victory-spirv-emit`.** Every semantic in
//! this crate is written from the AMD ISA manual (and the GFX10 opcode list) —
//! not from the emitter, not from a shared helper, not from the SPIR-V the
//! emitter produces. An oracle that agrees with the thing it checks because it
//! was copied from it proves nothing. Reading `victory-shader/src/gfx10` for the
//! *list* of opcodes, their mnemonics and their encodings is fine; taking an
//! operation's *behaviour* from there, or from `victory-spirv-emit`, is not.
//!
//! Scope so far is the first step of PLAN §24 R5: one wave, its exec mask, the
//! SGPR/VGPR files, SCC and VCC ([`Wave`]), the integer ALU subset the
//! translator accepts ([`Op`]), and two single-instruction entry points taking
//! operand values and answering outputs — no encoding and no register file:
//!
//! - [`run_one`] evaluates one instruction at one field position, which is
//!   what a per-lane comparison wants.
//! - [`run_wave`] evaluates one instruction over a whole wave of 32 or 64
//!   lanes and answers the destination's lanes, SCC, VCC and EXEC. **This is
//!   the API a GPU fuzz harness uses**: `run_wave(op, &operands, 32)` has no
//!   encoding, no register file and no state to carry between opcodes.
//! - [`corpus`] is the input list that harness feeds both sides: a fixed-seed
//!   generator biased to the values an emitter gets wrong (both zeroes, a
//!   denormal, a NaN, an infinity, the f16 edges, shift counts of 32 or more,
//!   an EXEC with no lanes), and the [`corpus::Mismatch`] line it reports a
//!   disagreement through. Fixed seed, so a case index reproduces anywhere.
//!
//! The operands carry everything the instruction's mode bits select
//! ([`Operands::with_clamp`], [`Operands::half_select`] for the packed forms'
//! `op_sel`/`op_sel_hi`, [`Operands::float_mode`] for the `f16` denormal mode
//! and NaN form), so an opcode's whole behaviour is reachable from the values
//! a fuzz harness generates.
//!
//! The float half is here too, and it is where an emitter is easiest to get
//! wrong: `v_add/sub/mul_f32`, `v_fma_f32` against `v_mad_f32` (one rounding
//! against two), `v_min/max_f32` as IEEE `minNum`/`maxNum`, `v_mul_legacy_f32`
//! with its denormal flush, the VOP3 clamp bit, and the whole sixteen-row
//! `v_cmp_*_f32` family. **No fast-math**: every rule is IEEE-754 exact, and
//! [`float`] says why min/max are written out rather than taken from `f32`.
//!
//! The 16-bit half is [`half`]: IEEE-754 binary16 with the hardware's
//! `minNum`/`maxNum`, its canonical NaN, and the `s_denorm_mode` subnormal
//! rules; the packed VOP3P `v_pk_*` forms are one arm per opcode over its two
//! lanes, and [`half::low`]/[`half::high`]/[`half::pack`] are how a harness
//! loads and stores one lane of a pair.
//!
//! Still missing: `f64`, the transcendental and the conversion/round-mode
//! forms, `v_fma_mix*`, the dot products, memory and wave control ([`buffer`]
//! holds only the range check of buffer accesses: which dwords read zero). Every vector
//! op that was here has its SGPR form, and the compares carry the manual's
//! whole predicate table, so a wrong predicate (`lt` for `le`, `ge` for `gt`)
//! is a failing test rather than a picture nobody can explain.

#![forbid(unsafe_code)]

mod alu;
mod bits;
pub mod buffer;
pub mod corpus;
pub mod float;
pub mod half;
pub mod host_math;
pub mod lane;
pub mod mask;
pub mod op;
pub mod program;
pub mod reg;
pub mod run;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_corpus;
#[cfg(test)]
mod tests_dpp;
#[cfg(test)]
mod tests_half_rtz;
#[cfg(test)]
mod tests_edges;
#[cfg(test)]
mod tests_scc_rules;
#[cfg(test)]
mod tests_float;
#[cfg(test)]
mod tests_half;
#[cfg(test)]
mod tests_lane;
#[cfg(test)]
mod tests_replay;
#[cfg(test)]
mod tests_unary;

pub use op::{Dest, Op, OpInfo};
pub use program::{Inst, Program, Reg};
pub use reg::{Lanes, Mask, SGPR_COUNT, VGPR_COUNT, WAVE_LANES, Wave};
pub use run::{Field, Operands, Outputs, Source, run_one, run_wave};
