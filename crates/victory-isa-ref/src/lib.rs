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
//! translator accepts ([`Op`]), and a single-instruction entry point
//! ([`run_one`]) taking operand values and answering outputs.
//!
//! The float half is here too, and it is where an emitter is easiest to get
//! wrong: `v_add/sub/mul_f32`, `v_fma_f32` against `v_mad_f32` (one rounding
//! against two), `v_min/max_f32` as IEEE `minNum`/`maxNum`, `v_mul_legacy_f32`
//! with its denormal flush, the VOP3 clamp bit, and the whole sixteen-row
//! `v_cmp_*_f32` family. **No fast-math**: every rule is IEEE-754 exact, and
//! [`float`] says why min/max are written out rather than taken from `f32`.
//!
//! Still missing: 16-bit packing beyond `s_pack_ll_b32_b16`, `f64`, the
//! transcendental and conversion forms, memory and wave control. Every vector
//! op that was here has its SGPR form, and the compares carry the manual's
//! whole predicate table, so a wrong predicate (`lt` for `le`, `ge` for `gt`)
//! is a failing test rather than a picture nobody can explain.

#![forbid(unsafe_code)]

mod alu;
mod bits;
pub mod float;
pub mod mask;
pub mod op;
pub mod program;
pub mod reg;
pub mod run;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_edges;
#[cfg(test)]
mod tests_float;
#[cfg(test)]
mod tests_replay;

pub use op::{Dest, Op, OpInfo};
pub use program::{Inst, Program, Reg};
pub use reg::{Lanes, Mask, SGPR_COUNT, VGPR_COUNT, WAVE_LANES, Wave};
pub use run::{Field, Operands, Outputs, Source, run_one};
