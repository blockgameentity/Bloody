//! What the container's `PSV0` part says about the signature rows, for the
//! interface the emitter declares.
//!
//! The native program names its rows by register and the emitter declares
//! every one a `vec4` of floats. The part types them: a `uint` or `sint` row
//! is an integer the stages pass through unchanged (`nointerpolation`), and a
//! `SV_Target` of an unsigned or signed render target is an integer output.
//! Interpolating an integer's bits as a float corrupts it, so a constant row
//! is declared `Flat` at both ends, and an integer colour target is declared
//! `uvec4`/`ivec4` and written with the program's raw bits.

use victory_shader::io::Io;
use victory_shader::psv::{Psv, PsvComponent, PsvInterp};
use victory_spirv::enums::Decoration;
use victory_spirv::module::Id;

use crate::module::Module;

/// `DXIL::SemanticKind` of an ordinary user semantic and of `SV_Target`.
const ARBITRARY: u8 = 0;
const TARGET: u8 = 16;

/// The scalar an integer render target is written as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntKind {
    Uint,
    Sint,
}

/// Whether every user element packed in register `row` is `nointerpolation`.
fn constant<'a>(mut rows: impl Iterator<Item = &'a victory_shader::psv::PsvElement>) -> bool {
    let mut any = false;
    for e in rows.by_ref().filter(|e| e.semantic_kind == ARBITRARY) {
        if e.interp != PsvInterp::Constant {
            return false;
        }
        any = true;
    }
    any
}

/// A pixel input row the signature declares `nointerpolation`.
pub fn constant_input(io: &Io, row: u8) -> bool {
    let row = row & !victory_shader::pack2::HIGH_ROW;
    io.psv
        .as_deref()
        .is_some_and(|p: &Psv| constant(p.inputs_at(u32::from(row))))
}

/// A vertex or mesh output row the signature declares `nointerpolation`.
pub fn constant_output(io: &Io, row: u8) -> bool {
    let row = row & !victory_shader::pack2::HIGH_ROW;
    io.psv
        .as_deref()
        .is_some_and(|p: &Psv| constant(p.outputs_at(u32::from(row))))
}

/// The integer type of `SV_Target<n>`, `None` for a float (or unknown) one.
pub fn color_kind(io: &Io, n: u8) -> Option<IntKind> {
    let p = io.psv.as_deref()?;
    let e = p
        .outputs
        .iter()
        .find(|e| e.semantic_kind == TARGET && e.semantic_index == u32::from(n))?;
    match e.component {
        PsvComponent::U32 => Some(IntKind::Uint),
        PsvComponent::I32 => Some(IntKind::Sint),
        _ => None,
    }
}

/// `Flat` on a pixel input variable of register `row` that the signature
/// declares `nointerpolation`.
pub fn flat_input(module: &mut Module, io: &Io, variable: Id, row: u8) {
    if constant_input(io, row) {
        module.builder().decorate(variable, Decoration::Flat, &[]);
    }
}

/// `Flat` on a vertex or mesh output of register `row` likewise.
pub fn flat_output(module: &mut Module, io: &Io, variable: Id, row: u8) {
    if constant_output(io, row) {
        module.builder().decorate(variable, Decoration::Flat, &[]);
    }
}

/// The type of colour output `n`: `uvec4`/`ivec4` for an integer render
/// target, `float_vec` otherwise.
pub fn color_type(module: &mut Module, io: &Io, n: u8, float_vec: Id) -> Id {
    let scalar = match color_kind(io, n) {
        Some(IntKind::Uint) => module.u32_ty,
        Some(IntKind::Sint) => module.i32_ty,
        None => return float_vec,
    };
    module.builder().vector(scalar, 4)
}

/// `Flat` for a vertex or mesh output of register `row` at `location`: on the variable, or, for a
/// mesh program made as compute, in the list the pull vertex shader decorates from.
pub fn flat_vertex_output(module: &mut Module, io: &Io, variable: Id, row: u8, location: u32, pulled: &mut Vec<u32>) {
    if !module.mesh_compute() {
        flat_output(module, io, variable, row);
    } else if constant_output(io, row) {
        pulled.push(location);
    }
}
