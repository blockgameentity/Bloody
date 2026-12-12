//! The console's denormal mode as SPIR-V execution modes
//! (`VK_KHR_shader_float_controls`).
//!
//! The plan is [`victory_shader::float_mode::plan`]'s: the program's
//! `FLOAT_MODE` against what the device offers. A device that offers
//! `DenormFlushToZero` for 32 bits (RADV, Intel) flushes `f32` denormals in
//! and out the way the console's `0xc0` mode does, at no per-instruction cost;
//! a device that does not (NVIDIA) gets no `f32` mode and keeps the
//! translation it always had. A 16/64-bit mode is declared only for a width the
//! module uses, where the device's independence allows leaving one out.

use victory_shader::float_mode::{Mode, Plan};
use victory_spirv::builder::Builder;
use victory_spirv::module::{Id, Section};
use victory_spirv::ops::{Capability, ExecutionMode};

/// Declares `plan`'s execution modes on `entry`, after the body is written
/// (so the module's `f16`/`f64` capabilities are known). `bits` are the
/// device's float controls the plan was made for.
pub fn declare(b: &mut Builder, entry: Id, plan: &Plan, bits: u32) {
    if plan.modes.is_empty() {
        return;
    }
    let caps = b.module().section(Section::Capability).to_vec();
    let has = |cap: Capability| caps.chunks(2).any(|w| w.get(1) == Some(&(cap as u32)));
    let plan = plan.trimmed(bits, has(Capability::Float16), has(Capability::Float64));
    if plan.modes.is_empty() {
        return;
    }
    // SPIR-V 1.3 modules take the extension; 1.4 has the modes in core, and the
    // extension is still allowed there.
    b.extension("SPV_KHR_float_controls");
    let mut declared = Vec::new();
    for &(mode, width) in &plan.modes {
        let (cap, exec) = match mode {
            Mode::Preserve => (Capability::DenormPreserve, ExecutionMode::DenormPreserve),
            Mode::FlushToZero => (Capability::DenormFlushToZero, ExecutionMode::DenormFlushToZero),
        };
        if !declared.contains(&mode) {
            b.capability(cap);
            declared.push(mode);
        }
        b.execution_mode(entry, exec, &[width]);
    }
}
