//! A pixel program's hardware system inputs, seeded in the entry block.
//!
//! `SPI_PS_INPUT_ADDR` has the hardware pre-load pixel VGPRs in fixed order:
//! barycentrics (handled by `interp.rs`), then line stipple, `gl_FragCoord`
//! channels (`Position(0..=3)`), `FrontFace`, `Ancillary`, `SampleCoverage`,
//! and `FixedPosition`. `victory_shader::io` decodes that bitmask into
//! `self.io.inputs`, and this pass loads each non-barycentric input from its
//! SPIR-V built-in (or safe 1x MSAA default) into its target VGPR.

use victory_shader::io::Input;
use victory_spirv::builder::Builder;
use victory_spirv::enums::BuiltIn;
use victory_spirv::module::Id;

use super::Emitter;

/// `VICTORY_POS_W=1` (keyed; off = old): `POS_W_FLOAT` is clip-space w, as on the console. `gl_FragCoord.w` is its reciprocal, so
/// a program that takes it as the view distance (the glass prepass, whose depth the depth of field reads) got 1/w.
fn clip_w() -> bool {
    std::env::var("VICTORY_POS_W").is_ok_and(|v| !matches!(v.trim(), "" | "0"))
}

impl<'a> Emitter<'a> {
    /// Stores each hardware pixel input the program reads from its built-in.
    pub(crate) fn load_fragment_inputs(&mut self, b: &mut Builder) {
        let inputs: Vec<_> = self.io.inputs.clone();
        let mut frag_coord: Option<Id> = None;
        let load_frag_coord = |this: &Self, b: &mut Builder, cached: &mut Option<Id>| -> Option<Id> {
            if let Some(id) = *cached {
                return Some(id);
            }
            let row = this.interface.frag_coord?;
            let id = b.load(this.types.f32_4, row.variable.id);
            *cached = Some(id);
            Some(id)
        };

        for (value, input) in inputs {
            let Some(reg) = self.reg_of(value) else {
                continue;
            };
            match input {
                Input::Position(c) => {
                    let Some(fc) = load_frag_coord(self, b, &mut frag_coord) else {
                        continue;
                    };
                    let mut comp = b.composite_extract(self.types.f32_, fc, u32::from(c.min(3)));
                    if c >= 3 && clip_w() {
                        let one = b.constant_f32(1.0);
                        comp = b.fdiv(self.types.f32_, one, comp);
                    }
                    let bits = b.bitcast(self.types.i32_, comp);
                    self.store_i32(b, reg, bits);
                }
                Input::FrontFace => {
                    let Some(row) = self.interface.builtin(BuiltIn::FrontFacing).copied() else {
                        continue;
                    };
                    let ff = b.load(self.types.bool_, row.variable.id);
                    let one = b.constant_i32(1);
                    let zero = b.constant_i32(0);
                    let val = b.select(self.types.i32_, ff, one, zero);
                    self.store_i32(b, reg, val);
                }
                Input::FixedPosition => {
                    let Some(fc) = load_frag_coord(self, b, &mut frag_coord) else {
                        continue;
                    };
                    // RDNA2 `POS_FIXED_PT`: integer pixel X in [15:0], Y in [31:16].
                    let fx = b.composite_extract(self.types.f32_, fc, 0);
                    let fy = b.composite_extract(self.types.f32_, fc, 1);
                    let ux = b.convert_f_to_u(self.types.u32_, fx);
                    let uy = b.convert_f_to_u(self.types.u32_, fy);
                    let mask = b.constant_u32(0xffff);
                    let x16 = b.bitwise_and(self.types.u32_, ux, mask);
                    let y16 = b.bitwise_and(self.types.u32_, uy, mask);
                    let sh16 = b.constant_u32(16);
                    let y_hi = b.shift_left(self.types.u32_, y16, sh16);
                    let packed = b.bitwise_or(self.types.u32_, x16, y_hi);
                    let bits = b.bitcast(self.types.i32_, packed);
                    self.store_i32(b, reg, bits);
                }
                Input::SampleCoverage => {
                    let one = b.constant_i32(1);
                    self.store_i32(b, reg, one);
                }
                Input::Ancillary | Input::LineStipple => {
                    let zero = b.constant_i32(0);
                    self.store_i32(b, reg, zero);
                }
                _ => {}
            }
        }
    }
}
