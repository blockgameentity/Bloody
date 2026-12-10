//! Exports to an integer render target (`SV_Target` of `uint` or `sint`).
//!
//! The output is declared `uvec4`/`ivec4` (`psv_rows::color_type`), so the
//! program's raw dwords are stored as the integers they are; a float store
//! into it would be invalid SPIR-V and, on a float output, a conversion the
//! driver does for an integer attachment.

use victory_shader::io::Export;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use crate::Error;
use crate::interface::Row;
use crate::psv_rows::IntKind;

impl<'a> Emitter<'a> {
    /// Stores the four channels of `export` into the integer colour `row`.
    pub(super) fn export_int_color(
        &mut self,
        b: &mut Builder,
        export: &Export,
        row: &Row,
        kind: IntKind,
    ) -> Result<(), Error> {
        let scalar = match kind {
            IntKind::Uint => self.types.u32_,
            IntKind::Sint => self.types.i32_,
        };
        let mut parts: Vec<Id> = Vec::with_capacity(4);
        for k in 0..4usize {
            let bits = if export.compressed {
                // `compr`: two 16-bit integers per dword (`v_cvt_pk_u16/i16`).
                self.export_value(b, export, (k / 2) * 2).map(|dword| {
                    let u = b.bitcast(self.types.u32_, dword);
                    if k % 2 == 0 {
                        let m = b.constant_u32(0xFFFF);
                        let lo = b.bitwise_and(self.types.u32_, u, m);
                        if kind == IntKind::Sint {
                            // sign-extend the low half
                            let s = b.constant_u32(16);
                            let up = b.shift_left(self.types.u32_, lo, s);
                            b.shift_right_arithmetic(self.types.u32_, up, s)
                        } else {
                            lo
                        }
                    } else {
                        let s = b.constant_u32(16);
                        if kind == IntKind::Sint {
                            b.shift_right_arithmetic(self.types.u32_, u, s)
                        } else {
                            b.shift_right_logical(self.types.u32_, u, s)
                        }
                    }
                })
            } else {
                self.export_value(b, export, k)
            };
            parts.push(match bits {
                Some(bits) if kind == IntKind::Uint || export.compressed => b.bitcast(scalar, bits),
                Some(bits) => bits,
                None => b.undef(scalar),
            });
        }
        let value = b.composite_construct(row.variable.ty, &parts);
        b.store(row.variable.id, value);
        Ok(())
    }
}
