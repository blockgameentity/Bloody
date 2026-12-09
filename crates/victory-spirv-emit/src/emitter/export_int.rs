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
            let bits = self.export_value(b, export, k);
            parts.push(match bits {
                Some(bits) if kind == IntKind::Uint => b.bitcast(scalar, bits),
                Some(bits) => bits,
                None => b.undef(scalar),
            });
        }
        let value = b.composite_construct(row.variable.ty, &parts);
        b.store(row.variable.id, value);
        Ok(())
    }
}
