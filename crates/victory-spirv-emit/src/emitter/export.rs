//! Exports: what the program writes to the pipeline's outputs.
//!
//! A pixel shader's export of `exp mrt<n>` becomes a store into the output
//! variable at location `n`; a vertex shader's position export goes to
//! `gl_Position` and its parameters to the output locations the interface
//! numbered. The store is a store into an `Output` variable, the same in
//! every stage, so the arm only has to find which row the export names.
//!
//! The tracer already resolved the target (`Io::exports`), because which
//! `exp` target means which MRT or parameter is a property of the
//! container's signature, not of the instruction.

use victory_shader::gfx10::Fields;
use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    /// One export instruction.
    pub(crate) fn export(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Exp { .. } = inst.fields else {
            return Err(unsupported(inst));
        };
        let export = self
            .io
            .exports
            .iter()
            .find(|e| e.site == self.site)
            .cloned()
            .ok_or_else(|| Error::Unsupported {
                offset: inst.machine.offset,
                what: "an export the tracer did not name",
            })?;
        // A `null` or unread target is a discard of the values, not a store:
        // the console writes it where it has nothing to pass on. A
        // *position* export that resolves to nothing is not a discard, though:
        // it is a vertex with no clip position, which rasterises nothing at
        // all. Said out loud rather than dropped, because the silence was a
        // whole black frame.
        let Some(row) = self.interface.output(&export.target).cloned() else {
            if matches!(
                export.target,
                victory_shader::io::Target::Position(_)
            ) {
                return Err(Error::Unsupported {
                    offset: inst.machine.offset,
                    what: "a position export with no gl_Position to write",
                });
            }
            return Ok(());
        };
        let n = u32::try_from(row.components).unwrap_or(1).clamp(1, 4);
        // What the export writes and where: the position's four components
        // are the whole of whether a vertex rasterises, and a wrong fourth
        // (`w`) is a vertex clipped away with no validation error.
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            let at = SAID.fetch_add(1, Ordering::Relaxed) + 1;
            if at <= 8 {
                tracing::warn!(
                    at = format_args!("{:#x}", inst.machine.offset),
                    target = ?export.target,
                    n,
                    values = ?export.values,
                    "an export writes"
                );
            }
        }
        let f32_ = self.types.f32_;

        // `VICTORY_VERTEX_TEST=triangle` overrides `gl_Position` with a
        // fullscreen triangle from `gl_VertexIndex` (`(-1,-1)`, `(3,-1)`,
        // `(-1,3)` at `z=0.5, w=1.0`). Paired with `VICTORY_FRAGMENT_TEST`,
        // this separates "vertex positions miss the viewport" from "pass /
        // target / draw state drops the pixels".
        if matches!(export.target, victory_shader::io::Target::Position(0))
            && std::env::var_os("VICTORY_VERTEX_TEST").is_some_and(|v| v == "triangle")
            && let Some(vi) = self
                .interface
                .builtin(victory_spirv::enums::BuiltIn::VertexIndex)
                .copied()
        {
            let idx = b.load(self.types.u32_, vi.variable.id);
            let one_u = b.constant_u32(1);
            let two_u = b.constant_u32(2);
            let is_1 = b.iequal(self.types.bool_, idx, one_u);
            let is_2 = b.iequal(self.types.bool_, idx, two_u);
            let neg1 = b.constant_f32(-1.0);
            let pos3 = b.constant_f32(3.0);
            let half = b.constant_f32(0.5);
            let one_f = b.constant_f32(1.0);
            let x = b.select(f32_, is_1, pos3, neg1);
            let y = b.select(f32_, is_2, pos3, neg1);
            let vec4 = b.vector(f32_, 4);
            let pos = b.composite_construct(vec4, &[x, y, half, one_f]);
            b.store(row.variable.id, pos);
            return Ok(());
        }

        // `VICTORY_FRAGMENT_TEST=r,g,b,a` exports that colour from every pixel
        // shader, whatever the program computed. The question it answers is
        // the one `VICTORY_CLEAR_TEST` cannot: the pass, the pipeline and the
        // draw all work -- the frame is red -- and the pixel shader's own
        // values are zero, or it is not and the raster path is at fault.
        let painted: Option<[f32; 4]> = if row.builtin.is_none()
            && matches!(export.target, victory_shader::io::Target::Color(0))
        {
            std::env::var("VICTORY_FRAGMENT_TEST").ok().and_then(|v| {
                let parts: Vec<f32> = v
                    .split(',')
                    .filter_map(|p| p.trim().parse::<f32>().ok())
                    .collect();
                (parts.len() == 4).then(|| [parts[0], parts[1], parts[2], parts[3]])
            })
        } else {
            None
        };
        // `VICTORY_VERTEX_TEST=colour` exports a known colour from every
        // *vertex* parameter, whatever the program computed. Paired with a
        // pixel program that passes its input straight through, it separates
        // "the parameter the fragment reads is black" from "the fragment's
        // output never reaches the target" -- the second is already ruled out
        // by `VICTORY_FRAGMENT_TEST`, so this one is about the value on the
        // wire between the stages.
        let as_colour: Option<[f32; 4]> = if self.stage() == crate::module::Stage::Vertex
            && matches!(export.target, victory_shader::io::Target::Param { .. })
            && std::env::var_os("VICTORY_VERTEX_TEST").is_some_and(|v| v == "colour")
        {
            Some([1.0, 0.0, 1.0, 1.0])
        } else {
            None
        };
        let mut parts: Vec<Id> = Vec::with_capacity(n as usize);
        if let Some(colour) = as_colour {
            for k in 0..n {
                parts.push(b.constant_f32(colour[k as usize]));
            }
            let pointer = row.variable.id;
            if n == 1 {
                let one = parts.pop().unwrap_or_else(|| b.undef(f32_));
                b.store(pointer, one);
                return Ok(());
            }
            let vec = match n {
                2 => self.types.f32_2,
                3 => self.types.f32_3,
                _ => self.types.f32_4,
            };
            let value = b.composite_construct(vec, &parts);
            b.store(pointer, value);
            return Ok(());
        }
        for k in 0..n {
            if let Some(colour) = painted {
                parts.push(b.constant_f32(colour[k as usize]));
                continue;
            }
            let value = export.values[k as usize];
            let id = match value {
                Some(value) => {
                    let Some(bits) = self.load_i32(b, value) else {
                        // A channel the program never wrote is undefined in
                        // SPIR-V, which is exactly what it is on the console.
                        parts.push(b.undef(f32_));
                        continue;
                    };
                    b.bitcast(f32_, bits)
                }
                None => b.undef(f32_),
            };
            parts.push(id);
        }
        let pointer = row.variable.id;
        let value = if n == 1 {
            let one = parts.pop().unwrap_or_else(|| b.undef(f32_));
            b.store(pointer, one);
            return Ok(());
        } else {
            let vec = match n {
                2 => self.types.f32_2,
                3 => self.types.f32_3,
                _ => self.types.f32_4,
            };
            b.composite_construct(vec, &parts)
        };
        b.store(pointer, value);
        Ok(())
    }
}
