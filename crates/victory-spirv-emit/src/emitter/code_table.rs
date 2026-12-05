//! Reads of the program's own code: the constant table the compiler appends
//! after the instructions and reaches with `s_getpc_b64`.
//!
//! The table is part of the shader, so its dwords are known when the module
//! is built. The code from the lowest byte any access names to its end is
//! declared once as a constant `Private` array of dwords, with one more, zero,
//! dword at the end; a read indexes it by the byte offset over four, clamped
//! to that last element, so an offset past the code reads zero as an access
//! past a buffer does on the console.

use victory_shader::ir::Reg;
use victory_shader::resource::{CODE, Source};
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::Emitter;
use crate::Error;

/// Dwords in one row of the table: a constant composite is one instruction
/// with a 16-bit word count, so a long table is rows of this many.
const ROW: usize = 1024;

/// The table in the module: its variable, the index of its trailing zero
/// dword, and the byte offset of its first dword.
#[derive(Clone, Copy)]
pub(crate) struct CodeTable {
    variable: Id,
    end: u32,
    start: u32,
}

/// The lowest code offset a `source` reads.
fn lowest(source: &Source, start: &mut u32) {
    match source {
        Source::Built { address, .. } if address.param == CODE => {
            *start = (*start).min(address.offset)
        }
        Source::Phi { args, .. } | Source::Select { args, .. } => {
            args.iter().for_each(|arg| lowest(arg, start));
        }
        _ => {}
    }
}

impl<'a> Emitter<'a> {
    /// The lowest byte of the code any access reads (dword aligned): where
    /// the table starts.
    fn code_start(&self) -> u32 {
        let mut start = u32::MAX;
        for (_, address) in &self.res.scalar {
            if address.param == CODE {
                start = start.min(address.offset);
            }
        }
        for descriptor in &self.res.descriptors {
            lowest(&descriptor.source, &mut start);
        }
        if start == u32::MAX { 0 } else { start & !3 }
    }

    fn code_array(&mut self, b: &mut Builder) -> CodeTable {
        if let Some(table) = self.code_table {
            return table;
        }
        let start = self.code_start();
        let code = self.program.patched_code();
        let u32_ = self.types.u32_;
        let from = (start as usize).min(code.len());
        let mut words: Vec<Id> = code[from..]
            .chunks(4)
            .map(|chunk| {
                let mut bytes = [0u8; 4];
                bytes[..chunk.len()].copy_from_slice(chunk);
                b.constant_u32(u32::from_le_bytes(bytes))
            })
            .collect();
        let end = words.len() as u32;
        // One more dword, zero, and the rest of the last row.
        let zero = b.constant_u32(0);
        words.resize((end as usize + 1).next_multiple_of(ROW), zero);
        let row_type = b.array(u32_, ROW as u32);
        let rows: Vec<Id> = words
            .chunks(ROW)
            .map(|row| b.constant_composite(row_type, row))
            .collect();
        let array = b.array(row_type, rows.len() as u32);
        let init = b.constant_composite(array, &rows);
        let variable = b.variable(array, StorageClass::Private, Some(init));
        let table = CodeTable {
            variable,
            end,
            start,
        };
        self.code_table = Some(table);
        table
    }

    /// Reads `n` dwords of the program's code at the byte `offset` (a `u32`)
    /// into `dst(0..n)`.
    pub(crate) fn code_read(
        &mut self,
        b: &mut Builder,
        offset: Id,
        n: u8,
        dst: impl Fn(u8) -> Reg,
    ) -> Result<(), Error> {
        let table = self.code_array(b);
        let u32_ = self.types.u32_;
        let bool_ = self.types.bool_;
        let table_start = b.constant_u32(table.start);
        let inside = b.isub(u32_, offset, table_start);
        let two = b.constant_u32(2);
        let first = b.shift_right_logical(u32_, inside, two);
        let end = b.constant_u32(table.end);
        let pointer = b.pointer(StorageClass::Private, u32_);
        let shift = b.constant_u32(ROW.trailing_zeros());
        let mask = b.constant_u32(ROW as u32 - 1);
        for k in 0..n {
            let step = b.constant_u32(u32::from(k));
            let index = b.iadd(u32_, first, step);
            // Past the end (or, wrapped, before the start) reads the zero.
            let past = b.ugt(bool_, index, end);
            let clamped = b.select(u32_, past, end, index);
            let row = b.shift_right_logical(u32_, clamped, shift);
            let column = b.bitwise_and(u32_, clamped, mask);
            let at = b.access_chain(pointer, table.variable, &[row, column]);
            let value = b.load(u32_, at);
            let bits = b.bitcast(self.types.i32_, value);
            self.store_i32(b, dst(k), bits);
        }
        Ok(())
    }
}
