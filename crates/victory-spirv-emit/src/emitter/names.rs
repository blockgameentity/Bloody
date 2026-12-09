//! What a memory instruction's *name* says about the access: how many dwords
//! it reads or writes, and which data formats need no conversion.
//!
//! Every suffix here is the hardware's own vocabulary (`dword`, `dwordx4`,
//! `ubyte`, `short`, `format_xyzw`), so the answer is a property of the
//! mnemonic rather than of the encoding, and nothing in this file needs the
//! emitter. It sits beside `memory.rs` rather than in it because that file is
//! at the line cap and these are pure functions of a string.

use victory_shader::ir::{Inst, Reg, Value};

use super::Emitter;

/// The dwords a typed (`*_format_*`) access reads, when its format needs no
/// conversion.
///
/// MTBUF's `format` field selects a per-channel conversion, and carries the
/// descriptor's data format as a number. Three formats are a whole dword wide
/// (`32_UINT`, `32_SINT`, `32_FLOAT`) and for those the register holds exactly
/// the bits the buffer holds, so the access is the plain dword one and what
/// the shader then treats the dword as is its own business. Every other format
/// converts (sign extension, unorm scaling, half packing), which is not
/// implemented, so this answers `None` and the caller refuses naming the
/// format.
/// `32_UINT`, `32_SINT` and `32_FLOAT` in GFX10's buffer data formats — the
/// one family a channel of which is a whole dword.
pub(crate) const WHOLE_DWORD: u8 = 20;

pub(crate) fn typed_dwords(name: &str, format: u8) -> Option<u8> {
    // The table's `32_*` families, whose indices `sp3::buffer_format` names.
    // An 8-, 16- or packed format converts (unorm scaling, sign extension, a
    // dword holding four bytes), which is not implemented.
    const DWORD_FORMATS: [u8; 12] = [
        20, 21, 22, // 32_UINT, 32_SINT, 32_FLOAT
        62, 63, 64, // 32_32_*
        72, 73, 74, // 32_32_32_*
        75, 76, 77, // 32_32_32_32_*
    ];
    // `format` here is a *format index* from the encoding, not a class: the
    // MUBUF case passes one of the whole-dword ones because it has none.
    if !DWORD_FORMATS.contains(&format) {
        return None;
    }
    let (_, channels) = name.rsplit_once("format_")?;
    // A `d16` form packs two halves into a dword, which a whole-dword format
    // is not.
    if channels.starts_with("d16") {
        return None;
    }
    match channels {
        "x" => Some(1),
        "xy" => Some(2),
        "xyz" => Some(3),
        "xyzw" => Some(4),
        _ => None,
    }
}

/// The dwords a load or store reads or writes, from its mnemonic.
///
/// The suffix is the hardware's own vocabulary (`dword`, `dwordx4`,
/// `ubyte`, `short`), so the count is a property of the name and not of the
/// encoding.
pub(crate) fn dwords(name: &str) -> Option<u8> {
    let rest = name
        .strip_prefix("s_load_")
        .or_else(|| name.strip_prefix("s_buffer_load_"))
        .or_else(|| name.strip_prefix("s_store_"))
        .or_else(|| name.strip_prefix("s_buffer_store_"))
        .or_else(|| name.strip_prefix("global_load_"))
        .or_else(|| name.strip_prefix("global_store_"))
        .or_else(|| name.strip_prefix("flat_load_"))
        .or_else(|| name.strip_prefix("flat_store_"))
        // A typed buffer read is the same dword count by the same suffix:
        // `buffer_load_dwordx3` reads the three dwords `s_buffer_load_dwordx3`
        // does, and refusing it left every shader that loads a struct through
        // a descriptor untranslated.
        .or_else(|| name.strip_prefix("buffer_load_"))
        .or_else(|| name.strip_prefix("buffer_store_"))
        .or_else(|| name.strip_prefix("ds_read_"))
        .or_else(|| name.strip_prefix("ds_write_"))?;

    Some(match rest {
        "dword" | "ubyte" | "sbyte" | "ushort" | "sshort" | "byte" | "short" | "byte_d16_hi"
        | "short_d16_hi" | "u8" | "i8" | "b32" => 1,
        "dwordx2" | "b64" => 2,
        "dwordx3" | "b96" => 3,
        "dwordx4" | "b128" => 4,
        "dwordx8" | "b256" => 8,
        "dwordx16" | "b512" => 16,
        _ => return None,
    })
}

/// The value `inst` reads from `reg`.
pub(crate) trait ReadValue {
    fn read_value(&self, inst: &Inst, reg: Reg) -> Value;
}

impl ReadValue for Emitter<'_> {
    fn read_value(&self, inst: &Inst, reg: Reg) -> Value {
        inst.read(reg).unwrap_or(Value(u32::MAX))
    }
}
