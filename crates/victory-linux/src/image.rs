//! A PE header read straight out of a mapping.
//!
//! `victory-pe` parses images from a `&[u8]`; this is the step in front of it
//! for a Linux layer that maps a title's file rather than reading it. The
//! structures are `repr(C)` and are read by [`zerocopy`], so there is no
//! hand-written `unsafe` cast and no copy.
//!
//! Only what a loader needs to answer "where am I mapping this and how much":
//! the DOS stub's `e_lfanew`, the PE signature, the COFF header's section
//! count and optional-header size, and each section's virtual address and
//! size. The full parse stays in `victory-pe`.

use zerocopy::byteorder::little_endian::{U16, U32, U64};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

/// A DOS header, as far as `e_lfanew` (the rest is the stub).
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct DosHeader {
    pub magic: [u8; 2],
    _rest: [u8; 58],
    pub e_lfanew: U32,
}

/// The COFF header inside a PE signature.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct CoffHeader {
    pub machine: U16,
    pub sections: U16,
    pub timestamp: U32,
    pub symbol_table: U32,
    pub symbols: U32,
    pub optional_size: U16,
    pub characteristics: U16,
}

/// One section header.
#[derive(Debug, Clone, Copy, FromBytes, IntoBytes, Immutable, KnownLayout)]
#[repr(C)]
pub struct SectionHeader {
    pub name: [u8; 8],
    pub virtual_size: U32,
    pub virtual_address: U32,
    pub raw_size: U32,
    pub raw_pointer: U32,
    pub relocations: U32,
    pub line_numbers: U32,
    pub relocation_count: U16,
    pub line_count: U16,
    pub characteristics: U32,
}

/// What a mapping says about itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    /// `IMAGE_OPTIONAL_HEADER.ImageBase`, at the start of the optional header.
    pub image_base: u64,
    /// `SizeOfImage`: how much address space the image wants.
    pub image_size: u64,
    /// `SizeOfHeaders`, which is where the first section's raw data ends.
    pub headers_size: u64,
    pub sections: u16,
    /// Where the section table starts.
    pub section_table: u64,
}

/// Why a mapping is not a PE32+ image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ImageError {
    #[error("the file is too short to hold a DOS header")]
    Short,
    #[error("no MZ signature")]
    NotMz,
    #[error("e_lfanew points outside the file")]
    BadStub,
    #[error("no PE signature at e_lfanew")]
    NotPe,
    #[error("the section table runs past the end of the file")]
    Truncated,
}

/// Reads a PE32+ header out of `bytes` without copying.
pub fn geometry(bytes: &[u8]) -> Result<Geometry, ImageError> {
    let (dos, _) = DosHeader::ref_from_prefix(bytes).map_err(|_| ImageError::Short)?;
    let dos = dos;
    if &dos.magic != b"MZ" {
        return Err(ImageError::NotMz);
    }
    let pe = dos.e_lfanew.get() as usize;
    let signature = bytes.get(pe..pe + 4).ok_or(ImageError::BadStub)?;
    if signature != b"PE\0\0" {
        return Err(ImageError::NotPe);
    }
    let (coff, _) =
        CoffHeader::ref_from_prefix(&bytes[pe + 4..]).map_err(|_| ImageError::Truncated)?;
    let optional = pe + 4 + size_of::<CoffHeader>();
    // PE32+ spells `ImageBase` as a u64 at 0x18 and `SizeOfImage` at 0x38 of
    // the optional header; PE32 uses a u32 at 0x1C and 0x38 as well, so a
    // 32-bit image would still read a sane `SizeOfImage` and a truncated base.
    let base = bytes
        .get(optional + 0x18..optional + 0x20)
        .and_then(|b| U64::read_from_bytes(b).ok())
        .ok_or(ImageError::Truncated)?;
    let image_size = bytes
        .get(optional + 0x38..optional + 0x3C)
        .and_then(|b| U32::read_from_bytes(b).ok())
        .ok_or(ImageError::Truncated)?;
    let headers_size = bytes
        .get(optional + 0x3C..optional + 0x40)
        .and_then(|b| U32::read_from_bytes(b).ok())
        .ok_or(ImageError::Truncated)?;
    let section_table = optional + coff.optional_size.get() as usize;
    let sections = coff.sections.get();
    let needed = section_table + sections as usize * size_of::<SectionHeader>();
    if needed > bytes.len() {
        return Err(ImageError::Truncated);
    }
    Ok(Geometry {
        image_base: base.get(),
        image_size: image_size.get() as u64,
        headers_size: headers_size.get() as u64,
        sections,
        section_table: section_table as u64,
    })
}

/// Every section header of a PE32+ image.
pub fn sections(bytes: &[u8]) -> Result<Vec<SectionHeader>, ImageError> {
    let geometry = geometry(bytes)?;
    let start = geometry.section_table as usize;
    let stride = size_of::<SectionHeader>();
    let mut headers = Vec::with_capacity(geometry.sections as usize);
    for index in 0..geometry.sections as usize {
        let at = start + index * stride;
        let header = bytes
            .get(at..at + stride)
            .and_then(|b| SectionHeader::read_from_bytes(b).ok())
            .ok_or(ImageError::Truncated)?;
        headers.push(header);
    }
    Ok(headers)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The smallest thing that parses: `MZ`, `e_lfanew`, `PE\0\0`, a COFF
    /// header with no sections, and an optional header with the three fields
    /// read here.
    fn image(base: u64, image_size: u32) -> Vec<u8> {
        let mut bytes = vec![0u8; 0x200];
        bytes[0..2].copy_from_slice(b"MZ");
        bytes[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        bytes[0x80..0x84].copy_from_slice(b"PE\0\0");
        // One section, and an optional header of 0xF0 bytes (PE32+).
        bytes[0x86..0x88].copy_from_slice(&1u16.to_le_bytes());
        bytes[0x94..0x96].copy_from_slice(&0xF0u16.to_le_bytes());
        // `PE\0\0` at 0x80, a 20-byte COFF header, then the optional header.
        let optional = 0x80 + 4 + size_of::<CoffHeader>();
        bytes[optional + 0x18..optional + 0x20].copy_from_slice(&base.to_le_bytes());
        bytes[optional + 0x38..optional + 0x3C].copy_from_slice(&image_size.to_le_bytes());
        bytes[optional + 0x3C..optional + 0x40].copy_from_slice(&0x400u32.to_le_bytes());
        bytes
    }

    #[test]
    fn a_pe32_plus_header_reads_out_of_the_bytes() {
        let bytes = image(0x1_4000_0000, 0x2000_0000);
        let geometry = geometry(&bytes).expect("a valid header");
        assert_eq!(geometry.image_base, 0x1_4000_0000);
        assert_eq!(geometry.image_size, 0x2000_0000);
        assert_eq!(geometry.headers_size, 0x400);
        assert_eq!(geometry.sections, 1);
        assert_eq!(geometry.section_table, (0x80 + 4 + 20 + 0xF0) as u64);
    }

    #[test]
    fn an_empty_or_foreign_file_is_refused_by_name() {
        assert_eq!(geometry(&[]), Err(ImageError::Short));
        assert_eq!(geometry(&[0u8; 0x100]), Err(ImageError::NotMz));
        let mut bytes = image(0, 0);
        bytes[0x3C..0x40].copy_from_slice(&0xFFF0u32.to_le_bytes());
        assert_eq!(geometry(&bytes), Err(ImageError::BadStub));
        let mut bytes = image(0, 0);
        bytes[0x80..0x84].copy_from_slice(b"PE\x00\x01");
        assert_eq!(geometry(&bytes), Err(ImageError::NotPe));
    }

    #[test]
    fn a_section_table_past_the_end_is_refused() {
        let mut bytes = image(0, 0);
        // 200 sections in a 512-byte file: the table cannot fit.
        bytes[0x86..0x88].copy_from_slice(&200u16.to_le_bytes());
        assert_eq!(geometry(&bytes), Err(ImageError::Truncated));
    }

    #[test]
    fn sections_reads_the_table_in_order() {
        let mut bytes = image(0, 0);
        let start = 0x80 + 4 + size_of::<CoffHeader>() + 0xF0;
        bytes[start..start + 8].copy_from_slice(b".text\0\0\0");
        bytes[start + 12..start + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        let headers = sections(&bytes).expect("one section");
        assert_eq!(headers.len(), 1);
        assert_eq!(&headers[0].name[..5], b".text");
        assert_eq!(headers[0].virtual_address.get(), 0x1000);
    }
}
