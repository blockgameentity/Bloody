//! Annotated x86-64 disassembly for `victory inspect --disasm <rva[:len]>`.
//!
//! Decodes instructions with `iced-x86` and annotates:
//! - `-->` on the target RVA,
//! - RIP-relative IAT slots (`; IAT: dll!symbol`),
//! - RIP-relative `.rdata`/`.data` UTF-8 & UTF-16LE string previews,
//! - direct `call`/`jmp` targets with `.pdata` function bounds or export names.

use std::collections::HashMap;

use anyhow::{Context, Result};
use iced_x86::{Decoder, DecoderOptions, Formatter, Instruction, IntelFormatter};
use victory_pe::ImageInfo;

/// `.pdata` entry covering `rva`: `(begin_rva, end_rva, unwind_rva)`.
pub fn function_of(data: &[u8], info: &ImageInfo, rva: u32) -> Option<(u32, u32, u32)> {
    let section = info
        .sections
        .iter()
        .find(|s| s.name.trim_end_matches('\0') == ".pdata")?;
    let count = (section.file_size / 12) as usize;
    let base = section.file_offset as usize;
    let word = |index: usize, nth: usize| -> Option<u32> {
        let at = base + index * 12 + nth * 4;
        let bytes = data.get(at..at + 4)?;
        Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    };
    let (mut low, mut high) = (0usize, count);
    while low < high {
        let mid = (low + high) / 2;
        let (Some(begin), Some(end), Some(unwind)) = (word(mid, 0), word(mid, 1), word(mid, 2))
        else {
            return None;
        };
        if rva < begin {
            high = mid;
        } else if rva >= end {
            low = mid + 1;
        } else {
            return Some((begin, end, unwind));
        }
    }
    None
}

/// Prints annotated x86-64 disassembly for one or more comma-separated specs
/// (`<hex_rva>[:<byte_len>][,...]`).
pub fn run(data: &[u8], info: &ImageInfo, spec: &str) -> Result<()> {
    let iat = build_iat_map(info);
    let exports = build_export_map(info);
    let mut first = true;
    for part in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if !first {
            println!();
        }
        first = false;
        run_one(data, info, part, &iat, &exports)?;
    }
    Ok(())
}

fn run_one(
    data: &[u8],
    info: &ImageInfo,
    spec: &str,
    iat: &HashMap<u32, String>,
    exports: &HashMap<u32, String>,
) -> Result<()> {
    let (rva_text, len_text) = match spec.split_once(':') {
        Some((rva, len)) => (rva, len),
        None => (spec, "96"),
    };
    let rva = parse_hex_u32(rva_text)?;
    let len = parse_len_u32(len_text)?;

    let section =
        section_of(info, rva).with_context(|| format!("rva {rva:#x} is in no section"))?;
    let func = function_of(data, info, rva);

    // When a `.pdata` function covers `rva`, start decoding from the function's
    // entry (or up to 64 bytes before `rva` for large functions) so instructions
    // stay aligned and the caller sees the check leading into the fault.
    let decode_start_rva = match func {
        Some((begin, _, _)) if rva >= begin && rva - begin <= 192 => begin,
        Some((begin, _, _)) if rva >= begin => rva.saturating_sub(64).max(begin),
        _ => rva,
    };
    let decode_end_rva = match func {
        Some((_, end, _)) => (rva.saturating_add(len)).min(end),
        None => rva.saturating_add(len),
    };
    let total_len = decode_end_rva.saturating_sub(decode_start_rva).max(len) as usize;

    let Some(bytes) = slice_rva(data, info, decode_start_rva, total_len) else {
        println!(
            "disasm         rva {rva:#x}  va {:#x}  {}  (unbacked in file)",
            info.image_base + rva as u64,
            section.name.trim_end_matches('\0'),
        );
        return Ok(());
    };

    println!(
        "disasm         rva {rva:#x}  va {:#x}  {}  decoding {:#x}..{:#x} ({} bytes)",
        info.image_base + rva as u64,
        section.name.trim_end_matches('\0'),
        decode_start_rva,
        decode_start_rva + bytes.len() as u32,
        bytes.len(),
    );
    match func {
        Some((begin, end, unwind)) => println!(
            "               in function {begin:#x}..{end:#x} (+{:#x}), unwind info {unwind:#x}",
            rva - begin
        ),
        None => println!("               (no .pdata entry covers this rva)"),
    }

    let start_va = info.image_base + decode_start_rva as u64;
    let mut decoder = Decoder::with_ip(64, bytes, start_va, DecoderOptions::NONE);
    let mut formatter = IntelFormatter::new();
    formatter.options_mut().set_uppercase_hex(false);
    formatter.options_mut().set_hex_prefix("0x");
    formatter.options_mut().set_hex_suffix("");

    let mut instr = Instruction::default();
    let mut text = String::new();
    let mut printed = 0usize;
    while decoder.can_decode() && printed < 64 {
        decoder.decode_out(&mut instr);
        let ins_rva = (instr.ip().saturating_sub(info.image_base)) as u32;
        text.clear();
        formatter.format(&instr, &mut text);
        let marker = if ins_rva == rva { "-->" } else { "   " };
        let note = annotate(data, info, &instr, iat, exports);
        if note.is_empty() {
            println!("{marker} {ins_rva:#010x}  {text}");
        } else {
            println!("{marker} {ins_rva:#010x}  {text:<42} ; {note}");
        }
        printed += 1;
        if ins_rva >= decode_end_rva {
            break;
        }
    }
    Ok(())
}

fn annotate(
    data: &[u8],
    info: &ImageInfo,
    instr: &Instruction,
    iat: &HashMap<u32, String>,
    exports: &HashMap<u32, String>,
) -> String {
    if instr.is_ip_rel_memory_operand() {
        let target_va = instr.ip_rel_memory_address();
        if let Some(target_rva) = target_va
            .checked_sub(info.image_base)
            .and_then(|v| u32::try_from(v).ok())
        {
            if let Some(sym) = iat.get(&target_rva) {
                return format!("IAT {sym}");
            }
            if let Some(preview) = string_preview(data, info, target_rva) {
                return format!("rva {target_rva:#x} {preview}");
            }
            if let Some(sec) = section_of(info, target_rva) {
                return format!(
                    "rva {target_rva:#x} ({}+{:#x})",
                    sec.name.trim_end_matches('\0'),
                    target_rva - sec.rva
                );
            }
            return format!("rva {target_rva:#x}");
        }
    }
    let branch_va = instr.near_branch_target();
    if branch_va != 0
        && let Some(target_rva) = branch_va
            .checked_sub(info.image_base)
            .and_then(|v| u32::try_from(v).ok())
    {
        if let Some(exp) = exports.get(&target_rva) {
            return format!("-> {target_rva:#x} (export {exp})");
        }
        if let Some((b, e, _)) = function_of(data, info, target_rva) {
            return format!("-> {target_rva:#x} (fn {b:#x}..{e:#x})");
        }
        return format!("-> {target_rva:#x}");
    }
    String::new()
}

fn build_iat_map(info: &ImageInfo) -> HashMap<u32, String> {
    let mut map = HashMap::new();
    for m in info.imports.iter().chain(&info.delay_imports) {
        for e in &m.entries {
            map.insert(e.iat_slot_rva, format!("{}!{}", m.dll, e.symbol));
        }
    }
    map
}

fn build_export_map(info: &ImageInfo) -> HashMap<u32, String> {
    let mut map = HashMap::new();
    for e in &info.exports {
        if let Some(rva) = e.rva {
            let name = e.name.clone().unwrap_or_else(|| format!("#{}", e.ordinal));
            map.insert(rva, name);
        }
    }
    map
}

fn section_of(info: &ImageInfo, rva: u32) -> Option<&victory_pe::SectionInfo> {
    info.sections
        .iter()
        .find(|s| rva >= s.rva && rva < s.rva + s.virtual_size.max(s.file_size))
}

fn slice_rva<'a>(data: &'a [u8], info: &ImageInfo, rva: u32, len: usize) -> Option<&'a [u8]> {
    let section = section_of(info, rva)?;
    let into = rva - section.rva;
    let start = section.file_offset as usize + into as usize;
    let backed = section.file_size.saturating_sub(into) as usize;
    let take = len.min(backed).min(data.len().saturating_sub(start));
    (take > 0).then(|| &data[start..start + take])
}

/// Previews a NUL-terminated ASCII or UTF-16LE string at `rva`, if >= 4 printable chars.
fn string_preview(data: &[u8], info: &ImageInfo, rva: u32) -> Option<String> {
    let bytes = slice_rva(data, info, rva, 96)?;
    // Try ASCII / UTF-8 first.
    let ascii_len = bytes.iter().take_while(|&&b| (0x20..0x7f).contains(&b)).count();
    if ascii_len >= 4 {
        let s = std::str::from_utf8(&bytes[..ascii_len.min(64)]).ok()?;
        return Some(format!("\"{s}\""));
    }
    // Try UTF-16LE (common in Windows/Xbox assert messages and paths).
    let mut utf16 = String::new();
    for pair in bytes.as_chunks::<2>().0.iter().take(48) {
        let ch = u16::from_le_bytes([pair[0], pair[1]]);
        if ch == 0 {
            break;
        }
        if (0x20..0x7f).contains(&ch) {
            utf16.push(ch as u8 as char);
        } else {
            return None;
        }
    }
    (utf16.len() >= 4).then(|| format!("L\"{utf16}\""))
}

fn parse_hex_u32(text: &str) -> Result<u32> {
    let hex = text
        .trim()
        .trim_start_matches('+')
        .trim_start_matches("0x")
        .trim_start_matches("0X");
    u32::from_str_radix(hex, 16).with_context(|| format!("not a hex rva: {text}"))
}

fn parse_len_u32(text: &str) -> Result<u32> {
    let trimmed = text.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        return u32::from_str_radix(hex, 16).with_context(|| format!("not a hex length: {text}"));
    }
    trimmed
        .parse::<u32>()
        .or_else(|_| u32::from_str_radix(trimmed, 16))
        .with_context(|| format!("not a length: {text}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hex_rvas() {
        assert_eq!(parse_hex_u32("0x55dd546").unwrap(), 0x55dd546);
        assert_eq!(parse_hex_u32("1000").unwrap(), 0x1000);
    }
}
