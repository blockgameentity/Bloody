//! Reverse cross-references (`--xrefs <symbol|rva>`) and string search
//! (`--find-string <text>`) for `victory inspect`.

use anyhow::{Context, Result};
use iced_x86::{Decoder, DecoderOptions, Formatter, Instruction, IntelFormatter, OpKind};
use memchr::memmem;
use rayon::prelude::*;
use victory_pe::ImageInfo;

const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const MAX_HITS: usize = 64;

/// Searches all backed sections for ASCII/UTF-8 and UTF-16LE occurrences of `needle`.
pub fn find_string(data: &[u8], info: &ImageInfo, needle: &str) -> Result<()> {
    anyhow::ensure!(!needle.is_empty(), "--find-string wants a non-empty string");
    let utf8_finder = memmem::Finder::new(needle.as_bytes());
    let utf16_bytes: Vec<u8> = needle.encode_utf16().flat_map(u16::to_le_bytes).collect();
    let utf16_finder = memmem::Finder::new(&utf16_bytes);

    let mut total = 0usize;
    for sec in &info.sections {
        let start = sec.file_offset as usize;
        let len = (sec.file_size as usize).min(data.len().saturating_sub(start));
        if len == 0 {
            continue;
        }
        let slice = &data[start..start + len];
        let sec_name = sec.name.trim_end_matches('\0');

        for pos in utf8_finder.find_iter(slice) {
            if total >= MAX_HITS {
                break;
            }
            let str_start = expand_ascii_start(slice, pos);
            let rva = sec.rva + str_start as u32;
            let preview = read_ascii_preview(&slice[str_start..]);
            println!(
                "string  rva {rva:#010x}  va {:#x}  {sec_name:<8}  \"{preview}\"",
                info.image_base + rva as u64
            );
            total += 1;
        }
        for pos in utf16_finder.find_iter(slice) {
            if total >= MAX_HITS {
                break;
            }
            let str_start = expand_utf16_start(slice, pos);
            let rva = sec.rva + str_start as u32;
            let preview = read_utf16_preview(&slice[str_start..]);
            println!(
                "string  rva {rva:#010x}  va {:#x}  {sec_name:<8}  L\"{preview}\"",
                info.image_base + rva as u64
            );
            total += 1;
        }
    }
    println!("found   {total} match(es) for {needle:?}");
    Ok(())
}

/// Finds `.pdata` functions and instructions referencing an IAT import, export, or hex RVA.
/// What a scan looks for: references to addresses, or one displacement.
enum Want {
    Targets(Vec<u64>),
    /// `disp:<hex>`: a memory operand with this displacement (not
    /// RIP-relative), or an immediate of this value: how a field of an object
    /// (`[rsi+0x3ced0]`) is found, which no address names.
    Disp(u64),
}

pub fn find_xrefs(data: &[u8], info: &ImageInfo, query: &str) -> Result<()> {
    if let Some(hex) = query.trim().strip_prefix("disp:") {
        let value = u64::from_str_radix(hex.trim().trim_start_matches("0x"), 16)
            .with_context(|| format!("--xrefs disp:<hex>: not hex: {hex}"))?;
        println!("target  displacement or immediate {value:#x}");
        return scan_all(data, info, &Want::Disp(value));
    }
    let targets = resolve_targets(info, query)?;
    for (rva, label) in &targets {
        println!(
            "target  rva {rva:#010x}  va {:#x}  ({label})",
            info.image_base + *rva as u64
        );
    }
    let target_vas: Vec<u64> = targets
        .iter()
        .map(|(rva, _)| info.image_base + *rva as u64)
        .collect();
    scan_all(data, info, &Want::Targets(target_vas))
}

fn scan_all(data: &[u8], info: &ImageInfo, target_vas: &Want) -> Result<()> {
    let funcs = pdata_functions(data, info);
    let hits: Vec<(u32, u32, u32, String)> = if !funcs.is_empty() {
        // Leaf routines need no unwind data, so `.pdata` does not list them:
        // the title's `jmp [IAT]` and table-lookup thunks live in the gaps
        // between listed functions, and a scan of `.pdata` alone missed every
        // reference they make. The gaps are decoded too, and their hits are
        // printed without a function.
        let gaps = pdata_gaps(info, &funcs);
        funcs
            .par_iter()
            .flat_map_iter(|&(begin, end)| scan_range(data, info, begin, end, target_vas))
            .chain(gaps.par_iter().flat_map_iter(|&(begin, end)| {
                scan_range(data, info, begin, end, target_vas)
                    .into_iter()
                    .map(|(at, _, _, text)| (at, 0, 0, text))
            }))
            .collect()
    } else {
        // Fallback: scan executable sections directly when `.pdata` is absent.
        info.sections
            .par_iter()
            .filter(|s| s.characteristics & IMAGE_SCN_MEM_EXECUTE != 0 && s.file_size > 0)
            .flat_map_iter(|s| scan_range(data, info, s.rva, s.rva + s.file_size, target_vas))
            .collect()
    };

    let mut sorted = hits;
    sorted.sort_by_key(|(ins_rva, _, _, _)| *ins_rva);
    let shown = sorted.len().min(MAX_HITS);
    for (ins_rva, fn_begin, fn_end, text) in sorted.iter().take(shown) {
        if *fn_end > *fn_begin {
            println!(
                "xref    rva {ins_rva:#010x}  fn {fn_begin:#x}..{fn_end:#x} (+{:#x})  {text}",
                ins_rva - fn_begin
            );
        } else {
            println!("xref    rva {ins_rva:#010x}  {text}");
        }
    }
    println!(
        "found   {} xref(s){}",
        sorted.len(),
        if sorted.len() > shown {
            format!(" (showing first {shown})")
        } else {
            String::new()
        }
    );
    Ok(())
}

fn scan_range(
    data: &[u8],
    info: &ImageInfo,
    begin_rva: u32,
    end_rva: u32,
    target_vas: &Want,
) -> Vec<(u32, u32, u32, String)> {
    let Some(bytes) = slice_rva(
        data,
        info,
        begin_rva,
        end_rva.saturating_sub(begin_rva) as usize,
    ) else {
        return Vec::new();
    };
    let start_va = info.image_base + begin_rva as u64;
    let mut decoder = Decoder::with_ip(64, bytes, start_va, DecoderOptions::NONE);
    let mut instr = Instruction::default();
    let mut out = Vec::new();
    while decoder.can_decode() {
        decoder.decode_out(&mut instr);
        let hit = match target_vas {
            Want::Targets(vas) => {
                (instr.is_ip_rel_memory_operand() && vas.contains(&instr.ip_rel_memory_address()))
                    || (instr.near_branch_target() != 0
                        && vas.contains(&instr.near_branch_target()))
            }
            Want::Disp(value) => (0..instr.op_count()).any(|i| match instr.op_kind(i) {
                OpKind::Memory => {
                    !instr.is_ip_rel_memory_operand() && instr.memory_displacement64() == *value
                }
                OpKind::Immediate8
                | OpKind::Immediate16
                | OpKind::Immediate32
                | OpKind::Immediate64
                | OpKind::Immediate8to16
                | OpKind::Immediate8to32
                | OpKind::Immediate8to64
                | OpKind::Immediate32to64 => instr.immediate(i) == *value,
                _ => false,
            }),
        };
        if hit {
            let mut formatter = IntelFormatter::new();
            formatter.options_mut().set_uppercase_hex(false);
            formatter.options_mut().set_hex_prefix("0x");
            formatter.options_mut().set_hex_suffix("");
            let mut text = String::new();
            formatter.format(&instr, &mut text);
            let ins_rva = (instr.ip().saturating_sub(info.image_base)) as u32;
            out.push((ins_rva, begin_rva, end_rva, text));
        }
    }
    out
}

fn resolve_targets(info: &ImageInfo, query: &str) -> Result<Vec<(u32, String)>> {
    let trimmed = query.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        && let Ok(rva) = u32::from_str_radix(hex, 16)
    {
        return Ok(vec![(rva, format!("rva {rva:#x}"))]);
    }
    let mut found = Vec::new();
    let lower = trimmed.to_ascii_lowercase();
    for m in info.imports.iter().chain(&info.delay_imports) {
        for e in &m.entries {
            let full = format!("{}!{}", m.dll, e.symbol);
            if full.to_ascii_lowercase() == lower
                || e.symbol.to_string().to_ascii_lowercase() == lower
            {
                found.push((e.iat_slot_rva, format!("IAT {full}")));
            }
        }
    }
    for e in &info.exports {
        if let (Some(rva), Some(name)) = (e.rva, &e.name)
            && name.to_ascii_lowercase() == lower
        {
            found.push((rva, format!("export {name}")));
        }
    }
    if found.is_empty()
        && let Ok(rva) = u32::from_str_radix(trimmed, 16)
    {
        return Ok(vec![(rva, format!("rva {rva:#x}"))]);
    }
    anyhow::ensure!(
        !found.is_empty(),
        "--xrefs: no IAT import, export, or hex RVA matched `{query}`"
    );
    Ok(found)
}

fn pdata_functions(data: &[u8], info: &ImageInfo) -> Vec<(u32, u32)> {
    let Some(section) = info
        .sections
        .iter()
        .find(|s| s.name.trim_end_matches('\0') == ".pdata")
    else {
        return Vec::new();
    };
    let count = (section.file_size / 12) as usize;
    let base = section.file_offset as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + i * 12;
        let Some(chunk) = data.get(at..at + 8) else {
            break;
        };
        let begin = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let end = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if end > begin {
            out.push((begin, end));
        }
    }
    out
}

/// The stretches of executable sections that no `.pdata` function covers.
/// Each starts where a listed function ends, so decoding from its start is
/// on an instruction boundary (or `int3` padding, which decodes one byte at a
/// time and re-syncs).
fn pdata_gaps(info: &ImageInfo, funcs: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut sorted = funcs.to_vec();
    sorted.sort_unstable();
    let mut gaps = Vec::new();
    for s in info
        .sections
        .iter()
        .filter(|s| s.characteristics & IMAGE_SCN_MEM_EXECUTE != 0 && s.file_size > 0)
    {
        let (start, end) = (s.rva, s.rva + s.file_size);
        let mut at = start;
        for &(b, e) in sorted.iter().filter(|(b, e)| *e > start && *b < end) {
            if b > at {
                gaps.push((at, b));
            }
            at = at.max(e);
        }
        if end > at {
            gaps.push((at, end));
        }
    }
    gaps
}

fn slice_rva<'a>(data: &'a [u8], info: &ImageInfo, rva: u32, len: usize) -> Option<&'a [u8]> {
    let section = info
        .sections
        .iter()
        .find(|s| rva >= s.rva && rva < s.rva + s.virtual_size.max(s.file_size))?;
    let into = rva - section.rva;
    let start = section.file_offset as usize + into as usize;
    let backed = section.file_size.saturating_sub(into) as usize;
    let take = len.min(backed).min(data.len().saturating_sub(start));
    (take > 0).then(|| &data[start..start + take])
}

fn expand_ascii_start(slice: &[u8], pos: usize) -> usize {
    let mut i = pos;
    let limit = pos.saturating_sub(64);
    while i > limit && (0x20..0x7f).contains(&slice[i - 1]) {
        i -= 1;
    }
    i
}

fn read_ascii_preview(slice: &[u8]) -> String {
    let len = slice
        .iter()
        .take(80)
        .take_while(|&&b| (0x20..0x7f).contains(&b))
        .count();
    String::from_utf8_lossy(&slice[..len]).into_owned()
}

fn expand_utf16_start(slice: &[u8], pos: usize) -> usize {
    let mut i = pos;
    let limit = pos.saturating_sub(128);
    while i >= limit + 2 {
        let ch = u16::from_le_bytes([slice[i - 2], slice[i - 1]]);
        if (0x20..0x7f).contains(&ch) {
            i -= 2;
        } else {
            break;
        }
    }
    i
}

fn read_utf16_preview(slice: &[u8]) -> String {
    let mut out = String::new();
    for pair in slice.as_chunks::<2>().0.iter().take(80) {
        let ch = u16::from_le_bytes([pair[0], pair[1]]);
        if ch == 0 || !(0x20..0x7f).contains(&ch) {
            break;
        }
        out.push(ch as u8 as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_ascii_and_utf16_strings() {
        let ascii = b"\0hello world\0";
        assert_eq!(expand_ascii_start(ascii, 7), 1);
        assert_eq!(read_ascii_preview(&ascii[1..]), "hello world");

        let utf16: Vec<u8> = "GameInput\0"
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(expand_utf16_start(&utf16, 8), 0);
        assert_eq!(read_utf16_preview(&utf16), "GameInput");
    }
}
