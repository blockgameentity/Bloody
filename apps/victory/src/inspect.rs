use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use victory_pe::implib::ImportLibrary;
use victory_pe::{ImageInfo, layout};

/// `--disasm`: the bytes at an RVA, as hex and with the file position they
/// came from.
///
/// The conversion is the section table's, never arithmetic done outside this
/// program: an RVA is inside a section whose file offset the image records, and
/// a hand-computed `rva - 0x1000 + 0x400` is right only for `.text` and only
/// if nothing else was misread. Half a day of this project's bring-up was spent
/// on addresses that were one digit short.
/// The `.pdata` entry covering `rva`: `(begin, end, unwind)`.
///
/// `.pdata` is what the title's own unwinder uses to decide where a function
/// starts, and it is sorted by begin rva, so a question about a code address
/// has an exact answer — the function's bounds — instead of whatever the bytes
/// before it happened to decode as. Slicing at a guessed offset is how a
/// disassembly comes out one instruction off and reads as nonsense.
fn function_of(data: &[u8], info: &ImageInfo, rva: u32) -> Option<(u32, u32, u32)> {
    let section = info.sections.iter().find(|s| s.name.trim_end_matches('\0') == ".pdata")?;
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

fn disasm(file: &Path, data: &[u8], info: &ImageInfo, spec: &str) -> Result<()> {
    let (rva_text, len_text) = match spec.split_once(':') {
        Some((rva, len)) => (rva, len),
        None => (spec, "64"),
    };
    let parse = |text: &str| -> Result<u32> {
        let text = text.trim_start_matches("0x");
        u32::from_str_radix(text, 16).with_context(|| format!("not a hex rva: {text}"))
    };
    let rva = parse(rva_text)?;
    let len: u32 = len_text
        .trim_start_matches("0x")
        .parse::<u32>()
        .or_else(|_| u32::from_str_radix(len_text, 16))
        .with_context(|| format!("not a length: {len_text}"))?;
    let section = info
        .sections
        .iter()
        .find(|s| rva >= s.rva && rva < s.rva + s.virtual_size.max(s.file_size))
        .with_context(|| format!("rva {rva:#x} is in no section"))?;
    let into = rva - section.rva;
    let start = section.file_offset as usize + into as usize;
    let backed = section.file_size.saturating_sub(into) as usize;
    let take = (len as usize).min(backed).min(data.len().saturating_sub(start));
    println!(
        "disasm         rva {rva:#x}  va {:#x}  {}  file {start:#x}  {take} of {len} bytes",
        info.image_base + rva as u64,
        section.name.trim_end_matches('\0'),
    );
    match function_of(data, info, rva) {
        Some((begin, end, unwind)) => println!(
            "               in function {begin:#x}..{end:#x} (+{:#x}), unwind info {unwind:#x}",
            rva - begin
        ),
        None => println!("               (no .pdata entry covers this rva)"),
    }
    if take == 0 {
        println!("               (nothing of this range is in the file)");
        return Ok(());
    }
    let bytes = &data[start..start + take];
    for (index, chunk) in bytes.chunks(16).enumerate() {
        let at = rva + (index * 16) as u32;
        let hex: Vec<String> = chunk.iter().map(|b| format!("{b:02x}")).collect();
        println!("  {at:#010x}  {}", hex.join(" "));
    }
    // Where a branch at this rva goes, in the same units as the input.
    //
    // `e9`/`e8` + rel32 is most of what a thunk is, and following it by hand
    // means adding a signed displacement to an address that is sometimes an
    // RVA and sometimes a VA. That is a sum done wrong repeatedly in this
    // project's bring-up, always in the same way: two bases mixed, and an
    // address outside the image that silently disassembles to nothing.
    if let Some(target) = branch_target(bytes, rva) {
        println!("               branches to rva {target:#x}  va {:#x}", info.image_base + target as u64);
    }
    Ok(())
}

/// The target of a `jmp`/`call rel32` at the start of `bytes`, as an RVA.
fn branch_target(bytes: &[u8], rva: u32) -> Option<u32> {
    // e9 = jmp rel32, e8 = call rel32, eb = jmp rel8, 0f 8x = jcc rel32.
    let (opcode_len, disp_len) = match bytes.first()? {
        0xe9 | 0xe8 => (1usize, 4usize),
        0xeb => (1, 1),
        0x0f if bytes.get(1)? & 0xf0 == 0x80 => (2, 4),
        0x74 | 0x75 | 0x7c | 0x7d | 0x7e | 0x7f | 0x72 | 0x73 => (1, 1),
        _ => return None,
    };
    let disp = bytes.get(opcode_len..opcode_len + disp_len)?;
    let offset = match disp_len {
        1 => i64::from(disp[0] as i8),
        _ => i64::from(i32::from_le_bytes([disp[0], disp[1], disp[2], disp[3]])),
    };
    let next = i64::from(rva) + (opcode_len + disp_len) as i64;
    u32::try_from(next + offset).ok()
}

pub fn run(file: &Path, list_imports: bool, list_exports: bool, disasm_at: Option<&str>) -> Result<()> {
    let data = std::fs::read(file).with_context(|| format!("reading {}", file.display()))?;
    let info = ImageInfo::parse(&data).with_context(|| format!("parsing {}", file.display()))?;

    if let Some(spec) = disasm_at {
        return disasm(file, &data, &info, spec);
    }
    println!("file           {}", file.display());
    println!("file size      {} bytes", data.len());
    println!("blake3         {}", blake3::hash(&data).to_hex());
    if let Some(cv) = &info.codeview {
        println!("pdb            {}  (key {})", cv.pdb_path, cv.symbol_key());
    }
    println!(
        "kind           {}",
        if info.is_dll() { "dll" } else { "exe" }
    );
    println!(
        "subsystem      {} ({})",
        info.subsystem,
        info.subsystem_name()
    );
    println!(
        "image base     {:#x}  size {:#x}",
        info.image_base, info.size_of_image
    );
    println!("entry rva      {:#x}", info.entry_rva);
    println!(
        "stack          reserve {:#x} commit {:#x}",
        info.stack_reserve, info.stack_commit
    );
    println!(
        "dll flags      {:#06x}{}",
        info.dll_characteristics,
        dll_flags(info.dll_characteristics)
    );
    println!(
        "relocations    {}   exception table {}   load config {}",
        yes(info.has_relocations),
        yes(info.has_exception_table),
        yes(info.has_load_config)
    );
    if let Some(tls) = &info.tls {
        println!("tls            {} callback(s)", tls.callback_rvas.len());
    }

    println!("\nsections");
    for s in &info.sections {
        println!(
            "  {:<8} rva {:#010x} vsize {:#010x} raw {:#010x} flags {:#010x}",
            s.name.trim_end_matches('\0'),
            s.rva,
            s.virtual_size,
            s.file_size,
            s.characteristics
        );
    }

    println!(
        "\nimports        {} functions from {} DLLs",
        info.import_count(),
        info.imports.len()
    );
    for m in &info.imports {
        println!("  {:<48} {:>5}", m.dll, m.entries.len());
        if list_imports {
            for e in &m.entries {
                println!("      {}", e.symbol);
            }
        }
    }
    if !info.delay_imports.is_empty() {
        println!("\ndelay-load imports");
        for m in &info.delay_imports {
            println!("  {:<48} {:>5}", m.dll, m.entries.len());
            if list_imports {
                for e in &m.entries {
                    println!("      {}", e.symbol);
                }
            }
        }
    }

    println!("\nexports        {}", info.exports.len());
    if list_exports {
        for e in &info.exports {
            let name = e.name.as_deref().unwrap_or("(by ordinal)");
            match (&e.rva, &e.forward) {
                (_, Some(fwd)) => println!("  {:>5}  {name} -> {fwd}", e.ordinal),
                (Some(rva), _) => println!("  {:>5}  {name}  {rva:#x}", e.ordinal),
                _ => println!("  {:>5}  {name}", e.ordinal),
            }
        }
    }
    Ok(())
}

pub fn lib_exports(lib: &Path, list: bool) -> Result<()> {
    let data = std::fs::read(lib).with_context(|| format!("reading {}", lib.display()))?;
    let parsed =
        ImportLibrary::parse(&data).with_context(|| format!("parsing {}", lib.display()))?;
    let mut by_dll: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for i in &parsed.imports {
        by_dll
            .entry(i.dll.to_ascii_lowercase())
            .or_default()
            .push(i.export.to_string());
    }
    println!(
        "{} exports from {} DLLs ({} other members)",
        parsed.imports.len(),
        by_dll.len(),
        parsed.other_members
    );
    for (dll, names) in &by_dll {
        println!("{dll:<60} {:>5}", names.len());
        if list {
            for n in names {
                println!("    {n}");
            }
        }
    }
    Ok(())
}

fn yes(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

fn dll_flags(v: u16) -> String {
    use layout::dll_flags::*;
    let names = [
        (HIGH_ENTROPY_VA, "high-entropy-va"),
        (DYNAMIC_BASE, "dynamic-base"),
        (FORCE_INTEGRITY, "force-integrity"),
        (NX_COMPAT, "nx"),
        (APPCONTAINER, "appcontainer"),
        (GUARD_CF, "cfg"),
    ];
    let set: Vec<_> = names
        .iter()
        .filter(|(f, _)| v & f != 0)
        .map(|(_, n)| *n)
        .collect();
    if set.is_empty() {
        String::new()
    } else {
        format!("  ({})", set.join(", "))
    }
}
