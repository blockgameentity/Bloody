//! `victory replay --inspect --cb S:C[:VOFF[:W,W,...]]`: a command's constant buffer, read from
//! the captured bytes with no device. The command's root parameters are the ring slice its last
//! bind named (dynamic or descriptor offset); slot 0 of that slice is the title's root table (the
//! address a shader reaches through user data, `s[8:9]` in the AlphaPrepass pixel shaders); the
//! buffer descriptor (V#) at `table + VOFF` gives the constant buffer's base and size; the words
//! asked for are read from the captured title memory at `base + W`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use victory_vulkan::capture::{CmdRec, Opened};

type Open = Opened<std::io::BufReader<std::fs::File>>;

/// Parses `S:C[:VOFF[:W,W,...]]` (numbers decimal or `0x` hex). Defaults: VOFF 0x600, words 0x72c.
pub fn parse(text: &str) -> Result<(usize, usize, usize, u64, Vec<u64>), String> {
    let num = |s: &str| -> Result<u64, String> {
        let s = s.trim();
        let r = if let Some(h) = s.strip_prefix("0x") { u64::from_str_radix(h, 16) } else { s.parse() };
        r.map_err(|e| format!("--cb {text:?}: {s:?}: {e}"))
    };
    let parts: Vec<&str> = text.split(':').collect();
    if parts.len() < 2 || parts.len() > 4 {
        return Err(format!("--cb {text:?}: expected SUBMISSION:COMMAND[:VSHARP_OFFSET[:WORD,WORD...]]"));
    }
    // `sN+VOFF` reads the table from ring slot N (default slot 0).
    let (slot, voff) = match parts.get(2) {
        Some(v) => match v.strip_prefix('s').and_then(|r| r.split_once('+')) {
            Some((n, o)) => (num(n)? as usize, num(o)?),
            None => (0, num(v)?),
        },
        None => (0, 0x600),
    };
    if slot >= 8 {
        return Err(format!("--cb {text:?}: slot {slot} is past the 8 printed"));
    }
    let words = match parts.get(3) {
        Some(w) => w.split(',').map(num).collect::<Result<Vec<_>, _>>()?,
        None => vec![0x72c],
    };
    Ok((num(parts[0])? as usize, num(parts[1])? as usize, slot, voff, words))
}

/// The ring byte offset the command's root parameters come from: the last graphics (or compute,
/// for a dispatch) dynamic or descriptor offset before it in the same submission.
pub fn slice_of(sub: &[CmdRec], cmd: usize) -> Option<u64> {
    let compute = matches!(sub.get(cmd)?, CmdRec::Dispatch { .. } | CmdRec::DispatchIndirect { .. });
    sub[..cmd].iter().rev().find_map(|r| match r {
        CmdRec::BindDescriptorSets { compute: c, dynamic_offsets, .. } if *c == compute && !dynamic_offsets.is_empty() => {
            dynamic_offsets.first().map(|o| u64::from(*o))
        }
        CmdRec::SetDescriptorOffsets { compute: c, offsets, .. } if *c == compute && !offsets.is_empty() => offsets.first().copied(),
        _ => None,
    })
}

/// The emulator's view record tag (`descriptor.rs` `VIEW_TAG`): such a slot carries the stamped
/// size at +12 and device address at +16 (`list::stamp_cas::write_size_addr`).
pub const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// `(base, size, kind)` of a 32-byte descriptor slot: a stamped view record or a raw V#.
pub fn descriptor(v: &[u32]) -> (u64, u32, &'static str) {
    if v[0] == VIEW_TAG && v.len() >= 6 {
        (u64::from(v[4]) | (u64::from(v[5]) << 32), v[3], "stamped view record")
    } else {
        let (b, n) = vsharp([v[0], v[1], v[2], v[3]]);
        (b, n, "raw V#")
    }
}

/// Base address and size of a GFX10 buffer descriptor (V#): 48-bit base, dword 2 = size in bytes.
pub fn vsharp(words: [u32; 4]) -> (u64, u32) {
    (u64::from(words[0]) | (u64::from(words[1] & 0xffff) << 32), words[2])
}

struct Mem<'a> {
    open: &'a mut Open,
    cache: HashMap<String, Vec<u8>>,
}

impl Mem<'_> {
    /// `n` bytes of captured title memory at `addr`, or why not.
    fn read(&mut self, addr: u64, n: usize) -> Result<Vec<u8>, String> {
        let m = self
            .open
            .meta
            .memory
            .iter()
            .find_map(|m| {
                let inside = |b: u64| addr >= b && addr + n as u64 <= b + m.len;
                if inside(m.base) {
                    Some((m.clone(), addr - m.base))
                } else {
                    m.device_address.filter(|d| inside(*d)).map(|d| (m.clone(), addr - d))
                }
            })
            .ok_or_else(|| format!("{addr:#x}+{n:#x} lies in no captured range (title or device address)"))?;
        let (m, at) = m;
        if !self.cache.contains_key(&m.section) {
            let bytes = self.open.blob(&m.section).map_err(|e| e.to_string())?;
            self.cache.insert(m.section.clone(), bytes);
        }
        let at = at as usize;
        Ok(self.cache[&m.section][at..at + n].to_vec())
    }

    /// `n` bytes of the parameter ring at byte `offset`.
    fn ring(&mut self, offset: u64, n: usize) -> Result<Vec<u8>, String> {
        let r = self
            .open
            .meta
            .ring
            .iter()
            .find(|r| offset >= r.offset && offset + n as u64 <= r.offset + r.len)
            .cloned()
            .ok_or_else(|| format!("ring {offset:#x}+{n:#x} was not captured"))?;
        if !self.cache.contains_key(&r.section) {
            let bytes = self.open.blob(&r.section).map_err(|e| e.to_string())?;
            self.cache.insert(r.section.clone(), bytes);
        }
        let at = (offset - r.offset) as usize;
        Ok(self.cache[&r.section][at..at + n].to_vec())
    }
}

fn u32s(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The report for `--cb`.
pub fn report(path: &Path, spec: &str) -> Result<String, String> {
    let (si, ci, slot, voff, words) = parse(spec)?;
    let mut open = super::open(path)?;
    let sub = open.submissions.get(si).cloned().ok_or_else(|| format!("no submission {si}"))?;
    let rec = sub.get(ci).ok_or_else(|| format!("submission {si} has no command {ci}"))?;
    let mut s = format!("cb of submission {si} command {ci} ({})\n", rec.name());
    let slice = slice_of(&sub, ci).ok_or("no dynamic or descriptor offset is bound before it in its submission")?;
    let mut mem = Mem { open: &mut open, cache: HashMap::new() };
    let slots: Vec<u64> = mem.ring(slice, 64)?.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap_or_default())).collect();
    let _ = writeln!(s, "  ring slice at {slice:#x}: slots 0..8 = {:x?}", slots);
    let table = slots[slot];
    let _ = writeln!(s, "  table (slot {slot}) {table:#x}; descriptor at +{voff:#x}");
    let v = match mem.read(table + voff, 32) {
        Ok(b) => u32s(&b),
        Err(e) => return Ok(format!("{s}  V#: {e}\n")),
    };
    let (base, size, what) = descriptor(&v);
    let _ = writeln!(s, "  descriptor {:08x?}: {what}, base {base:#x}, {size:#x} bytes", v);
    for w in words {
        let past = if w + 4 > u64::from(size) { " (past the V# size: a buffer load reads 0)" } else { "" };
        match mem.read(base + w, 4) {
            Ok(b) => {
                let x = u32s(&b)[0];
                let _ = writeln!(s, "  word +{w:#x} = {x} ({x:#x}, as f32 {}){past}", f32::from_bits(x));
            }
            Err(e) => {
                let _ = writeln!(s, "  word +{w:#x}: {e}{past}");
            }
        }
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cb_spec_parses_with_defaults() {
        let _serial = crate::test_serial::lock();
        assert_eq!(parse("189:42"), Ok((189, 42, 0, 0x600, vec![0x72c])));
        assert_eq!(parse("1:2:0x80:0x4b0,12"), Ok((1, 2, 0, 0x80, vec![0x4b0, 12])));
        assert_eq!(parse("1:2:s1+0:0"), Ok((1, 2, 1, 0, vec![0])));
        assert!(parse("1:2:s9+0").is_err());
        assert!(parse("1").is_err() && parse("1:x").is_err());
    }

    #[test]
    fn a_draw_takes_the_last_graphics_offset_before_it() {
        let _serial = crate::test_serial::lock();
        let bind = |compute, o: u32| CmdRec::BindDescriptorSets { compute, layout: 1, first_set: 0, sets: vec![9], dynamic_offsets: vec![o] };
        let sub = vec![
            bind(false, 0x400),
            bind(true, 0x800),
            CmdRec::Dispatch { x: 1, y: 1, z: 1 },
            bind(false, 0xc00),
            CmdRec::DrawMeshTasks { x: 1, y: 1, z: 1 },
        ];
        assert_eq!(slice_of(&sub, 4), Some(0xc00));
        assert_eq!(slice_of(&sub, 2), Some(0x800), "a dispatch takes the compute one");
        assert_eq!(slice_of(&sub, 0), None);
    }

    #[test]
    fn a_stamped_record_gives_its_stamped_address() {
        let _serial = crate::test_serial::lock();
        let v = [VIEW_TAG, 0xfad4_a200, 0x8000_1700, 0x7fc, 0x5201_9000, 0x5, 0, 0];
        assert_eq!(descriptor(&v), (0x5_5201_9000, 0x7fc, "stamped view record"));
        assert_eq!(descriptor(&[0x1234_5000, 0x12, 0x800, 0, 0, 0]).0, 0x12_1234_5000);
    }

    #[test]
    fn a_vsharp_gives_base_and_size() {
        let _serial = crate::test_serial::lock();
        assert_eq!(vsharp([0x1234_5000, 0x0008_0012, 0x800, 0]), (0x12_1234_5000, 0x800));
    }
}
