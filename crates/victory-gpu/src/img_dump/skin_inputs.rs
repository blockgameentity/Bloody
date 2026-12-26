//! What a ped skinning dispatch reads, saved twice: as title memory held it when the dispatch was
//! recorded, and as the GPU had it right after running it. With both, "the title computed this bone"
//! and "something wrote over it on the way" are told apart, and the dispatch can be replayed offline.
//!
//! Part of `VICTORY_DRAW_COVERAGE=1` + `VICTORY_SKIN_ALLOC=1`, for the programs of `VICTORY_SKIN_INPUTS=<hash,...>`
//! (first eight digits; default `043bea6c`, the ped head). Files: `at-<s>/skin/f<frame>-<order>-<address>-<program>.in`,
//! a run of parts: name (16 bytes, zero padded), title address (u64), length (u64), the GPU's bytes, the
//! CPU's bytes. Names: `t0`/`t1` the root tables, `cb` the job constants, `heap.*` a resource-heap slot,
//! `palette`, `remap`, `mesh`, `t0+<off>` and `t1+<off>` the other views, from their first byte.
//! `gpu.<off>` parts hold only the stamped GPU view at the selected head offset.
//! Their CPU halves are zero padding.

use crate::skin_alloc::Writer;

#[path = "skin_stamped.rs"]
mod stamped;
#[path = "face_graph.rs"]
mod graph;
pub(super) use graph::capture as graph_capture;

/// A part this large shows every head's whole input; nothing here is larger but the mesh pool.
const VIEW_BYTES: u64 = 64 << 10;
const MESH_BYTES: u64 = 512 << 10;
const BONES: u64 = 1024;

#[derive(Clone)]
pub(super) struct Part {
    name: String,
    address: u64,
    cpu: Vec<u8>,
    /// Where its pieces land behind the sample's other bytes.
    pub at: u64,
    /// `(buffer, offset in it, length)`: scattered pages are several.
    pub pieces: Vec<(u64, u64, u64)>,
}

impl Part {
    pub fn len(&self) -> u64 {
        if self.cpu.is_empty() { self.pieces.iter().map(|p| p.2).sum() } else { self.cpu.len() as u64 }
    }
}

fn wanted(hash: &str) -> bool {
    static SET: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    SET.get_or_init(|| {
        let list = std::env::var("VICTORY_SKIN_INPUTS").unwrap_or_else(|_| "043bea6c".into());
        list.split(',').map(|h| h.trim().chars().take(8).collect::<String>().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect()
    })
    .iter()
    .any(|h| hash.starts_with(h.as_str()))
}

/// Title memory at `address`, as far as it is readable and the GPU can copy it, up to `len` bytes.
fn part(name: impl Into<String>, address: u64, len: u64) -> Option<Part> {
    let address = address & !3;
    let (mut pieces, mut got) = (Vec::new(), 0);
    while got < len && pieces.len() < 64 {
        let Some((buffer, offset, room)) = crate::resource::device_span(address + got) else { break };
        let take = room.min(len - got) & !3;
        if take == 0 {
            break;
        }
        pieces.push((buffer, offset, take));
        got += take;
    }
    let mut cpu = vec![0u8; got as usize];
    (got > 0 && crate::host_os::read_own_memory(address, &mut cpu)).then(|| Part { name: name.into(), address, cpu, at: 0, pieces })
}

fn word(bytes: &[u8], i: usize) -> u64 {
    bytes.get(4 * i..4 * i + 4).map_or(0, |b| u64::from(u32::from_le_bytes(b.try_into().expect("four bytes"))))
}

/// The inputs of the dispatch `writer` describes; empty for a program not asked for.
pub(super) fn of(writer: &Writer) -> Vec<Part> {
    if !wanted(&writer.hash) {
        return Vec::new();
    }
    let [t0, t1, cbv] = writer.inputs;
    let host = |slot: u64| match crate::frame_dump::host_and_full(crate::descriptor::view(slot)) {
        (Some(at), full) => Some((at, full.unwrap_or(VIEW_BYTES))),
        _ => None,
    };
    let mut out = Vec::new();
    out.extend(part("t0", t0, 0x340));
    out.extend(part("t1", t1, 0x200));
    let Some(cb) = part("cb", cbv, 0x60) else { return out };
    let (palette, offset, mesh, remap) = (word(&cb.cpu, 10), word(&cb.cpu, 12), word(&cb.cpu, 16) & 0xffff, word(&cb.cpu, 17));
    out.push(cb);
    if let Some((at, full)) = host(t0 + 0x20) {
        out.extend(part("palette", at + palette * 48, (BONES * 48).min(full.saturating_sub(palette * 48))));
    }
    let heap = crate::list::heap_roots::start_addr();
    for (name, slot, skip, most) in [("remap", remap, offset * 2, 8 << 10), ("mesh", mesh, 0, MESH_BYTES)] {
        let record = heap + slot * 32;
        out.extend(part(format!("heap.{name}"), record, 32));
        if let Some((at, full)) = host(record) {
            out.extend(part(name, at + skip, full.saturating_sub(skip).min(most)));
        }
    }
    for (table, name, slots) in [(t0, "t0", &[0x0u64, 0xa0, 0xc0, 0x120][..]), (t1, "t1", &[0x0, 0x60, 0xa0, 0x120][..])] {
        for &slot in slots {
            if name == "t1" && matches!(slot, 0 | 0x60) && writer.hash == "043bea6c" {
                continue;
            }
            if let Some((at, full)) = host(table + slot) {
                out.extend(part(format!("{name}+{slot:x}"), at, full.min(VIEW_BYTES)));
            }
        }
    }
    if writer.hash == "043bea6c"
        && let Some(control) = out.iter().find(|p| p.name == "t1+120" && p.cpu.len() >= 16)
        && let Some(table) = out.iter().find(|p| p.name == "t1")
    {
        let Some((start, len)) = head_record(&control.cpu) else { return out };
        let selected = [0, 0x60].map(|slot| stamped::view(&table.cpu, slot, start, len));
        out.extend(selected.into_iter().flatten());
    }
    out
}

/// 043bea6c loads s[8:11] at PC 0xb0c. Both ping-pong buffers start their
/// reads at s8, with the position array another 28 bytes on (0xb9c..0xc44).
/// s9 and s10 are the normals offset and the entire record length.
fn head_record(control: &[u8]) -> Option<(u64, u64)> {
    let (start, pos_end, len, active) = (word(control, 0), word(control, 1), word(control, 2), word(control, 3));
    (active != 0 && pos_end >= 28 && len >= pos_end).then_some((start, len.min(96 << 10)))
}

/// Lays the parts out from `from` on; the end of the last.
pub(super) fn place(parts: &mut [Part], mut from: u64) -> u64 {
    for p in parts {
        p.at = from.next_multiple_of(16);
        from = p.at + p.len();
    }
    from
}

/// The file of `parts`, whose GPU bytes are in `all` from `base` on.
pub(super) fn file(parts: &[Part], all: &[u8], base: u64) -> Vec<u8> {
    let mut out = Vec::new();
    for p in parts {
        let mut name = [0u8; 16];
        for (to, from) in name.iter_mut().zip(p.name.bytes()) {
            *to = from;
        }
        out.extend(name);
        out.extend(p.address.to_le_bytes());
        out.extend(p.len().to_le_bytes());
        out.extend(&all[(base + p.at) as usize..(base + p.at + p.len()) as usize]);
        if p.cpu.is_empty() {
            out.resize(out.len() + p.len() as usize, 0);
        } else {
            out.extend(&p.cpu);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_varies_between_heads_of_the_same_size() {
        for start in [0u32, 0x13984, 0x2c328, 0x84978] {
            let b = [start, 0xd10c, 0x13984, 1].map(u32::to_le_bytes).concat();
            assert_eq!(head_record(&b), Some((u64::from(start), 0x13984)));
            assert_eq!(head_record(&b[..12]), None);
        }
        let invalid = [0u32, 0xd10c, 16, 1].map(u32::to_le_bytes).concat();
        assert_eq!(head_record(&invalid), None);
    }

    #[test]
    fn a_file_holds_what_the_gpu_and_the_cpu_had() {
        let part = |name: &str, cpu: &[u8]| Part { name: name.into(), address: 0x1000, cpu: cpu.to_vec(), at: 0, pieces: Vec::new() };
        let mut parts = vec![part("cb", &[1; 20]), part("palette", &[2; 4])];
        assert_eq!(place(&mut parts, 5), 52);
        assert_eq!((parts[0].at, parts[1].at), (16, 48));
        let mut all = vec![0u8; 80];
        all[8 + 16..8 + 36].fill(7);
        all[8 + 48..8 + 52].fill(9);
        let file = file(&parts, &all, 8);
        assert_eq!(file.len(), 2 * 32 + 2 * 20 + 2 * 4);
        assert_eq!((&file[..2], file[24], file[32], file[52]), (&b"cb"[..], 20, 7, 1));
        assert_eq!((&file[72..79], file[104], file[108]), (&b"palette"[..], 9, 2));
    }
}
