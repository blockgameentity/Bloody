//! The console's own pipeline descriptions: what device methods `0x1c8`
//! and `0x218` take.
//!
//! Both are called `(this, description, iid, out)` with `description` a table
//! of 16 `u64` words: word 0 is not a pair, and from word 1 on each pair is
//! `(pointer, length)`. A run reports the pairs it was given (`device.rs`,
//! `a pipeline description points at a block`); the blocks a run has reported
//! so far start with a 64-bit shader key (`0x4005cf00...`, the 16 hex digits a
//! run names a shader by) or with GFX10 code (`0xd5808d2e`, `110101` = VOP3),
//! not with `DXBC`.
//!
//! So this classifies every block by its own magic ([`Kind`]), and the one
//! shape it can act on today is a DXBC container: it is parsed with the same
//! [`victory_shader::Container`] every other path uses, its stage comes from
//! the `DXIL` part's program header, and it goes out through the same
//! [`super::hand_out`] as `create_compute`. Nothing here invents a second
//! parser or a second pipeline. A block of any other shape is named in the log
//! and the method keeps refusing, so a run shows what still has to be written
//! instead of making a pipeline out of bytes nobody has read.

use super::Bytecode;

/// Words in a description.
pub(super) const WORDS: usize = 16;

/// The most one block may be. A shader container is far under this, and a
/// title's stray word must not become an allocation.
const MAX_BLOCK: usize = 8 << 20;

/// What a block's first bytes say it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    /// `"DXBC"`: a shader container, the one shape this can build from.
    Container,
    /// `"XBCH"`: a zlib-packed native program (`victory_shader::native`).
    Native,
    /// A dword whose top bits are a GFX10 encoding (`gfx10::Encoding`).
    Gfx10,
    /// A 64-bit shader key and nothing else this module knows.
    Key,
    /// None of the above.
    Other,
}

/// One `(pointer, length)` pair of the description, and its first bytes.
#[derive(Debug)]
pub(super) struct Block {
    pub(super) at: usize,
    pub(super) len: usize,
    pub(super) head: [u8; 32],
    pub(super) kind: Kind,
}

/// What `head` starts with.
fn kind_of(head: &[u8]) -> Kind {
    match &head[0..4] {
        b"DXBC" => return Kind::Container,
        b"XBCH" | b"FSSM" => return Kind::Native,
        _ => {}
    }
    let word = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
    // gfx10/mod.rs: the top bits name the encoding, and a program starts at
    // its own offset 0.
    let gfx10 = match word >> 26 {
        0b110101 | 0b110011 | 0b110110 | 0b110111 | 0b111000 | 0b111010 | 0b111100
        | 0b111101 | 0b111110 => true,
        0b110010 | 0b110011 => true,
        _ => false,
    };
    if gfx10 {
        return Kind::Gfx10;
    }
    // A shader key: the 64-bit value a run names a shader by, whose low dword
    // reads `0x4005xxxx` in the keys reported so far.
    let key = u64::from_le_bytes(head[0..8].try_into().expect("8 bytes"));
    if key >> 40 == 0x40 && key >> 32 & 0xff == 0x05 {
        return Kind::Key;
    }
    Kind::Other
}

/// An `D3D12_INPUT_ELEMENT_DESC`: the console's per-attribute layout.
///
/// The struct is `(name, index, format, input_slot, aligned_byte_offset,
/// classification, step_rate, step_rate_present)`: a pointer to the semantic
/// name, two `u32`, then a byte offset, and four more words. It is the only
/// place the title states how its vertices are laid out, so it is what turns
/// "every location is four floats" from a guess into a reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Element {
    /// `DXGI_FORMAT`, the console's numbering.
    pub(super) format: u32,
    /// Bytes from the start of the vertex.
    pub(super) offset: u32,
    /// Which of the title's vertex buffers it comes from.
    pub(super) slot: u32,
}

const ELEMENT_WORDS: usize = 6;

/// The elements of `words` that read as `D3D12_INPUT_ELEMENT_DESC`s.
///
/// A pair whose first word is a pointer into the title's own image, followed
/// by a plausible `DXGI_FORMAT` (1..=189), a small slot, and an offset under
/// 4 KiB, is an element. Everything else is a shader block or a stray word, so
/// this refuses rather than inventing a layout: an empty answer means the
/// caller keeps the layout it had.
pub(super) fn elements(
    words: &[u64; WORDS],
    read: &dyn Fn(usize, &mut [u8]) -> bool,
) -> Vec<Element> {
    let mut out = Vec::new();
    for pair in words.get(1..).unwrap_or_default().chunks_exact(2) {
        let (at, count) = (pair[0] as usize, pair[1]);
        if at == 0 || count == 0 || count as usize > 64 {
            continue;
        }
        let bytes = count as usize * ELEMENT_WORDS * size_of::<u32>();
        if bytes > MAX_BLOCK {
            continue;
        }
        let mut raw = vec![0u8; bytes];
        if !read(at, &mut raw) {
            continue;
        }
        for element in raw.chunks_exact(ELEMENT_WORDS * size_of::<u32>()) {
            let word = |i: usize| {
                u32::from_le_bytes(element[i * 4..i * 4 + 4].try_into().expect("4 bytes"))
            };
            let (name, format, slot) = (word(0), word(2), word(3));
            let offset = word(4);
            // Reported before the pair is rejected, so a run can say what the
            // title's input layout actually looks like rather than only that it
            // did not parse. Measured on this title: the first pair's words are
            // `name=0x4005cf00 format=0 slot=524296 offset=1`, which is a 64-bit
            // shader key and its length, not an element -- see the note on
            // [`elements`].
            tracing::debug!(
                name = format_args!("{name:#x}"),
                format,
                slot,
                offset,
                ok = name != 0 && (1..=189).contains(&format) && slot <= 3 && offset < 4096,
                "a candidate input element"
            );
            if name == 0 || !(1..=189).contains(&format) || slot > 3 || offset >= 4096 {
                break;
            }
            out.push(Element {
                format,
                offset,
                slot,
            });
        }
    }
    out
}

/// Every `(pointer, length)` pair of a description, in order.
///
/// `read` is the host's fault-free reader: neither pointer is known to be
/// mapped, so a pair that cannot be read is skipped rather than faulted on.
pub(super) fn blocks(words: &[u64; WORDS], read: &dyn Fn(usize, &mut [u8]) -> bool) -> Vec<Block> {
    let mut out = Vec::new();
    for pair in words.get(1..).unwrap_or_default().chunks_exact(2) {
        let (at, len) = (pair[0] as usize, pair[1] as usize);
        if at == 0 || len == 0 || len > MAX_BLOCK {
            continue;
        }
        let mut head = [0u8; 32];
        let shown = len.min(head.len());
        if !read(at, &mut head[..shown]) {
            continue;
        }
        let kind = kind_of(&head);
        out.push(Block { at, len, head, kind });
    }
    out
}

/// The stage a container's `DXIL` part names, or `None` where it names none
/// this build has a stage for (`dxil.rs`, `ShaderKind::from_raw`).
///
/// Zero-allocation scan of the DXBC part table: avoids `Container::parse`'s
/// `Vec<Part>` allocation across ~18,664 archived containers at boot.
pub(super) fn stage(container: &[u8]) -> Option<&'static str> {
    if container.get(0..4)? != b"DXBC" {
        return None;
    }
    let u32_at = |o: usize| Some(u32::from_le_bytes(container.get(o..o + 4)?.try_into().ok()?));
    let count = u32_at(0x1c)? as usize;
    let mut accc_version = None;
    let mut dxil_version = None;
    for i in 0..count {
        let off = u32_at(0x20 + i.checked_mul(4)?)? as usize;
        let fourcc = container.get(off..off + 4)?;
        if fourcc == b"DXIL" {
            dxil_version = u32_at(off + 8);
            break;
        } else if fourcc == b"ACCC" && accc_version.is_none() {
            accc_version = u32_at(off + 8);
        }
    }
    let version = dxil_version.or(accc_version)?;
    // 0x00 program version: kind << 16 | major << 4 | minor.
    Some(match (version >> 16) as u16 {
        1 => "vertex",
        0 => "pixel",
        4 => "domain",
        3 => "hull",
        2 => "geometry",
        5 => "compute",
        13 => "mesh",
        14 => "amplification",
        _ => return None,
    })
}

/// The description's shader container, at the stage its own `DXIL` part names.
///
/// `None` when no block is such a container; the caller logs every block's
/// [`Kind`] and keeps refusing, as the method did before.
pub(super) fn container(
    blocks: &[Block],
    read: &dyn Fn(usize, &mut [u8]) -> bool,
) -> Option<(&'static str, Bytecode)> {
    for block in blocks {
        if block.kind != Kind::Container {
            continue;
        }
        let mut bytes = vec![0u8; block.len];
        if !read(block.at, &mut bytes) {
            continue;
        }
        if let Some(stage) = stage(&bytes) {
            return Some((
                stage,
                Bytecode {
                    code: block.at as *const u8,
                    size: block.len,
                },
            ));
        }
    }
    None
}

fn dump_config() -> Option<&'static (std::path::PathBuf, u32)> {
    static CFG: std::sync::OnceLock<Option<(std::path::PathBuf, u32)>> = std::sync::OnceLock::new();
    CFG.get_or_init(|| {
        let dir = std::env::var_os("VICTORY_DESCRIPTION_DUMP")?;
        let most: u32 = std::env::var("VICTORY_DESCRIPTION_DUMP_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64);
        Some((std::path::PathBuf::from(dir), most))
    })
    .as_ref()
}

pub(super) fn dumping() -> bool {
    dump_config().is_some()
}

/// `VICTORY_DESCRIPTION_DUMP=<dir>`: the first 64 descriptions' blocks (every
/// description, the archive-built ones too) as
/// files, `<call>-<block>-<kind>.bin`, and the first 64 words as `<call>-desc.bin`. The
/// bytes a parser for this shape has to be written against.
pub(super) fn dump(
    call: u32,
    desc: usize,
    blocks: &[Block],
    read: &dyn Fn(usize, &mut [u8]) -> bool,
) {
    let Some((dir, most)) = dump_config() else {
        return;
    };
    if call > *most {
        return;
    }
    let _ = std::fs::create_dir_all(dir);
    let mut raw = [0u8; 64 * 8];
    if read(desc, &mut raw) {
        let _ = std::fs::write(dir.join(format!("{call:03}-desc.bin")), raw);
    }
    for (i, block) in blocks.iter().enumerate() {
        let mut bytes = vec![0u8; block.len];
        if read(block.at, &mut bytes) {
            let name = format!("{call:03}-{i}-{:?}.bin", block.kind);
            let _ = std::fs::write(dir.join(name), bytes);
        }
    }
}

/// The containers of the native programs a description's blocks hold, by
/// stage, from the title's shader archive ([`super::native_index`]): what a
/// description with no container of its own is built from. Each block long
/// enough to be code is looked up by its program header; a stage found twice
/// keeps the first.
pub(super) fn archived(blocks: &[Block]) -> Vec<(&'static str, &'static [u8])> {
    static STAGE_BY_PTR: std::sync::OnceLock<
        parking_lot::Mutex<rustc_hash::FxHashMap<usize, Option<&'static str>>>,
    > = std::sync::OnceLock::new();
    let mut out: Vec<(&'static str, &'static [u8])> = Vec::new();
    for block in blocks.iter().filter(|b| b.len >= 64) {
        let Some(container) =
            super::native_index::container_for(&block.head[..super::native_index::HEADER])
        else {
            continue;
        };
        let ptr = container.as_ptr() as usize;
        let map = STAGE_BY_PTR.get_or_init(|| parking_lot::Mutex::new(Default::default()));
        let found_stage = if let Some(&cached) = map.lock().get(&ptr) {
            cached
        } else {
            let computed = stage(container);
            map.lock().insert(ptr, computed);
            computed
        };
        let Some(stage) = found_stage else {
            continue;
        };
        if !out.iter().any(|(s, _)| *s == stage) {
            out.push((stage, container));
        }
    }
    out
}

/// Byte offset of the end of the fixed render-state register section inside a
/// `0x4005d8xx` graphics-state block, read from the `u16` at byte 40.
///
/// Measured across all 5,680 `0x4005d8xx` blocks in the title's PSO cache:
/// - vertex-shader PSOs (`word[1] == 4`, `0x4005d800/08/10`): `0x11c` (284),
///   putting `DB_DEPTH_CONTROL` at 184 and `CB_BLEND0..7_CONTROL` at 208..240;
/// - mesh-shader PSOs (`word[1] == 6`, `0x4005d800`, 3,153 of 5,680 blocks):
///   `0x170` (368, +84 bytes), putting `DB_DEPTH_CONTROL` at 268 and
///   `CB_BLEND0..7_CONTROL` at 292..324.
///
/// Every register in the fixed render-state section sits at a constant negative
/// offset from `tail_end` (`-100` for `DB_DEPTH_CONTROL`, `-76` for
/// `CB_BLEND0_CONTROL`). Hardcoding 184/208 read `0x0000_0001` from mesh-shader
/// blocks, which disabled depth test/write and set `stencil_test=true` with
/// `front.compare_op=NEVER`, rejecting 100% of depth-prepass and GBuffer
/// fragments.
fn graphics_state_end<'a>(
    blocks: &'a [Block],
    read: &dyn Fn(usize, &mut [u8]) -> bool,
) -> Option<(&'a Block, usize)> {
    const TAIL_END_OFFSET: usize = 40;
    const MIN_TAIL_END: usize = 120;
    let block = blocks.iter().find(|b| {
        b.len >= TAIL_END_OFFSET + 4
            && u32::from_le_bytes([b.head[0], b.head[1], b.head[2], b.head[3]]) >> 8 == 0x40_05d8
    })?;
    let mut raw = [0u8; 2];
    if !read(block.at + TAIL_END_OFFSET, &mut raw) {
        return None;
    }
    let tail_end = u16::from_le_bytes(raw) as usize;
    if tail_end < MIN_TAIL_END || tail_end % 4 != 0 || tail_end > block.len {
        return None;
    }
    Some((block, tail_end))
}

/// Target 0's `CB_BLEND0_CONTROL` from a description's graphics-state block:
/// at `tail_end - 76` (byte 208 for vertex PSOs, byte 292 for mesh PSOs),
/// verified across all 5,680 blocks in the title's PSO cache (`DISABLE_ROP3`
/// bit 31 set in 100% of blocks).
pub(super) fn blend(blocks: &[Block], read: &dyn Fn(usize, &mut [u8]) -> bool) -> Option<u32> {
    let (block, tail_end) = graphics_state_end(blocks, read)?;
    let mut word = [0u8; 4];
    if !read(block.at + tail_end - 76, &mut word) {
        return None;
    }
    let control = u32::from_le_bytes(word);
    (control >> 31 == 1).then_some(control)
}

/// `DB_DEPTH_CONTROL`, `DB_STENCIL_CONTROL` and `DB_STENCILREFMASK` from the
/// same graphics-state block as [`blend`], at `tail_end - 100..tail_end - 88`
/// (bytes 184..196 for vertex PSOs, bytes 268..280 for mesh PSOs).
///
/// Rejects words with unused bits 24..29 set, as well as the impossible
/// shifted-offset signature (`stencil_test=true`, `depth_test=false`,
/// `front.compare_op=NEVER`, e.g. `0x0000_0001`).
pub(super) fn depth_stencil(blocks: &[Block], read: &dyn Fn(usize, &mut [u8]) -> bool) -> Option<[u32; 3]> {
    let (block, tail_end) = graphics_state_end(blocks, read)?;
    let mut bytes = [0u8; 12];
    if !read(block.at + tail_end - 100, &mut bytes) {
        return None;
    }
    let word = |i: usize| u32::from_le_bytes([bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2], bytes[i * 4 + 3]]);
    let words = [word(0), word(1), word(2)];
    if words[0] & 0x3f00_0000 != 0 {
        return None;
    }
    let bogus_stencil_never = (words[0] & 0x03 == 1) && ((words[0] >> 8) & 7 == 0);
    (!bogus_stencil_never).then_some(words)
}

/// Targets 1..7's `CB_BLENDn_CONTROL` from the same block as [`blend`], at
/// `tail_end - 72..tail_end - 44` (bytes 212..240 for vertex PSOs, bytes
/// 296..324 for mesh PSOs). Requires `DISABLE_ROP3` (bit 31) on every slot so
/// a shifted or unknown layout never emits garbage blend equations.
pub(super) fn blend_rest(blocks: &[Block], read: &dyn Fn(usize, &mut [u8]) -> bool) -> std::sync::Arc<[u32]> {
    let Some((block, tail_end)) = graphics_state_end(blocks, read) else {
        return std::sync::Arc::default();
    };
    let mut bytes = [0u8; 28];
    if !read(block.at + tail_end - 72, &mut bytes) {
        return std::sync::Arc::default();
    }
    let words: std::sync::Arc<[u32]> = bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    if words.iter().all(|w| w >> 31 == 1) {
        words
    } else {
        std::sync::Arc::default()
    }
}

/// Every word of the graphics-state block (the one [`blend`] reads) and its
/// `tail_end` in bytes: what the colour write mask is read from ([`masks`]).
/// The block is a few hundred bytes; one longer than 4 KiB is not read.
pub(super) fn state_words(blocks: &[Block], read: &dyn Fn(usize, &mut [u8]) -> bool) -> Option<(Vec<u32>, usize)> {
    let (block, tail_end) = graphics_state_end(blocks, read)?;
    if block.len > 4096 {
        return None;
    }
    let mut bytes = vec![0u8; block.len / 4 * 4];
    if !read(block.at, &mut bytes) {
        return None;
    }
    let words = bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
    Some((words, tail_end))
}

/// The colour write mask (`CB_TARGET_MASK`) of an archive-built pipeline.
#[path = "description_masks.rs"]
pub(super) mod masks;

#[cfg(test)]
#[path = "description_tests.rs"]
mod tests;
