//! G16: what the **store width** of a `CS_Primary_GatherCopy`-shaped kernel costs when its UAV is host RAM
//! (imported, written over PCIe) versus VRAM.
//!
//! `eed314ce` copies one 6-byte record per lane (6 R8 loads, 6 one-byte stores at `6 * record + 0..5`; 8 lanes of a
//! row are consecutive records, rows are 16 records apart, 8x4 lanes per group, 8 groups per 16x16 tile). The
//! translated module already issues real 8-bit stores (`VICTORY_TYPED_STORE_NARROW`), so what is left on a
//! host-placed UAV is the *number of write transactions* a warp makes: a one-byte store of 32 lanes at stride 6
//! leaves a sector with a few scattered bytes, which cannot leave the GPU as one burst.
//!
//! Five stand-in kernels write the same bytes (same indices, same data, source always in VRAM) and differ only in
//! how the record leaves the lane:
//!
//! - `u8x6`   six 1-byte stores (what the translation does),
//! - `u32+u16` one dword and one halfword (a record starts at an even byte; 4-byte aligned for even records),
//! - `u16x3`  three halfwords,
//! - `row-dw` each 8-lane row exchanges its records through `subgroupShuffle` and writes its 48 bytes as 12 dwords,
//! - `u8x6/fold64` the translation's `u8x6` with two 32-lane groups per 64-thread workgroup (what
//!   `VICTORY_WG_FOLD_INDIRECT=eed314ce` does to the live kernel: more warps resident per SM).
//!
//! `scripts/gpu env VICTORY_GATES=G16 cargo nextest run -p victory-vulkan g16_byte_stores --no-capture`
//!
//! The verdict line reports ms per variant on host and VRAM, the host/VRAM ratio, and the speed-up over `u8x6` on
//! host. A fused emitter path (several R8 typed stores of consecutive indices -> wider stores) is worth building
//! only if `u32+u16` / `row-dw` beat `u8x6` on host by a wide margin; if all four match, the cost is not the
//! transaction count and the fix is placement only. Every variant is checked byte for byte against the source.
//! `VICTORY_G16_GROUPS` (default 11168, the live dispatch) scales the work.

use ash::vk;

use super::g14_host_vram::{Buf, copy_buf, time_dispatch};
use super::{glsl, opted_in, say};
use crate::device::Device;
use crate::pipeline::{Bound, Layout, Pipeline, write_compute_parameters};

pub(super) const GROUPS: u32 = 11_168;
/// Records per 16x16 tile and bytes per record, as in the title's atlas.
const TILE: u32 = 256;
pub(super) const REC: u64 = 6;
pub(super) const BYTES: u64 = 6 << 20;

/// The destination record of lane `l` of group `g`: group = (tile, 8x4 block of the tile), lane = (x, y) in the block.
pub(super) fn record(g: u32, l: u32) -> u32 {
    let (req, blk, lx, ly) = (g >> 3, g & 7, l & 7, l >> 3);
    req * TILE + ((blk >> 1) * 4 + ly) * 16 + (blk & 1) * 8 + lx
}

const HEAD: &str = "#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_shuffle : require
layout(local_size_x = 32) in;
layout(set = 0, binding = 0) readonly buffer Params { uint64_t slots[]; } params;
layout(buffer_reference, std430, buffer_reference_align = 1) buffer B8 { uint8_t b[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer B16 { uint16_t h[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer B32 { uint w[]; };
void main() {
  uint g = gl_WorkGroupID.x, l = gl_LocalInvocationID.x, lx = l & 7u, ly = l >> 3;
  uint rec = (g >> 3) * 256u + (((g & 7u) >> 1) * 4u + ly) * 16u + (g & 1u) * 8u + lx;
  uint64_t so = params.slots[0] + uint64_t(rec) * 6ul, d = params.slots[1] + uint64_t(rec) * 6ul;
  uint b0 = uint(B8(so).b[0]), b1 = uint(B8(so).b[1]), b2 = uint(B8(so).b[2]);
  uint b3 = uint(B8(so).b[3]), b4 = uint(B8(so).b[4]), b5 = uint(B8(so).b[5]);
  uint lo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24), hi = b4 | (b5 << 8);
";

pub(super) fn kernel(variant: &str) -> String {
    let body = match variant.trim_end_matches("/fold64") {
        "u8x6" => "  B8 o = B8(d);
  o.b[0] = uint8_t(b0); o.b[1] = uint8_t(b1); o.b[2] = uint8_t(b2); o.b[3] = uint8_t(b3); o.b[4] = uint8_t(b4); o.b[5] = uint8_t(b5);
",
        "u32+u16" => "  if ((rec & 1u) == 0u) { B32(d).w[0] = lo; B16(d + 4ul).h[0] = uint16_t(hi); }
  else { B16(d).h[0] = uint16_t(lo & 0xFFFFu); B32(d + 2ul).w[0] = (lo >> 16) | (hi << 16); }
",
        "u16x3" => "  B16 o = B16(d);
  o.h[0] = uint16_t(lo & 0xFFFFu); o.h[1] = uint16_t(lo >> 16); o.h[2] = uint16_t(hi);
",
        // Row of 8 lanes = 48 bytes = 12 dwords at a 48-byte-aligned address. Every lane takes part in every shuffle
        // (a source lane must be active), so the round's dword index is clamped and only the store is conditional.
        "row-dw" => "  uint row = l & ~7u;
  uint64_t rowdst = d - uint64_t(lx) * 6ul;
  for (uint round = 0u; round < 2u; round++) {
    uint dw = lx + 8u * round, dc = min(dw, 11u), v = 0u;
    for (uint q = 0u; q < 4u; q++) {
      uint p = 4u * dc + q, r = p / 6u, k = p % 6u;
      uint sl = subgroupShuffle(lo, row + r), sh = subgroupShuffle(hi, row + r);
      v |= (((k < 4u) ? (sl >> (8u * k)) : (sh >> (8u * (k - 4u)))) & 255u) << (8u * q);
    }
    if (dw < 12u) B32(rowdst).w[dw] = v;
  }
",
        other => panic!("unknown variant {other}"),
    };
    let head = if variant.ends_with("/fold64") {
        HEAD.replace("local_size_x = 32", "local_size_x = 64")
            .replace("uint g = gl_WorkGroupID.x, l = gl_LocalInvocationID.x,", "uint g = gl_WorkGroupID.x * 2u + (gl_LocalInvocationID.x >> 5), l = gl_LocalInvocationID.x & 31u,")
    } else { HEAD.to_owned() };
    format!("{head}{body}}}\n")
}

pub(super) const VARIANTS: [&str; 5] = ["u8x6", "u32+u16", "u16x3", "row-dw", "u8x6/fold64"];

pub(super) fn noise(n: usize) -> Vec<u8> {
    let mut x = 0x2545_F491u32;
    (0..n.div_ceil(4)).flat_map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x.to_le_bytes() }).take(n).collect()
}

/// The destination records a dispatch of `groups` writes, as byte ranges.
pub(super) fn written(groups: u32) -> Vec<u32> {
    (0..groups).flat_map(|g| (0..32).map(move |l| record(g, l))).collect()
}

fn put(dev: &Device, stage: &Buf, dst: &Buf, host: bool, bytes: &[u8]) -> Result<(), String> {
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), if host { dst.host_ptr } else { stage.host_ptr }, bytes.len()) };
    if host { Ok(()) } else { copy_buf(dev, stage.buffer, dst.buffer, bytes.len() as u64) }
}

fn get(dev: &Device, stage: &Buf, src: &Buf, host: bool, len: usize) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; len];
    if host { unsafe { std::ptr::copy_nonoverlapping(src.host_ptr, out.as_mut_ptr(), len) }; return Ok(out); }
    copy_buf(dev, src.buffer, stage.buffer, len as u64)?;
    unsafe { std::ptr::copy_nonoverlapping(stage.host_ptr, out.as_mut_ptr(), len) };
    Ok(out)
}

#[test]
fn g16_byte_stores() {
    if !opted_in("G16") { return say("G16", "SKIP", "opt-in: VICTORY_GATES=G16"); }
    let dev = match crate::device::create(c"g16_byte_stores", &[]) { Ok(Some(d)) => d, Ok(None) => return say("G16", "SKIP", "no Vulkan device"), Err(e) => panic!("device: {e}") };
    let groups: u32 = std::env::var("VICTORY_G16_GROUPS").ok().and_then(|s| s.parse().ok()).unwrap_or(GROUPS);
    let mut mods = Vec::new();
    for v in VARIANTS {
        let Some(words) = glsl(&kernel(v), "comp") else { return say("G16", "SKIP", &format!("{v}: no glslangValidator or it refused the kernel")); };
        mods.push((v, dev.shader_module(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()).expect("module")));
    }
    let (mut host_p, mut p2) = (vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default(), vk::PhysicalDeviceProperties2::default());
    p2.p_next = std::ptr::from_mut(&mut host_p).cast();
    unsafe { dev.instance().get_physical_device_properties2(dev.physical(), &mut p2) };
    let (align, period) = (host_p.min_imported_host_pointer_alignment.max(4096), f64::from(p2.properties.limits.timestamp_period));
    let (layout, stage) = (Layout::new(&dev).expect("layout"), Buf::alloc(&dev, BYTES, 4096, false, true).expect("staging"));
    let bound = Bound::new(&dev, &layout).expect("bound");
    let src_bytes = noise(BYTES as usize);
    let src = Buf::alloc(&dev, BYTES, align, false, false).expect("src in VRAM");
    put(&dev, &stage, &src, false, &src_bytes).expect("src upload");
    let recs = written(groups);
    let used = recs.iter().map(|&r| (u64::from(r) + 1) * REC).max().unwrap_or(0).min(BYTES) as usize;
    let (mut rows, mut bad) = (Vec::new(), Vec::new());
    for (place, host) in [("Host-RAM", true), ("VRAM", false)] {
        let dst = Buf::alloc(&dev, BYTES, align, host, false).expect("dst");
        for (name, module) in &mods {
            put(&dev, &stage, &dst, host, &vec![0u8; BYTES as usize]).expect("clear");
            let pipe = Pipeline::compute(&dev, &layout, module, vk::PipelineCache::null()).unwrap_or_else(|e| panic!("{name}: {e}"));
            let off = write_compute_parameters(&[(0, src.addr), (1, dst.addr)]);
            let ms = time_dispatch(&dev, &layout, &bound, &pipe, off, if name.ends_with("/fold64") { groups.div_ceil(2) } else { groups }, period).expect("dispatch");
            let now = get(&dev, &stage, &dst, host, used).expect("readback");
            let wrong = recs.iter().filter(|&&r| { let a = r as usize * REC as usize; now[a..a + 6] != src_bytes[a..a + 6] }).count();
            if wrong != 0 { bad.push(format!("{name}/{place}: {wrong} of {} records differ from the source", recs.len())); }
            rows.push((*name, place, ms));
        }
    }
    eprintln!("G16 byte stores  groups={groups} records={} ({} B written)\n  {:<12} {:>10} {:>10} {:>9} {:>14}", recs.len(), recs.len() as u64 * REC, "variant", "host ms", "vram ms", "host/vram", "host vs u8x6");
    let ms = |n: &str, p: &str| rows.iter().find(|r| r.0 == n && r.1 == p).map_or(f64::NAN, |r| r.2);
    for v in VARIANTS { eprintln!("  {v:<12} {:>10.3} {:>10.3} {:>8.1}x {:>13.2}x", ms(v, "Host-RAM"), ms(v, "VRAM"), ms(v, "Host-RAM") / ms(v, "VRAM"), ms("u8x6", "Host-RAM") / ms(v, "Host-RAM")); }
    let summary = VARIANTS.map(|v| format!("{v} host {:.2} vram {:.3}", ms(v, "Host-RAM"), ms(v, "VRAM"))).join(" | ");
    if bad.is_empty() { say("G16", "PASS", &format!("[{summary}]")); } else { say("G16", "FAIL", &format!("[{summary}] {}", bad.join("; "))); }
    assert!(bad.is_empty(), "{bad:?}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lane_map_covers_each_record_once_inside_the_tiles() {
        let mut recs = written(64);
        recs.sort_unstable();
        recs.dedup();
        assert_eq!(recs.len(), 64 * 32, "no record written twice");
        assert!(recs.iter().all(|&r| r < 8 * TILE), "8 tiles for 64 groups");
        // Within a group, 8 consecutive records per row: 48 contiguous bytes, the row-dword variant's premise.
        for l in (0..32).step_by(8) { assert!((1..8).all(|i| record(5, l + i) == record(5, l) + i)); }
        assert_eq!(record(5, 0) * 6 % 48, 0, "a row starts on a 48-byte boundary");
    }

    #[test]
    fn every_variant_compiles_when_glslang_is_there() {
        if std::process::Command::new("glslangValidator").arg("--version").output().is_err() { return; }
        for v in VARIANTS { assert!(glsl(&kernel(v), "comp").is_some(), "{v} does not compile"); }
    }
}
