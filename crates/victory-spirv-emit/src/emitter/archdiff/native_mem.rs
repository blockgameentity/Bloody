//! Memory instructions of the reference: scalar loads, raw buffer and global
//! dword accesses, from the manual's addressing rules. Typed (format) buffer
//! accesses (`native_atomic.rs` has the buffer atomics), sub-dword accesses, LDS and images are not here, and
//! refuse by name so the histogram says what is missing.

use victory_isa_ref::buffer::{Access, Vsharp, in_range, s_buffer_in_range};
use victory_shader::gfx10::{Fields, NULL, Operand};

use super::native::Native;

/// The dwords of a buffer access the hardware moves (`victory_isa_ref::buffer`):
/// bit `k` for dword `k`. `offset` is `inst_offset + vgpr_offset` (no `soffset`).
pub(super) fn range_mask(words: [u32; 4], index: u64, offset: u64, lane: usize, dwords: u32, bytes: u32, whole: bool) -> u16 {
    let access = Access {
        index: index as u32,
        offset: offset as u32,
        lane: lane as u32,
        dwords: dwords.max(1) as u8,
        bytes: bytes as u8,
        whole,
    };
    in_range(&Vsharp::from_words(words), &access)
}

/// Whether an indexed *load* of a view without a length starts past 4 GiB: the translation answers 0 there
/// (`load_bounds.rs::index_in`) instead of reading at the wrapped offset of [`buffer_at`]. No buffer is that long.
pub(super) fn starts_past_4g(words: [u32; 4], index: u64, stride: u64) -> bool {
    let room = if crate::emitter::guard_spv::signed_bounds() { 1 << 31 } else { 1u64 << 32 };
    words[2] == u32::MAX && stride > 0 && index * stride + stride > room
}

/// The dwords of a raw access at byte `offset` that end inside a view of 4 GiB - 1 bytes: `v0 - 4` with `v0` 0 names
/// 0xffff_fffc, whose last byte is past it, so the console drops the store (as `smh_gen_*:CS_InterpolateStrands`; the SGPR
/// offset counts, `vfx_triangleClip:CS_RelocateVfxStartIndexLocation`).
fn below_4g(words: [u32; 4], offset: u64) -> u16 {
    let ends = |k: u64| (offset & 0xffff_ffff) + 4 * k + 4 <= 0xffff_ffff;
    (0..16).filter(|&k| words[2] != u32::MAX || ends(k)).fold(0, |m, k| m | 1 << k)
}

/// The address of a buffer access: `base` plus the byte offset `index * stride + voffset +
/// inst_offset + soffset` taken mod 2^32. The translation holds a view's byte offset as a `u32`
/// (`memory.rs::byte_offset`: no view the title makes reaches 4 GiB), and the fake memory's random
/// words used as indices (a float's bits, `0x40xx_xxxx`) reach past it often: wrapped on both
/// sides, those runs compare the program, not that design limit. `ARCHDIFF_WIDE_OFFSETS=1`:
/// the 64-bit sum (the limit shows up as `mem:extra`/`missing` 4 GiB apart).
pub(super) fn buffer_at(base: u64, offset: u64) -> u64 {
    if std::env::var_os("ARCHDIFF_WIDE_OFFSETS").is_some() { base + offset } else { base + (offset & 0xffff_ffff) }
}

/// `(bytes, signed)` of a sub-dword buffer load.
fn sub_load(name: &str) -> Option<(u32, bool)> {
    Some(match name.strip_prefix("buffer_load_")? {
        "ubyte" => (1, false),
        "sbyte" => (1, true),
        "ushort" => (2, false),
        "sshort" => (2, true),
        _ => return None,
    })
}

/// `(bytes, signed)` of a sub-dword global access (not the `_d16` forms, which keep half a register).
fn global_sub(name: &str) -> Option<(u32, bool)> {
    Some(match name {
        "global_load_ubyte" | "global_store_byte" => (1, false),
        "global_load_sbyte" => (1, true),
        "global_load_ushort" | "global_store_short" => (2, false),
        "global_load_sshort" => (2, true),
        _ => return None,
    })
}

/// Dwords a `..._dword[xN]` access moves; `None` for any other width.
pub fn width(name: &str) -> Option<u32> {
    if let Some(at) = name.find("format_") {
        return match &name[at + 7..] {
            "x" => Some(1),
            "xy" => Some(2),
            "xyz" => Some(3),
            "xyzw" => Some(4),
            _ => None,
        };
    }
    let tail = &name[name.find("dword")? + 5..];
    match tail {
        "" => Some(1),
        t => t.strip_prefix('x')?.parse().ok(),
    }
}

impl Native<'_> {
    fn lane_on(&self) -> bool {
        self.wave.exec >> self.lane & 1 != 0
    }

    /// `Ok(true)` when `name` was a memory instruction and has run.
    pub(super) fn memory(&mut self, name: &str, f: &Fields) -> Result<bool, String> {
        self.mem.tag = self.now;
        match f {
            Fields::Smem { data, base, offset, soffset, .. } => {
                let (Some(Operand::Scalar { code: d, .. }), Operand::Scalar { code: b, .. }) =
                    (data, base)
                else {
                    return Err(format!("ref: operands of {name}"));
                };
                let n = width(name).ok_or_else(|| format!("ref: {name}"))?;
                let w = |k: u8| self.wave.sgpr[(*b + k) as usize];
                let mut address = if name.starts_with("s_buffer_") {
                    u64::from(w(0)) | u64::from(w(1) & 0xffff) << 32
                } else if name.starts_with("s_load_") {
                    u64::from(w(0)) | u64::from(w(1)) << 32
                } else {
                    return Err(format!("ref: {name}"));
                };
                address = address.wrapping_add(i64::from(*offset) as u64);
                if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
                    address = address.wrapping_add(u64::from(self.read(soffset)?));
                }
                self.tainting = (0..n).any(|k| self.mem.in_window(address + 4 * u64::from(k)));
                // `s_buffer_load` reads zero past `NUM_RECORDS` (bytes, dword by dword).
                let mask = if name.starts_with("s_buffer_") && super::strides::no_view(w(0), w(1)) {
                    0
                } else if name.starts_with("s_buffer_") {
                    let rel = address.wrapping_sub(u64::from(w(0)) | u64::from(w(1) & 0xffff) << 32);
                    s_buffer_in_range(w(2), rel as u32, n as u8)
                } else {
                    u16::MAX
                };
                // The scalar cache reads whole dwords: the offset's two low bits are dropped (an
                // odd `soffset`, `CS_Slod_BatchCull`'s header + 0x68 on a captured header, read the
                // unaligned bytes here where the hardware and the translation read the dword).
                // Relative to the base, as the translation indexes dwords from it (real bases are
                // aligned; some test views are not).
                let at = if name.starts_with("s_buffer_") {
                    let base = u64::from(w(0)) | u64::from(w(1) & 0xffff) << 32;
                    base.wrapping_add(address.wrapping_sub(base) & !3)
                } else {
                    address
                };
                let window = self.tainting;
                for k in 0..n {
                    // A T# field a test lays over a window (`fake::TSHARP_SLOTS`) is meant to agree
                    // (except under `pixel_ref`, where `auto_views` lays a real T# on native and a stamp on ours).
                    self.tainting = window && (super::pixel_ref::on() || !super::fake::tsharp_agreed(at + 4 * u64::from(k)));
                    let v = if mask >> k & 1 != 0 { self.mem.read(at + 4 * u64::from(k), 4) as u32 } else { 0 };
                    if window {
                        super::wg_images::loaded(*d + k as u8, at + 4 * u64::from(k));
                    }
                    self.write32(&Operand::Scalar { code: *d + k as u8, dwords: 1 }, v)?;
                }
                Ok(true)
            }
            // The ray-tracing node test reads its node from memory (`native_bvh.rs`).
            Fields::Image { .. } if crate::emitter::bvh::is_node_test(name) => self.bvh(name, f).map(|()| true),
            // Textures are not simulated on either side: loads and samples read zero, stores vanish.
            Fields::Image { .. } if super::pixel_ref::on() && super::pixel_ref::reads(name) && self.pixel_image(name, f)? => Ok(true),
            Fields::Image { .. } if name.starts_with("image_load") || name.starts_with("image_sample") || name.starts_with("image_gather") => {
                if super::pictures::native(self, name, f)? {
                    return Ok(true);
                }
                // `tl_oracle`: a dumped image answers its own texels (a model is installed only there).
                if self.tl_image(name, f)? {
                    return Ok(true);
                }
                self.image_zero(f, name.starts_with("image_gather")).map(|()| true)
            }
            Fields::Image { .. } if name.starts_with("image_store") => {
                super::wg_images::native(self, f)?;
                self.tl_store(f).map(|()| true)
            }
            Fields::Image { data: Operand::Vector { reg, .. }, dmask, .. } if matches!(name, "image_get_lod" | "image_get_resinfo") => {
                // A texture's size and the hardware's LOD are not simulated on either side (the
                // texture descriptors are fakes): the channels become tainted zeros.
                if self.lane_on() {
                    self.tainting = true;
                    for k in 0..dmask.count_ones().max(1) as u8 {
                        self.write32(&Operand::Vector { reg: reg + k, dwords: 1 }, 0)?;
                    }
                }
                Ok(true)
            }
            // The 64-bit `umax` of a pixel program run as compute: every texel holds zero on both sides, so it stores
            // what is not zero (`image_atomic64.rs`).
            Fields::Image { data: Operand::Vector { reg, .. }, dmask: 0x3, cache, .. }
                if name == "image_atomic_umax" && (super::pixel_ref::on() || std::env::var_os("ARCHDIFF_PS_AS_CS").is_some()) =>
            {
                let word = |k: u8| self.read(&Operand::Vector { reg: reg + k, dwords: 1 });
                if word(0)? | word(1)? != 0 {
                    super::wg_images::native(self, f)?;
                }
                if cache.glc && self.lane_on() {
                    for k in 0..2 {
                        self.write32(&Operand::Vector { reg: reg + k, dwords: 1 }, 0)?;
                    }
                }
                Ok(true)
            }
            // Image atomics act on texels neither side simulates: one that returns the old value
            // (`glc`) reads zero, like a load.
            Fields::Image { data: Operand::Vector { reg, .. }, cache, .. } if name.starts_with("image_atomic_") => {
                if cache.glc && self.wave.exec >> self.lane & 1 != 0 {
                    let n: u8 = if name.contains("cmpswap") || name.ends_with("_x2") { 2 } else { 1 };
                    for k in 0..n {
                        self.write32(&Operand::Vector { reg: reg + k, dwords: 1 }, 0)?;
                    }
                }
                Ok(true)
            }
            Fields::Buffer { .. } if name.contains("_format_d16_") && super::knobs::half4_views() => self.half4(name, f).map(|()| true),
            Fields::Buffer { .. } if name.starts_with("buffer_atomic_") => self.buffer_atomic(name, f),
            Fields::Buffer { data: Some(Operand::Vector { reg: d, .. }), lds: false, tfe: false, .. }
                if name.contains("load_format_d16_") =>
            {
                // A 16-bit format load converts each channel by the descriptor's (or the
                // instruction's) format to a half or a 16-bit integer: not modelled. The registers
                // become tainted zeros, so what is computed from them stays out of the comparison.
                let channels = name.rsplit('_').next().map_or(1, |c| c.len() as u8);
                if self.lane_on() {
                    self.tainting = true;
                    for k in 0..channels.div_ceil(2) {
                        self.write32(&Operand::Vector { reg: d + k, dwords: 1 }, 0)?;
                    }
                }
                Ok(true)
            }
            Fields::Buffer { rsrc: Operand::Scalar { code, .. }, .. }
                if name.starts_with("buffer_load_format_") && (self.wave.sgpr[usize::from(*code) + 3] >> 12) & 127 == 27 =>
            {
                self.typed_load(name, f).map(|()| true)
            }
            Fields::Buffer { .. } if name.starts_with("tbuffer_load_format_") => self.typed_load(name, f).map(|()| true),
            Fields::Buffer { data, addr, rsrc, soffset, offset, offen, idxen, format, lds, tfe, .. }
                if name.starts_with("buffer_load_dword") || sub_load(name).is_some() || name.starts_with("buffer_store_dword") || (format.is_none() && (name.starts_with("buffer_load_format_") || name.starts_with("buffer_store_format_"))) =>
            {
                if format.is_some() || *lds || *tfe {
                    return Err(format!("ref: typed or lds buffer access {name}"));
                }
                let (Some(Operand::Vector { reg: d, .. }), Operand::Scalar { code: r, .. }) =
                    (data, rsrc)
                else {
                    return Err(format!("ref: operands of {name}"));
                };
                // V# FORMAT bits 12..18. R16_UINT returns a zero-extended halfword.
                let sub = if name == "buffer_load_format_x" && (self.wave.sgpr[usize::from(*r) + 3] >> 12) & 127 == 11 {
                    Some((2, false))
                } else {
                    sub_load(name)
                };
                let n = if sub.is_some() { 1 } else { width(name).ok_or_else(|| format!("ref: {name}"))? };
                let w = |k: u8| self.wave.sgpr[(*r + k) as usize];
                let base = u64::from(w(0)) | u64::from(w(1) & 0xffff) << 32;
                let stride = u64::from(w(1) >> 16 & 0x3fff);
                let vaddr = match addr {
                    Operand::Vector { reg, .. } => *reg,
                    _ => 0,
                };
                let lane = self.lane;
                let vg = |this: &Self, k: u8| u64::from(this.wave.vgpr[(vaddr + k) as usize][lane]);
                let (index, voff) = match (*idxen, *offen) {
                    (true, true) => (vg(self, 0), vg(self, 1)),
                    (true, false) => (vg(self, 0), 0),
                    (false, true) => (0, vg(self, 0)),
                    (false, false) => (0, 0),
                };
                let soff = if matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128)) {
                    0
                } else {
                    u64::from(self.read(soffset)?)
                };
                // A format access moves the descriptor's channels: with a 4-byte element
                // (stride 4, `R32`) that is one, whatever the mnemonic names.
                let named = n;
                let n = if name.contains("format_") && stride != 0 { n.min((stride / 4).max(1) as u32) } else { n };
                let words = [w(0), w(1), w(2), w(3)];
                let (bytes, whole) = match sub { Some((b, _)) => (b, true), None => (0, name.contains("format_")) };
                // A load's channels the format has not: 0, for the fourth too (1 on the console): the fake stamp
                // names no format, and without one the translation reads 0. `tests_typed.rs` has the formats.
                if name.starts_with("buffer_load_format_") && self.lane_on() {
                    for k in n..named {
                        self.tainting = false;
                        self.write32(&Operand::Vector { reg: d + k as u8, dwords: 1 }, 0)?;
                    }
                }
                let past = *idxen && name.starts_with("buffer_load") && starts_past_4g(words, index, stride);
                let mask = if past || super::strides::no_view(words[0], words[1]) { 0 } else { range_mask(words, index, voff + u64::from(*offset), self.lane, n, bytes, whole) };
                let mask = if *idxen { mask } else { mask & below_4g(words, voff + u64::from(*offset) + soff) };
                let mut at = super::native_mem::buffer_at(base, index * stride + voff + u64::from(*offset) + soff);
                // A dword access drops the offset's two low bits, as the translation does (`view_direct::byte_pointer`):
                // D3D12 allows no unaligned one, only random offsets make it. `ARCHDIFF_MUBUF_ALIGN=0`: the unaligned bytes.
                if sub.is_none() && !std::env::var("ARCHDIFF_MUBUF_ALIGN").is_ok_and(|v| v == "0") {
                    at = base.wrapping_add(at.wrapping_sub(base) & !3);
                }
                if at & 3 != 0 && sub.is_none() && std::env::var_os("ARCHDIFF_MUBUF_UNALIGNED").is_some() {
                    eprintln!("unaligned MUBUF dword access {name} at {at:#x} (base {base:#x}, index {index}, stride {stride}, voff {voff:#x}, offset {offset})");
                }
                self.tainting = (0..n).any(|k| self.mem.in_window(at + 4 * u64::from(k)));
                if self.lane_on() {
                    let storing = name.starts_with("buffer_store");
                    for k in 0..n {
                        let reg = Operand::Vector { reg: d + k as u8, dwords: 1 };
                        if storing {
                            if mask >> k & 1 != 0 {
                                let v = u64::from(self.read(&reg)?);
                                self.mem.write(at + 4 * u64::from(k), 4, v);
                            }
                        } else if let Some((bytes, signed)) = sub {
                            let raw = if mask & 1 != 0 { self.mem.read(at, bytes) as u32 } else { 0 };
                            let shift = 32 - 8 * bytes;
                            let v = if signed { ((raw << shift) as i32 >> shift) as u32 } else { raw };
                            self.write32(&reg, v)?;
                        } else {
                            let v = if mask >> k & 1 != 0 { self.mem.read(at + 4 * u64::from(k), 4) as u32 } else { 0 };
                            self.write32(&reg, v)?;
                        }
                    }
                }
                Ok(true)
            }
            Fields::Flat { dst, addr, data, saddr, offset, lds, .. }
                if name.starts_with("global_load_dword") || name.starts_with("global_store_dword") || global_sub(name).is_some() =>
            {
                if *lds {
                    return Err("ref: lds global access".into());
                }
                let sub = global_sub(name);
                let n = if sub.is_some() { 1 } else { width(name).ok_or_else(|| format!("ref: {name}"))? };
                let Some(Operand::Vector { reg: va, .. }) = addr else {
                    return Err(format!("ref: operands of {name}"));
                };
                let lane = self.lane;
                let lo = u64::from(self.wave.vgpr[*va as usize][lane]);
                // `saddr` NULL (125) is "off" on GFX10: the address is the 64-bit VGPR pair. It
                // was read as a zero SGPR base plus the low VGPR, dropping the high dword (found by
                // `tests_rt_loops`: 0f82's BVH root pointer read at 0x45495630, not 0x49_45495630).
                let mut at = match saddr {
                    Some(Operand::Scalar { code: victory_shader::gfx10::NULL, .. }) | None => {
                        lo | u64::from(self.wave.vgpr[*va as usize + 1][lane]) << 32
                    }
                    Some(s @ Operand::Scalar { .. }) => self.read64(&Operand::Scalar {
                        code: match s { Operand::Scalar { code, .. } => *code, _ => 0 },
                        dwords: 2,
                    })?
                    .wrapping_add(lo),
                    _ => lo | u64::from(self.wave.vgpr[*va as usize + 1][lane]) << 32,
                };
                at = at.wrapping_add(i64::from(*offset) as u64);
                if self.lane_on() {
                    let storing = name.starts_with("global_store");
                    let reg0 = match (storing, data, dst) {
                        (true, Some(Operand::Vector { reg, .. }), _)
                        | (false, _, Some(Operand::Vector { reg, .. })) => *reg,
                        _ => return Err(format!("ref: operands of {name}")),
                    };
                    for k in 0..n {
                        let reg = Operand::Vector { reg: reg0 + k as u8, dwords: 1 };
                        if let Some((bytes, signed)) = sub {
                            // The low bytes stored; a load zero- or sign-extends to a dword.
                            if storing {
                                let v = u64::from(self.read(&reg)?);
                                self.mem.write(at, bytes, v & ((1 << (8 * bytes)) - 1));
                            } else {
                                let raw = self.mem.read(at, bytes) as u32;
                                let shift = 32 - 8 * bytes;
                                self.write32(&reg, if signed { ((raw << shift) as i32 >> shift) as u32 } else { raw })?;
                            }
                        } else if storing {
                            let v = u64::from(self.read(&reg)?);
                            self.mem.write(at + 4 * u64::from(k), 4, v);
                        } else {
                            let v = self.mem.read(at + 4 * u64::from(k), 4) as u32;
                            self.write32(&reg, v)?;
                        }
                    }
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// `buffer_{load,store}_format_d16_<channels>` of a four-half element (`knobs::half4_views`): no
    /// conversion, each channel one half of the register pair. For a narrow
    /// integer view, only its declared channels can be stored, even for xyzw.
    fn half4(&mut self, name: &str, f: &Fields) -> Result<(), String> {
        let Fields::Buffer { data: Some(Operand::Vector { reg: d, .. }), addr, rsrc: Operand::Scalar { code: r, .. }, soffset, offset, offen, idxen, .. } = f else {
            return Err(format!("ref: operands of {name}"));
        };
        let n = name.rsplit('_').next().map_or(0, str::len) as u64;
        let w = |k: u8| self.wave.sgpr[(*r + k) as usize];
        let words = [w(0), w(1), w(2), w(3)];
        let base = u64::from(words[0]) | u64::from(words[1] & 0xffff) << 32;
        let stride = u64::from(words[1] >> 16 & 0x3fff);
        let vaddr = if let Operand::Vector { reg, .. } = addr { *reg } else { 0 };
        let vg = |k: u8| u64::from(self.wave.vgpr[(vaddr + k) as usize][self.lane]);
        let (index, voff) = match (*idxen, *offen) {
            (true, true) => (vg(0), vg(1)),
            (true, false) => (vg(0), 0),
            (false, true) => (0, vg(0)),
            (false, false) => (0, 0),
        };
        let soff = if matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128)) { 0 } else { u64::from(self.read(soffset)?) };
        let inside = range_mask(words, index, voff + u64::from(*offset), self.lane, 2, 0, true) != 0
            && !(*idxen && starts_past_4g(words, index, stride));
        // The fake bases carry the stamp's magic in their low dword and are 2 bytes off a dword: the
        // translation works in whole dwords from the base's own, which real tensors start on.
        let at = buffer_at(base & !3, index * stride + voff + u64::from(*offset) + soff);
        self.tainting = self.mem.in_window(at);
        if !self.lane_on() {
            return Ok(());
        }
        let reg = |k: u64| Operand::Vector { reg: d + (k / 2) as u8, dwords: 1 };
        let channels = stride / 2;
        if name.starts_with("buffer_store") {
            for k in (0..n.min(channels)).filter(|_| inside) {
                let half = self.read(&reg(k))? >> (16 * (k % 2)) & 0xffff;
                self.mem.write(at + 2 * k, 2, u64::from(half));
            }
            return Ok(());
        }
        for k in (0..n).step_by(2) {
            let half = |j: u64| {
                if !inside || j >= n {
                    0
                } else if j >= channels {
                    u32::from(j == 3)
                } else {
                    self.mem.read(at + 2 * j, 2) as u32
                }
            };
            let word = half(k) | half(k + 1) << 16;
            self.write32(&reg(k), word)?;
        }
        Ok(())
    }
}
