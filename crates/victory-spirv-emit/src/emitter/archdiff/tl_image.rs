//! Real texels for the console reference (`tl_oracle.rs`): while a model is installed, an
//! `image_load` / `image_sample*` of a 2D image whose T# names a dumped image (the T# word 0 is the
//! image's id, laid there by the oracle) answers that image's texel instead of `ARCHDIFF_TEXEL`.
//! Loads take integer coordinates (out of range reads zero, as the hardware does); samples are
//! nearest, mip 0, clamped (no filtering, no LOD, no compare): the model is exact for the G-buffer
//! point loads and approximate for the lookup tables, which the stats say (`TL_STATS`).
//!
//! Formats are the dump's own: the byte layout comes from the Vulkan format of the image the dump
//! copied (`vkfmt`), the meaning from the view's DXGI format (an `R32_UINT` image read as E5B9G9R9,
//! sRGB views linearised).

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

use victory_shader::gfx10::{Fields, Operand};

use super::native::Native;

/// One dumped image.
pub(super) struct Img {
    pub w: u32,
    pub h: u32,
    /// Z slices in `data` (a 3D image the dump kept whole; `1` otherwise and for every older dump).
    pub d: u32,
    pub vkfmt: i32,
    pub view_dxgi: u32,
    pub data: Vec<u8>,
    /// The stencil aspect, `w * h` bytes (empty: the dump kept none, the stencil is `ARCHDIFF_TL_STENCIL`).
    pub stencil: Vec<u8>,
}

thread_local! {
    /// T# word 0 -> image.
    pub(super) static MODEL: RefCell<Option<HashMap<u32, Img>>> = const { RefCell::new(None) };
    /// What the model did, by outcome (`load ok`, `sample nearest`, `unmodelled: ...`).
    pub(super) static TL_STATS: RefCell<BTreeMap<String, u64>> = const { RefCell::new(BTreeMap::new()) };
    /// `image_store`s of the program under `cs_oracle`: `(T# id, x, y, dmask channels in order)`.
    pub(super) static STORES: RefCell<Vec<(u32, u32, u32, Vec<u32>)>> = const { RefCell::new(Vec::new()) };
}

fn note(what: impl Into<String>) {
    TL_STATS.with(|s| *s.borrow_mut().entry(what.into()).or_default() += 1);
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// `E5B9G9R9_SHAREDEXP`: three 9-bit mantissas and a 5-bit exponent (bias 15).
pub(super) fn e5b9g9r9(w: u32) -> [f32; 3] {
    let scale = f32::powi(2.0, (w >> 27) as i32 - 15 - 9);
    [(w & 0x1ff) as f32 * scale, (w >> 9 & 0x1ff) as f32 * scale, (w >> 18 & 0x1ff) as f32 * scale]
}

/// `ARCHDIFF_TL_STENCIL=<n>`: the stencil every texel of a depth-stencil image answers on a stencil view.
fn stencil_env() -> Option<u32> {
    std::env::var("ARCHDIFF_TL_STENCIL").ok().and_then(|v| v.parse().ok())
}

fn half(h: u16) -> f32 {
    super::native_typed::half_to_f32(h)
}

impl Img {
    /// A single-slice image with no stencil plane (every dump before slices and stencil planes were kept).
    pub(super) fn flat(w: u32, h: u32, vkfmt: i32, view_dxgi: u32, data: Vec<u8>) -> Self {
        Self { w, h, d: 1, vkfmt, view_dxgi, data, stencil: Vec::new() }
    }

    /// The image `e` names: its slices (as many as the file holds, at most the index says) and its stencil plane.
    pub(super) fn from_entry(e: &super::tl_dump::ImageEntry) -> Self {
        let mut img = Self::flat(e.w, e.h, e.vkfmt, e.view_dxgi, std::fs::read(&e.raw).unwrap_or_default());
        if let Some(bpp) = img.bpp()
            && e.depth > 1
        {
            let slice = e.w as usize * e.h as usize * bpp;
            img.d = (img.data.len() / slice.max(1)).clamp(1, e.depth as usize) as u32;
        }
        img.stencil = e.stencil_raw.as_ref().and_then(|p| std::fs::read(p).ok()).unwrap_or_default();
        img
    }

    /// The dumped stencil of texel `(x, y)` (0 without a plane or past it).
    fn stencil_at(&self, x: u32, y: u32) -> u32 {
        self.stencil.get(y as usize * self.w as usize + x as usize).copied().map_or(0, u32::from)
    }

    /// Channels the format holds (what a store to it keeps).
    pub(super) fn channels(&self) -> usize {
        match self.vkfmt {
            16 | 77 | 83 | 101 => 2,
            143 => 3,
            37 | 41 | 43 | 44 | 50 | 64 | 97 | 109 => 4,
            _ => 1,
        }
    }

    /// `(bytes per texel, label)` of a format the model reads.
    fn bpp(&self) -> Option<usize> {
        Some(match self.vkfmt {
            9 | 13 => 1,
            16 | 70 | 74 | 76 => 2,
            37 | 41 | 43 | 44 | 50 | 64 | 77 | 83 | 98 | 100 | 129 | 130 => 4,
            97 | 101 => 8,
            109 => 16,
            _ => return None,
        })
    }

    /// The texel at `(x, y)` as register bits (floats for unorm / float views, integers for uint views).
    pub(super) fn texel(&self, x: u32, y: u32) -> Option<[u32; 4]> {
        self.texel_z(x, y, 0)
    }

    /// [`Self::texel`] of slice `z` of a 3D image (`None` past the slices the dump holds).
    pub(super) fn texel_z(&self, x: u32, y: u32, z: u32) -> Option<[u32; 4]> {
        if self.vkfmt == 143 && self.view_dxgi == 95 {
            if z != 0 || x >= self.w || y >= self.h {
                return None;
            }
            let block = u64::from(y / 4) * u64::from(self.w.div_ceil(4)) + u64::from(x / 4);
            let start = usize::try_from(block).ok()?.checked_mul(16)?;
            let bytes = self.data.get(start..)?.get(..16)?;
            let pixels = victory_formats::bcn::decode_block(95, bytes).ok()?;
            return Some(pixels[((y % 4) * 4 + x % 4) as usize].map(f32::to_bits));
        }
        let bpp = self.bpp()?;
        let at = ((z as usize * self.h as usize + y as usize) * self.w as usize + x as usize) * bpp;
        let b = self.data.get(at..at + bpp)?;
        let w32 = |k: usize| u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
        let f = |x: f32| x.to_bits();
        let one = 1.0f32.to_bits();
        // The hair resolve writes encoded bytes through an UNORM UAV of an
        // sRGB image. The view determines conversion when the dump names it.
        let srgb = match self.view_dxgi {
            28 | 87 => false,
            29 | 91 => true,
            _ => matches!(self.vkfmt, 43 | 50),
        };
        let unorm8 = |v: u8| {
            let c = f32::from(v) / 255.0;
            f(if srgb { srgb_to_linear(c) } else { c })
        };
        Some(match (self.vkfmt, self.view_dxgi) {
            (98, 67) => {
                let [r, g, bl] = e5b9g9r9(w32(0));
                [f(r), f(g), f(bl), one]
            }
            (98, 41) | (100, _) => [w32(0), 0, 0, one],
            (98, _) => [w32(0), 0, 0, 1],
            (101, _) => [w32(0), w32(1), 0, 1],
            (83, _) => [f(half(w32(0) as u16)), f(half((w32(0) >> 16) as u16)), 0, one],
            // The stencil view (`X32_TYPELESS_G8X24_UINT`, `X24_TYPELESS_G8_UINT`; G): the stencil plane the dump kept
            // (`<image>-stencil`), unless `ARCHDIFF_TL_STENCIL=<n>` forces one value everywhere; a dump without the plane
            // answers 0 (the hair program reads bits 0-3 of it).
            (130, 22) | (129, 47) => [0, stencil_env().unwrap_or_else(|| self.stencil_at(x, y)), 0, 1],
            (130, _) => [w32(0), 0, 0, one],
            (74, _) => [u32::from(u16::from_le_bytes([b[0], b[1]])), 0, 0, 1],
            (129, _) => [f((w32(0) & 0xff_ffff) as f32 / 16_777_215.0), 0, 0, one],
            (37 | 43, _) => [unorm8(b[0]), unorm8(b[1]), unorm8(b[2]), f(f32::from(b[3]) / 255.0)],
            (44 | 50, _) => [unorm8(b[2]), unorm8(b[1]), unorm8(b[0]), f(f32::from(b[3]) / 255.0)],
            // A2B10G10R10_UNORM (the title's R10G10B10A2 packed normals).
            (64, _) => [f((w32(0) & 0x3ff) as f32 / 1023.0), f((w32(0) >> 10 & 0x3ff) as f32 / 1023.0), f((w32(0) >> 20 & 0x3ff) as f32 / 1023.0), f((w32(0) >> 30) as f32 / 3.0)],
            (41, _) => [u32::from(b[0]), u32::from(b[1]), u32::from(b[2]), u32::from(b[3])],
            (9, _) => [f(f32::from(b[0]) / 255.0), 0, 0, one],
            (13, _) => [u32::from(b[0]), 0, 0, 1],
            (16, _) => [f(f32::from(b[0]) / 255.0), f(f32::from(b[1]) / 255.0), 0, one],
            (70, _) => [f(f32::from(u16::from_le_bytes([b[0], b[1]])) / 65535.0), 0, 0, one],
            (77, _) => [f((w32(0) & 0xffff) as f32 / 65535.0), f((w32(0) >> 16) as f32 / 65535.0), 0, one],
            (76, _) => [f(half(u16::from_le_bytes([b[0], b[1]]))), 0, 0, one],
            (97, _) => {
                let h = |k: usize| f(half(u16::from_le_bytes([b[2 * k], b[2 * k + 1]])));
                [h(0), h(1), h(2), h(3)]
            }
            (109, _) => [w32(0), w32(1), w32(2), w32(3)],
            _ => return None,
        })
    }
}

impl Native<'_> {
    /// An image op answered from the installed model; `Ok(false)` leaves it to the constant-texel path.
    pub(super) fn tl_image(&mut self, name: &str, f: &Fields) -> Result<bool, String> {
        if MODEL.with(|m| m.borrow().is_none()) {
            return Ok(false);
        }
        let Fields::Image { data: Operand::Vector { reg, .. }, addr, rsrc: Operand::Scalar { code, .. }, dmask, dim, d16: false, tfe: false, a16: false, .. } = f else {
            note(format!("unmodelled: {name} operands"));
            return Ok(false);
        };
        if self.wave.exec >> self.lane & 1 == 0 {
            return Ok(true);
        }
        // `ARCHDIFF_TL_GRID=<layer 0>:<other layers>` (hex u32 words; `<layer 0>:<layer>:<mask>` = only that layer; `dump:` forms below): the light-cluster 3D grid (t1+0x140), which
        // no dump holds yet, as one value for every cell: layer 0 = `min | max << 16` of the cell's mask layers
        // (`-1` = no lights), layer z >= 1 = the mask of lights (bit b of layer z = light (z - 1) * 32 + b).
        // `dump:<mask>` (or `dump:<layer>:<mask>`): layer 0 is the dumped slice 0 of this very image (the cell's own
        // `min | max << 16`, what `img_dump` copies of a 3D image), the other layers are the mask.
        if *dim & 7 == 2
            && name.starts_with("image_load")
            && !MODEL.with(|m| m.borrow().as_ref().and_then(|m| m.get(&self.wave.sgpr[*code as usize])).is_some_and(|i| i.d > 1))
            && let Ok(spec) = std::env::var("ARCHDIFF_TL_GRID")
        {
            let dumped = spec.starts_with("dump:");
            let words: Vec<u32> = spec.trim_start_matches("dump:").split(':').filter_map(|w| u32::from_str_radix(w.trim().trim_start_matches("0x"), 16).ok()).collect();
            let seed = match (dumped, &words[..]) {
                (true, [r]) => Some((None, None, *r)),
                (true, [z, r]) => Some((None, Some(*z), *r)),
                (false, [f, r]) => Some((Some(*f), None, *r)),
                (false, [f, z, r]) => Some((Some(*f), Some(*z), *r)),
                _ => None,
            };
            if let Some((first, zsel, rest)) = seed {
                let (x, y, z) = match addr.as_slice() {
                    [Operand::Vector { reg: r, .. }] => (self.read(&Operand::Vector { reg: *r, dwords: 1 })?, self.read(&Operand::Vector { reg: r.wrapping_add(1), dwords: 1 })?, self.read(&Operand::Vector { reg: r.wrapping_add(2), dwords: 1 })?),
                    [a, b, third, ..] => (self.read(a)?, self.read(b)?, self.read(third)?),
                    _ => return Ok(false),
                };
                let layer0 = match first {
                    Some(w) => w,
                    None => {
                        let id = self.wave.sgpr[*code as usize];
                        MODEL.with(|m| m.borrow().as_ref().and_then(|m| m.get(&id)).and_then(|i| i.texel(x, y)).map(|t| t[0])).unwrap_or(u32::MAX)
                    }
                };
                self.write32(&Operand::Vector { reg: *reg, dwords: 1 }, if z == 0 { layer0 } else if zsel.is_none_or(|s| s == z) { rest } else { 0 })?;
                note(if dumped { "grid: slice 0 dumped, other layers seeded" } else { "grid seeded" });
                return Ok(true);
            }
        }
        // A 3D load takes (x, y, z), a 3D sample (u, v, w) nearest: the slice the dump holds (`Img::d`; a dump from before
        // slices were kept holds slice 0 only, and every z answers it, which the stats say).
        let three = *dim & 7 == 2 && (name.starts_with("image_sample") || name.starts_with("image_load"));
        if three && MODEL.with(|m| m.borrow().as_ref().and_then(|m| m.get(&self.wave.sgpr[*code as usize])).is_some_and(|i| i.d <= 1)) {
            note("3d: slice 0 only");
        }
        // `image_gather4*`: the four texels of the bilinear footprint, one channel (the dmask's) of each.
        if name.starts_with("image_gather4") && !name.contains("_c") && matches!(*dim & 7, 1 | 5) {
            let tail = name.trim_start_matches("image_gather4");
            let k = usize::from(tail.contains("_o")) + usize::from(tail.contains("_b"));
            let at = |k: usize| -> Result<u32, String> {
                let op = match addr.as_slice() {
                    [Operand::Vector { reg, .. }] => Operand::Vector { reg: reg.wrapping_add(k as u8), dwords: 1 },
                    [one] => *one,
                    many => many[k.min(many.len() - 1)],
                };
                self.read(&op)
            };
            let (u, v) = (f32::from_bits(at(k)?), f32::from_bits(at(k + 1)?));
            let id = self.wave.sgpr[*code as usize];
            let ch = (0..4).find(|c| dmask >> c & 1 != 0).unwrap_or(0) as usize;
            let four = MODEL.with(|m| {
                let m = m.borrow();
                let img = m.as_ref()?.get(&id)?;
                let (i0, j0) = ((u * img.w as f32 - 0.5).floor() as i64, (v * img.h as f32 - 0.5).floor() as i64);
                let tap = |i: i64, j: i64| -> Option<u32> {
                    let (i, j) = (i.clamp(0, i64::from(img.w) - 1) as u32, j.clamp(0, i64::from(img.h) - 1) as u32);
                    img.texel(i, j).map(|t| t[ch])
                };
                // Gather order: (i0, j1), (i1, j1), (i1, j0), (i0, j0).
                Some([tap(i0, j0 + 1)?, tap(i0 + 1, j0 + 1)?, tap(i0 + 1, j0)?, tap(i0, j0)?])
            });
            return match four {
                Some(t) => {
                    for (n, w) in t.iter().enumerate() {
                        self.write32(&Operand::Vector { reg: reg + n as u8, dwords: 1 }, *w)?;
                    }
                    note("gather ok");
                    Ok(true)
                }
                None => {
                    note(format!("unmodelled: {name} T# id {id:#x} not dumped"));
                    Ok(false)
                }
            };
        }
        if !matches!(*dim & 7, 1 | 5) && !three {
            note(format!("unmodelled: {name} dim {dim}"));
            return Ok(false);
        }
        let at = |k: usize| -> Result<u32, String> {
            let op = match addr.as_slice() {
                [Operand::Vector { reg, .. }] => Operand::Vector { reg: reg.wrapping_add(k as u8), dwords: 1 },
                [one] => *one,
                many => many[k.min(many.len() - 1)],
            };
            self.read(&op)
        };
        let id = self.wave.sgpr[*code as usize];
        let load = name.starts_with("image_load");
        let sample = name.starts_with("image_sample");
        if !load && !sample {
            note(format!("unmodelled: {name}"));
            return Ok(false);
        }
        let ((x, y, z), kind) = if load {
            ((at(0)?, at(1)?, if three { at(2)? } else { 0 }), "load")
        } else {
            let tail = name.trim_start_matches("image_sample");
            let compare = tail.contains("_c");
            if compare {
                note(format!("unmodelled: {name} (compare)"));
                return Ok(false);
            }
            let mut k = 0;
            if tail.contains("_o") {
                k += 1;
            }
            if tail.contains("_b") {
                k += 1;
            }
            if tail.contains("_d") {
                k += if three { 6 } else { 4 };
            }
            let (u, v) = (f32::from_bits(at(k)?), f32::from_bits(at(k + 1)?));
            let ww = if three { f32::from_bits(at(k + 2)?) } else { 0.0 };
            let out = MODEL.with(|m| m.borrow().as_ref().and_then(|m| m.get(&id).map(|i| (i.w, i.h, i.d))));
            let Some((w, h, d)) = out else {
                note(format!("unmodelled: {name} T# id {id:#x} not dumped"));
                return Ok(false);
            };
            let px = |c: f32, n: u32| (((c * n as f32).floor().max(0.0)) as u32).min(n.saturating_sub(1));
            ((px(u, w), px(v, h), if three { px(ww, d) } else { 0 }), "sample nearest")
        };
        let texel = MODEL.with(|m| {
            let m = m.borrow();
            let Some(img) = m.as_ref().and_then(|m| m.get(&id)) else { return Err(format!("T# id {id:#x} not dumped")) };
            if x >= img.w || y >= img.h || z >= img.d.max(1) {
                return Ok([0; 4]);
            }
            img.texel_z(x, y, z).ok_or_else(|| format!("format vk{} view dxgi{}", img.vkfmt, img.view_dxgi))
        });
        match texel {
            Ok(t) => {
                let mut k = 0u8;
                for c in (0..4).filter(|c| dmask >> c & 1 != 0) {
                    self.write32(&Operand::Vector { reg: reg + k, dwords: 1 }, t[c])?;
                    k += 1;
                }
                note(kind);
                Ok(true)
            }
            Err(why) => {
                note(format!("unmodelled: {name} {why}"));
                Ok(false)
            }
        }
    }
}

#[test]
fn e5b9g9r9_decodes_shared_exponent() {
    // exponent field 15: mantissa 512 would be 1.0.
    let w = 15u32 << 27 | 256 << 18 | 128 << 9 | 64;
    assert_eq!(e5b9g9r9(w), [0.125, 0.25, 0.5]);
}

#[test]
fn rgba8_srgb_view_linearises() {
    let img = Img::flat(1, 1, 43, 29, vec![255, 0, 128, 255]);
    let t = img.texel(0, 0).unwrap();
    assert_eq!(f32::from_bits(t[0]), 1.0);
    assert!((f32::from_bits(t[2]) - 0.2158).abs() < 1e-3);
}

impl Native<'_> {
    /// An `image_store` of a 2D image while a model is installed (`cs_oracle`): recorded, not applied.
    pub(super) fn tl_store(&mut self, f: &Fields) -> Result<(), String> {
        if MODEL.with(|m| m.borrow().is_none()) || self.wave.exec >> self.lane & 1 == 0 {
            return Ok(());
        }
        let Fields::Image { data: Operand::Vector { reg, .. }, addr, rsrc: Operand::Scalar { code, .. }, dmask, dim, .. } = f else { return Ok(()) };
        if *dim & 7 != 1 {
            note("store unmodelled: dim");
            return Ok(());
        }
        let at = |k: usize| -> Result<u32, String> {
            let op = match addr.as_slice() {
                [Operand::Vector { reg, .. }] => Operand::Vector { reg: reg.wrapping_add(k as u8), dwords: 1 },
                [one] => *one,
                many => many[k.min(many.len() - 1)],
            };
            self.read(&op)
        };
        let (x, y) = (at(0)?, at(1)?);
        let mut vals = Vec::new();
        for (k, _) in (0..4).filter(|c| dmask >> c & 1 != 0).enumerate() {
            vals.push(self.read(&Operand::Vector { reg: reg + k as u8, dwords: 1 })?);
        }
        let id = self.wave.sgpr[*code as usize];
        STORES.with(|s| s.borrow_mut().push((id, x, y, vals)));
        Ok(())
    }
}

#[test]
fn hair_visibility_motion_and_albedo_views() {
    let image = |vkfmt, view_dxgi, data| Img::flat(1, 1, vkfmt, view_dxgi, data);
    let vis = image(101, 17, vec![1, 2, 3, 4, 5, 6, 7, 255]);
    assert_eq!(vis.channels(), 2);
    assert_eq!(vis.texel(0, 0), Some([0x04030201, 0xff070605, 0, 1]));
    let motion = image(83, 34, vec![0, 0x3c, 0, 0xc0]);
    assert_eq!(motion.channels(), 2);
    assert_eq!(motion.texel(0, 0).unwrap().map(f32::from_bits), [1., -2., 0., 1.]);
    let albedo = image(43, 28, vec![128, 0, 255, 6]);
    assert_eq!(albedo.texel(0, 0).unwrap().map(f32::from_bits), [128. / 255., 0., 1., 6. / 255.]);
}

#[test]
fn r16_uint_and_stencil_views() {
    // R16_UINT (vk74), what the hair local-shadow weights (`image_gather4` of t1+0x120) are made of.
    let w = Img::flat(1, 1, 74, 57, vec![0x34, 0x12]);
    assert_eq!(w.texel(0, 0), Some([0x1234, 0, 0, 1]));
    // The stencil view (dxgi 22) of a depth-stencil image: `img_dump` keeps the depth aspect only, so the
    // stencil is the `ARCHDIFF_TL_STENCIL` value (default 0) in the green channel.
    let ds = Img::flat(1, 1, 130, 22, vec![0, 0, 0, 0]);
    assert_eq!(ds.texel(0, 0), Some([0, stencil_env().unwrap_or(0), 0, 1]));
}

#[test]
fn rg16_unorm_keeps_both_channels_and_texel_stride() {
    let img = Img::flat(2, 1, 77, 35, vec![0, 0, 255, 255, 0, 128, 52, 18]);
    assert_eq!(img.channels(), 2);
    assert_eq!(img.texel(0, 0).unwrap().map(f32::from_bits), [0., 1., 0., 1.]);
    assert_eq!(img.texel(1, 0).unwrap().map(f32::from_bits), [32768. / 65535., 4660. / 65535., 0., 1.]);
}

#[test]
fn bc6h_uses_block_rows_and_refuses_missing_or_reserved_blocks() {
    // 5x5 spans four blocks. Only the bottom-right block is valid.
    let mut bytes = vec![255; 64];
    bytes[48..].fill(0);
    let mut img = Img::flat(5, 5, 143, 95, bytes);
    assert_eq!(img.texel(4, 4).unwrap().map(f32::from_bits), [0., 0., 0., 1.]);
    assert_eq!(img.texel(0, 4), None);
    assert_eq!(img.texel(5, 4), None);
    assert_eq!(img.texel_z(4, 4, 1), None);
    img.data.pop();
    assert_eq!(img.texel(4, 4), None);
}
