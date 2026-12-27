//! What a pixel program meets on the console and a compute program does not, for the whole-wave comparison of `pixel_wave.rs`:
//! `v_interp_*`, every channel of every export, and textures whose answer depends on the image, the channel, the coordinate
//! and the level (`ARCHDIFF_TEXEL` answers all alike, so a swapped coordinate or a wrong image went unseen).
//!
//! Both sides ask the same functions ([`attribute`], [`sampled`], [`fetched`]). The console side finds the arguments by the
//! ISA's own rules from the machine code; the translation hands over what its SPIR-V instruction was given. Off unless
//! [`PLAN`] is set on this thread.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;

use victory_isa_ref::half::{pack, to_f16_bits};
use victory_shader::gfx10::{Fields, Operand};
use victory_shader::native::PsInput;

use super::fake::{TSHARP_SHAPE, mix};
use super::native::Native;
use super::native_typed::half_to_f32;
use crate::emitter::{ImageDim, ImageOp, UINT_IMAGE_BIT};

/// What the console side needs to know of the draw.
pub(super) struct Plan {
    pub(super) seed: u64,
    pub(super) inputs: Vec<PsInput>,
    /// `Location`s the module reads as integers.
    pub(super) ints: HashSet<u32>,
    pub(super) exports: Vec<Export>,
    /// `v_interp_mov_f32` of a vertex's own value (`p10`, `p20`, or `p0` of an attribute that is not flat).
    pub(super) vertex_reads: usize,
}

/// One lane's export.
#[derive(Clone, Debug)]
pub(super) struct Export {
    pub(super) lane: usize,
    pub(super) target: u8,
    pub(super) compr: bool,
    pub(super) done: bool,
    /// The dword each enabled channel is taken from (`compr`: channels 0, 1 share one, 2, 3 the other).
    pub(super) words: [Option<u32>; 4],
    /// Channels whose register holds something the reference does not know.
    pub(super) unknown: [bool; 4],
}

thread_local! {
    pub(super) static PLAN: RefCell<Option<Plan>> = const { RefCell::new(None) };
    /// Relative change of every interpolant and texel of the console's side: how far its own result moves with it says
    /// whether a difference is the arithmetic's last bits (`pixel_wave.rs`).
    pub(super) static NUDGE: Cell<f32> = const { Cell::new(0.0) };
}

/// Whether [`Native::pixel_image`] knows `name`.
pub(super) fn reads(name: &str) -> bool {
    name == "image_get_resinfo" || ["image_load", "image_sample", "image_gather4"].iter().any(|n| name.starts_with(n))
}

pub(super) fn on() -> bool {
    PLAN.with(|p| p.borrow().is_some())
}

/// Decodes a `MODE` write into `Some(true)` for round-toward-zero (mode 3), `Some(false)` for
/// other modes, or `None` when bits 3:2 are left unchanged.
pub(super) fn mode16_rtz(name: &str, f: &Fields) -> Option<bool> {
    let m = match (name, f) {
        ("s_round_mode", Fields::Sopp { imm }) => (imm >> 2 & 3) as u8,
        ("s_setreg_imm32_b32" | "s_setreg_b32", Fields::Sop { src, imm: Some(h), .. }) => {
            let (id, off, size) = (u32::from(*h) & 0x3F, u32::from(*h) >> 6 & 0x1F, (u32::from(*h) >> 11 & 0x1F) + 1);
            if id != 1 || off >= 4 || off + size <= 2 {
                return None;
            }
            match src.first() {
                Some(&Operand::Literal(x)) if off <= 2 && off + size >= 4 => (x >> (2 - off) & 3) as u8,
                _ => 0,
            }
        }
        _ => return None,
    };
    Some(m == 3)
}

/// The word channel `ch` of the interpolant at `location` holds at `lane`: lanes are quads (`x = lane & 1`,
/// `y = lane >> 1 & 1`), 16 lanes a triangle. Flat ones are the triangle's, a third of them small integers.
pub(super) fn attribute(seed: u64, location: u32, ch: u8, lane: usize, flat: bool, int: bool) -> u32 {
    let key = mix(seed ^ 0xa77 << 40 ^ u64::from(location) << 8 ^ u64::from(ch));
    let h = |k: u64| mix(key ^ k << 17);
    let unit = |k: u64| (h(k) >> 40) as f32 / (1u64 << 24) as f32;
    let triangle = lane as u64 >> 4;
    // Seeds take turns: values as a colour or a texture coordinate has them, and values of either sign.
    let place = |u: f32| if seed & 1 == 0 { u } else { 4.0 * u - 2.0 };
    if int || flat && mix(seed ^ u64::from(location) << 9) % 3 == 0 {
        return (h(100 + triangle) % 13) as u32;
    }
    if flat {
        return place(unit(200 + triangle)).to_bits();
    }
    let (x, y) = ((lane & 1) as f32, (lane >> 1 & 1) as f32);
    let quad = unit(300 + lane as u64 / 4);
    let v = 0.7 * unit(1) + 0.25 * quad + 0.02 * (unit(2) - 0.4) * x + 0.02 * (unit(3) - 0.4) * y + 0.01;
    place(v).to_bits()
}

/// A sample's channel `ch` of the image in `slot`: smooth, in 0.05..=0.95, another function for each image and channel.
/// `more`: the level, bias or gradients.
pub(super) fn sampled(slot: u32, ch: u32, at: [f32; 3], more: f32) -> f32 {
    let key = mix(u64::from(slot) << 8 ^ u64::from(ch) ^ 0x5a << 50);
    let h = |k: u64| (mix(key ^ k << 20) >> 40) as f64 / (1u64 << 24) as f64;
    let phase = 6.0 * h(0) + (0..3).map(|k| f64::from(at[k]) * (0.6 + h(1 + k as u64))).sum::<f64>() + f64::from(more);
    if !phase.is_finite() { 0.25 } else { (0.5 + 0.45 * phase.sin()) as f32 }
}

/// A texel of the image in `slot`, as its word: any other coordinate is another value.
pub(super) fn fetched(slot: u32, ch: u32, at: [i32; 3], uint: bool) -> u32 {
    let h = mix(u64::from(slot) << 40 ^ u64::from(ch) << 60 ^ u64::from(at[0] as u32) ^ (u64::from(at[1] as u32) << 21) ^ mix(at[2] as u64));
    if uint { (h >> 20) as u32 & 0x3f } else { ((h >> 44) as f32 / (1u64 << 20) as f32).to_bits() }
}

/// The slot, tag and integer format of the image a T# names: `pixel_wave.rs` writes them in word 0 of those it lays; the
/// seeded windows stamp every other record as slot 4, 2D. A word outside every window has no `VIEW` tag, so the
/// translation reads slot 0 (the stand-in).
fn image_of(word0: u32) -> (u32, u32, bool) {
    if word0 >> 24 & 0xf == LAID {
        return (word0 & 0xffff, word0 & 0x7000_0000, word0 & UINT_IMAGE_BIT != 0);
    }
    if word0 == super::fake::MAGIC {
        return (4, 0, false);
    }
    (0, 0, false)
}

/// Marks word 0 of a T# with its slot word (bits 24..28 are free there).
pub(super) fn laid_word(stamp: u32) -> u32 {
    stamp & 0xf0ff_ffff | LAID << 24
}

const LAID: u32 = 0xa;

/// The coordinates the host's view of tag `tag` takes for an instruction of `dim`: how many of the three, or `None` where no
/// view fits and the read is zero by design (`with_sample_alias`).
fn seen(dim: u8, op: ImageOp, tag: u32) -> Option<usize> {
    let own = ImageDim::for_op(dim, op);
    if own.encoded_bits() == tag {
        return Some(own.int_coords());
    }
    match own {
        // A 2D instruction on an array view: layer 0.
        ImageDim::TwoD if tag == ImageDim::TwoDArray.encoded_bits() && op == ImageOp::Sample => Some(2),
        d if d.is_extended() && d.legacy() == ImageDim::TwoD && tag == 0 => Some(2),
        _ => None,
    }
}

const COORDS: [usize; 8] = [1, 2, 3, 3, 2, 3, 3, 4];
const GRADS: [usize; 8] = [1, 2, 3, 2, 1, 2, 2, 2];

impl Native<'_> {
    fn lane_word(&self, k: usize, addr: &[Operand]) -> Result<u32, String> {
        match addr {
            [Operand::Vector { reg, .. }] => self.read(&Operand::Vector { reg: reg.wrapping_add(k as u8), dwords: 1 }),
            many => self.read(many.get(k).ok_or("ref: image address")?),
        }
    }

    /// `v_interp_*` at the lane.
    pub(super) fn interpolate(&mut self, name: &str, f: &Fields) -> Result<(), String> {
        let (dst, attr, vertex, v) = match f {
            Fields::Vintrp { dst, src, attr } => (*dst, *attr, *src, None),
            Fields::Valu(v) => (v.dst.ok_or("ref: interp")?, *v.src.first().ok_or("ref: interp")?, Operand::Const(9), Some(v)),
            _ => return Err(format!("ref: {name}")),
        };
        if self.wave.exec >> self.lane & 1 == 0 {
            return Ok(());
        }
        if name.contains("_p1") {
            self.tainting = true;
            return self.write32(&dst, 0);
        }
        self.tainting = false;
        let Operand::Attr { index, chan, high } = attr else { return Err(format!("ref: attribute of {name}")) };
        let lane = self.lane;
        let word = PLAN.with(|p| -> Result<u32, String> {
            let mut p = p.borrow_mut();
            let p = p.as_mut().ok_or("ref: interpolation operand")?;
            let i = *p.inputs.iter().find(|i| i.attr == index).ok_or("ref: an attribute the signature lacks")?;
            let at = |high: bool, ch: u8| {
                let location = if high && i.pack2 { victory_shader::pack2::high_location(i.row) } else { 8 + u32::from(i.row) };
                let w = attribute(p.seed, location, ch, lane, i.flat, p.ints.contains(&location));
                if i.flat { w } else { (f32::from_bits(w) * (1.0 + NUDGE.get())).to_bits() }
            };
            if name == "v_interp_mov_f32" {
                let corner = !i.flat || vertex != Operand::Const(2);
                p.vertex_reads += usize::from(corner);
                if corner && vertex != Operand::Const(2) {
                    return Ok(0);
                }
                // The parameter dword itself: a 16-bit row is one half of it.
                let half = |w: u32| to_f16_bits(f32::from_bits(w), true);
                return Ok(match (i.fp16, i.pack2) {
                    (false, _) => at(false, chan),
                    (true, false) => u32::from(half(at(false, chan))),
                    (true, true) => pack(half(at(false, chan)), half(at(true, chan))),
                });
            }
            Ok(at(high, chan))
        })?;
        let Some(v) = v.filter(|_| name == "v_interp_p2_f16") else { return self.write32(&dst, word) };
        if v.neg | v.abs != 0 {
            return Err(format!("ref: modifier on {name}"));
        }
        let mut x = f32::from_bits(word) * [1.0, 2.0, 4.0, 0.5][usize::from(v.omod & 3)];
        if v.clamp {
            x = x.clamp(0.0, 1.0);
        }
        let half = if self.round_rtz {
            victory_isa_ref::half::to_f16_bits_rtz(x, true)
        } else {
            to_f16_bits(x, true)
        };
        let old = self.read(&dst)?;
        let whole = if v.opsel & 8 != 0 { pack(old as u16, half) } else { pack(half, (old >> 16) as u16) };
        self.write32(&dst, whole)
    }

    /// Every channel of an export at the lane.
    pub(super) fn pixel_export(&mut self, f: &Fields) -> Result<(), String> {
        let Fields::Exp { target, src, compr, done, .. } = f else { return Ok(()) };
        if self.wave.exec >> self.lane & 1 == 0 {
            return Ok(());
        }
        let (mut words, mut unknown) = ([None; 4], [false; 4]);
        for (k, s) in src.iter().enumerate() {
            if let Some(op) = s {
                words[k] = Some(self.read(op)?);
                unknown[k] = self.tainted(op);
            }
        }
        let e = Export { lane: self.lane, target: *target, compr: *compr, done: *done, words, unknown };
        PLAN.with(|p| p.borrow_mut().as_mut().expect("on").exports.push(e));
        Ok(())
    }

    /// `image_load*`, `image_sample*`, `image_gather4*` and `image_get_resinfo` at the lane; `false` for anything else.
    pub(super) fn pixel_image(&mut self, name: &str, f: &Fields) -> Result<bool, String> {
        let Fields::Image { data: Operand::Vector { reg, .. }, addr, rsrc: Operand::Scalar { code, .. }, sampler, dmask, dim, a16, d16, tfe: false, .. } = f
        else {
            return Err(format!("ref: operands of {name}"));
        };
        if self.wave.exec >> self.lane & 1 == 0 {
            return Ok(true);
        }
        self.tainting = addr.iter().any(|a| self.tainted(a));
        let (slot, tag, uint) = image_of(self.wave.sgpr[usize::from(*code)]);
        let kind = usize::from(*dim & 7);
        let half = |w: u32, k: usize| half_to_f32((w >> (16 * (k & 1))) as u16);
        let mut out = [0u32; 4];
        let gather = name.starts_with("image_gather4");
        if name == "image_get_resinfo" {
            let shape = TSHARP_SHAPE.with(Cell::get);
            let (Some([w, h, d, levels]), Some(_)) = (shape.filter(|_| slot != 4 && slot != 0), seen(*dim, ImageOp::Query, tag)) else { return Ok(false) };
            let deep = !matches!(kind, 0 | 1 | 6);
            out = [w, if matches!(kind, 0 | 4) { 1 } else { h }, if !deep { 1 } else if kind == 4 { h } else { d }, if kind >= 6 { 1 } else { levels }];
        } else if name.starts_with("image_load") {
            let mut at = [0i32; 3];
            for (k, x) in at.iter_mut().enumerate().take(COORDS[kind].min(3)) {
                *x = if *a16 { (self.lane_word(k / 2, addr)? >> (16 * (k & 1)) & 0xffff) as i32 } else { self.lane_word(k, addr)? as i32 };
            }
            if slot != 0 && let Some(n) = seen(*dim, ImageOp::Load, tag) {
                at[n..].fill(0);
                out = std::array::from_fn(|c| fetched(slot, c as u32, at, uint));
            }
        } else {
            let mods = crate::emitter::image_sample::parse_sample_mods(name);
            let mut cursor = 0;
            let mut next = |n: &Self| -> Result<u32, String> {
                cursor += 1;
                n.lane_word(cursor - 1, addr)
            };
            let offset = if mods.offset { next(self)? } else { 0 };
            let mut more = 0.0;
            if mods.bias {
                let w = next(self)?;
                more += level_term(BIAS, if *a16 { half(w, 0) } else { f32::from_bits(w) });
            }
            let reference = if mods.compare { Some(f32::from_bits(next(self)?)) } else { None };
            if mods.derivs {
                let packed = *a16 || name.contains("g16");
                for way in 0..2 {
                    let words = if packed { GRADS[kind].div_ceil(2) } else { GRADS[kind] };
                    let w: Vec<u32> = (0..words).map(|_| next(self)).collect::<Result<_, _>>()?;
                    for k in 0..GRADS[kind].min(2) {
                        more += level_term(GRAD + 2 * way + k as u32, if packed { half(w[k / 2], k) } else { f32::from_bits(w[k]) });
                    }
                }
            }
            let tail = COORDS[kind] + usize::from(mods.lod || mods.clamp);
            let mut c = [0f32; 5];
            let first = cursor;
            for (k, x) in c.iter_mut().enumerate().take(tail) {
                *x = if *a16 { half(self.lane_word(first + k / 2, addr)?, k) } else { f32::from_bits(self.lane_word(first + k, addr)?) };
            }
            if mods.lod {
                more += level_term(LOD, c[COORDS[kind]]);
            }
            if (slot != 0 || !mods.compare) && let Some(n) = seen(*dim, ImageOp::Sample, tag) {
                let mut at = [c[0], c[1], c[2]];
                if kind == 3 && n == 3 {
                    // Cube: face coordinates run over 1..2, eight faces a slice.
                    at = [at[0] - 1.0, at[1] - 1.0, at[2] - 2.0 * (at[2] * 0.125).floor()];
                }
                at[n..].fill(0.0);
                if gather && mods.offset {
                    let [w, h, ..] = TSHARP_SHAPE.with(Cell::get).unwrap_or([1; 4]);
                    for (k, size) in [(0, w), (1, h)] {
                        at[k] += ((offset >> (8 * k) << 26) as i32 >> 26) as f32 / size as f32;
                    }
                }
                let nudge = 1.0 + NUDGE.get();
                let at = at.map(|x| x * nudge);
                let texel = |c: u32| sampled(slot, c, at, if gather { 0.0 } else { more });
                let passes = |x: f32| {
                    let func = match sampler {
                        Some(Operand::Scalar { code, .. }) if *code < 100 => self.wave.sgpr[usize::from(*code)] >> 12 & 7,
                        _ => 0,
                    };
                    let r = reference.unwrap_or(0.0);
                    let yes = [false, r < x, r == x, r <= x, r > x, r != x, r >= x, true][func as usize];
                    f32::from(u8::from(yes))
                };
                let part = if mods.compare { 0 } else { dmask.trailing_zeros().min(3) };
                out = std::array::from_fn(|c| match (gather, mods.compare) {
                    (true, false) => texel(part),
                    (false, false) => texel(c as u32),
                    _ => passes(texel(0)),
                }
                .to_bits());
            }
        }
        let mask = if gather || *dmask == 0 { 15 } else { *dmask };
        let words: Vec<u32> = (0..4).filter(|c| mask >> c & 1 != 0).map(|c| out[c]).collect();
        let to = |k: usize| Operand::Vector { reg: reg.wrapping_add(k as u8), dwords: 1 };
        if !*d16 {
            for (k, w) in words.iter().enumerate() {
                self.write32(&to(k), *w)?;
            }
            return Ok(true);
        }
        let short = |w: Option<&u32>| w.map_or(0, |w| if uint { *w as u16 } else { to_f16_bits(f32::from_bits(*w), true) });
        for (k, two) in words.chunks(2).enumerate() {
            self.write32(&to(k), pack(short(two.first()), short(two.get(1))))?;
        }
        Ok(true)
    }
}

/// Which level argument [`level_term`] weighs.
pub(super) const LOD: u32 = 0;
pub(super) const BIAS: u32 = 1;
pub(super) const GRAD: u32 = 2;

/// What a level, a bias or one gradient component adds to a sample's argument.
pub(super) fn level_term(which: u32, x: f32) -> f32 {
    x * [0.31, 0.17, 0.23, 0.29, 0.37, 0.41][which as usize]
}
