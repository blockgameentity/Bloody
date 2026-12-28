//! One synthetic picture for both sides of the whole-workgroup diff: what a sample and a load
//! answer depends on the texel, so a program that reads the wrong texel gives another result
//! (`ARCHDIFF_TEXEL` answers every texel alike). Installed by a test on its own thread.
//!
//! A sample is a point sample of mip 0, clamped to the edge: the console rounds the coordinate to
//! 1/256 of a texel and takes the floor (`point_snap.rs`); the module has already moved it to that
//! texel. Only for programs whose samplers are such, and with one size for all sampled images.

use std::cell::{Cell, RefCell};

use victory_shader::gfx10::{Fields, Operand};

use super::native::Native;

type Texels = Box<dyn Fn(u32, u32) -> f32>;

pub(super) struct Pictures {
    /// The sampled image's size.
    pub size: [u32; 2],
    /// Its first channel (the others read 0).
    pub sampled: Texels,
    /// The first channel of the image that is loaded, at any coordinate.
    pub loaded: Texels,
}

thread_local! {
    pub(super) static PICTURES: RefCell<Option<Pictures>> = const { RefCell::new(None) };
    /// In place of [`PICTURES`], for a program that only loads: channel `.2` of texel `(.0, .1)`, of
    /// every image alike (the binding is not in it).
    #[allow(clippy::type_complexity)] pub(super) static COLOURS: Cell<Option<fn(u32, u32, u32) -> f32>> = const { Cell::new(None) };
}

/// The reference's `image_load` of a 2D image under [`COLOURS`].
fn native_colours(n: &mut Native, name: &str, f: &Fields, colour: fn(u32, u32, u32) -> f32) -> Result<bool, String> {
    let Fields::Image { data: Operand::Vector { reg, .. }, addr, dmask, dim, a16, d16: false, tfe: false, .. } = f else {
        return Err(format!("ref: colours: {name} operands"));
    };
    if *dim & 7 != 1 || name != "image_load" {
        return Err(format!("ref: colours: {name} of dim {dim}"));
    }
    if n.wave.exec >> n.lane & 1 == 0 {
        return Ok(true);
    }
    let word = |k: usize| match addr.as_slice() {
        [Operand::Vector { reg, .. }] => n.read(&Operand::Vector { reg: reg + k as u8, dwords: 1 }),
        many => n.read(&many[k]),
    };
    let first = word(0)?;
    let [x, y] = if *a16 { [first & 0xffff, first >> 16] } else { [first, word(1)?] };
    for (k, channel) in (0..4).filter(|c| dmask >> c & 1 != 0).enumerate() {
        n.write32(&Operand::Vector { reg: reg + k as u8, dwords: 1 }, colour(x, y, channel).to_bits())?;
    }
    Ok(true)
}

/// The texel a point sample at `u` (0..1) reads of `size`, on the console.
pub(super) fn point_texel(u: f32, size: u32) -> u32 {
    let fixed = (f64::from(u) * f64::from(size) * 256.0).round();
    (fixed / 256.0).floor().clamp(0.0, f64::from(size - 1)) as u32
}

/// The reference's `image_sample_lz` / `image_load` of a 2D image; `false` without pictures.
pub(super) fn native(n: &mut Native, name: &str, f: &Fields) -> Result<bool, String> {
    if let Some(colour) = COLOURS.get() {
        return native_colours(n, name, f, colour);
    }
    if PICTURES.with(|p| p.borrow().is_none()) {
        return Ok(false);
    }
    let Fields::Image { data: Operand::Vector { reg, .. }, addr, dmask, dim, a16: false, d16: false, tfe: false, .. } = f else {
        return Err(format!("ref: pictures: {name} operands"));
    };
    if *dim & 7 != 1 || !matches!(name, "image_sample_lz" | "image_load") {
        return Err(format!("ref: pictures: {name} of dim {dim}"));
    }
    if n.wave.exec >> n.lane & 1 == 0 {
        return Ok(true);
    }
    let word = |k: usize| match addr.as_slice() {
        [Operand::Vector { reg, .. }] => n.read(&Operand::Vector { reg: reg + k as u8, dwords: 1 }),
        many => n.read(&many[k]),
    };
    let at = [word(0)?, word(1)?];
    let value = PICTURES.with(|p| {
        let p = p.borrow();
        let p = p.as_ref().expect("looked above");
        if name == "image_load" {
            return (p.loaded)(at[0], at[1]);
        }
        (p.sampled)(point_texel(f32::from_bits(at[0]), p.size[0]), point_texel(f32::from_bits(at[1]), p.size[1]))
    });
    let (reg, dmask) = (*reg, *dmask);
    for (k, channel) in (0..4).filter(|c| dmask >> c & 1 != 0).enumerate() {
        let v = if channel == 0 { value } else { 0.0 };
        n.write32(&Operand::Vector { reg: reg + k as u8, dwords: 1 }, v.to_bits())?;
    }
    Ok(true)
}

/// The module's sample (`op` 87..=94) or fetch (95) at the coordinate words `coord`.
pub(super) fn translated(op: u32, channel: u32, coord: &[u32]) -> Option<f32> {
    if let (Some(colour), 95, &[x, y, ..]) = (COLOURS.get(), op, coord) {
        return Some(colour(x, y, channel));
    }
    PICTURES.with(|p| {
        let p = p.borrow();
        let p = p.as_ref()?;
        let [x, y] = [*coord.first()?, *coord.get(1)?];
        if channel != 0 {
            return Some(0.0);
        }
        let texel = |w: u32, size: u32| (f64::from(f32::from_bits(w)) * f64::from(size)).floor().clamp(0.0, f64::from(size - 1)) as u32;
        Some(if op == 95 { (p.loaded)(x, y) } else { (p.sampled)(texel(x, p.size[0]), texel(y, p.size[1])) })
    })
}

/// An image query of the module: the sampled image's size, one level.
pub(super) fn query(op: u32) -> Option<[u32; 3]> {
    PICTURES.with(|p| p.borrow().as_ref().map(|p| if op == 106 { [1; 3] } else { [p.size[0], p.size[1], 1] }))
}
