//! Input knobs of the differential harness that put a program on a path the seeded memory never
//! reaches (a tiled-lighting pixel program with lights in it), identical on both sides.
//!
//! * `ARCHDIFF_TEXEL3D=<v0,v1,v2,v3>` (floats or `0x` bits): what a **3D** image load answers on both
//!   sides, in place of `ARCHDIFF_TEXEL` (which answers every dimension). The reference tells 3D
//!   by the instruction's `dim`; the translation by an `OpImageFetch` with a 3-component
//!   coordinate (a 2D-array fetch looks the same: none is made by the programs this serves). A 3D *sample* of the
//!   translation answers `ARCHDIFF_TEXEL`: give both the same value for a program that samples a 3D image.
//! * `ARCHDIFF_SLOT3D=<hex byte offset>,...`: 32-byte descriptors, by offset in their table window, whose
//!   stamped form carries the 3D dimension tag. The translation reads a load through the alias the
//!   tag names; the default tag (2D) makes it skip a 3D load, whatever `ARCHDIFF_TEXEL3D` says.
//! * `ARCHDIFF_SLOT2DA=<hex byte offset>,...`: the same for the 2D-array tag (a layered `image_store`: under the
//!   default tag the translation writes every layer's texel to layer 0, as it would to a plain 2D image).
//! * `ARCHDIFF_CB=<table sgpr>:<descriptor hex offset>:<byte hex offset>:<v,v,..>[;...]`: words of the
//!   buffer the 16-byte descriptor at `<descriptor offset>` of the table in `<table sgpr>` names,
//!   from `<byte offset>` on (floats or `0x` bits). Both sides read the same bytes.
//! * `ARCHDIFF_SGPR=<n>:<v>,...`: SGPR `n` at the start (the root-constant words a program
//!   reads as constants also change in the translation's block).
//! * `ARCHDIFF_TEXEL_STRICT=1`: `ARCHDIFF_TEXEL` answers only the dimensions the translation reads (2D,
//!   cube/2D-array through the 2D alias); 3D answers `ARCHDIFF_TEXEL3D`; 1D and the rest answer zero on both sides.
//! * `ARCHDIFF_BOOLMASK=1`: a lane-uniform wave mask is `u32::MAX` natively and a bool in bit 0 translated.
//! * Values take `v*N` (N copies). Reference cube ops: `native_cube.rs`.
//!
//! TL_PS_PBR_MATERIAL_STANDARD (70b2acafa6820847, 2026-12-13): `ARCHDIFF_PS_AS_CS=1 ARCHDIFF_STAGE=ps ARCHDIFF_WG=70b2
//! ARCHDIFF_MAX_BYTES=30000 ARCHDIFF_STEPS=2000000 ARCHDIFF_NO_UB=1 ARCHDIFF_NEAR=1 ARCHDIFF_BOOLMASK=1 ARCHDIFF_FLOATS=1
//! ARCHDIFF_TEXEL_STRICT=1 ARCHDIFF_TEXEL=0.25,0.5,0.75,1 ARCHDIFF_TEXEL3D=0x00010001,0,0,0 ARCHDIFF_SLOT3D=140
//! ARCHDIFF_CB='8:2a0:0:1.0,1.0'` (s11 = 1.0 pre-exposure; the light mask word 0x00010001 selects lights 32 and 48,
//! records at `8:360:4000` / `8:360:6000`, flag word +0x18 bit 24 = enabled, +0x3c = 0 skips the shadow-sample loop)
//! `cargo nextest run -p victory-spirv-emit wg_explain --no-capture`; `ARCHDIFF_CUT=3632 ARCHDIFF_LIVE=V14,V11,V16,V9
//! ARCHDIFF_SHOW=1` prints the four export sources, native against translated.

//!
//! `ARCHDIFF_HALF4=1`: every view is a `Buffer<float16_t4>` (`R16G16B16A16_FLOAT`, 8-byte elements):
//! the tensors of the title's GPU networks (`compute_graph_ops`, the ped heads' blendshapes), whose
//! `buffer_{load,store}_format_d16_*` the reference then runs (`native_mem.rs::half4`).
//! Add `ARCHDIFF_U16_SLOTS=0:4,20:4,40:1` for W318's 37c17107. Each entry
//! gives a table offset in hex bytes and the number of UINT16 channels.

use std::cell::RefCell;
use std::collections::BTreeMap;

use super::fake::Mem;
use crate::emitter::ImageDim;

thread_local! {
    /// Bytes laid over memory (by address) on both sides, after the program's own stores.
    pub(super) static BYTES: RefCell<BTreeMap<u64, u8>> = const { RefCell::new(BTreeMap::new()) };
}

/// `ARCHDIFF_HALF4=1` (module doc).
pub(super) fn half4_views() -> bool {
    std::env::var_os("ARCHDIFF_HALF4").is_some()
}

/// The stamp's `+24` word of such a view: stride 8 and the format code of four 16-bit floats
/// (`tests_typed_format.rs`: `(channels - 1) | class << 2 | kind << 4`, low nibble at bit 28, rest at 24).
pub(super) const HALF4_STAMP: u32 = 8 | (3 | 1 << 2) << 28 | 5 << 24;

/// For networks that store binary16 bit patterns in integer views. R16 and
/// R16G16B16A16 descriptors can refer to the same arena at different strides.
pub(super) fn u16_slot(rel: u64) -> Option<(u32, u32)> {
    let list = std::env::var("ARCHDIFF_U16_SLOTS").ok()?;
    u16_format(&list, rel & !31)
}

fn u16_format(list: &str, slot: u64) -> Option<(u32, u32)> {
    list.split(',').find_map(|s| {
        let (offset, channels) = s.split_once(':')?;
        let n = channels.parse::<u32>().ok()?;
        if u64::from_str_radix(offset, 16).ok()? != slot || !matches!(n, 1 | 2 | 4) {
            return None;
        }
        let stride = 2 * n;
        let stamp = ((n - 1) | 4) << 28 | 3 << 24 | stride;
        Some((stride, stamp))
    })
}

#[test]
fn graph_views_match_the_captured_strides_and_type_words() {
    let list = "0:4,20:4,40:1";
    assert_eq!(u16_format(list, 0), Some((8, 0x7300_0008)));
    assert_eq!(u16_format(list, 0x20), Some((8, 0x7300_0008)));
    assert_eq!(u16_format(list, 0x40), Some((2, 0x4300_0002)));
    assert_eq!(u16_format(list, 0x60), None);
}

/// One value: a float, or `0x` bits.
pub(super) fn value(x: &str) -> Option<u32> {
    let x = x.trim();
    match x.strip_prefix("0x") {
        Some(h) => u32::from_str_radix(&h.replace('_', ""), 16).ok(),
        None => x.parse::<f32>().ok().map(f32::to_bits),
    }
}

/// `v,v,v*N`: a value may repeat (`0x3c003c00*128` is a 512-byte record).
fn values(list: &str) -> Option<Vec<u32>> {
    let mut out = Vec::new();
    for x in list.split(',') {
        let (v, n) = match x.split_once('*') {
            Some((v, n)) => (v, n.trim().parse::<usize>().ok()?),
            None => (x, 1),
        };
        out.extend(std::iter::repeat_n(value(v)?, n));
    }
    Some(out)
}

/// `ARCHDIFF_TEXEL3D`: the answer of a 3D load, or `None` (unset or malformed).
pub(super) fn texel3d() -> Option<[f32; 4]> {
    let v = values(&std::env::var("ARCHDIFF_TEXEL3D").ok()?)?;
    let mut out = [0.0; 4];
    for (o, w) in out.iter_mut().zip(v) {
        *o = f32::from_bits(w);
    }
    Some(out)
}

/// The stamped slot word of the descriptor at window offset `rel - 24`, when `ARCHDIFF_SLOT3D` or
/// `ARCHDIFF_SLOT2DA` names it.
pub(super) fn stamped_slot_word(rel: u64) -> Option<u32> {
    let named = |var: &str| {
        std::env::var(var).is_ok_and(|list| {
            list.split(',')
                .filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok())
                .any(|d| d + 24 == rel)
        })
    };
    // Slot 4, as every stamp here, with the dimension tag.
    [("ARCHDIFF_SLOT3D", ImageDim::ThreeD), ("ARCHDIFF_SLOT2DA", ImageDim::TwoDArray)]
        .into_iter()
        .find_map(|(var, dim)| named(var).then(|| 4 | dim.encoded_bits()))
}

/// Applies `ARCHDIFF_CB` for the table windows `(address, size, param)` and the SGPR file `sgpr`
/// (a table's first SGPR holds its window address).
pub(super) fn apply_cb(windows: &[(u64, u64, u64)], sgpr: &[u32]) -> Result<(), String> {
    let Ok(spec) = std::env::var("ARCHDIFF_CB") else { return Ok(()) };
    for entry in spec.split(';').filter(|e| !e.trim().is_empty()) {
        let f: Vec<&str> = entry.splitn(4, ':').collect();
        let [s, d, o, v] = f[..] else { return Err(format!("input: ARCHDIFF_CB entry {entry:?}")) };
        let hex = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).map_err(|_| format!("input: ARCHDIFF_CB number {x:?}"));
        let s: usize = s.trim().parse().map_err(|_| format!("input: ARCHDIFF_CB sgpr {s:?}"))?;
        let at = *sgpr.get(s).ok_or("input: ARCHDIFF_CB sgpr out of range")?;
        let &(_, _, p) = windows
            .iter()
            .find(|(a, ..)| *a as u32 == at)
            .ok_or_else(|| format!("input: ARCHDIFF_CB: no table window at s{s} = {at:#x}"))?;
        // Descriptor granule g names data base D(g + 1) on both sides (`fake.rs`).
        let base = Mem::data_base(p, hex(d)? / 16 + 1) + hex(o)?;
        let words = values(v).ok_or_else(|| format!("input: ARCHDIFF_CB values {v:?}"))?;
        BYTES.with(|b| {
            let mut b = b.borrow_mut();
            for (k, w) in words.iter().enumerate() {
                for j in 0..4 {
                    b.insert(base + 4 * k as u64 + j, (w >> (8 * j)) as u8);
                }
            }
        });
    }
    Ok(())
}

/// `ARCHDIFF_SGPR=<n>:<v>,...` -> `(n, bits)`.
pub(super) fn sgpr_overrides() -> Vec<(usize, u32)> {
    let Ok(spec) = std::env::var("ARCHDIFF_SGPR") else { return Vec::new() };
    spec.split(',')
        .filter_map(|e| {
            let (n, v) = e.split_once(':')?;
            Some((n.trim().trim_start_matches('s').parse().ok()?, value(v)?))
        })
        .collect()
}

pub(super) fn byte(address: u64) -> Option<u8> {
    BYTES.with(|b| b.borrow().get(&address).copied())
}

/// The texel a reference image load of GFX10 `dim` answers (`ARCHDIFF_TEXEL`, `ARCHDIFF_TEXEL3D`), `None` = zero.
/// `ARCHDIFF_TEXEL_STRICT=1`: only the dimensions whose stamped alias the translation reads get a texel (2D
/// `ARCHDIFF_TEXEL`, 3D `ARCHDIFF_TEXEL3D` with `ARCHDIFF_SLOT3D`), as the translation skips the rest;
/// without it `ARCHDIFF_TEXEL` answers every dimension (3D from `ARCHDIFF_TEXEL3D` when set).
pub(super) fn texel_for_dim(dim: u8) -> Option<[f32; 4]> {
    let strict = std::env::var_os("ARCHDIFF_TEXEL_STRICT").is_some();
    match dim & 7 {
        2 => texel3d().or_else(|| if strict { None } else { super::run::texel_constant() }),
        // 2D, and the cube / 2D array a sample reads through the 2D alias (the stamp's tag mismatches).
        1 | 3 | 5 => super::run::texel_constant(),
        _ if strict => None,
        _ => super::run::texel_constant(),
    }
}

/// `ARCHDIFF_BOOLMASK=1`: a scalar wave mask the reference holds as all ones (`s_cselect_b32 s, exec_lo, 0`,
/// `s_and_b32 s, exec_lo, s`) is a lane-uniform `true` the translation stores as `1`; with every lane
/// of the wave running the two are the same value, not a difference.
pub(super) fn bool_mask(want: u32, got: u32) -> bool {
    // The translation keeps a wave mask as a bool in bit 0 (`~true` = `0xfffffffe`, `true` = `1`).
    std::env::var_os("ARCHDIFF_BOOLMASK").is_some()
        && matches!(want, 0 | u32::MAX)
        && matches!(got, 0 | 1 | 0xffff_fffe | u32::MAX)
        && (want != 0) == (got & 1 != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_ones_mask_is_true() {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("ARCHDIFF_BOOLMASK", "1") };
        assert!(bool_mask(u32::MAX, 1) && bool_mask(0, 0));
        assert!(bool_mask(0, 0xffff_fffe) && bool_mask(u32::MAX, u32::MAX));
        assert!(!bool_mask(1, 1) && !bool_mask(u32::MAX, 0) && !bool_mask(0, 1) && !bool_mask(u32::MAX, 0xffff_fffe));
    }

    #[test]
    fn values_parse_floats_and_bits() {
        assert_eq!(values("1.0, 0x00010001,0.25"), Some(vec![1.0f32.to_bits(), 0x0001_0001, 0.25f32.to_bits()]));
        assert_eq!(values("x"), None);
        assert_eq!(values("0x3c003c00*3,1"), Some(vec![0x3c00_3c00, 0x3c00_3c00, 0x3c00_3c00, 1.0f32.to_bits()]));
    }

    #[test]
    fn cb_words_are_visible_to_both_sides() {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("ARCHDIFF_CB", "8:1640:90:0.5,0x3f800000;8:20:0:7") };
        let windows = vec![(0x1000_0000u64, 0x10_0000, 3)];
        apply_cb(&windows, &[0, 0, 0, 0, 0, 0, 0, 0, 0x1000_0000]).unwrap();
        for side in [super::super::fake::Side::Native, super::super::fake::Side::Stamped] {
            let m = Mem::new(1, side, windows.clone());
            let base = Mem::data_base(3, 0x164 + 1) + 0x90;
            assert_eq!(f32::from_bits(m.read(base, 4) as u32), 0.5);
            assert_eq!(m.read(base + 4, 4) as u32, 0x3f80_0000);
            assert_eq!(m.read(Mem::data_base(3, 3), 4) as u32, 7.0f32.to_bits());
        }
        assert!(apply_cb(&windows, &[0; 9]).is_err());
    }

    #[test]
    fn sgpr_and_slot_knobs() {
        // SAFETY: as above.
        unsafe {
            std::env::set_var("ARCHDIFF_SGPR", "s11:0.25,12:0x3f800000");
            std::env::set_var("ARCHDIFF_SLOT3D", "140,2c0");
        }
        assert_eq!(sgpr_overrides(), vec![(11, 0.25f32.to_bits()), (12, 0x3f80_0000)]);
        assert_eq!(stamped_slot_word(0x140 + 24), Some(4 | ImageDim::ThreeD.encoded_bits()));
        assert_eq!(stamped_slot_word(0x141 + 24), None);
    }
}

/// `ARCHDIFF_STAMP_LEN=<bytes>`: the byte length every stamped view has, instead of "unbounded" (`u32::MAX`). For an
/// A/B of two translations' range checks (`tests_exact_ab`): the console side does not follow it.
pub(super) fn stamp_len() -> u32 {
    static LEN: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LEN.get_or_init(|| std::env::var("ARCHDIFF_STAMP_LEN").ok().and_then(|v| v.parse().ok()).unwrap_or(u32::MAX))
}

/// `ARCHDIFF_NEAREST=<size>`: every image is `size` x `size` with one level, and a sample reads the texel a nearest
/// sampler takes, not a value of the coordinate's bits: for an A/B that moves a coordinate inside its texel
/// (`VICTORY_POINT_SNAP_SKIP_OWN`).
pub(super) fn nearest_image() -> Option<u32> {
    static SIZE: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *SIZE.get_or_init(|| std::env::var("ARCHDIFF_NEAREST").ok().and_then(|v| v.parse().ok()))
}

/// `ARCHDIFF_GROUP=<x>,<y>,<z>`: the workgroup id of both sides, in place of the seed's small one.
pub(super) fn group() -> Option<[u32; 3]> {
    let v = std::env::var("ARCHDIFF_GROUP").ok()?;
    let words: Vec<u32> = v.split(',').filter_map(|w| w.trim().parse().ok()).collect();
    words.try_into().ok()
}
