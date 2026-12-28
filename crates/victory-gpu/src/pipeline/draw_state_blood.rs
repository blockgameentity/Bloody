//! Blood AVX2 `DynamicMeta` diff glue for [`super::draw_state`] (`VICTORY_BLOOD_HOOKS_FAST`).

use super::{DynamicMeta, State};

#[inline]
fn opt_u32_word(v: Option<u32>) -> u64 {
    v.map_or(u64::MAX, u64::from)
}

/// Losslessly packs a [`DynamicMeta`] into the 20-`u64` (160 B) layout consumed by
/// `victory_blood::hooks_fast::dynamic_meta_diff`.
#[inline]
pub(super) fn pack_meta(m: &DynamicMeta) -> [u64; victory_blood::hooks_fast::META_WORDS] {
    let ds = m.depth_stencil.unwrap_or([0; 3]);
    let db = m.depth_bias.unwrap_or([0; 3]);
    let bn = m.depth_bounds.unwrap_or([0; 2]);
    let bf = m.blend_factor.unwrap_or([0.0; 4]);
    let clip = match m.depth_clip {
        None => 0u64,
        Some(false) => 1u64,
        Some(true) => 2u64,
    };
    let flags = u64::from(m.depth_stencil.is_some())
        | (u64::from(m.raster.is_some()) << 1)
        | (u64::from(m.depth_bias.is_some()) << 2)
        | (u64::from(m.depth_bounds.is_some()) << 3)
        | (u64::from(m.blend_factor.is_some()) << 4);
    let ds01 = u64::from(ds[0]) | (u64::from(ds[1]) << 32);
    let ds2_r = u64::from(ds[2]) | (u64::from(m.raster.unwrap_or(0)) << 32);
    let db01 = u64::from(db[0]) | (u64::from(db[1]) << 32);
    let db2_c = u64::from(db[2]) | (clip << 32);
    let bn01 = u64::from(bn[0]) | (u64::from(bn[1]) << 32);
    let bf01 = u64::from(bf[0].to_bits()) | (u64::from(bf[1].to_bits()) << 32);
    let bf23 = u64::from(bf[2].to_bits()) | (u64::from(bf[3].to_bits()) << 32);
    [
        opt_u32_word(m.topology),
        opt_u32_word(m.stride),
        opt_u32_word(m.blend),
        m.bind_shaders.0 as u64,
        m.bind_shaders.1 as u64,
        m.elements.0 as u64,
        m.elements.1 as u64,
        m.writes.0 as u64,
        m.writes.1 as u64,
        m.blend_rest.0 as u64,
        m.blend_rest.1 as u64,
        m.formats.map_or(0, |p| p as u64),
        ds01,
        ds2_r,
        db01,
        db2_c,
        bn01,
        flags,
        bf01,
        bf23,
    ]
}

#[inline]
pub(super) fn diff_meta(before: &DynamicMeta, after: &State) -> u8 {
    let after_meta = DynamicMeta::of(after);
    let b = pack_meta(before);
    let a = pack_meta(&after_meta);
    victory_blood::hooks_fast::dynamic_meta_diff(&b, &a) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::topology;

    #[test]
    fn dynamic_meta_diff_matches_scalar_across_all_fields() {
        if !victory_blood::hooks_fast::supported() {
            return;
        }
        let base = State::default();
        let mut s_topo = base.clone();
        s_topo.topology = Some(4);
        let mut s_rect = base.clone();
        assert_eq!(topology::RECTANGLES, 17, "must match HF_TOPO_RECTANGLES in hooks_fast.blood");
        s_rect.topology = Some(topology::RECTANGLES);
        let mut s_stride = base.clone();
        s_stride.stride = Some(32);
        let mut s_blend = base.clone();
        s_blend.blend = Some(0x1234);
        let mut s_ds = base.clone();
        s_ds.depth_stencil = Some([1, 2, 3]);
        let mut s_raster = base.clone();
        s_raster.raster = Some(7);
        let mut s_bias = base.clone();
        s_bias.depth_bias = Some([1, 2, 3]);
        let mut s_clip = base.clone();
        s_clip.depth_clip = Some(true);
        let mut s_bounds = base.clone();
        s_bounds.depth_bounds = Some([0, 0x3f80_0000]);
        let mut s_bf = base.clone();
        s_bf.blend_factor = Some([0.5, 0.25, 0.75, 1.0]);
        let mut s_elems = base.clone();
        s_elems.elements = std::sync::Arc::from([(1u32, 0u32, 0u32)]);
        let mut s_writes = base.clone();
        s_writes.writes = std::sync::Arc::from([0xfu8]);
        let mut s_rest = base.clone();
        s_rest.blend_rest = std::sync::Arc::from([0x99u32]);
        let mut s_fmt = base.clone();
        s_fmt.formats = Some(std::sync::Arc::new((vec![97], Some(126))));

        let states = [
            base, s_topo, s_rect, s_stride, s_blend, s_ds, s_raster, s_bias,
            s_clip, s_bounds, s_bf, s_elems, s_writes, s_rest, s_fmt,
        ];
        for b in &states {
            let bm = DynamicMeta::of(b);
            for a in &states {
                assert_eq!(diff_meta(&bm, a), bm.diff_scalar(a));
            }
        }
    }
}
