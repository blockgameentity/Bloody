//! The decoder's arithmetic, replaceable: the caller of [`super::Decoder::with_kernels`] may hand in faster versions.

/// Three loops of a frame. Any version must give the bits of [`RUST`].
#[derive(Debug)]
pub struct Kernels {
    /// Half-length inverse MDCT: coefficients, samples (as many), scale. 128, 256 or 512 of them.
    pub imdct: fn(&[f32], &mut [f32], f32),
    /// Window and overlap-add in place: block, rising half of the window (of the same length, 128, 256 or 512).
    pub window: fn(&mut [f32], &[f32]),
    /// Appends samples as 16-bit PCM, two channels interleaved. The channels have one length, a multiple of 8.
    pub pcm: fn(&[f32], Option<&[f32]>, &mut Vec<i16>),
}

/// The versions of this crate.
pub static RUST: Kernels = Kernels {
    imdct: super::imdct_half,
    window: super::window_overlap,
    pcm,
};

fn pcm(left: &[f32], right: Option<&[f32]>, out: &mut Vec<i16>) {
    for (i, &l) in left.iter().enumerate() {
        out.push(super::to_i16(l));
        if let Some(right) = right {
            out.push(super::to_i16(right[i]));
        }
    }
}
