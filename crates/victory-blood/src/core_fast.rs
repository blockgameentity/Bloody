//! Safe Rust wrapper around `blood/kernels/core_fast.blood`: XXH3-128 (default secret, seed 0) of long inputs.

/// Inputs this short take XXH3's scalar paths, which this kernel does not have.
pub const SHORT_MAX: usize = 240;

unsafe extern "C" {
    fn victory_blood_xxh3_long(input: *const u8, len: usize, out: *mut u64, out_len: usize) -> bool;
}

/// Whether this CPU can run the kernel (it is AVX2 code; detection is a cached load).
#[inline]
pub fn available() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

/// The reference XXH3-128 of `input`, or `None` where the kernel does not serve it (short input, no AVX2).
#[inline]
pub fn xxh3_128_long(input: &[u8]) -> Option<u128> {
    if input.len() <= SHORT_MAX || !available() {
        return None;
    }
    let mut acc = [0u64; 8];
    // SAFETY: live slices with their lengths, AVX2 checked; the kernel is 100%-safe signal-safe Blood.
    let ok = unsafe { victory_blood_xxh3_long(input.as_ptr(), input.len(), acc.as_mut_ptr(), acc.len()) };
    ok.then(|| finish(&acc, input.len() as u64))
}

/// The digest of the eight accumulators of an input of `len` bytes.
#[inline]
pub fn finish(acc: &[u64; 8], len: u64) -> u128 {
    /// The default secret from byte 11 on, and from byte 117 on.
    const LOW: [u64; 8] = [
        0x6dd4de1cad21f72c, 0xa44072db979083e9, 0xe679cb1f67b3b7a4, 0xd05a8278e5c0cc4e,
        0x4608b82172ffcc7d, 0x9035e08e2443f774, 0x52283c4c263a81e6, 0x65d088cb00c391bb,
    ];
    const HIGH: [u64; 8] = [
        0xd9c97e9fc83159b4, 0x3483acc5ea647378, 0xfaffa081c5c3ebd3, 0xb751dd0d17eb6313,
        0x29265516d349daf0, 0x7d58be162b9e68d4, 0x7ad1b8f88ffca147, 0x958f3acb45ce31d0,
    ];
    let merge = |secret: &[u64; 8], mut sum: u64| {
        for i in [0, 2, 4, 6] {
            let p = u128::from(acc[i] ^ secret[i]) * u128::from(acc[i + 1] ^ secret[i + 1]);
            sum = sum.wrapping_add(p as u64 ^ (p >> 64) as u64);
        }
        sum = (sum ^ (sum >> 37)).wrapping_mul(0x165667919e3779f9);
        sum ^ (sum >> 32)
    };
    let lo = merge(&LOW, len.wrapping_mul(0x9e3779b185ebca87));
    let hi = merge(&HIGH, !len.wrapping_mul(0xc2b2ae3d27d4eb4f));
    u128::from(lo) | u128::from(hi) << 64
}
