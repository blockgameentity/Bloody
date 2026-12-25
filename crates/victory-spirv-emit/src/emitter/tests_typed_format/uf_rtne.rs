//! `VICTORY_UF_SUBNORM_RTNE`: `R11G11B10_FLOAT` typed-store subnormal rounding (`uf_encode` and
//! `uf_encode_c`) verified on the SPIR-V simulator against an independent IEEE 754 round-to-nearest-even
//! reference.

use super::super::sim;
use super::super::tests::compute_module_with;
use super::super::typed_format::r8_store;
use super::super::{tests_ptr, typed_format, typed_format_branch, typed_format_conv, typed_format_outline};
use super::{DATA, Host, layout, program_at, store_op, word24};

/// Exact software IEEE 754 `f32 -> unsigned float (5-bit exp, `mbits` mantissa, RTNE, neg->0, NaN->0x1f<<m|1)`.
fn ref_uf_encode(bits: u32, mbits: u32) -> u32 {
    if bits >> 31 != 0 {
        return 0;
    }
    let abs = bits & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        return (31 << mbits) | 1;
    }
    if abs >= 0x3880_0000 {
        let sh = 23 - mbits;
        let lsb = (abs >> sh) & 1;
        let half = (1u32 << (22 - mbits)) - 1;
        let r = (abs + half + lsb) >> sh;
        let normal = r - (112 << mbits);
        normal.min(31 << mbits)
    } else {
        let af = f32::from_bits(abs);
        let scale = f32::from_bits((141 + mbits) << 23);
        let dn = (af * scale).round_ties_even() as u32;
        dn.min(31 << mbits)
    }
}

fn ref_pack_r11g11b10(r: u32, g: u32, b: u32) -> u32 {
    ref_uf_encode(r, 6) | (ref_uf_encode(g, 6) << 11) | (ref_uf_encode(b, 5) << 22)
}

fn store_module(regs: [u32; 4], branch: bool, rtne: bool) -> Vec<u8> {
    typed_format::force(Some(true));
    typed_format_outline::force(Some(true));
    typed_format_branch::force(Some(branch));
    typed_format_conv::force_uf_subnorm_rtne(Some(rtne));
    r8_store::force(Some(false));
    let m = tests_ptr::with_ptr_check(false, || compute_module_with(&program_at(regs, store_op(3), 0), 8, layout()));
    r8_store::force(None);
    typed_format_conv::force_uf_subnorm_rtne(None);
    typed_format_branch::force(None);
    typed_format_outline::force(None);
    typed_format::force(None);
    m
}

fn run_store(m: &[u8]) -> u32 {
    let code = (3 - 1) | (3 << 2) | (5 << 4); // R11G11B10_FLOAT
    let mut h = Host::view(word24(4, code), [0xA5; 8]);
    sim::run_hooked(m, &[], &mut h);
    h.word(DATA)
}

#[test]
fn old_path_rounds_subnormal_ties_up_and_new_path_matches_ieee_rtne() {
    // Exact halfway ties between even and odd subnormals:
    // mbits=6: 0.5 * 2^-20 = 0x3500_0000 (even=0, old gives 1)
    // mbits=6: 62.5 * 2^-20 = 0x387A_0000 (even=62, old gives 63)
    // mbits=5: 0.5 * 2^-19 = 0x3580_0000 (even=0, old gives 1)
    let r_tie = (0.5f32 * f32::from_bits((127 - 20) << 23)).to_bits();
    let g_tie = (62.5f32 * f32::from_bits((127 - 20) << 23)).to_bits();
    let b_tie = (0.5f32 * f32::from_bits((127 - 19) << 23)).to_bits();
    let regs = [r_tie, g_tie, b_tie, 0];

    for branch in [false, true] {
        let old = store_module(regs, branch, false);
        let new = store_module(regs, branch, true);
        let got_old = run_store(&old);
        let got_new = run_store(&new);
        let want_old = 1 | (63 << 11) | (1 << 22);
        let want_new = ref_pack_r11g11b10(r_tie, g_tie, b_tie);
        assert_eq!(got_old, want_old, "branch={branch} old should reproduce half-up bug");
        assert_eq!(got_new, want_new, "branch={branch} new should match IEEE RTNE");
        assert_eq!(want_new, 0 | (62 << 11) | (0 << 22));
    }
}

#[test]
fn all_subnormal_ties_boundaries_specials_and_random_match_ref() {
    let mut cases: Vec<[u32; 3]> = Vec::new();
    // Every subnormal midpoint tie for 6-bit (R/G) and 5-bit (B) mantissa.
    let u6 = f32::from_bits((127 - 20) << 23);
    let u5 = f32::from_bits((127 - 19) << 23);
    for k in 0..64u32 {
        let r = ((k as f32) + 0.5) * u6;
        let g = ((63 - k) as f32 + 0.5) * u6;
        let b = (((k % 32) as f32) + 0.5) * u5;
        cases.push([r.to_bits(), g.to_bits(), b.to_bits()]);
    }
    // Critical boundaries, infinities, NaNs, zeros, negatives.
    let specials = [
        0x0000_0000u32,
        0x8000_0000,
        0x0000_0001,
        0x34FF_FFFF,
        0x3500_0000,
        0x3500_0001,
        0x387F_FFFF,
        0x3880_0000,
        0x477E_FFFF,
        0x477F_0000,
        0x7F80_0000,
        0x7FC0_0001,
        0xBF80_0000,
        0xFFFF_FFFF,
    ];
    for chunk in specials.chunks(3) {
        cases.push([chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)]);
    }
    // Deterministic pseudo-random values across exponents.
    let mut s = 0xD1B5_4A32_D192_ED03u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 16) as u32
    };
    for _ in 0..16 {
        cases.push([next(), next(), next()]);
    }

    for branch in [false, true] {
        for &[r, g, b] in &cases {
            let new = store_module([r, g, b, 0], branch, true);
            let got = run_store(&new);
            let want = ref_pack_r11g11b10(r, g, b);
            assert_eq!(got, want, "branch={branch} rgb=({r:#010x},{g:#010x},{b:#010x})");
        }
    }
}
