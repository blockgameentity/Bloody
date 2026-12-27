//! The functions neither the console nor Vulkan define to the last bit (sine, cosine, `exp2`, `log2`), in two forms.
//!
//! The reference rounds the exact result; a translation goes through the host's `f32` function of a rounded angle, and its last
//! bit differs. That is nobody's fault, but a program that hashes such a result stores something else altogether.
//! With [`set`] the reference computes them as the translation's simulator does, so a difference that stays has another cause.

use std::cell::Cell;

thread_local!(static ON: Cell<bool> = const { Cell::new(false) });

/// From now on, on this thread: the host's functions (`true`) or the exact ones (`false`, the default).
pub fn set(on: bool) {
    ON.set(on);
}

pub(crate) fn exp2(x: f32) -> f32 {
    if ON.get() { x.exp2() } else { f64::from(x).exp2() as f32 }
}

pub(crate) fn log2(x: f32) -> f32 {
    if ON.get() { x.log2() } else { f64::from(x).log2() as f32 }
}

/// The sine of `x` turns (`quarter` 0) or its cosine (1), exact at the quarter turns: `cos(0.25)` is 0, where the cosine
/// of a rounded `pi / 2` is 6e-17, and a program that divides by it or stores it has something else.
pub(crate) fn turns(x: f32, quarter: i64) -> f32 {
    if x == 0.0 && quarter == 0 {
        return x; // RDNA2 ISA, V_SIN_F32: sin(-0) is -0
    }
    if ON.get() {
        let part = x - x.round_ties_even();
        let angle = part * std::f32::consts::TAU;
        return match quarter {
            0 if part.abs() == 0.5 => 0.0,
            0 => angle.sin(),
            _ if part.abs() == 0.25 => 0.0,
            _ => angle.cos(),
        };
    }
    let t = f64::from(x) - f64::from(x).round();
    let q = (t * 4.0).round();
    let (sin, cos) = ((t - q / 4.0) * std::f64::consts::TAU).sin_cos();
    let v = match (q as i64 + quarter).rem_euclid(4) {
        0 => sin,
        1 => cos,
        2 => -sin,
        _ => -cos,
    };
    (v + 0.0) as f32
}

#[test]
fn quarter_turns_are_exact() {
    let all = |q| [0.0, 0.25, 0.5, 0.75, 1.0, -0.25, 7.5].map(|x| turns(x, q));
    assert_eq!(all(0), [0.0, 1.0, 0.0, -1.0, 0.0, -1.0, 0.0]);
    assert_eq!(all(1), [1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0]);
    assert!(turns(-0.0, 0).is_sign_negative());
    assert!((turns(0.1, 0) - 0.587_785_24).abs() < 1e-6 && (turns(1.9, 1) - 0.809_017).abs() < 1e-6);
}

#[test]
fn both_forms_agree_but_for_the_last_bits() {
    let mut differ = 0;
    for k in 1..4000 {
        let x = k as f32 * 0.000_731;
        let at = || [turns(x, 0), turns(x, 1), exp2(x), log2(x)];
        set(false);
        let exact = at();
        set(true);
        let host = at();
        set(false);
        assert!(exact.iter().zip(&host).all(|(a, b)| (a - b).abs() < 3e-6), "{x}: {exact:?} {host:?}");
        differ += usize::from(exact != host);
    }
    assert!(differ > 100, "the two forms are the same: {differ}");
}
