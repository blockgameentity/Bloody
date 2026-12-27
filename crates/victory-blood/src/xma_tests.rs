use super::kernels;
use victory_formats::xma::{Decoder, RUST};

fn next(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

/// Values over many magnitudes, zeros of both signs, and for `odd` infinities and NaNs too.
fn values(x: &mut u64, n: usize, odd: bool) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let r = next(x);
            match r % 16 {
                0..=2 => 0.0,
                3 => -0.0,
                4 if odd => [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MIN_POSITIVE][(r >> 8) as usize % 4],
                _ => ((r >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2f32.powi((r >> 8) as i32 % 24 - 4),
            }
        })
        .collect()
}

/// The bits; every NaN is one value (which NaN an operation keeps is not defined).
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|v| if v.is_nan() { u32::MAX } else { v.to_bits() }).collect()
}

#[test]
fn imdct_and_window_give_the_bits_of_rust() {
    let Some(blood) = kernels() else { return };
    let mut x = 0x9e37_79b9_7f4a_7c15;
    for n in [128usize, 256, 512] {
        for round in 0..600 {
            let mut input = values(&mut x, n, round % 8 == 7);
            if round < 4 {
                input.fill([0.0, -0.0, 1.0, -1.0][round]);
            }
            let scale = 2.0 / n as f32 / 32768.0;
            let (mut a, mut b) = (vec![0f32; n], vec![7f32; n]);
            (RUST.imdct)(&input, &mut a, scale);
            (blood.imdct)(&input, &mut b, scale);
            assert_eq!(bits(&a), bits(&b), "n {n}, round {round}");
            let window = values(&mut x, n, false);
            let (mut a, mut b) = (input.clone(), input);
            (RUST.window)(&mut a, &window);
            (blood.window)(&mut b, &window);
            assert_eq!(bits(&a), bits(&b), "window {n}, round {round}");
        }
    }
}

/// Every half and its neighbours, the ends of the range, what is no number, and random bits.
#[test]
fn pcm_rounds_as_rust() {
    let Some(blood) = kernels() else { return };
    let mut v = vec![f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, f32::MAX, f32::MIN];
    for i in -65_600i32..65_600 {
        let half = i as f32 / 2.0 / 32768.0;
        v.extend([half.next_down(), half, half.next_up()]);
    }
    let mut x = 0xd1b5_4a32_d192_ed03;
    v.extend((0..200_000).map(|_| f32::from_bits(next(&mut x) as u32)));
    v.truncate(v.len() & !7);
    let (mut a, mut b) = (vec![5i16; 3], vec![5i16; 3]);
    for c in v.chunks(512) {
        let back: Vec<f32> = c.iter().rev().copied().collect();
        for right in [None, Some(&back[..])] {
            (RUST.pcm)(c, right, &mut a);
            (blood.pcm)(c, right, &mut b);
        }
    }
    assert!(a == b);
}

/// Frames of noise, most of them damaged: errors, overlap and samples are the same.
#[test]
fn a_decoder_with_blood_gives_the_samples_of_rust() {
    let Some(blood) = kernels() else { return };
    let mut x = 0x2545_f491_4f6c_dd1d;
    let mut good = 0;
    for channels in [1, 2] {
        let mut rust = Decoder::new(channels, 48_000);
        let mut fast = Decoder::with_kernels(channels, 48_000, blood);
        for round in 0..6000 {
            let mut data: Vec<u8> = (0..4000).map(|_| (next(&mut x) >> 32) as u8).collect();
            // A length of 31,900 bits, one tile layout for both channels.
            data[0] = 0xf9;
            data[1] = 0x39;
            let (mut a, mut b) = (Vec::new(), Vec::new());
            let ra = rust.decode(&data, 32_000, &mut a);
            assert_eq!(ra, fast.decode(&data, 32_000, &mut b), "round {round}");
            assert_eq!(a, b, "{channels} channels, round {round}");
            good += usize::from(ra.is_ok());
        }
        let (mut a, mut b) = (Vec::new(), Vec::new());
        rust.flush(&mut a);
        fast.flush(&mut b);
        assert_eq!(a, b);
    }
    assert!(good > 100, "{good} whole frames");
}

#[test]
#[should_panic(expected = "a window of")]
fn a_window_of_another_length_is_refused() {
    match kernels() {
        Some(k) => (k.window)(&mut [0.0; 128], &[0.0; 256]),
        None => panic!("a window of"),
    }
}
