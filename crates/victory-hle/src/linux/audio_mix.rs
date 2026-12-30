//! Spatial downmix, equal-power azimuth panning, channel layout conversion,
//! linear resampling, and minimal RIFF IEEE-float WAV dumping.

use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_4, PI};
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

/// Host audio device channel layout (standard WAVE/Windows speaker order):
/// - `Stereo`: `[FL, FR]`
/// - `Surround51`: `[FL, FR, FC, LFE, SL, SR]`
/// - `Surround71`: `[FL, FR, FC, LFE, BL, BR, SL, SR]`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Stereo,
    Surround51,
    Surround71,
}

impl Layout {
    /// Picks the host layout matching `channels` reported by `cpal`.
    pub fn from_channels(channels: usize) -> Self {
        if channels >= 8 {
            Self::Surround71
        } else if channels >= 6 {
            Self::Surround51
        } else {
            Self::Stereo
        }
    }

    pub const fn channels(self) -> usize {
        match self {
            Self::Stereo => 2,
            Self::Surround51 => 6,
            Self::Surround71 => 8,
        }
    }
}

/// Gains into `[FL, FR, FC, LFE, BL, BR, SL, SR]` (first `layout.channels()`
/// slots are active) for one Windows 7.1.4 static speaker bit (`0x1..=0x800`).
///
/// Height channels (`TopFrontLeft` `0x100`, `TopFrontRight` `0x200`,
/// `TopBackLeft` `0x400`, `TopBackRight` `0x800`) fold into their corresponding
/// ear-level pairs at `-3 dB` (`FRAC_1_SQRT_2`).
pub fn bed_gains(speaker_bit: u32, layout: Layout) -> [f32; 8] {
    let mut g = [0.0f32; 8];
    const H: f32 = FRAC_1_SQRT_2; // -3 dB height fold
    match layout {
        Layout::Stereo => match speaker_bit {
            0x1 => g[0] = 1.0,                                 // FL
            0x2 => g[1] = 1.0,                                 // FR
            0x4 => { g[0] = H; g[1] = H; }                     // FC (-3 dB)
            0x8 => { g[0] = 0.5; g[1] = 0.5; }                 // LFE (-6 dB)
            0x10 | 0x40 => g[0] = H,                           // BL / SL -> FL (-3 dB)
            0x20 | 0x80 => g[1] = H,                           // BR / SR -> FR (-3 dB)
            0x100 | 0x400 => g[0] = H,                         // TopFL / TopBL -> FL (-3 dB)
            0x200 | 0x800 => g[1] = H,                         // TopFR / TopBR -> FR (-3 dB)
            _ => {}
        },
        Layout::Surround51 => match speaker_bit {
            0x1 => g[0] = 1.0,                                 // FL
            0x2 => g[1] = 1.0,                                 // FR
            0x4 => g[2] = 1.0,                                 // FC
            0x8 => g[3] = 1.0,                                 // LFE
            0x10 | 0x40 => g[4] = 1.0,                         // BL / SL -> SL
            0x20 | 0x80 => g[5] = 1.0,                         // BR / SR -> SR
            0x100 => g[0] = H,                                 // TopFL -> FL (-3 dB)
            0x200 => g[1] = H,                                 // TopFR -> FR (-3 dB)
            0x400 => g[4] = H,                                 // TopBL -> SL (-3 dB)
            0x800 => g[5] = H,                                 // TopBR -> SR (-3 dB)
            _ => {}
        },
        Layout::Surround71 => match speaker_bit {
            0x1 => g[0] = 1.0,                                 // FL
            0x2 => g[1] = 1.0,                                 // FR
            0x4 => g[2] = 1.0,                                 // FC
            0x8 => g[3] = 1.0,                                 // LFE
            0x10 => g[4] = 1.0,                                // BL
            0x20 => g[5] = 1.0,                                // BR
            0x40 => g[6] = 1.0,                                // SL
            0x80 => g[7] = 1.0,                                // SR
            0x100 => g[0] = H,                                 // TopFL -> FL (-3 dB)
            0x200 => g[1] = H,                                 // TopFR -> FR (-3 dB)
            0x400 => g[4] = H,                                 // TopBL -> BL (-3 dB)
            0x800 => g[5] = H,                                 // TopBR -> BR (-3 dB)
            _ => {}
        },
    }
    g
}

/// Hard safety bound applied after the soft limiter.
pub const SAFETY_CEILING: f32 = 0.98;
/// Soft-knee onset and ceiling for [`SoftLimiter`].
const LIMITER_THRESHOLD: f32 = 0.85;
const LIMITER_CEILING: f32 = 0.95;

/// Replaces `NaN` or `±Inf` audio samples with `0.0`.
#[inline]
pub fn sanitize_sample(sample: f32) -> f32 {
    if sample.is_finite() { sample } else { 0.0 }
}

/// Energy-preserving headroom factor for folding a 7.1.4 static bed into `layout`
/// so all 12 full-scale channels summed together stay near 0 dBFS instead of +14 dB.
#[inline]
pub const fn bed_headroom_gain(layout: Layout) -> f32 {
    match layout {
        Layout::Stereo => 0.5,             // -6 dB
        Layout::Surround51 => FRAC_1_SQRT_2, // -3 dB
        Layout::Surround71 => FRAC_1_SQRT_2, // -3 dB
    }
}

/// Zero-latency peak-tracking master soft limiter with ~50 ms release and `tanh`
/// soft-knee safety ceiling (`0.95`) — prevents hard digital clipping on multi-stream peaks.
pub struct SoftLimiter {
    env: f32,
}

impl Default for SoftLimiter {
    fn default() -> Self {
        Self::new()
    }
}

impl SoftLimiter {
    pub const fn new() -> Self {
        Self { env: 0.0 }
    }

    /// Sanitizes and soft-limits interleaved `samples` (`channels` per frame) in place.
    pub fn process(&mut self, samples: &mut [f32], channels: usize, sample_rate: u32) {
        let ch = channels.max(1);
        let rate = sample_rate.max(1) as f32;
        let release_coeff = (-1.0_f32 / (0.050 * rate)).exp();
        for frame in samples.chunks_exact_mut(ch) {
            let mut peak = 0.0_f32;
            for s in frame.iter_mut() {
                *s = sanitize_sample(*s);
                peak = peak.max(s.abs());
            }
            if peak > self.env {
                self.env = peak;
            } else {
                self.env = peak + (self.env - peak) * release_coeff;
            }
            let gain = if self.env > LIMITER_THRESHOLD {
                let range = LIMITER_CEILING - LIMITER_THRESHOLD;
                let over = (self.env - LIMITER_THRESHOLD) / range;
                let shaped = LIMITER_THRESHOLD + range * over.tanh();
                shaped / self.env
            } else {
                1.0
            };
            for s in frame.iter_mut() {
                *s = (*s * gain).clamp(-SAFETY_CEILING, SAFETY_CEILING);
            }
        }
    }
}

/// Equal-power azimuth panning gains for a dynamic spatial object at `(x, y, z)`
/// (Windows right-handed listener space: `+x` right, `+y` up, `-z` front).
///
/// Guarantees constant total power `sum(g_i^2) == volume^2`.
pub fn pan_gains(pos: [f32; 3], volume: f32, layout: Layout) -> [f32; 8] {
    let mut g = [0.0f32; 8];
    let vol = if volume.is_finite() { volume.clamp(0.0, 2.0) } else { 0.0 };
    if vol == 0.0 {
        return g;
    }
    let [x, _y, z] = [sanitize_sample(pos[0]), sanitize_sample(pos[1]), sanitize_sample(pos[2])];
    let horiz = (x * x + z * z).sqrt();
    if layout == Layout::Stereo {
        let pan = if horiz > 1e-5 { (x / horiz).clamp(-1.0, 1.0) } else { 0.0 };
        let angle = (pan + 1.0) * FRAC_PI_4;
        g[0] = angle.cos() * vol;
        g[1] = angle.sin() * vol;
        return g;
    }
    // Surround 5.1 / 7.1 equal-power speaker pair interpolation on azimuth [-PI, PI].
    // Azimuth: 0 = front (-z), +PI/2 = right (+x), -PI/2 = left (-x), +-PI = rear (+z).
    let theta = if horiz > 1e-5 { x.atan2(-z) } else { 0.0 };
    // Ordered clockwise around circle: (angle_deg, channel_index)
    const RING_51: [(f32, usize); 5] = [
        (0.0, 2),    // FC
        (30.0, 1),   // FR
        (110.0, 5),  // SR
        (250.0, 4),  // SL (-110)
        (330.0, 0),  // FL (-30)
    ];
    const RING_71: [(f32, usize); 7] = [
        (0.0, 2),    // FC
        (30.0, 1),   // FR
        (90.0, 7),   // SR
        (145.0, 5),  // BR
        (215.0, 4),  // BL (-145)
        (270.0, 6),  // SL (-90)
        (330.0, 0),  // FL (-30)
    ];
    let ring: &[(f32, usize)] = match layout {
        Layout::Surround51 => &RING_51,
        Layout::Surround71 => &RING_71,
        Layout::Stereo => unreachable!(),
    };
    let deg = theta.to_degrees().rem_euclid(360.0);
    for w in 0..ring.len() {
        let (a0, ch0) = ring[w];
        let (a1_raw, ch1) = ring[(w + 1) % ring.len()];
        let a1 = if a1_raw <= a0 { a1_raw + 360.0 } else { a1_raw };
        let d = if deg < a0 { deg + 360.0 } else { deg };
        if d >= a0 && d <= a1 {
            let t = ((d - a0) / (a1 - a0)).clamp(0.0, 1.0);
            let angle = t * (PI * 0.5);
            g[ch0] = angle.cos() * vol;
            g[ch1] = angle.sin() * vol;
            return g;
        }
    }
    g[2] = vol;
    g
}

/// Converts interleaved `src` (`src_channels` per frame) into `layout` channels
/// using energy-preserving downmix coefficients when collapsing multi-channel streams.
pub fn map_interleaved(src: &[f32], src_channels: usize, layout: Layout, out: &mut Vec<f32>) {
    let dst_ch = layout.channels();
    let src_ch = src_channels.max(1);
    let frames = src.len() / src_ch;
    out.clear();
    out.resize(frames * dst_ch, 0.0);
    if src_ch == dst_ch {
        let len = frames * dst_ch;
        if victory_blood::stream_dsp::enabled()
            && victory_blood::stream_dsp::sanitize_f32(&src[..len], out)
        {
            return;
        }
        for (dst, &s) in out.iter_mut().zip(src.iter()) {
            *dst = sanitize_sample(s);
        }
        return;
    }
    if layout == Layout::Stereo && src_ch == 8 && victory_blood::audio_dsp_v3::enabled() {
        victory_blood::audio_dsp_v3::f32_downmix_71_to_stereo(&src[..frames * 8], out);
        return;
    }
    for f in 0..frames {
        let s = &src[f * src_ch..];
        let d = &mut out[f * dst_ch..(f + 1) * dst_ch];
        if src_ch == 1 {
            let v = sanitize_sample(s[0]);
            if layout == Layout::Stereo {
                d[0] = v * FRAC_1_SQRT_2;
                d[1] = v * FRAC_1_SQRT_2;
            } else {
                d[2] = v; // FC
            }
        } else if src_ch == 2 {
            d[0] = sanitize_sample(s[0]);
            d[1] = sanitize_sample(s[1]);
        } else if layout == Layout::Stereo && src_ch >= 6 {
            // Downmix 5.1/7.1 cleanly into Stereo: L/R + -3dB C + -6dB LFE + -3dB surrounds.
            let fl = sanitize_sample(s[0]);
            let fr = sanitize_sample(s[1]);
            let fc = sanitize_sample(s[2]) * FRAC_1_SQRT_2;
            let lfe = sanitize_sample(s[3]) * 0.5;
            let mut l_sur = sanitize_sample(s[4]) * FRAC_1_SQRT_2;
            let mut r_sur = sanitize_sample(s[5]) * FRAC_1_SQRT_2;
            if src_ch >= 8 {
                l_sur += sanitize_sample(s[6]) * FRAC_1_SQRT_2;
                r_sur += sanitize_sample(s[7]) * FRAC_1_SQRT_2;
            }
            let norm = if src_ch >= 8 { 0.5 } else { FRAC_1_SQRT_2 };
            d[0] = (fl + fc + lfe + l_sur) * norm;
            d[1] = (fr + fc + lfe + r_sur) * norm;
        } else {
            let copy = src_ch.min(dst_ch);
            for c in 0..copy {
                d[c] = sanitize_sample(s[c]);
            }
        }
    }
}

/// Converts interleaved `src` from `src_rate` to `dst_rate` using linear interpolation.
pub fn resample_linear(
    src: &[f32],
    src_rate: u32,
    dst_rate: u32,
    channels: usize,
    out: &mut Vec<f32>,
) {
    let ch = channels.max(1);
    if src_rate == dst_rate || src_rate == 0 || dst_rate == 0 {
        out.clear();
        out.extend_from_slice(src);
        return;
    }
    let src_frames = src.len() / ch;
    if src_frames == 0 {
        out.clear();
        return;
    }
    let dst_frames = ((src_frames as u64 * u64::from(dst_rate)).div_ceil(u64::from(src_rate))) as usize;
    out.clear();
    out.resize(dst_frames * ch, 0.0);
    if ch == 2
        && victory_blood::stream_dsp::enabled()
        && victory_blood::stream_dsp::resample_stereo_f32(
            &src[..src_frames * 2],
            src_rate,
            dst_rate,
            out,
        )
    {
        return;
    }
    let step = f64::from(src_rate) / f64::from(dst_rate);
    for df in 0..dst_frames {
        let pos = df as f64 * step;
        let i0 = (pos as usize).min(src_frames - 1);
        let i1 = (i0 + 1).min(src_frames - 1);
        let frac = (pos - i0 as f64) as f32;
        for c in 0..ch {
            let a = sanitize_sample(src[i0 * ch + c]);
            let b = sanitize_sample(src[i1 * ch + c]);
            out[df * ch + c] = a + (b - a) * frac;
        }
    }
}

/// Minimal 32-bit IEEE float RIFF WAV writer for `VICTORY_AUDIO_DUMP=<wav>`.
pub struct WavWriter {
    file: BufWriter<File>,
    data_bytes: u64,
}

impl WavWriter {
    pub fn create(path: &Path, rate: u32, channels: u16) -> std::io::Result<Self> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        let ch = channels.max(1);
        let block_align = ch * 4;
        let byte_rate = rate.saturating_mul(u32::from(block_align));
        // 44-byte RIFF IEEE-float header (`WAVE_FORMAT_IEEE_FLOAT = 3`)
        writer.write_all(b"RIFF")?;
        writer.write_all(&0u32.to_le_bytes())?; // placeholder riff_size
        writer.write_all(b"WAVE")?;
        writer.write_all(b"fmt ")?;
        writer.write_all(&16u32.to_le_bytes())?;
        writer.write_all(&3u16.to_le_bytes())?; // IEEE float
        writer.write_all(&ch.to_le_bytes())?;
        writer.write_all(&rate.to_le_bytes())?;
        writer.write_all(&byte_rate.to_le_bytes())?;
        writer.write_all(&block_align.to_le_bytes())?;
        writer.write_all(&32u16.to_le_bytes())?;
        writer.write_all(b"data")?;
        writer.write_all(&0u32.to_le_bytes())?; // placeholder data_size
        writer.flush()?;
        Ok(Self {
            file: writer,
            data_bytes: 0,
        })
    }

    pub fn write_samples(&mut self, samples: &[f32]) -> std::io::Result<()> {
        for &s in samples {
            self.file.write_all(&s.to_le_bytes())?;
        }
        self.data_bytes = self.data_bytes.saturating_add((samples.len() * 4) as u64);
        Ok(())
    }

    pub fn update_header(&mut self) -> std::io::Result<()> {
        self.file.flush()?;
        let data_size = self.data_bytes.min(u64::from(u32::MAX - 36)) as u32;
        let riff_size = data_size.saturating_add(36);
        let inner = self.file.get_mut();
        inner.seek(SeekFrom::Start(4))?;
        inner.write_all(&riff_size.to_le_bytes())?;
        inner.seek(SeekFrom::Start(40))?;
        inner.write_all(&data_size.to_le_bytes())?;
        inner.seek(SeekFrom::End(0))?;
        inner.flush()?;
        Ok(())
    }
}

impl Drop for WavWriter {
    fn drop(&mut self) {
        let _ = self.update_header();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_power_panning_preserves_total_energy() {
        for layout in [Layout::Stereo, Layout::Surround51, Layout::Surround71] {
            for pos in [
                [0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [-0.6, 0.4, -0.8],
                [0.7, -0.2, 0.7],
            ] {
                let g = pan_gains(pos, 0.8, layout);
                let energy: f32 = g.iter().take(layout.channels()).map(|x| x * x).sum();
                assert!(
                    (energy - 0.64).abs() < 1e-4,
                    "{layout:?} {pos:?} => {g:?} energy={energy}"
                );
            }
        }
    }

    #[test]
    fn height_bed_channels_fold_at_minus_3db() {
        let h = FRAC_1_SQRT_2;
        let s_tfl = bed_gains(0x100, Layout::Stereo);
        assert!((s_tfl[0] - h).abs() < 1e-6 && s_tfl[1] == 0.0);
        let s5_tbr = bed_gains(0x800, Layout::Surround51);
        assert!((s5_tbr[5] - h).abs() < 1e-6);
        let s7_tbl = bed_gains(0x400, Layout::Surround71);
        assert!((s7_tbl[4] - h).abs() < 1e-6);
    }

    #[test]
    fn wav_writer_writes_valid_ieee_float_riff_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.wav");
        {
            let mut wav = WavWriter::create(&path, 48_000, 2).unwrap();
            wav.write_samples(&[0.25, -0.5, 0.75, 0.0]).unwrap();
        }
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 36 + 16);
        assert_eq!(&bytes[8..16], b"WAVEfmt ");
        assert_eq!(u16::from_le_bytes(bytes[20..22].try_into().unwrap()), 3); // IEEE float
        assert_eq!(&bytes[36..40], b"data");
        assert_eq!(u32::from_le_bytes(bytes[40..44].try_into().unwrap()), 16);
        assert_eq!(bytes.len(), 60);
    }

    #[test]
    fn soft_limiter_prevents_hard_clipping_and_sanitizes_non_finite() {
        let mut limiter = SoftLimiter::new();
        let mut buf = Vec::with_capacity(200);
        for i in 0..100 {
            let phase = (i as f32) * 0.12;
            buf.push(if i == 10 { f32::NAN } else { phase.sin() * 4.5 });
            buf.push(if i == 11 { f32::INFINITY } else { phase.cos() * 4.5 });
        }
        limiter.process(&mut buf, 2, 48_000);
        for &s in &buf {
            assert!(s.is_finite());
            assert!(s.abs() <= SAFETY_CEILING, "sample exceeded safety ceiling: {s}");
        }
        // Adjacent samples of a continuous 4.5x sine should remain smoothly bounded, not flat-topped at 1.0.
        assert!(buf[40] < 0.96);
    }
}
