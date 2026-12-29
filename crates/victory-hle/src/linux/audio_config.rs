//! Audio settings model for the host mixer: the user-facing config parsed from
//! settings strings, the speaker-layout rule, headphone crossfeed, output
//! device fallback and per-source delivery counters. Pure logic, no device.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};

use parking_lot::Mutex;

use super::audio_mix::Layout;

/// How the 7.1.4 bed and the dynamic objects are mixed down.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LayoutPref {
    /// Follow the device's channel count (today's behaviour).
    #[default]
    Auto,
    Stereo,
    /// Stereo plus a mild crossfeed so hard-panned sounds do not sit in one ear.
    Headphones,
    Surround51,
    Surround71,
}

impl LayoutPref {
    pub fn parse(s: &str) -> Self {
        match s {
            "stereo" => Self::Stereo,
            "headphones" => Self::Headphones,
            "5.1" => Self::Surround51,
            "7.1" => Self::Surround71,
            _ => Self::Auto,
        }
    }

    /// The layout the mix is built in for a device with `device_channels`
    /// outputs: never more channels than the device has.
    pub fn effective(self, device_channels: usize) -> Layout {
        let dev = Layout::from_channels(device_channels);
        match self {
            Self::Auto => dev,
            Self::Stereo | Self::Headphones => Layout::Stereo,
            Self::Surround51 if dev != Layout::Stereo => Layout::Surround51,
            Self::Surround51 => Layout::Stereo,
            Self::Surround71 => dev,
        }
    }

    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Stereo,
            2 => Self::Headphones,
            3 => Self::Surround51,
            4 => Self::Surround71,
            _ => Self::Auto,
        }
    }
}

/// Everything the audio settings rows control.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioConfig {
    pub volume_pct: u32,
    pub mute: bool,
    pub mute_unfocused: bool,
    /// `None` = the system default device.
    pub device: Option<String>,
    pub layout: LayoutPref,
    pub latency_ms: u32,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            volume_pct: 100,
            mute: false,
            mute_unfocused: false,
            device: None,
            layout: LayoutPref::Auto,
            latency_ms: 10,
        }
    }
}

impl AudioConfig {
    /// Builds the config from setting values by key (`VICTORY_AUDIO_*`);
    /// anything missing or malformed keeps its default.
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let d = Self::default();
        let on = |k: &str, def: bool| match get(k).as_deref() {
            Some("on" | "1") => true,
            Some("off" | "0") => false,
            _ => def,
        };
        Self {
            volume_pct: get("VICTORY_AUDIO_VOLUME")
                .and_then(|v| v.trim().parse::<u32>().ok())
                .map_or(d.volume_pct, |v| v.min(100)),
            mute: on("VICTORY_AUDIO_MUTE", d.mute),
            mute_unfocused: on("VICTORY_AUDIO_MUTE_UNFOCUSED", d.mute_unfocused),
            device: get("VICTORY_AUDIO_DEVICE").filter(|v| !v.is_empty() && v != "default"),
            layout: get("VICTORY_AUDIO_LAYOUT").map_or(d.layout, |v| LayoutPref::parse(&v)),
            latency_ms: get("VICTORY_AUDIO_LATENCY")
                .and_then(|v| v.trim().parse::<u32>().ok())
                .map_or(d.latency_ms, |v| v.clamp(2, 500)),
        }
    }

    pub fn gain(&self) -> f32 {
        self.volume_pct.min(100) as f32 / 100.0
    }
}

/// Opens with the requested device; when it is gone (unplugged, renamed) falls
/// back to the system default. `Err` only when the default fails too.
pub fn open_with_fallback<T>(
    requested: Option<&str>,
    mut open: impl FnMut(Option<&str>) -> Result<T, String>,
) -> Result<T, String> {
    match open(requested) {
        Err(why) if requested.is_some() => {
            tracing::warn!(%why, "requested audio device unavailable; using the system default");
            open(None)
        }
        other => other,
    }
}

/// Index of `requested` among `available`, or `None` for the default device.
pub fn pick_device(requested: Option<&str>, available: &[String]) -> Option<usize> {
    let want = requested?;
    available.iter().position(|n| n == want)
}

/// Fraction of the opposite channel bled into each ear for [`LayoutPref::Headphones`].
pub const CROSSFEED: f32 = 0.28;

/// Headphone crossfeed over interleaved stereo, energy-normalised so a centred
/// sound keeps its level.
pub fn crossfeed(stereo: &mut [f32]) {
    let norm = 1.0 / (1.0 + CROSSFEED);
    if stereo.len() >= 8
        && victory_blood::stream_dsp::enabled()
        && victory_blood::stream_dsp::crossfeed_f32(stereo, CROSSFEED, norm)
    {
        return;
    }
    for f in stereo.as_chunks_mut::<2>().0 {
        let (l, r) = (f[0], f[1]);
        f[0] = (l + CROSSFEED * r) * norm;
        f[1] = (r + CROSSFEED * l) * norm;
    }
}

/// Zero-pads interleaved `src` (`src_ch` per frame) to `dst_ch` per frame.
pub fn pad_channels(src: &[f32], src_ch: usize, dst_ch: usize, out: &mut Vec<f32>) {
    let src_ch = src_ch.max(1);
    let frames = src.len() / src_ch;
    out.clear();
    out.resize(frames * dst_ch, 0.0);
    let copy = src_ch.min(dst_ch);
    for f in 0..frames {
        out[f * dst_ch..f * dst_ch + copy].copy_from_slice(&src[f * src_ch..f * src_ch + copy]);
    }
}

/// Delivery counters of one source name (`WASAPI`, `WASAPI-Spatial`, `XAudio2`).
#[derive(Default)]
pub struct SourceStats {
    pub pushed: AtomicU64,
    pub dropped: AtomicU64,
    pub underrun: AtomicU64,
    /// Pushed frames (in blocks) that were entirely silent.
    pub silent: AtomicU64,
}

type SourceList = Vec<(String, Arc<SourceStats>)>;
static SOURCES: LazyLock<Mutex<SourceList>> =
    LazyLock::new(|| Mutex::new(Vec::new()));
/// Frames the device callback (or the discard clock) asked for.
pub static DEVICE_FRAMES: AtomicU64 = AtomicU64::new(0);
/// Of those, frames played as silence because of mute.
pub static SILENCED_FRAMES: AtomicU64 = AtomicU64::new(0);

/// Shared counters for `name` (every producer of one name adds to the same).
pub fn source_stats(name: &str) -> Arc<SourceStats> {
    let mut all = SOURCES.lock();
    if let Some((_, s)) = all.iter().find(|(n, _)| n == name) {
        return Arc::clone(s);
    }
    let s = Arc::new(SourceStats::default());
    all.push((name.to_owned(), Arc::clone(&s)));
    s
}

/// One-line summary of every counter, for the periodic log line and tests.
pub fn stats_line() -> String {
    let mut out = format!(
        "device_frames={} silenced={}",
        DEVICE_FRAMES.load(Ordering::Relaxed),
        SILENCED_FRAMES.load(Ordering::Relaxed)
    );
    for (name, s) in SOURCES.lock().iter() {
        out += &format!(
            " | {name}: pushed={} dropped={} silent={} underrun={}",
            s.pushed.load(Ordering::Relaxed),
            s.dropped.load(Ordering::Relaxed),
            s.silent.load(Ordering::Relaxed),
            s.underrun.load(Ordering::Relaxed)
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(pairs: &[(&str, &str)]) -> AudioConfig {
        AudioConfig::from_lookup(|k| {
            pairs.iter().find(|(key, _)| *key == k).map(|(_, v)| (*v).to_owned())
        })
    }

    #[test]
    fn defaults_are_todays_behaviour() {
        let c = cfg(&[]);
        assert_eq!(c, AudioConfig::default());
        assert_eq!(c.gain(), 1.0);
        assert_eq!(c.layout.effective(2), Layout::Stereo);
        assert_eq!(c.layout.effective(8), Layout::Surround71);
    }

    #[test]
    fn parses_values_and_clamps() {
        let c = cfg(&[
            ("VICTORY_AUDIO_VOLUME", "40"),
            ("VICTORY_AUDIO_MUTE", "on"),
            ("VICTORY_AUDIO_MUTE_UNFOCUSED", "on"),
            ("VICTORY_AUDIO_DEVICE", "USB DAC"),
            ("VICTORY_AUDIO_LAYOUT", "5.1"),
            ("VICTORY_AUDIO_LATENCY", "9999"),
        ]);
        assert_eq!(c.volume_pct, 40);
        assert!((c.gain() - 0.4).abs() < 1e-6);
        assert!(c.mute && c.mute_unfocused);
        assert_eq!(c.device.as_deref(), Some("USB DAC"));
        assert_eq!(c.layout, LayoutPref::Surround51);
        assert_eq!(c.latency_ms, 500);
        assert_eq!(cfg(&[("VICTORY_AUDIO_VOLUME", "250")]).volume_pct, 100);
        assert_eq!(cfg(&[("VICTORY_AUDIO_VOLUME", "x")]).volume_pct, 100);
        assert_eq!(cfg(&[("VICTORY_AUDIO_DEVICE", "default")]).device, None);
    }

    #[test]
    fn layout_never_exceeds_the_device() {
        use LayoutPref::*;
        assert_eq!(Surround71.effective(2), Layout::Stereo);
        assert_eq!(Surround71.effective(6), Layout::Surround51);
        assert_eq!(Surround71.effective(8), Layout::Surround71);
        assert_eq!(Surround51.effective(8), Layout::Surround51);
        assert_eq!(Surround51.effective(2), Layout::Stereo);
        assert_eq!(Stereo.effective(8), Layout::Stereo);
        assert_eq!(Headphones.effective(8), Layout::Stereo);
        for p in [Auto, Stereo, Headphones, Surround51, Surround71] {
            assert_eq!(LayoutPref::from_u8(p.to_u8()), p);
        }
    }

    #[test]
    fn missing_device_falls_back_to_default_then_errors() {
        let avail = vec!["A".to_owned(), "B".to_owned()];
        assert_eq!(pick_device(Some("B"), &avail), Some(1));
        assert_eq!(pick_device(Some("gone"), &avail), None);
        assert_eq!(pick_device(None, &avail), None);
        let open = |d: Option<&str>| match d {
            Some("B") => Ok("B".to_owned()),
            Some(_) => Err("not found".to_owned()),
            None => Ok("default".to_owned()),
        };
        assert_eq!(open_with_fallback(Some("B"), open).unwrap(), "B");
        assert_eq!(open_with_fallback(Some("gone"), open).unwrap(), "default");
        let mut calls = 0;
        let r: Result<(), String> = open_with_fallback(Some("gone"), |_| {
            calls += 1;
            Err("down".into())
        });
        assert!(r.is_err());
        assert_eq!(calls, 2);
    }

    #[test]
    fn crossfeed_keeps_centre_level_and_bleeds_hard_pans() {
        let mut centre = [0.5, 0.5];
        crossfeed(&mut centre);
        assert!((centre[0] - 0.5).abs() < 1e-6 && (centre[1] - 0.5).abs() < 1e-6);
        let mut hard = [1.0, 0.0];
        crossfeed(&mut hard);
        assert!(hard[0] < 1.0 && hard[1] > 0.2);
        assert!((hard[0] - 1.0 / (1.0 + CROSSFEED)).abs() < 1e-6);
    }

    #[test]
    fn pad_channels_zero_fills_extra_outputs() {
        let mut out = Vec::new();
        pad_channels(&[1.0, 2.0, 3.0, 4.0], 2, 6, &mut out);
        assert_eq!(out, [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn source_stats_are_shared_by_name() {
        let a = source_stats("test-src");
        a.pushed.fetch_add(5, Ordering::Relaxed);
        let b = source_stats("test-src");
        assert_eq!(b.pushed.load(Ordering::Relaxed), 5);
        assert!(stats_line().contains("test-src: pushed=5"));
    }
}
