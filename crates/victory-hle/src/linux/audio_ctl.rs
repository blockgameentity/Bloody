//! Live audio controls shared by the mixer and the settings rows: master gain,
//! mute, focus mute, host format, layout preference, requested device.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};

use parking_lot::Mutex;

use super::audio_config::{AudioConfig, LayoutPref};
use super::audio_device;
use super::audio_mix::Layout;
use super::audio_out::{MIXER, ensure_mixer};

pub(super) const DEFAULT_RATE: u32 = 48_000;

static MASTER_GAIN_BITS: AtomicU32 = AtomicU32::new(1.0f32.to_bits());
static MUTED: AtomicBool = AtomicBool::new(false);
static MUTE_UNFOCUSED: AtomicBool = AtomicBool::new(false);
static WINDOW_FOCUSED: AtomicBool = AtomicBool::new(true);
pub(super) static HOST_RATE: AtomicU32 = AtomicU32::new(DEFAULT_RATE);
pub(super) static HOST_CHANNELS: AtomicUsize = AtomicUsize::new(2);
static LAYOUT_PREF: AtomicU8 = AtomicU8::new(0);
/// Requested device buffer length in ms (`VICTORY_AUDIO_LATENCY`).
pub(super) static LATENCY_MS: AtomicU32 = AtomicU32::new(10);
/// Device the settings asked for (`None` = system default); read when the mixer opens.
pub(super) static REQUESTED_DEVICE: Mutex<Option<String>> = Mutex::new(None);
static APPLIED: Mutex<Option<AudioConfig>> = Mutex::new(None);

pub(super) fn layout_pref() -> LayoutPref {
    LayoutPref::from_u8(LAYOUT_PREF.load(Ordering::Acquire))
}

/// The layout the 7.1.4 bed and objects are mixed down to: the speaker-layout
/// setting capped by the device. Frames in the rings are padded to the device.
pub fn mix_layout() -> Layout {
    layout_pref().effective(HOST_CHANNELS.load(Ordering::Acquire))
}

/// Applies the audio settings live. Volume, mute and layout take effect at the
/// next callback; a changed device or latency reopens the stream (falling back
/// to the system default when the device is gone). Returns the result of the
/// reopen when one happened.
pub fn apply_config(cfg: &AudioConfig) -> Option<Result<String, String>> {
    let prev = APPLIED.lock().replace(cfg.clone());
    set_master_gain(cfg.gain());
    set_muted(cfg.mute);
    set_mute_when_unfocused(cfg.mute_unfocused);
    LAYOUT_PREF.store(cfg.layout.to_u8(), Ordering::Release);
    LATENCY_MS.store(cfg.latency_ms, Ordering::Release);
    *REQUESTED_DEVICE.lock() = cfg.device.clone();
    let changed = prev
        .as_ref()
        .is_some_and(|p| p.device != cfg.device || p.latency_ms != cfg.latency_ms);
    // Before the title opens its first stream nothing is open yet: the statics
    // above are read when the mixer is made.
    (changed && MIXER.get().is_some()).then(|| ensure_mixer().lock().reopen(cfg.device.as_deref()))
}

pub fn set_master_gain(gain: f32) {
    MASTER_GAIN_BITS.store(gain.clamp(0.0, 2.0).to_bits(), Ordering::Release);
}

pub fn master_gain() -> f32 {
    f32::from_bits(MASTER_GAIN_BITS.load(Ordering::Acquire))
}

pub fn set_muted(muted: bool) {
    MUTED.store(muted, Ordering::Release);
}

pub fn is_muted() -> bool {
    MUTED.load(Ordering::Acquire) || audio_device::env_muted()
}

pub fn set_mute_when_unfocused(enabled: bool) {
    MUTE_UNFOCUSED.store(enabled, Ordering::Release);
}

pub fn set_window_focused(focused: bool) {
    WINDOW_FOCUSED.store(focused, Ordering::Release);
}

pub(super) fn hardware_silenced() -> bool {
    is_muted() || (MUTE_UNFOCUSED.load(Ordering::Acquire) && !WINDOW_FOCUSED.load(Ordering::Acquire))
}

/// Channel layout of the device frames (what the rings carry).
pub fn host_layout() -> Layout {
    Layout::from_channels(HOST_CHANNELS.load(Ordering::Acquire))
}

pub fn host_rate() -> u32 {
    HOST_RATE.load(Ordering::Acquire).max(1)
}
