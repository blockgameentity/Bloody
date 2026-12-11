//! Bridges the `VICTORY_AUDIO_*` settings rows to the host mixer
//! (`victory_hle::linux::audio_out`): live volume, mute, focus mute, speaker
//! layout, latency and output device, plus the device list for the row.

use victory_settings::Settings;

/// Applies every audio row from `snap` to the mixer. Returns a toast when the
/// output stream was reopened (device or latency changed).
#[cfg(target_os = "linux")]
pub fn apply_audio_snapshot(snap: &Settings) -> Option<String> {
    use victory_hle::linux::audio_config::AudioConfig;
    let cfg = AudioConfig::from_lookup(|k| snap.value(k).map(str::to_owned));
    match victory_hle::linux::audio_out::apply_config(&cfg)? {
        Ok(name) => Some(format!("Audio output: {name}")),
        Err(err) => Some(format!("Audio switch failed: {err}")),
    }
}

#[cfg(not(target_os = "linux"))]
pub fn apply_audio_snapshot(_snap: &Settings) -> Option<String> {
    not_wired();
    None
}

/// One log line per run: the mixer rows drive the Linux mixer (`victory_hle::linux::audio_out`);
/// on Windows the title's audio leaves through the host's WASAPI default device and the Windows
/// volume mixer, so the rows have no effect there yet.
#[cfg(not(target_os = "linux"))]
pub(crate) fn not_wired() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            "audio rows (volume, mute, device, latency, focus mute): not wired on this host; \
             the default WASAPI device and the Windows mixer decide"
        );
    });
}

/// Re-enumerates output devices for the "Output Device" row on a worker thread
/// (device enumeration can take hundreds of ms on ALSA).
pub fn refresh_audio_devices() {
    #[cfg(target_os = "linux")]
    {
        let _ = std::thread::Builder::new().name("audio-enum".into()).spawn(|| {
            let devices = victory_hle::linux::audio_out::list_output_devices();
            victory_settings::set_dynamic_choices("VICTORY_AUDIO_DEVICE", devices);
        });
    }
}

/// Tells the mixer whether the game window has focus (for "Mute When Unfocused").
pub fn note_window_focus(focused: bool) {
    #[cfg(target_os = "linux")]
    victory_hle::linux::audio_out::set_window_focused(focused);
    #[cfg(not(target_os = "linux"))]
    let _ = focused;
}
