//! Shared host sound mixer (`cpal` + lock-free N-producer `ringbuf`s).
//!
//! One global `Mixer` owns the shared stream (via `audio_device`, or a real-time
//! 10 ms `Discard` clock when no audio device exists or `VICTORY_MUTE=1` is set).
//! `XAudio2`, `WASAPI`, and `ISpatialAudioClient` push into lock-free SPSC
//! rings summed inside the audio callback with master gain, focus muting,
//! live device switching, event-driven period pacing, and `VICTORY_AUDIO_DUMP`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use ringbuf::traits::{Consumer, Observer, Producer, Split};

use super::audio_device::{self, DeviceHost};
use super::audio_mix::{self, Layout};

const DEFAULT_RATE: u32 = 48_000;
/// Two 10 ms passes at 48 kHz for paced blocking `Sink::write` callers (`XAudio2`).
const QUEUED_FRAMES: usize = 960;
/// 100 ms ring per producer so large PipeWire/ALSA host buffers never starve or drop.
const RING_FRAMES: usize = 4800;
/// Samples to ramp down/up on ring underrun/recovery (~0.67 ms at 48 kHz) to prevent clicks.
const UNDERRUN_FADE_FRAMES: usize = 32;

static MASTER_GAIN_BITS: AtomicU32 = AtomicU32::new(1.0f32.to_bits());
static MUTED: AtomicBool = AtomicBool::new(false);
static MUTE_UNFOCUSED: AtomicBool = AtomicBool::new(false);
static WINDOW_FOCUSED: AtomicBool = AtomicBool::new(true);
static HOST_RATE: AtomicU32 = AtomicU32::new(DEFAULT_RATE);
static HOST_CHANNELS: AtomicUsize = AtomicUsize::new(2);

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

pub fn host_layout() -> Layout {
    Layout::from_channels(HOST_CHANNELS.load(Ordering::Acquire))
}

pub fn host_rate() -> u32 {
    HOST_RATE.load(Ordering::Acquire).max(1)
}

pub fn list_output_devices() -> Vec<String> {
    audio_device::list_output_devices()
}

pub fn current_output_device() -> Option<String> {
    MIXER.get()?.lock().device_name.clone()
}

pub fn select_output_device(name: Option<&str>) -> Result<String, String> {
    let mixer = ensure_mixer();
    mixer.lock().reopen(name)
}

/// Opens a paced blocking stereo/multi-channel `Sink` (used by `XAudio2`).
pub fn open(name: &str, rate: u32, channels: u32) -> Box<dyn Sink> {
    let handle = open_producer(name, rate, (rate / 100).max(128) as usize, RING_FRAMES);
    Box::new(StreamSink {
        handle,
        src_rate: rate,
        src_channels: channels.max(1) as usize,
    })
}

/// Opens a non-blocking producer with event-driven period pacing (`WASAPI` / `Spatial`).
pub fn open_producer(
    name: &str,
    _rate: u32,
    period_frames: usize,
    capacity_frames: usize,
) -> ProducerHandle {
    ensure_mixer()
        .lock()
        .add_producer(name, period_frames, capacity_frames)
}

pub trait Sink {
    fn write(&mut self, frames: &[f32]);
}

struct StreamSink {
    handle: ProducerHandle,
    src_rate: u32,
    src_channels: usize,
}

impl Sink for StreamSink {
    fn write(&mut self, frames: &[f32]) {
        self.handle
            .write_paced(self.src_rate, self.src_channels, frames);
    }
}

struct ActiveProducer {
    cons: ringbuf::HeapCons<f32>,
    capacity_samples: usize,
    period_samples: usize,
    target_samples: Arc<AtomicUsize>,
    event: Arc<AtomicUsize>,
    running: Arc<AtomicBool>,
    clear: Arc<AtomicBool>,
    dropped: Arc<AtomicBool>,
    last_frame: [f32; 8],
    in_underrun: bool,
}

pub(super) struct CallbackState {
    producers: Vec<ActiveProducer>,
    mix_buf: Vec<f32>,
    temp_buf: Vec<f32>,
    dump: Option<ringbuf::HeapProd<f32>>,
    limiter: audio_mix::SoftLimiter,
    pub(super) sample_rate: u32,
    pub(super) layout: Layout,
}

impl CallbackState {
    pub(super) fn mix_into(&mut self, frames: usize) -> &[f32] {
        let ch = self.layout.channels();
        let need = frames * ch;
        if need == 0 {
            return &[];
        }
        if self.mix_buf.len() < need {
            self.mix_buf.resize(need, 0.0);
        }
        if self.temp_buf.len() < need {
            self.temp_buf.resize(need, 0.0);
        }
        self.mix_buf[..need].fill(0.0);
        self.producers
            .retain(|p| !p.dropped.load(Ordering::Acquire));
        for p in &mut self.producers {
            if p.clear.swap(false, Ordering::AcqRel) {
                p.cons.clear();
                p.last_frame = [0.0; 8];
                p.in_underrun = false;
            }
            // Adapt producer target fill to at least 2x observed device callback period.
            let desired = (need * 2)
                .max(p.period_samples * 2)
                .min(p.capacity_samples.saturating_sub(p.period_samples));
            if desired > p.target_samples.load(Ordering::Relaxed) {
                p.target_samples.store(desired, Ordering::Release);
            }
            let read = p.cons.pop_slice(&mut self.temp_buf[..need]);
            let read_frames = read / ch;
            if read_frames > 0 {
                // Smoothly fade in if recovering from an underrun.
                let ramp = if p.in_underrun {
                    UNDERRUN_FADE_FRAMES.min(read_frames)
                } else {
                    0
                };
                for f in 0..read_frames {
                    let scale = if f < ramp {
                        (f + 1) as f32 / ramp as f32
                    } else {
                        1.0
                    };
                    let base = f * ch;
                    for c in 0..ch {
                        let s = audio_mix::sanitize_sample(self.temp_buf[base + c]) * scale;
                        self.mix_buf[base + c] += s;
                    }
                }
                let last_base = (read_frames - 1) * ch;
                for c in 0..ch.min(8) {
                    p.last_frame[c] = audio_mix::sanitize_sample(self.temp_buf[last_base + c]);
                }
                p.in_underrun = read_frames < frames;
            } else {
                p.in_underrun = true;
            }
            // Smoothly fade out any remaining underrun frames instead of snapping to 0.
            if read_frames < frames {
                let tail = frames - read_frames;
                let fade = tail.min(UNDERRUN_FADE_FRAMES);
                if fade > 0 && p.last_frame[..ch.min(8)].iter().any(|&v| v != 0.0) {
                    for i in 0..fade {
                        let atten = 1.0 - ((i + 1) as f32 / fade as f32);
                        let base = (read_frames + i) * ch;
                        for c in 0..ch.min(8) {
                            self.mix_buf[base + c] += p.last_frame[c] * atten;
                        }
                    }
                }
                p.last_frame = [0.0; 8];
            }
            if p.running.load(Ordering::Acquire) {
                let occupied = p.cons.occupied_len();
                let target = p.target_samples.load(Ordering::Acquire);
                let free = p.capacity_samples.saturating_sub(occupied);
                if free >= p.period_samples && occupied + p.period_samples <= target {
                    let ev = p.event.load(Ordering::Acquire);
                    if ev != 0 {
                        super::w32_synch::SetEvent(ev);
                    }
                }
            }
        }
        let gain = master_gain();
        for s in &mut self.mix_buf[..need] {
            *s = audio_mix::sanitize_sample(*s) * gain;
        }
        self.limiter
            .process(&mut self.mix_buf[..need], ch, self.sample_rate);
        if let Some(dump) = &mut self.dump {
            let _ = dump.push_slice(&self.mix_buf[..need]);
        }
        &self.mix_buf[..need]
    }
}

/// Handle held by an audio source (`WASAPI`, `Spatial`, `XAudio2`) to push
/// frames and receive device-driven period wakeups.
pub struct ProducerHandle {
    prod: ringbuf::HeapProd<f32>,
    capacity_samples: usize,
    period_samples: usize,
    target_samples: Arc<AtomicUsize>,
    event: Arc<AtomicUsize>,
    running: Arc<AtomicBool>,
    clear: Arc<AtomicBool>,
    dropped: Arc<AtomicBool>,
    scratch_map: Vec<f32>,
    scratch_rate: Vec<f32>,
}

impl ProducerHandle {
    pub fn set_event(&self, handle: usize) {
        self.event.store(handle, Ordering::Release);
    }

    pub fn set_running(&self, running: bool) {
        self.running.store(running, Ordering::Release);
        if running && self.free_samples() >= self.period_samples {
            let ev = self.event.load(Ordering::Acquire);
            if ev != 0 {
                super::w32_synch::SetEvent(ev);
            }
        }
    }

    pub fn clear(&self) {
        self.clear.store(true, Ordering::Release);
    }

    pub fn queued_frames(&self) -> u32 {
        let ch = host_layout().channels();
        (self.prod.occupied_len() / ch) as u32
    }

    fn free_samples(&self) -> usize {
        self.capacity_samples
            .saturating_sub(self.prod.occupied_len())
    }

    /// Converts interleaved `frames` (`src_rate`, `src_channels`) into the host
    /// layout/rate and pushes non-blockingly. Returns source frames pushed.
    pub fn push_interleaved(&mut self, src_rate: u32, src_channels: usize, frames: &[f32]) -> usize {
        let layout = host_layout();
        let rate = host_rate();
        audio_mix::map_interleaved(frames, src_channels, layout, &mut self.scratch_map);
        let samples = if src_rate != rate {
            audio_mix::resample_linear(
                &self.scratch_map,
                src_rate,
                rate,
                layout.channels(),
                &mut self.scratch_rate,
            );
            &self.scratch_rate[..]
        } else {
            &self.scratch_map[..]
        };
        let pushed = self.prod.push_slice(samples);
        self.maybe_signal_next();
        pushed / layout.channels()
    }

    /// Pushes interleaved host-layout frames directly (already in `host_layout()`).
    pub fn push_host_frames(&mut self, host_frames: &[f32]) -> usize {
        let ch = host_layout().channels();
        let pushed = self.prod.push_slice(host_frames);
        self.maybe_signal_next();
        pushed / ch
    }

    /// If the host device callback drained multiple periods in one pass, re-signal
    /// the stream event immediately until the device demand window is refilled.
    fn maybe_signal_next(&self) {
        if !self.running.load(Ordering::Acquire) {
            return;
        }
        let occupied = self.prod.occupied_len();
        let target = self.target_samples.load(Ordering::Acquire);
        let free = self.capacity_samples.saturating_sub(occupied);
        if free >= self.period_samples && occupied + self.period_samples <= target {
            let ev = self.event.load(Ordering::Acquire);
            if ev != 0 {
                super::w32_synch::SetEvent(ev);
            }
        }
    }

    fn write_paced(&mut self, src_rate: u32, src_channels: usize, frames: &[f32]) {
        let layout = host_layout();
        let rate = host_rate();
        let ch = layout.channels();
        audio_mix::map_interleaved(frames, src_channels, layout, &mut self.scratch_map);
        let samples = if src_rate != rate {
            audio_mix::resample_linear(
                &self.scratch_map,
                src_rate,
                rate,
                ch,
                &mut self.scratch_rate,
            );
            &self.scratch_rate[..]
        } else {
            &self.scratch_map[..]
        };
        let limit = QUEUED_FRAMES * ch;
        let deadline = Instant::now() + Duration::from_millis(500);
        let mut offset = 0usize;
        while offset < samples.len() && Instant::now() < deadline {
            offset += self.prod.push_slice(&samples[offset..]);
            if offset >= samples.len() {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        while self.prod.occupied_len() > limit && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl Drop for ProducerHandle {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Release);
        self.dropped.store(true, Ordering::Release);
    }
}

struct Mixer {
    cb: Arc<Mutex<CallbackState>>,
    host: DeviceHost,
    discard_quit: Option<Arc<AtomicBool>>,
    device_name: Option<String>,
}

static MIXER: OnceLock<Mutex<Mixer>> = OnceLock::new();

fn ensure_mixer() -> &'static Mutex<Mixer> {
    MIXER.get_or_init(|| Mutex::new(Mixer::open(None)))
}

impl Mixer {
    fn open(device_name: Option<&str>) -> Self {
        let cb = Arc::new(Mutex::new(CallbackState {
            producers: Vec::new(),
            mix_buf: Vec::new(),
            temp_buf: Vec::new(),
            dump: None,
            limiter: audio_mix::SoftLimiter::new(),
            sample_rate: DEFAULT_RATE,
            layout: Layout::Stereo,
        }));
        let host = DeviceHost::start(Arc::clone(&cb));
        let mut mixer = Mixer {
            cb,
            host,
            discard_quit: None,
            device_name: None,
        };
        let _ = mixer.reopen(device_name);
        mixer
    }

    fn add_producer(
        &mut self,
        name: &str,
        period_frames: usize,
        capacity_frames: usize,
    ) -> ProducerHandle {
        let ch = host_layout().channels();
        let cap_samples = capacity_frames.max(period_frames * 4).max(RING_FRAMES) * ch;
        let period_samples = period_frames.max(1) * ch;
        let target_samples = Arc::new(AtomicUsize::new((period_samples * 2).min(cap_samples)));
        let (prod, cons) = ringbuf::HeapRb::<f32>::new(cap_samples).split();
        let event = Arc::new(AtomicUsize::new(0));
        let running = Arc::new(AtomicBool::new(false));
        let clear = Arc::new(AtomicBool::new(false));
        let dropped = Arc::new(AtomicBool::new(false));
        self.cb.lock().producers.push(ActiveProducer {
            cons,
            capacity_samples: cap_samples,
            period_samples,
            target_samples: Arc::clone(&target_samples),
            event: Arc::clone(&event),
            running: Arc::clone(&running),
            clear: Arc::clone(&clear),
            dropped: Arc::clone(&dropped),
            last_frame: [0.0; 8],
            in_underrun: false,
        });
        tracing::debug!(name, capacity_frames, channels = ch, "audio producer attached");
        ProducerHandle {
            prod,
            capacity_samples: cap_samples,
            period_samples,
            target_samples,
            event,
            running,
            clear,
            dropped,
            scratch_map: Vec::new(),
            scratch_rate: Vec::new(),
        }
    }

    fn init_dump_if_needed(&self, rate: u32, layout: Layout) {
        let need_dump = {
            let mut cb = self.cb.lock();
            cb.layout = layout;
            cb.sample_rate = rate.max(1);
            cb.dump.is_none()
        };
        if need_dump
            && let Some(path) = std::env::var_os("VICTORY_AUDIO_DUMP").filter(|p| !p.is_empty())
            && let Some(prod) =
                audio_device::spawn_wav_dumper(PathBuf::from(path), rate, layout.channels() as u16)
        {
            self.cb.lock().dump = Some(prod);
        }
    }

    fn reopen(&mut self, requested: Option<&str>) -> Result<String, String> {
        if let Some(q) = self.discard_quit.take() {
            q.store(true, Ordering::Release);
        }
        if audio_device::env_muted() {
            self.host.close();
            return Ok(self.start_discard(DEFAULT_RATE, Layout::Stereo, "muted (VICTORY_MUTE=1)"));
        }
        match self.host.open(requested) {
            Ok((name, rate, layout)) => {
                HOST_RATE.store(rate, Ordering::Release);
                HOST_CHANNELS.store(layout.channels(), Ordering::Release);
                self.init_dump_if_needed(rate, layout);
                self.device_name = Some(name.clone());
                tracing::info!(device = %name, rate, channels = layout.channels(), "shared audio mixer open");
                Ok(name)
            }
            Err(why) => {
                tracing::warn!(%why, "no host audio output: using real-time discard sink");
                Ok(self.start_discard(DEFAULT_RATE, Layout::Stereo, "discard (no device)"))
            }
        }
    }

    fn start_discard(&mut self, rate: u32, layout: Layout, label: &str) -> String {
        HOST_RATE.store(rate, Ordering::Release);
        HOST_CHANNELS.store(layout.channels(), Ordering::Release);
        self.init_dump_if_needed(rate, layout);
        self.discard_quit = Some(audio_device::spawn_discard_clock(Arc::clone(&self.cb), rate));
        self.device_name = Some(label.to_owned());
        label.to_owned()
    }
}

pub(crate) fn module() -> crate::HleModule {
    crate::HleModule {
        name: "audio-out",
        dlls: &[],
        exports: vec![],
    }
}

/// Stereo gains for one Windows `KSAUDIO_SPEAKER_*` bit (`xaudio2` mastering voice downmix).
pub fn stereo_gains(speaker: u32, _channels: u32) -> (f32, f32) {
    const CENTRE: f32 = std::f32::consts::FRAC_1_SQRT_2;
    const LFE: f32 = 0.5;
    match speaker {
        0 | 0x4 => (0.5, 0.5),
        0x1 => (1.0, 0.0),
        0x2 => (0.0, 1.0),
        0x8 => (LFE, LFE),
        0x10 | 0x40 => (CENTRE, 0.0),
        0x20 | 0x80 => (0.0, CENTRE),
        _ => (0.0, 0.0),
    }
}

#[cfg(test)]
#[path = "audio_out_tests.rs"]
mod tests;
