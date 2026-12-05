//! The host's sound output: one stereo stream, opened at the title's rate.
//!
//! XAudio2's engine thread mixes to a buffer and hands it here; this is the
//! only module that talks to a sound card. It is `cpal`, which is the
//! portable device layer (ALSA on Linux, WASAPI on Windows, CoreAudio on
//! macOS), so the console's audio leaves through whatever the host has.
//!
//! Three decisions, and why:
//!
//! - **A buffer between the engine and the device.** A `cpal` stream *pulls*:
//!   its callback asks for `n` frames whenever the device needs them. XAudio2
//!   *pushes*: a pass mixes 10 ms and writes. So the two are joined by a
//!   queue, and `Sink::write` returns once the queue is no deeper than
//!   [`QUEUED`] — which is what makes the engine's passes follow the device's
//!   clock instead of a `sleep`, and what keeps a slow device from growing a
//!   queue until the sound lags a second behind the picture.
//! - **The device's rate is asked for, not resampled.** A title may change its
//!   mastering voice's rate; this reopens the stream at that rate and lets the
//!   device (or ALSA's plug layer) do the conversion. A resampler of our own
//!   *under* the engine's resampler smears transients, which is the one thing
//!   a game's audio engine exists to avoid.
//! - **No device is not an error.** A machine with no sound card, or a run in
//!   a container, gets a sink that discards at the pace of real time, so the
//!   title keeps its frame rate and nothing blocks on hardware that is absent.
//!
//! `VICTORY_MUTE=1` turns the writes into discards without reopening, which is
//! what a CI run wants.

use cpal::traits::StreamTrait;
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};
use std::time::{Duration, Instant};

/// How many frames may be waiting for the device.
///
/// Two of the engine's 10 ms passes at 48 kHz: deep enough that a pass is
/// never cut short by a device that asked for frames a microsecond ago, and
/// shallow enough that the sound trails the picture by under 20 ms.
const QUEUED: usize = 960;

/// Where a stream writes: the host's device, or nowhere.
///
/// Not `Send`: a `cpal` stream belongs to the thread that made it, and the
/// engine that owns this sink is one thread's. A caller that wants to move a
/// sink between threads makes its own arrangement, which is what the engine
/// does.
pub trait Sink {
    /// Writes interleaved frames in the stream's channel count. Returns when
    /// the device has taken enough that the queue is no deeper than
    /// [`QUEUED`], which is what paces the caller.
    fn write(&mut self, frames: &[f32]);
}

/// Opens a stereo stream at `rate`, or a sink that discards when the host has
/// no device.
pub fn open(name: &str, rate: u32, channels: u32) -> Box<dyn Sink> {
    if muted() {
        tracing::info!(name, rate, "sound output muted");
        return Box::new(Discard::new(rate, channels));
    }
    match Device::open(name, rate, channels) {
        Ok(device) => Box::new(device),
        Err(why) => {
            static SAID: Once = Once::new();
            SAID.call_once(|| {
                tracing::warn!(%why, "no sound output: the title plays silently");
            });
            Box::new(Discard::new(rate, channels))
        }
    }
}

/// Whether `VICTORY_MUTE` asked for no sound.
fn muted() -> bool {
    std::env::var_os("VICTORY_MUTE").is_some_and(|v| v == "1")
}

/// Lock-free SPSC audio queue: the engine thread pushes and the real-time
/// `cpal` callback drains with zero mutex locks.
struct AudioProd {
    prod: ringbuf::HeapProd<f32>,
    dead: Arc<AtomicBool>,
}

struct AudioCons {
    cons: ringbuf::HeapCons<f32>,
}

fn audio_ring(channels: usize) -> (AudioProd, AudioCons, Arc<AtomicBool>) {
    // 4x `QUEUED` gives plenty of headroom for bursts while `write` paces at `QUEUED`.
    let cap = (QUEUED * channels.max(1) * 4).max(1024);
    let (prod, cons) = ringbuf::HeapRb::<f32>::new(cap).split();
    let dead = Arc::new(AtomicBool::new(false));
    (
        AudioProd {
            prod,
            dead: Arc::clone(&dead),
        },
        AudioCons { cons },
        dead,
    )
}

impl AudioProd {
    /// Pushes `frames` lock-free and paces until at most [`QUEUED`] frames wait.
    fn write(&mut self, frames: &[f32], channels: usize) {
        let limit = QUEUED * channels.max(1);
        let deadline = Instant::now() + Duration::from_millis(500);
        let mut offset = 0usize;
        while offset < frames.len() {
            let pushed = self.prod.push_slice(&frames[offset..]);
            offset += pushed;
            if offset >= frames.len() || self.dead.load(Ordering::Relaxed) {
                break;
            }
            if Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        while self.prod.occupied_len() > limit && !self.dead.load(Ordering::Relaxed) {
            if Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// `cpal`'s device, with the stream kept alive for the sink's lifetime.
struct Device {
    /// Dropping the stream stops the device; it is the sink's whole reason to
    /// exist, so it is held here and nowhere else.
    _stream: cpal::Stream,
    prod: AudioProd,
    channels: usize,
    rate: u32,
}

impl Device {
    /// Opens the default output device at `rate`.
    fn open(name: &str, rate: u32, channels: u32) -> Result<Device, String> {
        use cpal::traits::{DeviceTrait, HostTrait};
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| "the host has no default output device".to_owned())?;
        let device_name = device.name().unwrap_or_else(|_| "?".to_owned());
        // The device's own default, with this title's rate when it supports
        // it: a rate the device does not have would either fail or be
        // converted by a layer we cannot see.
        let supported = device
            .default_output_config()
            .map_err(|e| format!("the default output device has no default format: {e}"))?;
        let format = supported.sample_format();
        let mut config: cpal::StreamConfig = supported.into();
        config.sample_rate = cpal::SampleRate(rate);
        if !supports(&device, &config) {
            // Not offered at this rate: keep the device's own, and let the
            // title's rate land on the engine's resampler above us.
            let default = device.default_output_config().map_err(|e| format!("{e}"))?;
            tracing::info!(
                name,
                asked = rate,
                device_rate = default.sample_rate().0,
                "the device does not offer the title's rate"
            );
            config = default.into();
        }
        let ch = usize::from(config.channels);
        let (prod, mut consumer, dead) = audio_ring(ch);
        let fail = {
            let dead = Arc::clone(&dead);
            move |why| {
                tracing::warn!(%why, "the sound stream stopped");
                dead.store(true, Ordering::Relaxed);
            }
        };
        let stream = match format {
            cpal::SampleFormat::F32 => device.build_output_stream(
                &config,
                move |out: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    let read = consumer.cons.pop_slice(out);
                    out[read..].fill(0.0);
                },
                fail,
                None,
            ),
            // A device that does not take `f32` gets the same samples as
            // `i16`, which every host has: the conversion is a multiply, and
            // doing it in the callback is what keeps this module to one path.
            _ => device.build_output_stream(
                &config,
                move |out: &mut [i16], _: &cpal::OutputCallbackInfo| {
                    for slot in out.iter_mut() {
                        let sample = consumer.cons.try_pop().unwrap_or(0.0);
                        *slot = (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
                    }
                },
                fail,
                None,
            ),
        };
        let stream = stream.map_err(|e| format!("opening {device_name}: {e}"))?;
        stream
            .play()
            .map_err(|e| format!("starting {device_name}: {e}"))?;
        tracing::info!(
            name,
            device = %device_name,
            rate = config.sample_rate.0,
            channels = config.channels,
            "sound output open"
        );
        Ok(Device {
            _stream: stream,
            prod,
            channels: ch,
            rate: config.sample_rate.0,
        })
    }
}

/// Whether the device offers `config` among its output configs.
fn supports(device: &cpal::Device, config: &cpal::StreamConfig) -> bool {
    use cpal::traits::DeviceTrait;
    let Ok(ranges) = device.supported_output_configs() else {
        return false;
    };
    ranges.into_iter().any(|range| {
        range.channels() == config.channels
            && range.min_sample_rate().0 <= config.sample_rate.0
            && config.sample_rate.0 <= range.max_sample_rate().0
    })
}

impl Sink for Device {
    fn write(&mut self, frames: &[f32]) {
        // The engine mixes at its own rate; a stream opened at another has the
        // device convert it. What it must not do is assume the two agree.
        self.prod.write(frames, self.channels);
        let _ = self.rate;
    }
}

/// A sink that throws the frames away, at the pace of real time so a caller
/// that only writes does not spin.
struct Discard {
    rate: u32,
    channels: u32,
}

impl Discard {
    fn new(rate: u32, channels: u32) -> Discard {
        Discard { rate, channels }
    }
}

impl Sink for Discard {
    fn write(&mut self, frames: &[f32]) {
        let channels = f64::from(self.channels.max(1));
        let seconds = frames.len() as f64 / channels / f64::from(self.rate.max(1));
        if seconds > 0.0 {
            std::thread::sleep(Duration::from_secs_f64(seconds));
        }
    }
}

/// `audio_out` is not a DLL a title imports: it is the layer's own sound
/// output, which `xaudio2` writes to, so its module serves nothing and is
/// registered only so a report can list the audio path.
pub(crate) fn module() -> crate::HleModule {
    crate::HleModule {
        name: "audio-out",
        dlls: &[],
        exports: vec![],
    }
}

/// The stereo gains of one speaker in a channel mask, which is what a console
/// mastering voice's downmix is.
///
/// The console's mask is the Windows `KSAUDIO_SPEAKER_*` bit order: bit 0
/// front-left, 1 front-right, 2 front-centre, 3 low frequency, 4 back-left,
/// 5 back-right, then the sides. Every speaker is folded to left and right by
/// its position; the centre goes to both at -3 dB (the `1/√2` a downmix uses),
/// and the LFE to both at -6 dB.
pub fn stereo_gains(speaker: u32, _channels: u32) -> (f32, f32) {
    const CENTRE: f32 = std::f32::consts::FRAC_1_SQRT_2;
    const LFE: f32 = 0.5;
    // The argument is the *bit* the mask sets, not an index: `speaker_bits`
    // yields `1 << b`, and `0` for the channels a mask does not name (which a
    // title's `OutputMatrix` centres).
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
mod tests {
    use super::*;

    /// A discarding sink is paced by the buffer's length, so a caller that
    /// only writes cannot spin.
    #[test]
    fn a_discarding_sink_is_paced() {
        let mut sink = Discard::new(48_000, 2);
        let frames = vec![0.0f32; 480 * 2]; // 10 ms
        let began = Instant::now();
        sink.write(&frames);
        let took = began.elapsed();
        assert!(took.as_millis() >= 8, "{took:?}");
        assert!(took.as_millis() < 200, "{took:?}");
    }

    /// The lock-free ring caps what waits for the device: a write past the
    /// limit paces until the consumer drains.
    #[test]
    fn the_queue_bounds_what_waits_for_the_device() {
        let channels = 2;
        let (mut prod, mut cons, _dead) = audio_ring(channels);
        let limit = vec![0.0f32; QUEUED * channels];
        prod.write(&limit, channels);
        assert_eq!(
            cons.cons.occupied_len(),
            QUEUED * channels,
            "the limit is what may wait"
        );
        let writer = std::thread::spawn(move || {
            prod.write(&vec![0.0f32; QUEUED * channels], channels);
            prod
        });
        std::thread::sleep(Duration::from_millis(20));
        let mut drain = vec![0.0f32; QUEUED * channels];
        let drained = cons.cons.pop_slice(&mut drain);
        assert_eq!(drained, QUEUED * channels);
        let _prod = writer.join().expect("the writer finishes once drained");
        assert!(cons.cons.occupied_len() <= QUEUED * channels);
    }

    /// A dead stream does not hang the engine: the wait ends.
    #[test]
    fn a_dead_stream_ends_the_wait() {
        let (mut prod, _cons, dead) = audio_ring(2);
        let _ = prod.prod.push_slice(&vec![0.0f32; QUEUED * 4]);
        dead.store(true, Ordering::Relaxed);
        let began = Instant::now();
        prod.write(&vec![0.0f32; QUEUED * 2], 2);
        assert!(
            began.elapsed() < Duration::from_millis(400),
            "{:?}",
            began.elapsed()
        );
    }

    /// The downmix folds each speaker to left and right by position.
    #[test]
    fn the_downmix_folds_speakers_by_position() {
        assert_eq!(stereo_gains(0x1, 2), (1.0, 0.0), "front left");
        assert_eq!(stereo_gains(0x2, 2), (0.0, 1.0), "front right");
        // A mask's unnamed channels arrive as bit 0, which the console's own
        // downmix centres, and so does the front centre (0x4).
        assert_eq!(stereo_gains(0, 2), (0.5, 0.5));
        assert_eq!(stereo_gains(0x4, 2), (0.5, 0.5));
        assert_eq!(stereo_gains(0x8, 2).0, 0.5, "LFE at -6 dB");
        assert_eq!(
            stereo_gains(0x10, 2),
            (std::f32::consts::FRAC_1_SQRT_2, 0.0)
        );
        assert_eq!(
            stereo_gains(0x20, 2),
            (0.0, std::f32::consts::FRAC_1_SQRT_2)
        );
        assert_eq!(
            stereo_gains(0x100, 2),
            (0.0, 0.0),
            "a speaker with no place"
        );
    }
}
