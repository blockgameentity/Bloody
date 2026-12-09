//! Dedicated `cpal` stream-owner thread and lock-free WAV dump writer.
//!
//! `cpal::Stream` is `!Send` on some platforms, so keeping it on a single
//! `audio-device` thread lets the rest of `audio_out` stay completely
//! `Send + Sync` without `unsafe impl Send` while still supporting live device
//! enumeration and switching (`select_output_device`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use parking_lot::Mutex;
use ringbuf::traits::Consumer;

use super::audio_config;
use super::audio_mix::{Layout, WavWriter};
use super::audio_ctl::hardware_silenced;
use super::audio_out::CallbackState;

const STREAM_FAULT_THRESHOLD: u32 = 3;

enum DeviceCmd {
    Open {
        requested: Option<String>,
        reply: mpsc::Sender<Result<(String, u32, Layout), String>>,
    },
    Close {
        reply: mpsc::Sender<()>,
    },
    StreamFault {
        gen_id: u64,
    },
}

/// Rate-limits `cpal` stream error callbacks (such as `alsa::poll() returned POLLERR`
/// during teardown/unplug) and triggers at most one stream recovery per generation.
#[derive(Default)]
struct StreamErrorGuard {
    count: AtomicU32,
    escalated: AtomicBool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FaultAction {
    LogAndContinue,
    DropAndRecover,
    Suppress,
}

impl StreamErrorGuard {
    fn on_error(&self) -> FaultAction {
        let prev = self.count.fetch_add(1, Ordering::Relaxed);
        if prev == 0 {
            FaultAction::LogAndContinue
        } else if prev + 1 >= STREAM_FAULT_THRESHOLD
            && !self.escalated.swap(true, Ordering::AcqRel)
        {
            FaultAction::DropAndRecover
        } else {
            FaultAction::Suppress
        }
    }
}

pub(super) struct DeviceHost {
    tx: mpsc::Sender<DeviceCmd>,
}

impl DeviceHost {
    pub(super) fn start(cb: Arc<Mutex<CallbackState>>) -> Self {
        let (tx, rx) = mpsc::channel::<DeviceCmd>();
        let fault_tx = tx.clone();
        let _ = std::thread::Builder::new()
            .name("audio-device".into())
            .spawn(move || {
                let mut active: Option<cpal::Stream> = None;
                let mut fallback_quit: Option<Arc<AtomicBool>> = None;
                let mut last_requested: Option<String> = None;
                let mut gen_id: u64 = 0;
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        DeviceCmd::Open { requested, reply } => {
                            gen_id = gen_id.wrapping_add(1);
                            if let Some(q) = fallback_quit.take() {
                                q.store(true, Ordering::Release);
                            }
                            drop(active.take());
                            last_requested = requested.clone();
                            match audio_config::open_with_fallback(requested.as_deref(), |req| {
                                open_cpal_stream(req, Arc::clone(&cb), fault_tx.clone(), gen_id)
                            }) {
                                Ok((stream, name, rate, layout)) => {
                                    active = Some(stream);
                                    let _ = reply.send(Ok((name, rate, layout)));
                                }
                                Err(e) => {
                                    let _ = reply.send(Err(e));
                                }
                            }
                        }
                        DeviceCmd::Close { reply } => {
                            gen_id = gen_id.wrapping_add(1);
                            if let Some(q) = fallback_quit.take() {
                                q.store(true, Ordering::Release);
                            }
                            drop(active.take());
                            let _ = reply.send(());
                        }
                        DeviceCmd::StreamFault { gen_id: fault_gen } => {
                            if fault_gen != gen_id {
                                continue;
                            }
                            gen_id = gen_id.wrapping_add(1);
                            // Drop the faulted ALSA/PipeWire stream immediately so POLLERR stops spinning.
                            drop(active.take());
                            match audio_config::open_with_fallback(last_requested.as_deref(), |req| {
                                open_cpal_stream(req, Arc::clone(&cb), fault_tx.clone(), gen_id)
                            }) {
                                Ok((stream, name, rate, _layout)) => {
                                    active = Some(stream);
                                    tracing::info!(device = %name, rate, "reopened audio output after stream fault");
                                }
                                Err(why) => {
                                    tracing::warn!(%why, "audio stream recovery failed; switching to real-time discard clock");
                                    let rate = cb.lock().sample_rate.max(1);
                                    fallback_quit = Some(spawn_discard_clock(Arc::clone(&cb), rate));
                                }
                            }
                        }
                    }
                }
                if let Some(q) = fallback_quit.take() {
                    q.store(true, Ordering::Release);
                }
                drop(active);
            });
        Self { tx }
    }

    pub(super) fn open(&self, requested: Option<&str>) -> Result<(String, u32, Layout), String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(DeviceCmd::Open {
                requested: requested.map(ToOwned::to_owned),
                reply: reply_tx,
            })
            .map_err(|_| "audio-device thread exited".to_owned())?;
        reply_rx
            .recv()
            .map_err(|_| "audio-device thread dropped reply".to_owned())?
    }

    pub(super) fn close(&self) {
        let (reply_tx, reply_rx) = mpsc::channel();
        if self.tx.send(DeviceCmd::Close { reply: reply_tx }).is_ok() {
            let _ = reply_rx.recv();
        }
    }
}

pub(super) fn list_output_devices() -> Vec<String> {
    let host = cpal::default_host();
    let Ok(devs) = host.output_devices() else {
        return Vec::new();
    };
    devs.filter_map(|d| d.name().ok()).collect()
}

pub(super) fn spawn_wav_dumper(
    path: PathBuf,
    rate: u32,
    channels: u16,
) -> Option<ringbuf::HeapProd<f32>> {
    use ringbuf::traits::Split;
    let mut writer = match WavWriter::create(&path, rate, channels) {
        Ok(w) => w,
        Err(why) => {
            tracing::warn!(path = %path.display(), %why, "VICTORY_AUDIO_DUMP open failed");
            return None;
        }
    };
    let (prod, mut cons) = ringbuf::HeapRb::<f32>::new(65_536).split();
    let _ = std::thread::Builder::new()
        .name("audio-wav-dump".into())
        .spawn(move || {
            let mut buf = [0.0f32; 4096];
            let mut last_flush = Instant::now();
            let mut dirty = false;
            loop {
                let n = cons.pop_slice(&mut buf);
                if n > 0 {
                    let _ = writer.write_samples(&buf[..n]);
                    dirty = true;
                } else {
                    if dirty && last_flush.elapsed() >= Duration::from_millis(250) {
                        let _ = writer.update_header();
                        last_flush = Instant::now();
                        dirty = false;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        });
    tracing::info!(path = %path.display(), rate, channels, "audio dump WAV opened (VICTORY_AUDIO_DUMP)");
    Some(prod)
}

pub(super) fn env_muted() -> bool {
    static ENV_MUTE: OnceLock<bool> = OnceLock::new();
    *ENV_MUTE.get_or_init(|| std::env::var_os("VICTORY_MUTE").is_some_and(|v| v == "1"))
}

fn open_cpal_stream(
    requested: Option<&str>,
    cb: Arc<Mutex<CallbackState>>,
    fault_tx: mpsc::Sender<DeviceCmd>,
    gen_id: u64,
) -> Result<(cpal::Stream, String, u32, Layout), String> {
    let host = cpal::default_host();
    let device = match requested {
        Some(name) => {
            let devs: Vec<cpal::Device> = host.output_devices().map_err(|e| format!("{e}"))?.collect();
            let names: Vec<String> = devs.iter().map(|d| d.name().unwrap_or_default()).collect();
            let idx = audio_config::pick_device(Some(name), &names)
                .ok_or_else(|| format!("audio output device '{name}' not found"))?;
            devs.into_iter().nth(idx).ok_or_else(|| "device list changed".to_owned())?
        }
        None => host
            .default_output_device()
            .ok_or_else(|| "the host has no default output device".to_owned())?,
    };
    let dev_name = device.name().unwrap_or_else(|_| "?".to_owned());
    let supported = device
        .default_output_config()
        .map_err(|e| format!("no default output format on {dev_name}: {e}"))?;
    let format = supported.sample_format();
    let buffer_range = *supported.buffer_size();
    let mut config: cpal::StreamConfig = supported.into();
    let want_rate = cpal::SampleRate(48_000);
    if config.sample_rate != want_rate
        && device.supported_output_configs().is_ok_and(|mut r| {
            r.any(|rng| {
                rng.channels() == config.channels
                    && rng.min_sample_rate() <= want_rate
                    && want_rate <= rng.max_sample_rate()
            })
        })
    {
        config.sample_rate = want_rate;
    }
    // Device buffer from the latency setting (default 10 ms = 480 frames @ 48 kHz), if supported.
    let latency_ms = super::audio_ctl::LATENCY_MS.load(Ordering::Acquire).clamp(2, 500);
    let want_frames = (config.sample_rate.0 / 1000 * latency_ms).max(64);
    if matches!(
        buffer_range,
        cpal::SupportedBufferSize::Range { min, max } if min <= want_frames && want_frames <= max
    ) {
        config.buffer_size = cpal::BufferSize::Fixed(want_frames);
    }
    let ch = usize::from(config.channels).max(1);
    let layout = Layout::from_channels(ch);
    let guard = Arc::new(StreamErrorGuard::default());
    let fail = move |why: cpal::StreamError| match guard.on_error() {
        FaultAction::LogAndContinue => {
            tracing::warn!(%why, "audio stream error (retrying before recovery)");
        }
        FaultAction::DropAndRecover => {
            tracing::warn!(%why, "audio stream repeated errors; recovering stream");
            let _ = fault_tx.send(DeviceCmd::StreamFault { gen_id });
        }
        FaultAction::Suppress => {}
    };
    let build_for_fmt = |cfg: &cpal::StreamConfig| match format {
        cpal::SampleFormat::F32 => {
            let cb = Arc::clone(&cb);
            let fail = fail.clone();
            device.build_output_stream(
                cfg,
                move |out: &mut [f32], _| write_cpal_block(&cb, ch, out, |s| s, 0.0f32),
                fail,
                None,
            )
        }
        cpal::SampleFormat::I32 => {
            let cb = Arc::clone(&cb);
            let fail = fail.clone();
            device.build_output_stream(
                cfg,
                move |out: &mut [i32], _| {
                    write_cpal_block(
                        &cb,
                        ch,
                        out,
                        |s| (f64::from(s.clamp(-1.0, 1.0)) * f64::from(i32::MAX)).round() as i32,
                        0i32,
                    );
                },
                fail,
                None,
            )
        }
        cpal::SampleFormat::U16 => {
            let cb = Arc::clone(&cb);
            let fail = fail.clone();
            device.build_output_stream(
                cfg,
                move |out: &mut [u16], _| {
                    write_cpal_block(
                        &cb,
                        ch,
                        out,
                        |s| (((s.clamp(-1.0, 1.0) + 1.0) * 0.5) * f32::from(u16::MAX)).round() as u16,
                        32_768u16,
                    );
                },
                fail,
                None,
            )
        }
        _ => {
            let cb = Arc::clone(&cb);
            let fail = fail.clone();
            device.build_output_stream(
                cfg,
                move |out: &mut [i16], _| {
                    write_cpal_block(
                        &cb,
                        ch,
                        out,
                        |s| (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16,
                        0i16,
                    );
                },
                fail,
                None,
            )
        }
    };
    let stream = match build_for_fmt(&config) {
        Ok(s) => s,
        Err(_) if !matches!(config.buffer_size, cpal::BufferSize::Default) => {
            config.buffer_size = cpal::BufferSize::Default;
            build_for_fmt(&config).map_err(|e| format!("opening {dev_name}: {e}"))?
        }
        Err(e) => return Err(format!("opening {dev_name}: {e}")),
    };
    stream.play().map_err(|e| format!("starting {dev_name}: {e}"))?;
    Ok((stream, dev_name, config.sample_rate.0, layout))
}

fn write_cpal_block<T: Copy>(
    cb: &Arc<Mutex<CallbackState>>,
    out_ch: usize,
    out: &mut [T],
    encode: impl Fn(f32) -> T,
    silence: T,
) {
    let frames = out.len() / out_ch.max(1);
    if hardware_silenced() {
        audio_config::SILENCED_FRAMES.fetch_add(frames as u64, Ordering::Relaxed);
        if let Some(mut state) = cb.try_lock() {
            let _ = state.mix_into(frames);
        }
        out.fill(silence);
        return;
    }
    let Some(mut state) = cb.try_lock() else {
        out.fill(silence);
        return;
    };
    let host_ch = state.layout.channels();
    let mixed = state.mix_into(frames);
    let copy_frames = frames.min(mixed.len() / host_ch.max(1));
    for f in 0..copy_frames {
        for c in 0..out_ch {
            let s = if c < host_ch { mixed[f * host_ch + c] } else { 0.0 };
            out[f * out_ch + c] = encode(s);
        }
    }
    if copy_frames * out_ch < out.len() {
        out[copy_frames * out_ch..].fill(silence);
    }
}

pub(super) fn spawn_discard_clock(
    cb: Arc<Mutex<CallbackState>>,
    rate: u32,
) -> Arc<AtomicBool> {
    let quit = Arc::new(AtomicBool::new(false));
    let q = Arc::clone(&quit);
    let period = Duration::from_millis(10);
    let frames = (rate / 100).max(1) as usize;
    let _ = std::thread::Builder::new()
        .name("audio-discard".into())
        .spawn(move || {
            let mut next = Instant::now() + period;
            while !q.load(Ordering::Acquire) {
                let now = Instant::now();
                if next > now {
                    std::thread::sleep(next - now);
                } else if now - next > period * 20 {
                    next = now;
                }
                next += period;
                cb.lock().mix_into(frames);
            }
        });
    quit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_error_guard_rate_limits_and_escalates_once() {
        let guard = StreamErrorGuard::default();
        assert_eq!(guard.on_error(), FaultAction::LogAndContinue);
        assert_eq!(guard.on_error(), FaultAction::Suppress);
        assert_eq!(guard.on_error(), FaultAction::DropAndRecover);
        for _ in 0..100 {
            assert_eq!(guard.on_error(), FaultAction::Suppress);
        }
    }
}
