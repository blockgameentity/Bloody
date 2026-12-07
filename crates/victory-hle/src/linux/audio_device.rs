//! Dedicated `cpal` stream-owner thread and lock-free WAV dump writer.
//!
//! `cpal::Stream` is `!Send` on some platforms, so keeping it on a single
//! `audio-device` thread lets the rest of `audio_out` stay completely
//! `Send + Sync` without `unsafe impl Send` while still supporting live device
//! enumeration and switching (`select_output_device`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use parking_lot::Mutex;
use ringbuf::traits::Consumer;

use super::audio_mix::{Layout, WavWriter};
use super::audio_out::{CallbackState, hardware_silenced};

enum DeviceCmd {
    Open {
        requested: Option<String>,
        reply: mpsc::Sender<Result<(String, u32, Layout), String>>,
    },
    Close {
        reply: mpsc::Sender<()>,
    },
}

pub(super) struct DeviceHost {
    tx: mpsc::Sender<DeviceCmd>,
}

impl DeviceHost {
    pub(super) fn start(cb: Arc<Mutex<CallbackState>>) -> Self {
        let (tx, rx) = mpsc::channel::<DeviceCmd>();
        let _ = std::thread::Builder::new()
            .name("audio-device".into())
            .spawn(move || {
                let mut active: Option<cpal::Stream> = None;
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        DeviceCmd::Open { requested, reply } => {
                            // Drop previous stream before opening the replacement.
                            drop(active.take());
                            match open_cpal_stream(requested.as_deref(), Arc::clone(&cb)) {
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
                            drop(active.take());
                            let _ = reply.send(());
                        }
                    }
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
) -> Result<(cpal::Stream, String, u32, Layout), String> {
    let host = cpal::default_host();
    let device = match requested {
        Some(name) => host
            .output_devices()
            .map_err(|e| format!("{e}"))?
            .find(|d| d.name().ok().as_deref() == Some(name))
            .ok_or_else(|| format!("audio output device '{name}' not found"))?,
        None => host
            .default_output_device()
            .ok_or_else(|| "the host has no default output device".to_owned())?,
    };
    let dev_name = device.name().unwrap_or_else(|_| "?".to_owned());
    let supported = device
        .default_output_config()
        .map_err(|e| format!("no default output format on {dev_name}: {e}"))?;
    let format = supported.sample_format();
    let mut config: cpal::StreamConfig = supported.into();
    let want_rate = cpal::SampleRate(48_000);
    if config.sample_rate != want_rate {
        let mut try_cfg = config.clone();
        try_cfg.sample_rate = want_rate;
        if device.supported_output_configs().is_ok_and(|mut r| {
            r.any(|rng| {
                rng.channels() == try_cfg.channels
                    && rng.min_sample_rate() <= want_rate
                    && want_rate <= rng.max_sample_rate()
            })
        }) {
            config = try_cfg;
        }
    }
    let ch = usize::from(config.channels).max(1);
    let layout = Layout::from_channels(ch);
    let fail = |why| tracing::warn!(%why, "the sound stream stopped");
    let stream = match format {
        cpal::SampleFormat::F32 => device.build_output_stream(
            &config,
            move |out: &mut [f32], _| {
                if hardware_silenced() {
                    if let Some(mut state) = cb.try_lock() {
                        let _ = state.mix_into(out.len() / ch);
                    }
                    out.fill(0.0);
                    return;
                }
                let Some(mut state) = cb.try_lock() else {
                    out.fill(0.0);
                    return;
                };
                let frames = out.len() / ch;
                let host_ch = state.layout.channels();
                let mixed = state.mix_into(frames);
                write_host_to_cpal_f32(mixed, host_ch, out, ch);
            },
            fail,
            None,
        ),
        _ => device.build_output_stream(
            &config,
            move |out: &mut [i16], _| {
                if hardware_silenced() {
                    if let Some(mut state) = cb.try_lock() {
                        let _ = state.mix_into(out.len() / ch);
                    }
                    out.fill(0);
                    return;
                }
                let Some(mut state) = cb.try_lock() else {
                    out.fill(0);
                    return;
                };
                let frames = out.len() / ch;
                let host_ch = state.layout.channels();
                let mixed = state.mix_into(frames);
                for f in 0..frames {
                    for c in 0..ch {
                        let s = if c < host_ch { mixed[f * host_ch + c] } else { 0.0 };
                        out[f * ch + c] = (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
                    }
                }
            },
            fail,
            None,
        ),
    }
    .map_err(|e| format!("opening {dev_name}: {e}"))?;
    stream.play().map_err(|e| format!("starting {dev_name}: {e}"))?;
    Ok((stream, dev_name, config.sample_rate.0, layout))
}

fn write_host_to_cpal_f32(mixed: &[f32], host_ch: usize, out: &mut [f32], out_ch: usize) {
    if host_ch == out_ch {
        let n = mixed.len().min(out.len());
        out[..n].copy_from_slice(&mixed[..n]);
        out[n..].fill(0.0);
        return;
    }
    let frames = (out.len() / out_ch).min(mixed.len() / host_ch);
    for f in 0..frames {
        for c in 0..out_ch {
            out[f * out_ch + c] = if c < host_ch {
                mixed[f * host_ch + c]
            } else {
                0.0
            };
        }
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
