//! WASAPI (`audioclient`): stereo render stream wired into [`super::audio_out`].
//!
//! Device enumeration (`IMMDeviceEnumerator`, `IMMDevice`, `IPropertyStore`)
//! lives in [`super::wasapi_device`]. Once activated, `IAudioClient` opens a
//! non-blocking producer on the shared `cpal` mixer (`audio_out`), `ReleaseBuffer`
//! forwards the title's rendered frames into the producer ring, and the host
//! callback (or real-time discard fallback when no audio device exists) drives
//! event pacing via `SetEvent`.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use parking_lot::Mutex;

use super::combase::{self, Com, E_NOINTERFACE, E_POINTER, Guid, HRESULT, S_OK, Vtbl, guid};
use super::w32_com::CoTaskMemAlloc;
pub use super::wasapi_device::create;
use crate::com_vtbl;

const IID_AUDIO_CLIENT: Guid = guid(
    0x1CB9AD4C,
    0xDBFA,
    0x4C32,
    [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
);
/// `IAudioClient2` and `IAudioClient3` (`IAudioClient` plus methods: one table serves all).
const IID_CLIENT2: Guid = guid(
    0x726778CD,
    0xF60A,
    0x4EDA,
    [0x82, 0xDE, 0xE4, 0x76, 0x10, 0xCD, 0x78, 0xAA],
);
const IID_CLIENT3: Guid = guid(
    0x7ED4EE07,
    0x8E67,
    0x4CD4,
    [0x8C, 0x1A, 0x2B, 0x7A, 0x59, 0x87, 0xAD, 0x42],
);
const IID_RENDER_CLIENT: Guid = guid(
    0xF294ACFC,
    0x3146,
    0x4483,
    [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
);

const AUDCLNT_E_BUFFER_TOO_LARGE: HRESULT = 0x8889_0006_u32 as i32;
const RATE: u32 = 48_000;
const CHANNELS: u32 = 2;

/// Declares the object type, its ids and its reference count in one place.
macro_rules! object {
    ($name:ident<$n:literal> $(, $field:ident: $ty:ty)* ; $($iid:expr),+) => {
        #[repr(C)]
        struct $name {
            vtbl: &'static Vtbl<$n>,
            refs: AtomicU32,
            $($field: $ty,)*
        }
        impl Com for $name {
            const IIDS: &'static [Guid] = &[$($iid),+];
            fn refs(&self) -> &AtomicU32 {
                &self.refs
            }
        }
    };
}

object!(Client<21>, stream: Arc<Stream>; IID_AUDIO_CLIENT, IID_CLIENT2, IID_CLIENT3);
object!(Render<5>, stream: Arc<Stream>; IID_RENDER_CLIENT);

pub(super) fn activate_client(iid: *const Guid, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: the title passes an id.
    if iid.is_null() || !Client::IIDS.contains(unsafe { &*iid }) {
        tracing::info!(
            iid = ?(!iid.is_null()).then(|| unsafe { *iid }),
            "an endpoint was asked to activate an interface that is not served"
        );
        return E_NOINTERFACE;
    }
    let stream = Arc::new(Stream::default());
    let object = combase::new(Client {
        vtbl: &CLIENT,
        refs: 0.into(),
        stream,
    });
    combase::hand_out(object, iid, out)
}

// ---- IAudioClient ----

/// One stream: what `Initialize` was told, and a clock for what it consumed.
#[derive(Default)]
struct Stream {
    state: Mutex<State>,
    quit: AtomicBool,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum SampleEncoding {
    #[default]
    F32,
    I16,
    I24,
    I32,
    U8,
}

fn parse_encoding(format: *const u8) -> (SampleEncoding, u32, u32, u32) {
    // SAFETY: a WAVEFORMATEX: tag at +0, channels at +2, rate at +4, block at +12, bits at +14.
    let (tag, channels, rate, block, bits, cb_size) = unsafe {
        (
            format.cast::<u16>().read_unaligned(),
            format.add(2).cast::<u16>().read_unaligned(),
            format.add(4).cast::<u32>().read_unaligned(),
            format.add(12).cast::<u16>().read_unaligned(),
            format.add(14).cast::<u16>().read_unaligned(),
            format.add(16).cast::<u16>().read_unaligned(),
        )
    };
    let is_float = if tag == 3 {
        true
    } else if tag == 0xFFFE && cb_size >= 22 {
        // KSDATAFORMAT_SUBTYPE_IEEE_FLOAT = {00000003-0000-0010-8000-00aa00389b71}
        let sub = unsafe { format.add(24).cast::<Guid>().read_unaligned() };
        sub == guid(3, 0, 0x10, [0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71])
    } else {
        false
    };
    let encoding = match (is_float, bits) {
        (true, 32) => SampleEncoding::F32,
        (false, 8) => SampleEncoding::U8,
        (false, 16) => SampleEncoding::I16,
        (false, 24) => SampleEncoding::I24,
        (false, 32) => SampleEncoding::I32,
        _ => SampleEncoding::F32,
    };
    let ch = u32::from(channels).max(1);
    let sample_bytes = u32::from(bits / 8).max(1);
    let block = u32::from(block).max(ch * sample_bytes);
    (encoding, ch, rate.max(1), block)
}

#[derive(Default)]
struct State {
    encoding: SampleEncoding,
    rate: u32,
    channels: u32,
    block: u32,
    frames: u32,
    event: usize,
    buffer: Vec<u8>,
    scratch: Vec<f32>,
    producer: Option<super::audio_out::ProducerHandle>,
}

impl Drop for Client {
    fn drop(&mut self) {
        self.stream.quit.store(true, Ordering::Release);
        let mut state = self.stream.state.lock();
        state.producer = None;
    }
}

static CLIENT: Vtbl<21> = com_vtbl!(Client; initialize, buffer_size, latency, padding, is_supported, mix_format,
    device_period, start, stop, reset, set_event, service, offload, properties, size_limits, shared_period,
    current_period, initialize_shared);

fn stream<'a>(this: *mut Client) -> &'a Arc<Stream> {
    &combase::this(this).stream
}

/// `Initialize(mode, flags, duration, period, format, session)`: opens a
/// producer on [`super::audio_out`] at the stream's format and buffer length.
extern "win64" fn initialize(
    this: *mut Client,
    _mode: i32,
    _flags: u32,
    duration: i64,
    _period: i64,
    format: *const u8,
    _session: *const c_void,
) -> HRESULT {
    if format.is_null() {
        return E_POINTER;
    }
    let (encoding, channels, rate, block) = parse_encoding(format);
    let frames = ((f64::from(rate) * duration as f64 / 1e7) as u32).max(rate / 50);
    let period_frames = (rate / 100).max(128) as usize;
    let producer = super::audio_out::open_producer(
        "WASAPI",
        rate,
        period_frames,
        (frames as usize).max(period_frames * 4),
    );
    let mut state = stream(this).state.lock();
    if state.event != 0 {
        producer.set_event(state.event);
    }
    state.encoding = encoding;
    state.rate = rate;
    state.channels = channels;
    state.block = block;
    state.frames = frames;
    state.buffer = vec![0; (frames * block) as usize];
    state.producer = Some(producer);
    S_OK
}

extern "win64" fn buffer_size(this: *mut Client, out: *mut u32) -> HRESULT {
    combase::put(out, stream(this).state.lock().frames);
    S_OK
}

extern "win64" fn latency(_: *mut Client, out: *mut i64) -> HRESULT {
    combase::put(out, 100_000);
    S_OK
}

extern "win64" fn padding(this: *mut Client, out: *mut u32) -> HRESULT {
    let state = stream(this).state.lock();
    let queued = state
        .producer
        .as_ref()
        .map_or(0, |p| p.queued_frames().min(state.frames));
    combase::put(out, queued);
    S_OK
}

/// `IsFormatSupported`: whatever the title asks for, as it asks.
extern "win64" fn is_supported(
    _: *mut Client,
    _mode: i32,
    _format: *const c_void,
    closest: *mut *mut c_void,
) -> HRESULT {
    combase::put(closest, std::ptr::null_mut());
    S_OK
}

/// `GetMixFormat`: `WAVEFORMATEXTENSIBLE`, 48 kHz stereo, 32-bit float.
extern "win64" fn mix_format(_: *mut Client, out: *mut *mut u8) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let format = CoTaskMemAlloc(40).cast::<u8>();
    let block = (CHANNELS * 4) as u16;
    // SAFETY: 40 bytes, written field by field.
    unsafe {
        std::ptr::write_bytes(format, 0, 40);
        format.cast::<u16>().write_unaligned(0xFFFE);
        format.add(2).cast::<u16>().write_unaligned(CHANNELS as u16);
        format.add(4).cast::<u32>().write_unaligned(RATE);
        format
            .add(8)
            .cast::<u32>()
            .write_unaligned(RATE * u32::from(block));
        format.add(12).cast::<u16>().write_unaligned(block);
        format.add(14).cast::<u16>().write_unaligned(32);
        format.add(16).cast::<u16>().write_unaligned(22);
        format.add(18).cast::<u16>().write_unaligned(32);
        format.add(20).cast::<u32>().write_unaligned(3);
        // KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.
        let subtype = guid(3, 0, 0x10, [0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]);
        format.add(24).cast::<Guid>().write_unaligned(subtype);
        out.write(format);
    }
    S_OK
}

/// `GetDevicePeriod`: 10 ms default, 3 ms minimum.
extern "win64" fn device_period(_: *mut Client, default: *mut i64, minimum: *mut i64) -> HRESULT {
    combase::put(default, 100_000);
    combase::put(minimum, 30_000);
    S_OK
}

extern "win64" fn start(this: *mut Client) -> HRESULT {
    let state = stream(this).state.lock();
    if let Some(p) = &state.producer {
        p.set_running(true);
    }
    S_OK
}

extern "win64" fn stop(this: *mut Client) -> HRESULT {
    let state = stream(this).state.lock();
    if let Some(p) = &state.producer {
        p.set_running(false);
    }
    S_OK
}

extern "win64" fn reset(this: *mut Client) -> HRESULT {
    let mut state = stream(this).state.lock();
    if let Some(p) = &mut state.producer {
        p.clear();
    }
    S_OK
}

extern "win64" fn set_event(this: *mut Client, handle: usize) -> HRESULT {
    let mut state = stream(this).state.lock();
    state.event = handle;
    if let Some(p) = &state.producer {
        p.set_event(handle);
    }
    S_OK
}

extern "win64" fn service(this: *mut Client, iid: *const Guid, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: the title passes an id.
    if iid.is_null() || unsafe { *iid } != IID_RENDER_CLIENT {
        return E_NOINTERFACE;
    }
    let object = combase::new(Render {
        vtbl: &RENDER,
        refs: 0.into(),
        stream: Arc::clone(stream(this)),
    });
    combase::hand_out(object, iid, out)
}

// ---- IAudioClient2 and IAudioClient3 ----

extern "win64" fn offload(_: *mut Client, _category: i32, out: *mut i32) -> HRESULT {
    combase::put(out, 0);
    S_OK
}

extern "win64" fn properties(_: *mut Client, _properties: *const c_void) -> HRESULT {
    S_OK
}

extern "win64" fn size_limits(
    _: *mut Client,
    _format: *const c_void,
    _event: i32,
    min: *mut i64,
    max: *mut i64,
) -> HRESULT {
    combase::put(min, 100_000);
    combase::put(max, 20_000_000);
    S_OK
}

/// `GetSharedModeEnginePeriod`: 480 frames (10 ms) at the mix rate, in steps of 1.
extern "win64" fn shared_period(
    _: *mut Client,
    _format: *const c_void,
    default: *mut u32,
    step: *mut u32,
    min: *mut u32,
    max: *mut u32,
) -> HRESULT {
    for (out, value) in [(default, 480), (step, 1), (min, 128), (max, 4800)] {
        combase::put(out, value);
    }
    S_OK
}

extern "win64" fn current_period(
    this: *mut Client,
    format: *mut *mut u8,
    frames: *mut u32,
) -> HRESULT {
    combase::put(frames, 480);
    mix_format(this, format)
}

/// `InitializeSharedAudioStream(flags, period frames, format, session)`.
extern "win64" fn initialize_shared(
    this: *mut Client,
    _flags: u32,
    frames: u32,
    format: *const u8,
    session: *const c_void,
) -> HRESULT {
    initialize(
        this,
        0,
        0,
        i64::from(frames) * 10_000_000 / i64::from(RATE),
        0,
        format,
        session,
    )
}

// ---- IAudioRenderClient ----

static RENDER: Vtbl<5> = com_vtbl!(Render; get_buffer, release_buffer);

extern "win64" fn get_buffer(this: *mut Render, frames: u32, out: *mut *mut u8) -> HRESULT {
    let mut state = combase::this(this).stream.state.lock();
    let queued = state.producer.as_ref().map_or(0, |p| p.queued_frames());
    if frames > state.frames.saturating_sub(queued) {
        return AUDCLNT_E_BUFFER_TOO_LARGE;
    }
    combase::put(out, state.buffer.as_mut_ptr());
    S_OK
}

extern "win64" fn release_buffer(this: *mut Render, frames: u32, flags: u32) -> HRESULT {
    let mut state = combase::this(this).stream.state.lock();
    if frames == 0 {
        return S_OK;
    }
    let ch = state.channels.max(1) as usize;
    let rate = state.rate;
    let sample_count = (frames as usize).saturating_mul(ch);
    let silent = flags & 0x2 != 0; // AUDCLNT_BUFFERFLAGS_SILENT
    let mut scratch = std::mem::take(&mut state.scratch);
    scratch.clear();
    if silent {
        scratch.resize(sample_count, 0.0);
    } else {
        let bytes_needed = (frames as usize).saturating_mul(state.block as usize);
        let bytes = &state.buffer[..bytes_needed.min(state.buffer.len())];
        scratch.reserve(sample_count);
        match state.encoding {
            SampleEncoding::F32 => {
                for chunk in bytes.as_chunks::<4>().0.iter().take(sample_count) {
                    let s = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    scratch.push(super::audio_mix::sanitize_sample(s));
                }
            }
            SampleEncoding::I16 => {
                for chunk in bytes.as_chunks::<2>().0.iter().take(sample_count) {
                    let s = i16::from_le_bytes([chunk[0], chunk[1]]);
                    scratch.push(f32::from(s) / 32_768.0);
                }
            }
            SampleEncoding::I24 => {
                for chunk in bytes.as_chunks::<3>().0.iter().take(sample_count) {
                    let raw = (i32::from(chunk[0])
                        | (i32::from(chunk[1]) << 8)
                        | (i32::from(chunk[2] as i8) << 16)) as f32;
                    scratch.push(raw / 8_388_608.0);
                }
            }
            SampleEncoding::I32 => {
                for chunk in bytes.as_chunks::<4>().0.iter().take(sample_count) {
                    let s = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    scratch.push((f64::from(s) / 2_147_483_648.0) as f32);
                }
            }
            SampleEncoding::U8 => {
                for &b in bytes.iter().take(sample_count) {
                    scratch.push((f32::from(b) - 128.0) / 128.0);
                }
            }
        }
        scratch.resize(sample_count, 0.0);
    }
    if let Some(p) = &mut state.producer {
        p.push_interleaved(rate, ch, &scratch);
    }
    state.scratch = scratch;
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_buffer_queues_rendered_and_silent_frames() {
        let mut client_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(activate_client(&IID_AUDIO_CLIENT, &mut client_ptr), S_OK);
        let client = client_ptr.cast::<Client>();
        // Minimal 48 kHz stereo WAVEFORMATEX (18 bytes).
        let mut fmt = [0u8; 18];
        fmt[0..2].copy_from_slice(&3u16.to_le_bytes()); // WAVE_FORMAT_IEEE_FLOAT
        fmt[2..4].copy_from_slice(&2u16.to_le_bytes());
        fmt[4..8].copy_from_slice(&48_000u32.to_le_bytes());
        fmt[12..14].copy_from_slice(&8u16.to_le_bytes());
        assert_eq!(
            initialize(client, 0, 0, 1_000_000, 0, fmt.as_ptr(), std::ptr::null()),
            S_OK
        );

        let mut render_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            service(client, &IID_RENDER_CLIENT, &mut render_ptr),
            S_OK
        );
        let render = render_ptr.cast::<Render>();

        let mut buf: *mut u8 = std::ptr::null_mut();
        assert_eq!(get_buffer(render, 4, &mut buf), S_OK);
        // SAFETY: `get_buffer(4)` grants 4 stereo f32 frames (32 bytes).
        unsafe {
            let samples = std::slice::from_raw_parts_mut(buf.cast::<f32>(), 8);
            samples.copy_from_slice(&[0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 0.1, -0.1]);
        }
        assert_eq!(release_buffer(render, 4, 0), S_OK);

        let mut pad = 0u32;
        assert_eq!(padding(client, &mut pad), S_OK);
        assert_eq!(pad, 4);

        // Silent flag clears frames instead of reusing previous buffer contents.
        assert_eq!(get_buffer(render, 2, &mut buf), S_OK);
        assert_eq!(release_buffer(render, 2, 0x2), S_OK);
        assert_eq!(padding(client, &mut pad), S_OK);
        assert_eq!(pad, 6);

        // Release both COM objects cleanly.
        combase::release_unknown(render_ptr);
        combase::release_unknown(client_ptr);
    }

    #[test]
    fn parse_encoding_distinguishes_pcm16_from_ieee_float() {
        let mut pcm16 = [0u8; 18];
        pcm16[0..2].copy_from_slice(&1u16.to_le_bytes()); // WAVE_FORMAT_PCM
        pcm16[2..4].copy_from_slice(&2u16.to_le_bytes());
        pcm16[4..8].copy_from_slice(&44_100u32.to_le_bytes());
        pcm16[12..14].copy_from_slice(&4u16.to_le_bytes());
        pcm16[14..16].copy_from_slice(&16u16.to_le_bytes());
        let (enc, ch, rate, block) = parse_encoding(pcm16.as_ptr());
        assert!(enc == SampleEncoding::I16);
        assert_eq!((ch, rate, block), (2, 44_100, 4));
    }
}
