//! WASAPI (`mmdeviceapi`/`audioclient`): one render endpoint that plays into
//! nothing.
//!
//! The title's own audio engine (`+0x43aea20`, once at start-up) creates an
//! `IMMDeviceEnumerator`, lists the active render endpoints, activates an
//! `IAudioClient` on one and drives an event-callback stream from its own
//! thread. With no endpoint it takes its failure path, and then a worker that
//! calls into the engine's queue (`+0x5267350`) returns with the queue's lock
//! still held (its early-out for "no stream yet" has no unlock), so the audio
//! thread's frame loop (`+0x1e95040`) waits on that lock for the whole run
//! and title-main's per-frame wait for it times out at 100 ms
//! (`boot_patches::frame_sync`).
//!
//! What is here is the contract the title reads, not a sound card: the mix
//! format is 48 kHz stereo float, the stream is paced by the clock (the event
//! is set every 10 ms while started, the padding drains at the sample rate)
//! and the samples the title writes are dropped. `XAudio2` (Bink's movie
//! sound) is separate and does reach the host's output.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::combase::{
    self, Com, E_INVALIDARG, E_NOINTERFACE, E_POINTER, Guid, HRESULT, S_OK, Vtbl, guid,
};
use super::w32_com::CoTaskMemAlloc;
use super::w32_synch::SetEvent;
use crate::com_vtbl;

const CLSID_MM_DEVICE_ENUMERATOR: Guid = guid(
    0xBCDE0395,
    0xE52F,
    0x467C,
    [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
);
const IID_ENUMERATOR: Guid = guid(
    0xA95664D2,
    0x9614,
    0x4F35,
    [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
);
const IID_COLLECTION: Guid = guid(
    0x0BD7A1BE,
    0x7A1A,
    0x44DB,
    [0x83, 0x97, 0xCC, 0x53, 0x92, 0x38, 0x7B, 0x5E],
);
const IID_DEVICE: Guid = guid(
    0xD666063F,
    0x1587,
    0x4E43,
    [0x81, 0xF1, 0xB9, 0x48, 0xE8, 0x07, 0x36, 0x3F],
);
const IID_PROPERTY_STORE: Guid = guid(
    0x886D8EEB,
    0x8CF2,
    0x4446,
    [0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99],
);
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
/// `PKEY_Device_FriendlyName`, `PKEY_DeviceInterface_FriendlyName` and
/// `PKEY_Device_DeviceDesc` share this format id (pids 14, 2 and 2).
const FMTID_DEVICE: Guid = guid(
    0xA45C254E,
    0xDF1C,
    0x4EFD,
    [0x80, 0x20, 0x67, 0xD1, 0x46, 0xA8, 0x50, 0xE0],
);
const FMTID_INTERFACE: Guid = guid(
    0x026E516E,
    0xB814,
    0x414B,
    [0x83, 0xCD, 0x85, 0x6D, 0x6F, 0xEF, 0x48, 0x22],
);

const E_NOTFOUND: HRESULT = 0x8007_0490_u32 as i32;
const AUDCLNT_E_BUFFER_TOO_LARGE: HRESULT = 0x8889_0006_u32 as i32;
const VT_LPWSTR: u16 = 31;
const RATE: u32 = 48_000;
const CHANNELS: u32 = 2;
/// The event is set this often while the stream runs.
const PERIOD: Duration = Duration::from_millis(10);
const NAME: &str = "Speakers (Victory)";
const ID: &str = "{0.0.0.00000000}.{00000000-0000-0000-0000-000000000001}";

/// The class the title asks `CoCreateInstance` for, when it is one served here.
pub fn create(class: &Guid, iid: *const Guid, out: *mut *mut c_void) -> Option<HRESULT> {
    // `VICTORY_AUDIO_ENDPOINT=0`: no endpoint, as before this module (the
    // class is "not registered"), to measure what the endpoint changes.
    if std::env::var("VICTORY_AUDIO_ENDPOINT").as_deref() == Ok("0") {
        return None;
    }
    (*class == CLSID_MM_DEVICE_ENUMERATOR).then(|| {
        let object = combase::new(Enumerator {
            vtbl: &ENUMERATOR,
            refs: 0.into(),
        });
        combase::hand_out(object, iid, out)
    })
}

/// A thread that calls `tick` every `period` until it answers false. The
/// deadlines are absolute (`next += period`), so a slow tick does not stretch
/// the stream's clock: the card's rate is the whole point of the emulation.
pub(super) fn spawn_clock(
    name: &str,
    period: Duration,
    mut tick: impl FnMut() -> bool + Send + 'static,
) {
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            let mut next = Instant::now() + period;
            loop {
                let now = Instant::now();
                if next > now {
                    std::thread::sleep(next - now);
                } else if now - next > period * 20 {
                    // Far behind (a stopped process): resume, do not replay.
                    next = now;
                }
                next += period;
                if !tick() {
                    break;
                }
            }
        })
        .ok();
}

fn wide(text: &str) -> *mut u16 {
    let units: Vec<u16> = text.encode_utf16().chain(Some(0)).collect();
    let memory = CoTaskMemAlloc(units.len() * 2).cast::<u16>();
    // SAFETY: `memory` has room for the units.
    unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), memory, units.len()) };
    memory
}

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

object!(Enumerator<8>; IID_ENUMERATOR);
object!(Collection<5>, count: u32; IID_COLLECTION);
object!(Device<7>; IID_DEVICE);
object!(Store<8>; IID_PROPERTY_STORE);
object!(Client<21>, stream: Arc<Stream>; IID_AUDIO_CLIENT, IID_CLIENT2, IID_CLIENT3);
object!(Render<5>, stream: Arc<Stream>; IID_RENDER_CLIENT);

fn device(out: *mut *mut c_void) -> HRESULT {
    let object = combase::new(Device {
        vtbl: &DEVICE,
        refs: 0.into(),
    });
    combase::hand_out(object, std::ptr::null(), out)
}

// ---- IMMDeviceEnumerator ----

static ENUMERATOR: Vtbl<8> =
    com_vtbl!(Enumerator; enum_endpoints, default_endpoint, get_device, register, register);

extern "win64" fn enum_endpoints(
    _: *mut c_void,
    flow: i32,
    mask: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    // eRender is 0 and eAll 2; DEVICE_STATE_ACTIVE is 1.
    let count = u32::from(matches!(flow, 0 | 2) && mask & 1 != 0);
    let object = combase::new(Collection {
        vtbl: &COLLECTION,
        refs: 0.into(),
        count,
    });
    combase::hand_out(object, std::ptr::null(), out)
}

extern "win64" fn default_endpoint(
    _: *mut c_void,
    flow: i32,
    _role: i32,
    out: *mut *mut c_void,
) -> HRESULT {
    if flow != 0 {
        return E_NOTFOUND;
    }
    device(out)
}

extern "win64" fn get_device(_: *mut c_void, _id: *const u16, out: *mut *mut c_void) -> HRESULT {
    device(out)
}

/// `RegisterEndpointNotificationCallback` and its twin: nothing ever changes.
extern "win64" fn register(_: *mut c_void, _client: *mut c_void) -> HRESULT {
    S_OK
}

// ---- IMMDeviceCollection ----

static COLLECTION: Vtbl<5> = com_vtbl!(Collection; collection_count, collection_item);

extern "win64" fn collection_count(this: *mut Collection, out: *mut u32) -> HRESULT {
    if !combase::put(out, combase::this(this).count) {
        return E_POINTER;
    }
    S_OK
}

extern "win64" fn collection_item(
    this: *mut Collection,
    index: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    if index >= combase::this(this).count {
        return E_INVALIDARG;
    }
    device(out)
}

// ---- IMMDevice ----

static DEVICE: Vtbl<7> = com_vtbl!(Device; activate, open_store, get_id, get_state);

extern "win64" fn activate(
    _: *mut c_void,
    iid: *const Guid,
    _context: u32,
    _params: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes an id.
    if !iid.is_null() && unsafe { *iid } == super::wasapi_spatial::IID_SPATIAL_CLIENT {
        return super::wasapi_spatial::client(out);
    }
    // SAFETY: the title passes an id.
    if iid.is_null() || !Client::IIDS.contains(unsafe { &*iid }) {
        tracing::info!(iid = ?(!iid.is_null()).then(|| unsafe { *iid }), "an endpoint was asked to activate an interface that is not served");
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

extern "win64" fn open_store(_: *mut c_void, _access: u32, out: *mut *mut c_void) -> HRESULT {
    let object = combase::new(Store {
        vtbl: &STORE,
        refs: 0.into(),
    });
    combase::hand_out(object, std::ptr::null(), out)
}

extern "win64" fn get_id(_: *mut c_void, out: *mut *mut u16) -> HRESULT {
    if !combase::put(out, wide(ID)) {
        return E_POINTER;
    }
    S_OK
}

/// `DEVICE_STATE_ACTIVE`.
extern "win64" fn get_state(_: *mut c_void, out: *mut u32) -> HRESULT {
    combase::put(out, 1);
    S_OK
}

// ---- IPropertyStore ----

static STORE: Vtbl<8> =
    com_vtbl!(Store; store_count, store_at, store_value, store_set, store_commit);

extern "win64" fn store_count(_: *mut c_void, out: *mut u32) -> HRESULT {
    combase::put(out, 0);
    S_OK
}

extern "win64" fn store_at(_: *mut c_void, _index: u32, _key: *mut c_void) -> HRESULT {
    E_INVALIDARG
}

/// The three name properties are the endpoint's name; any other is empty
/// (`VT_EMPTY`), which a property store answers for a key it does not have.
extern "win64" fn store_value(_: *mut c_void, key: *const [u8; 20], out: *mut u8) -> HRESULT {
    if key.is_null() || out.is_null() {
        return E_POINTER;
    }
    // SAFETY: a PROPERTYKEY (a GUID and a pid) and room for a PROPVARIANT (24 bytes).
    let (fmt, pid) = unsafe {
        let key = *key;
        (
            std::ptr::read_unaligned(key.as_ptr().cast::<Guid>()),
            u32::from_le_bytes([key[16], key[17], key[18], key[19]]),
        )
    };
    let named =
        (fmt == FMTID_DEVICE && matches!(pid, 2 | 14)) || (fmt == FMTID_INTERFACE && pid == 2);
    // SAFETY: as above.
    unsafe {
        std::ptr::write_bytes(out, 0, 24);
        if named {
            out.cast::<u16>().write_unaligned(VT_LPWSTR);
            out.add(8).cast::<*mut u16>().write_unaligned(wide(NAME));
        } else {
            tracing::info!(
                ?fmt,
                pid,
                "an endpoint property is not served: answered empty"
            );
        }
    }
    S_OK
}

extern "win64" fn store_set(_: *mut c_void, _key: *const c_void, _value: *const c_void) -> HRESULT {
    S_OK
}

extern "win64" fn store_commit(_: *mut c_void) -> HRESULT {
    S_OK
}

// ---- IAudioClient ----

/// One stream: what `Initialize` was told, and a clock for what it consumed.
#[derive(Default)]
struct Stream {
    state: Mutex<State>,
    quit: AtomicBool,
}

#[derive(Default)]
struct State {
    rate: u32,
    block: u32,
    frames: u32,
    event: usize,
    running: bool,
    /// Frames the title wrote that the "card" has not played yet.
    padding: u32,
    last: Option<Instant>,
    buffer: Vec<u8>,
    /// The ticking thread is running.
    ticking: bool,
}

impl State {
    /// Plays what the elapsed time covers.
    fn advance(&mut self) {
        let now = Instant::now();
        if let (true, Some(last)) = (self.running, self.last) {
            let played = (now.duration_since(last).as_secs_f64() * f64::from(self.rate)) as u32;
            self.padding = self.padding.saturating_sub(played);
        }
        self.last = Some(now);
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.stream.quit.store(true, Ordering::Release);
    }
}

static CLIENT: Vtbl<21> = com_vtbl!(Client; initialize, buffer_size, latency, padding, is_supported, mix_format,
    device_period, start, stop, reset, set_event, service, offload, properties, size_limits, shared_period,
    current_period, initialize_shared);

fn stream<'a>(this: *mut Client) -> &'a Arc<Stream> {
    &combase::this(this).stream
}

/// `Initialize(mode, flags, duration, period, format, session)`: the format's
/// rate and block size are kept, the buffer is the duration asked for (at
/// least 20 ms, as shared mode gives).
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
    // SAFETY: a WAVEFORMATEX: rate at 4, block align at 12.
    let (rate, block) = unsafe {
        (
            format.add(4).cast::<u32>().read_unaligned(),
            format.add(12).cast::<u16>().read_unaligned(),
        )
    };
    let frames = ((f64::from(rate) * duration as f64 / 1e7) as u32).max(rate / 50);
    let mut state = stream(this).state.lock();
    state.rate = rate.max(1);
    state.block = u32::from(block).max(1);
    state.frames = frames;
    state.buffer = vec![0; (frames * state.block) as usize];
    state.padding = 0;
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
    let mut state = stream(this).state.lock();
    state.advance();
    combase::put(out, state.padding);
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
    let stream = stream(this);
    let mut state = stream.state.lock();
    state.running = true;
    state.last = Some(Instant::now());
    if !std::mem::replace(&mut state.ticking, true) {
        let stream = Arc::clone(stream);
        spawn_clock("wasapi-clock", PERIOD, move || {
            if stream.quit.load(Ordering::Acquire) {
                return false;
            }
            let state = stream.state.lock();
            if state.running && state.event != 0 {
                SetEvent(state.event);
            }
            true
        });
    }
    S_OK
}

extern "win64" fn stop(this: *mut Client) -> HRESULT {
    let mut state = stream(this).state.lock();
    state.advance();
    state.running = false;
    S_OK
}

extern "win64" fn reset(this: *mut Client) -> HRESULT {
    stream(this).state.lock().padding = 0;
    S_OK
}

extern "win64" fn set_event(this: *mut Client, handle: usize) -> HRESULT {
    stream(this).state.lock().event = handle;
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
    state.advance();
    if frames > state.frames.saturating_sub(state.padding) {
        return AUDCLNT_E_BUFFER_TOO_LARGE;
    }
    combase::put(out, state.buffer.as_mut_ptr());
    S_OK
}

extern "win64" fn release_buffer(this: *mut Render, frames: u32, _flags: u32) -> HRESULT {
    let mut state = combase::this(this).stream.state.lock();
    state.padding = (state.padding + frames).min(state.frames);
    S_OK
}
