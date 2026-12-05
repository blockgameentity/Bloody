//! `ISpatialAudioClient` (Windows Sonic) over the WASAPI endpoint of
//! [`super::wasapi`]: a render stream of audio objects that plays into nothing.
//!
//! The title's audio engine (`+0x1e7f580`) activates this on its endpoint,
//! asks which formats, how many static bed channels and how many dynamic
//! objects the renderer has, then opens one `ISpatialAudioObjectRenderStream`
//! with an event handle and, per event, calls `BeginUpdatingAudioObjects`,
//! fills each object's buffer and calls `EndUpdatingAudioObjects`. The
//! contract is the hardware's pace: the event is set every period (10 ms,
//! 480 frames at 48 kHz) while the stream is started, and nothing is mixed
//! here -- the samples are dropped, as [`super::wasapi`]'s are.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Duration;

use parking_lot::Mutex;

use super::combase::{
    self, Com, E_INVALIDARG, E_NOINTERFACE, E_POINTER, Guid, HRESULT, S_OK, Vtbl, guid,
};
use super::w32_synch::SetEvent;
use crate::com_vtbl;

pub const IID_SPATIAL_CLIENT: Guid = guid(
    0xBBF8E066,
    0xAAAA,
    0x49BE,
    [0x9A, 0x4D, 0xFD, 0x2A, 0x85, 0x8E, 0xA2, 0x7F],
);
const IID_STREAM: Guid = guid(
    0xBAB5F473,
    0xB423,
    0x477B,
    [0x85, 0xF5, 0xB5, 0xA3, 0x32, 0xA0, 0x41, 0x53],
);
const IID_STREAM_BASE: Guid = guid(
    0xFEAAF403,
    0xC1D8,
    0x450D,
    [0xAA, 0x05, 0xE0, 0xCC, 0xEE, 0x75, 0x02, 0xA8],
);
const IID_OBJECT: Guid = guid(
    0xDDE28967,
    0x521B,
    0x46E5,
    [0x8F, 0x00, 0xBD, 0x6F, 0x2F, 0x8B, 0xD9, 0x63],
);
const IID_OBJECT_BASE: Guid = guid(
    0xCCE0B8F2,
    0x8D4D,
    0x4EFB,
    [0xA8, 0xCF, 0x3D, 0x6E, 0xCF, 0x1C, 0x30, 0xE0],
);

const RATE: u32 = 48_000;
/// Frames per update: 10 ms.
const FRAMES: u32 = 480;
const PERIOD: Duration = Duration::from_millis(10);
/// Front L/R/C, LFE, side L/R, back L/R and four top channels: a 7.1.4 bed.
const STATIC_MASK: u32 = 0xFFF;
/// Dynamic objects the "renderer" offers.
const MAX_DYNAMIC: u32 = 32;
const AUDCLNT_E_ALREADY_INITIALIZED: HRESULT = 0x8889_0002_u32 as i32;
const SPTLAUDCLNT_E_NO_MORE_OBJECTS: HRESULT = 0x8889_0701_u32 as i32;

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

object!(Client<11>, opened: AtomicBool; IID_SPATIAL_CLIENT);
#[repr(C)]
struct Formats {
    vtbl: &'static Vtbl<5>,
    refs: AtomicU32,
    format: [u8; 18],
}
// The enumerator is only ever reached through the pointer `GetSupportedAudioObjectFormatEnumerator` gave.
impl Com for Formats {
    const IIDS: &'static [Guid] = &[];
    fn refs(&self) -> &AtomicU32 {
        &self.refs
    }
}
object!(Stream<11>, shared: Arc<Shared>; IID_STREAM, IID_STREAM_BASE);
object!(Object<9>, shared: Arc<Shared>, kind: i32, buffer: Mutex<Vec<f32>>; IID_OBJECT, IID_OBJECT_BASE);

/// What the stream's clock and its objects share.
#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    quit: AtomicBool,
}

#[derive(Default)]
struct State {
    event: usize,
    running: bool,
    ticking: bool,
    /// Between `BeginUpdatingAudioObjects` and `EndUpdatingAudioObjects`.
    updating: bool,
    dynamic_left: u32,
    updates: u64,
}

/// `IMMDevice::Activate` for `ISpatialAudioClient`.
pub fn client(out: *mut *mut c_void) -> HRESULT {
    let object = combase::new(Client {
        vtbl: &CLIENT,
        refs: 0.into(),
        opened: AtomicBool::new(false),
    });
    tracing::info!("an ISpatialAudioClient was activated on the endpoint");
    combase::hand_out(object, std::ptr::null(), out)
}

// ---- ISpatialAudioClient ----

static CLIENT: Vtbl<11> = com_vtbl!(Client; static_position, static_mask, max_dynamic, format_enumerator,
    max_frames, format_supported, stream_available, activate_stream);

extern "win64" fn static_position(
    _: *mut Client,
    _kind: i32,
    x: *mut f32,
    y: *mut f32,
    z: *mut f32,
) -> HRESULT {
    for out in [x, y, z] {
        combase::put(out, 0.0);
    }
    S_OK
}

extern "win64" fn static_mask(_: *mut Client, out: *mut u32) -> HRESULT {
    if !combase::put(out, STATIC_MASK) {
        return E_POINTER;
    }
    S_OK
}

extern "win64" fn max_dynamic(_: *mut Client, out: *mut u32) -> HRESULT {
    if !combase::put(out, MAX_DYNAMIC) {
        return E_POINTER;
    }
    S_OK
}

/// The one format a spatial object takes: mono 32-bit float at 48 kHz.
fn object_format() -> [u8; 18] {
    let mut format = [0u8; 18];
    format[0..2].copy_from_slice(&3u16.to_le_bytes());
    format[2..4].copy_from_slice(&1u16.to_le_bytes());
    format[4..8].copy_from_slice(&RATE.to_le_bytes());
    format[8..12].copy_from_slice(&(RATE * 4).to_le_bytes());
    format[12..14].copy_from_slice(&4u16.to_le_bytes());
    format[14..16].copy_from_slice(&32u16.to_le_bytes());
    format
}

extern "win64" fn format_enumerator(_: *mut Client, out: *mut *mut c_void) -> HRESULT {
    let object = combase::new(Formats {
        vtbl: &FORMATS,
        refs: 0.into(),
        format: object_format(),
    });
    combase::hand_out(object, std::ptr::null(), out)
}

extern "win64" fn max_frames(_: *mut Client, _format: *const c_void, out: *mut u32) -> HRESULT {
    if !combase::put(out, FRAMES) {
        return E_POINTER;
    }
    S_OK
}

extern "win64" fn format_supported(_: *mut Client, _format: *const c_void) -> HRESULT {
    S_OK
}

extern "win64" fn stream_available(
    _: *mut Client,
    _iid: *const Guid,
    _params: *const c_void,
) -> HRESULT {
    S_OK
}

/// `ActivateSpatialAudioStream(PROPVARIANT *params, REFIID, void **stream)`:
/// a `VT_BLOB` (the blob's pointer at +16) holding the activation parameters,
/// whose event handle (+24) the clock sets.
extern "win64" fn activate_stream(
    this: *mut Client,
    params: *const u8,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    if params.is_null() || out.is_null() {
        return E_POINTER;
    }
    if combase::this(this).opened.swap(true, Ordering::AcqRel) {
        return AUDCLNT_E_ALREADY_INITIALIZED;
    }
    // SAFETY: a PROPVARIANT, and the blob it points at: the activation
    // parameters (object format, static mask, min/max dynamic, category,
    // event, notify object).
    let (event, mask, min, max) = unsafe {
        let blob = params.add(16).cast::<*const u8>().read_unaligned();
        if blob.is_null() {
            return E_INVALIDARG;
        }
        (
            blob.add(24).cast::<usize>().read_unaligned(),
            blob.add(8).cast::<u32>().read_unaligned(),
            blob.add(12).cast::<u32>().read_unaligned(),
            blob.add(16).cast::<u32>().read_unaligned(),
        )
    };
    tracing::info!(
        event = format_args!("{event:#x}"),
        mask = format_args!("{mask:#x}"),
        min,
        max,
        "a spatial audio stream was opened"
    );
    let shared = Arc::new(Shared::default());
    {
        let mut state = shared.state.lock();
        state.event = event;
        state.dynamic_left = max.min(MAX_DYNAMIC);
    }
    let object = combase::new(Stream {
        vtbl: &STREAM,
        refs: 0.into(),
        shared,
    });
    // SAFETY: the title passes an id.
    let wanted = (!iid.is_null()).then(|| unsafe { *iid });
    if wanted.is_some_and(|id| !Stream::IIDS.contains(&id)) {
        tracing::info!(iid = ?wanted, "a spatial stream interface that is not named here was asked for: handed out anyway");
        return combase::hand_out(object, std::ptr::null(), out);
    }
    combase::hand_out(object, iid, out)
}

// ---- IAudioFormatEnumerator ----

static FORMATS: Vtbl<5> = com_vtbl!(Formats; format_count, format_at);

extern "win64" fn format_count(_: *mut Formats, out: *mut u32) -> HRESULT {
    if !combase::put(out, 1) {
        return E_POINTER;
    }
    S_OK
}

/// The format lives as long as the enumerator, as the interface says.
extern "win64" fn format_at(this: *mut Formats, index: u32, out: *mut *const u8) -> HRESULT {
    if index != 0 {
        return E_INVALIDARG;
    }
    if !combase::put(out, combase::this(this).format.as_ptr()) {
        return E_POINTER;
    }
    S_OK
}

// ---- ISpatialAudioObjectRenderStream ----

static STREAM: Vtbl<11> = com_vtbl!(Stream; available_dynamic, get_service, start, stop, reset, begin_update,
    end_update, activate_object);

fn shared<'a>(this: *mut Stream) -> &'a Arc<Shared> {
    &combase::this(this).shared
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::Release);
    }
}

extern "win64" fn available_dynamic(this: *mut Stream, out: *mut u32) -> HRESULT {
    if !combase::put(out, shared(this).state.lock().dynamic_left) {
        return E_POINTER;
    }
    S_OK
}

extern "win64" fn get_service(_: *mut Stream, _iid: *const Guid, out: *mut *mut c_void) -> HRESULT {
    combase::put(out, std::ptr::null_mut());
    E_NOINTERFACE
}

extern "win64" fn start(this: *mut Stream) -> HRESULT {
    let shared = shared(this);
    let mut state = shared.state.lock();
    state.running = true;
    if !std::mem::replace(&mut state.ticking, true) {
        let shared = Arc::clone(shared);
        super::wasapi::spawn_clock("spatial-clock", PERIOD, move || {
            if shared.quit.load(Ordering::Acquire) {
                return false;
            }
            let state = shared.state.lock();
            if state.running && state.event != 0 {
                SetEvent(state.event);
            }
            true
        });
    }
    S_OK
}

extern "win64" fn stop(this: *mut Stream) -> HRESULT {
    shared(this).state.lock().running = false;
    S_OK
}

extern "win64" fn reset(_: *mut Stream) -> HRESULT {
    S_OK
}

/// `BeginUpdatingAudioObjects(UINT32 *dynamic, UINT32 *frames)`: how many
/// dynamic objects can still be activated and how many frames a buffer takes.
extern "win64" fn begin_update(this: *mut Stream, dynamic: *mut u32, frames: *mut u32) -> HRESULT {
    let mut state = shared(this).state.lock();
    state.updating = true;
    state.updates += 1;
    combase::put(dynamic, state.dynamic_left);
    combase::put(frames, FRAMES);
    S_OK
}

extern "win64" fn end_update(this: *mut Stream) -> HRESULT {
    shared(this).state.lock().updating = false;
    S_OK
}

/// `ActivateSpatialAudioObject(AudioObjectType, ISpatialAudioObject **)`: a
/// static (bed) type is free, a dynamic one takes one of the stream's.
extern "win64" fn activate_object(this: *mut Stream, kind: i32, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let shared = shared(this);
    if kind == 0 {
        let mut state = shared.state.lock();
        if state.dynamic_left == 0 {
            return SPTLAUDCLNT_E_NO_MORE_OBJECTS;
        }
        state.dynamic_left -= 1;
    }
    let object = combase::new(Object {
        vtbl: &OBJECT,
        refs: 0.into(),
        shared: Arc::clone(shared),
        kind,
        buffer: Mutex::new(vec![0.0; FRAMES as usize * 4]),
    });
    combase::hand_out(object, std::ptr::null(), out)
}

// ---- ISpatialAudioObject ----

static OBJECT: Vtbl<9> =
    com_vtbl!(Object; get_buffer, end_of_stream, is_active, object_type, set_position, set_volume);

/// `GetBuffer(BYTE **buffer, UINT32 *bytes)`: one update's frames of mono float.
extern "win64" fn get_buffer(this: *mut Object, buffer: *mut *mut f32, bytes: *mut u32) -> HRESULT {
    let object = combase::this(this);
    if !object.shared.state.lock().updating {
        // SPTLAUDCLNT_E_OUT_OF_ORDER.
        return 0x8889_0702_u32 as i32;
    }
    combase::put(buffer, object.buffer.lock().as_mut_ptr());
    combase::put(bytes, FRAMES * 4);
    S_OK
}

extern "win64" fn end_of_stream(_: *mut Object, _frames: u32) -> HRESULT {
    S_OK
}

extern "win64" fn is_active(_: *mut Object, out: *mut i32) -> HRESULT {
    combase::put(out, 1);
    S_OK
}

extern "win64" fn object_type(this: *mut Object, out: *mut i32) -> HRESULT {
    combase::put(out, combase::this(this).kind);
    S_OK
}

extern "win64" fn set_position(_: *mut Object, _x: f32, _y: f32, _z: f32) -> HRESULT {
    S_OK
}

extern "win64" fn set_volume(_: *mut Object, _volume: f32) -> HRESULT {
    S_OK
}
