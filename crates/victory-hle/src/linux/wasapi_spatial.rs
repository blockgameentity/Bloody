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
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::Mutex;

use super::audio_mix::{self, Layout};
use super::combase::{
    self, Com, E_INVALIDARG, E_NOINTERFACE, E_POINTER, Guid, HRESULT, S_OK, Vtbl, guid,
};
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
/// `AudioObjectType_FrontLeft (1<<1) .. TopBackRight (1<<12)`: a 7.1.4 static bed.
const STATIC_MASK: u32 = 0x1FFE;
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
object!(Object<9>, shared: Arc<Shared>, obj: Arc<ObjectState>; IID_OBJECT, IID_OBJECT_BASE);

struct ObjectState {
    kind: i32,
    position: Mutex<[f32; 3]>,
    volume: AtomicU32,
    frames: AtomicU32,
    buffer: Mutex<Vec<f32>>,
    touched: AtomicBool,
    active: AtomicBool,
}

impl ObjectState {
    fn new(kind: i32) -> Arc<Self> {
        Arc::new(Self {
            kind,
            position: Mutex::new([0.0, 0.0, -1.0]),
            volume: AtomicU32::new(1.0f32.to_bits()),
            frames: AtomicU32::new(FRAMES),
            buffer: Mutex::new(vec![0.0; FRAMES as usize]),
            touched: AtomicBool::new(false),
            active: AtomicBool::new(true),
        })
    }
}

/// What the stream's clock and its objects share.
struct Shared {
    state: Mutex<State>,
    objects: Mutex<Vec<Weak<ObjectState>>>,
    quit: AtomicBool,
}

struct State {
    /// Between `BeginUpdatingAudioObjects` and `EndUpdatingAudioObjects`.
    updating: bool,
    dynamic_left: u32,
    updates: u64,
    producer: super::audio_out::ProducerHandle,
    mix_scratch: Vec<f32>,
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
    let producer = super::audio_out::open_producer("WASAPI-Spatial", RATE, FRAMES as usize, 4800);
    producer.set_event(event);
    let shared = Arc::new(Shared {
        state: Mutex::new(State {
            updating: false,
            dynamic_left: max.min(MAX_DYNAMIC),
            updates: 0,
            producer,
            mix_scratch: Vec::new(),
        }),
        objects: Mutex::new(Vec::new()),
        quit: AtomicBool::new(false),
    });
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
    shared(this).state.lock().producer.set_running(true);
    S_OK
}

extern "win64" fn stop(this: *mut Stream) -> HRESULT {
    shared(this).state.lock().producer.set_running(false);
    S_OK
}

extern "win64" fn reset(this: *mut Stream) -> HRESULT {
    shared(this).state.lock().producer.clear();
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

/// Maps Windows `AudioObjectType` (`FrontLeft = 1<<1 .. TopBackRight = 1<<12`) to
/// `KSAUDIO_SPEAKER_*` bits expected by [`audio_mix::bed_gains`].
fn audio_object_to_speaker_bit(kind: i32) -> u32 {
    match kind {
        0x2 => 0x1,    // FrontLeft
        0x4 => 0x2,    // FrontRight
        0x8 => 0x4,    // FrontCenter
        0x10 => 0x8,   // LowFrequency
        0x20 => 0x40,  // SideLeft
        0x40 => 0x80,  // SideRight
        0x80 => 0x10,  // BackLeft
        0x100 => 0x20, // BackRight
        0x200 => 0x100, // TopFrontLeft
        0x400 => 0x200, // TopFrontRight
        0x800 => 0x400, // TopBackLeft
        0x1000 => 0x800, // TopBackRight
        other => other as u32,
    }
}

fn mix_spatial_period(objects: &[Arc<ObjectState>], layout: Layout, out: &mut Vec<f32>) {
    let ch = layout.channels();
    let frames = FRAMES as usize;
    let bed_scale = audio_mix::bed_headroom_gain(layout);
    out.clear();
    out.resize(frames * ch, 0.0);
    for obj in objects {
        if !obj.touched.swap(false, Ordering::AcqRel) {
            continue;
        }
        let raw_vol = f32::from_bits(obj.volume.load(Ordering::Acquire));
        let vol = if raw_vol.is_finite() {
            raw_vol.clamp(0.0, 2.0)
        } else {
            0.0
        };
        let is_dynamic = matches!(obj.kind, 0 | 1); // AudioObjectType_None or AudioObjectType_Dynamic
        let gains = if !is_dynamic {
            let speaker_bit = audio_object_to_speaker_bit(obj.kind);
            let mut g = audio_mix::bed_gains(speaker_bit, layout);
            for slot in &mut g[..ch] {
                *slot *= vol * bed_scale;
            }
            g
        } else {
            let pos = *obj.position.lock();
            audio_mix::pan_gains(pos, vol, layout)
        };
        let n_frames = (obj.frames.swap(FRAMES, Ordering::AcqRel) as usize).min(frames);
        let mut buf = obj.buffer.lock();
        let copy = n_frames.min(buf.len());
        if victory_blood::audio_dsp_v3::enabled() && matches!(ch, 2 | 6 | 8) {
            victory_blood::audio_dsp_v3::f32_spatial_accum(&buf[..copy], &gains[..ch], out);
        } else {
            for f in 0..copy {
                let s = audio_mix::sanitize_sample(buf[f]);
                let base = f * ch;
                for c in 0..ch {
                    out[base + c] += s * gains[c];
                }
            }
        }
        buf.fill(0.0);
    }
}

extern "win64" fn end_update(this: *mut Stream) -> HRESULT {
    let shared = shared(this);
    let live: Vec<Arc<ObjectState>> = {
        let mut objs = shared.objects.lock();
        objs.retain(|w| w.strong_count() > 0);
        objs.iter().filter_map(Weak::upgrade).collect()
    };
    let layout = super::audio_out::mix_layout();
    let mut state = shared.state.lock();
    state.updating = false;
    let mut mix = std::mem::take(&mut state.mix_scratch);
    mix_spatial_period(&live, layout, &mut mix);
    state.producer.push_mix_frames(&mix);
    state.mix_scratch = mix;
    S_OK
}

/// `ActivateSpatialAudioObject(AudioObjectType, ISpatialAudioObject **)`: a
/// static (bed) type is free, a dynamic one takes one of the stream's.
extern "win64" fn activate_object(this: *mut Stream, kind: i32, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let shared = shared(this);
    if matches!(kind, 0 | 1) {
        let mut state = shared.state.lock();
        if state.dynamic_left == 0 {
            return SPTLAUDCLNT_E_NO_MORE_OBJECTS;
        }
        state.dynamic_left -= 1;
    }
    let obj = ObjectState::new(kind);
    shared.objects.lock().push(Arc::downgrade(&obj));
    let object = combase::new(Object {
        vtbl: &OBJECT,
        refs: 0.into(),
        shared: Arc::clone(shared),
        obj,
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
    object.obj.touched.store(true, Ordering::Release);
    combase::put(buffer, object.obj.buffer.lock().as_mut_ptr());
    combase::put(bytes, FRAMES * 4);
    S_OK
}

extern "win64" fn end_of_stream(this: *mut Object, frames: u32) -> HRESULT {
    let object = combase::this(this);
    object.obj.frames.store(frames.min(FRAMES), Ordering::Release);
    if object.obj.active.swap(false, Ordering::AcqRel) && matches!(object.obj.kind, 0 | 1) {
        object.shared.state.lock().dynamic_left += 1;
    }
    S_OK
}

extern "win64" fn is_active(this: *mut Object, out: *mut i32) -> HRESULT {
    let active = i32::from(combase::this(this).obj.active.load(Ordering::Acquire));
    combase::put(out, active);
    S_OK
}

extern "win64" fn object_type(this: *mut Object, out: *mut i32) -> HRESULT {
    combase::put(out, combase::this(this).obj.kind);
    S_OK
}

extern "win64" fn set_position(this: *mut Object, x: f32, y: f32, z: f32) -> HRESULT {
    *combase::this(this).obj.position.lock() = [x, y, z];
    S_OK
}

extern "win64" fn set_volume(this: *mut Object, volume: f32) -> HRESULT {
    combase::this(this)
        .obj
        .volume
        .store(volume.max(0.0).to_bits(), Ordering::Release);
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_period_mixes_714_height_bed_and_dynamic_object() {
        let tfl = ObjectState::new(0x200); // AudioObjectType_TopFrontLeft -> FL at -3 dB * bed headroom
        tfl.touched.store(true, Ordering::Release);
        tfl.buffer.lock().fill(1.0);

        let dyn_obj = ObjectState::new(1); // AudioObjectType_Dynamic panned hard right (+x)
        *dyn_obj.position.lock() = [1.0, 0.0, 0.0];
        dyn_obj.volume.store(0.5f32.to_bits(), Ordering::Release);
        dyn_obj.touched.store(true, Ordering::Release);
        dyn_obj.buffer.lock().fill(1.0);

        let mut out = Vec::new();
        mix_spatial_period(&[tfl, dyn_obj], Layout::Stereo, &mut out);
        assert_eq!(out.len(), FRAMES as usize * 2);
        let expected_tfl = std::f32::consts::FRAC_1_SQRT_2 * audio_mix::bed_headroom_gain(Layout::Stereo);
        assert!((out[0] - expected_tfl).abs() < 1e-5);
        assert!((out[1] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn full_scale_714_bed_and_dynamic_objects_stay_bounded_after_soft_limiter() {
        let mut objs = Vec::new();
        for bit in 1..=12 {
            let bed = ObjectState::new(1 << bit);
            bed.touched.store(true, Ordering::Release);
            bed.buffer.lock().fill(1.0);
            objs.push(bed);
        }
        for i in 0..8 {
            let dyn_obj = ObjectState::new(1);
            *dyn_obj.position.lock() = [if i % 2 == 0 { -1.0 } else { 1.0 }, 0.0, -0.5];
            dyn_obj.touched.store(true, Ordering::Release);
            dyn_obj.buffer.lock().fill(1.0);
            objs.push(dyn_obj);
        }
        let mut out = Vec::new();
        mix_spatial_period(&objs, Layout::Stereo, &mut out);
        let mut limiter = audio_mix::SoftLimiter::new();
        limiter.process(&mut out, 2, 48_000);
        for &s in &out {
            assert!(s.is_finite());
            assert!(s.abs() <= audio_mix::SAFETY_CEILING, "exceeded ceiling: {s}");
        }
    }
}
