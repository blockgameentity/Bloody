//! WASAPI MMDevice enumeration (`IMMDeviceEnumerator`, `IMMDeviceCollection`,
//! `IMMDevice`, `IPropertyStore`).
//!
//! Exposes a single active render endpoint (`Speakers (Victory)`) whose
//! `Activate` delegates to [`super::wasapi::activate_client`] or
//! [`super::wasapi_spatial::client`].

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::atomic::AtomicU32;

use super::combase::{self, Com, E_INVALIDARG, E_POINTER, Guid, HRESULT, S_OK, Vtbl, guid};
use super::w32_com::CoTaskMemAlloc;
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
const VT_LPWSTR: u16 = 31;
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

fn wide(text: &str) -> *mut u16 {
    let units: Vec<u16> = text.encode_utf16().chain(Some(0)).collect();
    let memory = CoTaskMemAlloc(units.len() * 2).cast::<u16>();
    // SAFETY: `memory` has room for the units.
    unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), memory, units.len()) };
    memory
}

macro_rules! device_object {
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

device_object!(Enumerator<8>; IID_ENUMERATOR);
device_object!(Collection<5>, count: u32; IID_COLLECTION);
device_object!(Device<7>; IID_DEVICE);
device_object!(Store<8>; IID_PROPERTY_STORE);

fn device(out: *mut *mut c_void) -> HRESULT {
    let object = combase::new(Device {
        vtbl: &DEVICE,
        refs: 0.into(),
    });
    combase::hand_out(object, std::ptr::null(), out)
}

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
    super::wasapi::activate_client(iid, out)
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
