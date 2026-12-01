//! Portable D3D12 root signature serializer & deserializer for non-Windows hosts
//! where no host `d3d12.dll` is present.
//!
//! Emits a standard DXBC container with a single `RTS0` chunk (v1.0 or v1.1)
//! wrapped in an `ID3DBlob` COM object, and parses `RTS0` back for
//! `ID3D12RootSignatureDeserializer`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::object::{E_INVALIDARG, E_NOINTERFACE, E_POINTER, HRESULT, Iid, S_OK, guid};
use crate::root::{Desc, VersionedDesc};

/// `ID3D10Blob` / `ID3DBlob`: `{8BA5FB08-5195-40e2-AC58-0D989C3A0102}`.
const ID3DBLOB_IID: Iid = guid(
    0x8ba5_fb08,
    0x5195,
    0x40e2,
    [0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02],
);

/// `IUnknown`: `{00000000-0000-0000-C000-000000000046}`.
const IUNKNOWN_IID: Iid = guid(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);

/// `ID3D12RootSignatureDeserializer`: `{34AB647B-3CC8-46AC-841B-C0965645C046}`.
const DESERIALIZER_IID: Iid = guid(
    0x34ab_647b,
    0x3cc8,
    0x46ac,
    [0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45, 0xc0, 0x46],
);

const ROOT_SIG_V1_0: u32 = 1;
const ROOT_SIG_V1_1: u32 = 2;

#[repr(C)]
struct BlobVtbl {
    query: extern "win64" fn(*mut Blob, *const Iid, *mut *mut c_void) -> HRESULT,
    add_ref: extern "win64" fn(*mut Blob) -> u32,
    release: extern "win64" fn(*mut Blob) -> u32,
    get_buffer_pointer: extern "win64" fn(*mut Blob) -> *mut c_void,
    get_buffer_size: extern "win64" fn(*mut Blob) -> usize,
}

#[repr(C)]
struct Blob {
    vtbl: &'static BlobVtbl,
    refs: AtomicU32,
    data: Vec<u8>,
}

static BLOB_VTBL: BlobVtbl = BlobVtbl {
    query: blob_query,
    add_ref: blob_add_ref,
    release: blob_release,
    get_buffer_pointer: blob_ptr,
    get_buffer_size: blob_size,
};

extern "win64" fn blob_query(this: *mut Blob, iid: *const Iid, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    if iid.is_null() {
        unsafe { *out = std::ptr::null_mut() };
        return E_INVALIDARG;
    }
    let want = unsafe { *iid };
    if want == ID3DBLOB_IID || want == IUNKNOWN_IID {
        blob_add_ref(this);
        unsafe { *out = this.cast() };
        S_OK
    } else {
        unsafe { *out = std::ptr::null_mut() };
        E_NOINTERFACE
    }
}

extern "win64" fn blob_add_ref(this: *mut Blob) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}

extern "win64" fn blob_release(this: *mut Blob) -> u32 {
    let prev = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) };
    if prev == 1 {
        drop(unsafe { Box::from_raw(this) });
        0
    } else {
        prev - 1
    }
}

extern "win64" fn blob_ptr(this: *mut Blob) -> *mut c_void {
    unsafe { (*this).data.as_ptr().cast_mut().cast() }
}

extern "win64" fn blob_size(this: *mut Blob) -> usize {
    unsafe { (*this).data.len() }
}

fn wrap_blob(data: Vec<u8>) -> *mut c_void {
    Box::into_raw(Box::new(Blob {
        vtbl: &BLOB_VTBL,
        refs: AtomicU32::new(1),
        data,
    }))
    .cast()
}

/// Raw `D3D12_ROOT_PARAMETER` / `D3D12_ROOT_PARAMETER1` (32 bytes on Win64).
#[repr(C)]
#[derive(Clone, Copy)]
struct RawParam {
    param_type: u32,
    _pad0: u32,
    u0: u32,
    u1: u32,
    u2: u64,
    visibility: u32,
    _pad1: u32,
}
const _: () = assert!(size_of::<RawParam>() == 32);

/// Raw `D3D12_STATIC_SAMPLER_DESC` (52 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct RawStaticSampler {
    words: [u32; 13],
}
const _: () = assert!(size_of::<RawStaticSampler>() == 52);

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn encode_rts0(desc: &Desc, version: u32) -> Result<Vec<u8>, HRESULT> {
    if version != ROOT_SIG_V1_0 && version != ROOT_SIG_V1_1 {
        return Err(E_INVALIDARG);
    }
    let n_params = desc.parameter_count as usize;
    let n_samplers = desc.sampler_count as usize;
    if (n_params > 0 && desc.parameters.is_null()) || (n_samplers > 0 && desc.samplers.is_null()) {
        return Err(E_INVALIDARG);
    }

    let mut rts = Vec::with_capacity(24 + n_params * 32 + n_samplers * 52);
    // Header (24 bytes): version, num_params, params_off, num_samplers, samplers_off, flags.
    push_u32(&mut rts, version);
    push_u32(&mut rts, desc.parameter_count);
    push_u32(&mut rts, 24);
    push_u32(&mut rts, desc.sampler_count);
    let samplers_off_pos = rts.len();
    push_u32(&mut rts, 0);
    push_u32(&mut rts, desc.flags);

    // Reserve parameter header table (12 bytes each: type, visibility, data_offset).
    let table_start = rts.len();
    rts.resize(table_start + n_params * 12, 0);

    let params = if n_params == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(desc.parameters.cast::<RawParam>(), n_params) }
    };

    for (i, p) in params.iter().enumerate() {
        let data_off = rts.len() as u32;
        let hdr = table_start + i * 12;
        rts[hdr..hdr + 4].copy_from_slice(&p.param_type.to_le_bytes());
        rts[hdr + 4..hdr + 8].copy_from_slice(&p.visibility.to_le_bytes());
        rts[hdr + 8..hdr + 12].copy_from_slice(&data_off.to_le_bytes());

        match p.param_type {
            // D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE
            0 => {
                let count = p.u0 as usize;
                let ranges_ptr = p.u2 as *const u32;
                if count > 0 && ranges_ptr.is_null() {
                    return Err(E_INVALIDARG);
                }
                push_u32(&mut rts, p.u0);
                let ranges_off = (rts.len() + 4) as u32;
                push_u32(&mut rts, ranges_off);
                let words_per_range = if version == ROOT_SIG_V1_1 { 6 } else { 5 };
                if count > 0 {
                    let words = unsafe {
                        std::slice::from_raw_parts(ranges_ptr, count * words_per_range)
                    };
                    for &w in words {
                        push_u32(&mut rts, w);
                    }
                }
            }
            // D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS
            1 => {
                push_u32(&mut rts, p.u0); // ShaderRegister
                push_u32(&mut rts, p.u1); // RegisterSpace
                push_u32(&mut rts, p.u2 as u32); // Num32BitValues
            }
            // CBV (2), SRV (3), UAV (4)
            2..=4 => {
                push_u32(&mut rts, p.u0); // ShaderRegister
                push_u32(&mut rts, p.u1); // RegisterSpace
                if version == ROOT_SIG_V1_1 {
                    push_u32(&mut rts, p.u2 as u32); // Flags
                }
            }
            _ => return Err(E_INVALIDARG),
        }
    }

    let samplers_off = rts.len() as u32;
    rts[samplers_off_pos..samplers_off_pos + 4].copy_from_slice(&samplers_off.to_le_bytes());
    if n_samplers > 0 {
        let samplers = unsafe {
            std::slice::from_raw_parts(desc.samplers.cast::<RawStaticSampler>(), n_samplers)
        };
        for s in samplers {
            for &w in &s.words {
                push_u32(&mut rts, w);
            }
        }
    }

    // Wrap in a standard DXBC container with one RTS0 chunk.
    let total_size = (36 + 8 + rts.len()) as u32;
    let mut dxbc = Vec::with_capacity(total_size as usize);
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]); // digest
    push_u32(&mut dxbc, 1); // version
    push_u32(&mut dxbc, total_size);
    push_u32(&mut dxbc, 1); // chunk count
    push_u32(&mut dxbc, 36); // chunk 0 offset
    dxbc.extend_from_slice(b"RTS0");
    push_u32(&mut dxbc, rts.len() as u32);
    dxbc.extend_from_slice(&rts);
    Ok(dxbc)
}

pub(crate) fn serialize(
    desc: &Desc,
    version: u32,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    if !error.is_null() {
        unsafe { *error = std::ptr::null_mut() };
    }
    if blob.is_null() {
        return E_INVALIDARG;
    }
    match encode_rts0(desc, version) {
        Ok(bytes) => {
            unsafe { *blob = wrap_blob(bytes) };
            S_OK
        }
        Err(hr) => {
            unsafe { *blob = std::ptr::null_mut() };
            hr
        }
    }
}

pub(crate) fn serialize_versioned(
    desc: &VersionedDesc,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    serialize(&desc.desc, desc.version, blob, error)
}

#[repr(C)]
struct DeserializerVtbl {
    query: extern "win64" fn(*mut Deserializer, *const Iid, *mut *mut c_void) -> HRESULT,
    add_ref: extern "win64" fn(*mut Deserializer) -> u32,
    release: extern "win64" fn(*mut Deserializer) -> u32,
    get_desc: extern "win64" fn(*mut Deserializer) -> *const Desc,
}

#[repr(C)]
struct Deserializer {
    vtbl: &'static DeserializerVtbl,
    refs: AtomicU32,
    desc: Desc,
    _params: Vec<RawParam>,
    _ranges: Vec<Vec<u32>>,
    _samplers: Vec<RawStaticSampler>,
}

static DESER_VTBL: DeserializerVtbl = DeserializerVtbl {
    query: deser_query,
    add_ref: deser_add_ref,
    release: deser_release,
    get_desc: deser_get_desc,
};

extern "win64" fn deser_query(
    this: *mut Deserializer,
    iid: *const Iid,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    if iid.is_null() {
        unsafe { *out = std::ptr::null_mut() };
        return E_INVALIDARG;
    }
    let want = unsafe { *iid };
    if want == DESERIALIZER_IID || want == IUNKNOWN_IID {
        deser_add_ref(this);
        unsafe { *out = this.cast() };
        S_OK
    } else {
        unsafe { *out = std::ptr::null_mut() };
        E_NOINTERFACE
    }
}

extern "win64" fn deser_add_ref(this: *mut Deserializer) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}

extern "win64" fn deser_release(this: *mut Deserializer) -> u32 {
    let prev = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) };
    if prev == 1 {
        drop(unsafe { Box::from_raw(this) });
        0
    } else {
        prev - 1
    }
}

extern "win64" fn deser_get_desc(this: *mut Deserializer) -> *const Desc {
    unsafe { &raw const (*this).desc }
}

fn read_u32(slice: &[u8], off: usize) -> Option<u32> {
    let b = slice.get(off..off + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn find_rts0(blob: &[u8]) -> Option<&[u8]> {
    if blob.len() < 32 || &blob[..4] != b"DXBC" {
        return None;
    }
    let total = read_u32(blob, 24)? as usize;
    if total > blob.len() {
        return None;
    }
    let count = read_u32(blob, 28)? as usize;
    for i in 0..count {
        let off = read_u32(blob, 32 + i * 4)? as usize;
        let tag = blob.get(off..off + 4)?;
        let len = read_u32(blob, off + 4)? as usize;
        if tag == b"RTS0" {
            return blob.get(off + 8..off + 8 + len);
        }
    }
    None
}

pub(crate) fn create_deserializer(
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut *mut c_void,
) -> HRESULT {
    let bytes = unsafe { std::slice::from_raw_parts(blob, size) };
    let Some(rts) = find_rts0(bytes) else {
        return E_INVALIDARG;
    };
    let Some(version) = read_u32(rts, 0) else {
        return E_INVALIDARG;
    };
    if version != ROOT_SIG_V1_0 && version != ROOT_SIG_V1_1 {
        return E_INVALIDARG;
    }
    let Some(n_params) = read_u32(rts, 4) else {
        return E_INVALIDARG;
    };
    let Some(params_off) = read_u32(rts, 8) else {
        return E_INVALIDARG;
    };
    let Some(n_samplers) = read_u32(rts, 12) else {
        return E_INVALIDARG;
    };
    let Some(samplers_off) = read_u32(rts, 16) else {
        return E_INVALIDARG;
    };
    let Some(flags) = read_u32(rts, 20) else {
        return E_INVALIDARG;
    };

    let mut params = Vec::with_capacity(n_params as usize);
    let mut ranges: Vec<Vec<u32>> = Vec::new();
    for i in 0..n_params as usize {
        let hdr = params_off as usize + i * 12;
        let Some(ptype) = read_u32(rts, hdr) else {
            return E_INVALIDARG;
        };
        let Some(vis) = read_u32(rts, hdr + 4) else {
            return E_INVALIDARG;
        };
        let Some(doff) = read_u32(rts, hdr + 8) else {
            return E_INVALIDARG;
        };
        let doff = doff as usize;
        let (u0, u1, u2) = match ptype {
            0 => {
                let Some(rcount) = read_u32(rts, doff) else {
                    return E_INVALIDARG;
                };
                let Some(roff) = read_u32(rts, doff + 4) else {
                    return E_INVALIDARG;
                };
                let mut rv = Vec::with_capacity(rcount as usize * 5);
                let stride = if version == ROOT_SIG_V1_1 { 24 } else { 20 };
                for r in 0..rcount as usize {
                    let base = roff as usize + r * stride;
                    let (Some(w0), Some(w1), Some(w2), Some(w3)) = (
                        read_u32(rts, base),
                        read_u32(rts, base + 4),
                        read_u32(rts, base + 8),
                        read_u32(rts, base + 12),
                    ) else {
                        return E_INVALIDARG;
                    };
                    let w4_off = if version == ROOT_SIG_V1_1 { 20 } else { 16 };
                    let Some(w4) = read_u32(rts, base + w4_off) else {
                        return E_INVALIDARG;
                    };
                    rv.extend_from_slice(&[w0, w1, w2, w3, w4]);
                }
                let ptr = if rv.is_empty() { 0 } else { rv.as_ptr() as u64 };
                ranges.push(rv);
                (rcount, 0, ptr)
            }
            1 => {
                let (Some(a), Some(b), Some(c)) = (
                    read_u32(rts, doff),
                    read_u32(rts, doff + 4),
                    read_u32(rts, doff + 8),
                ) else {
                    return E_INVALIDARG;
                };
                (a, b, u64::from(c))
            }
            2..=4 => {
                let (Some(a), Some(b)) = (read_u32(rts, doff), read_u32(rts, doff + 4)) else {
                    return E_INVALIDARG;
                };
                (a, b, 0)
            }
            _ => return E_INVALIDARG,
        };
        params.push(RawParam {
            param_type: ptype,
            _pad0: 0,
            u0,
            u1,
            u2,
            visibility: vis,
            _pad1: 0,
        });
    }

    let mut samplers = Vec::with_capacity(n_samplers as usize);
    for i in 0..n_samplers as usize {
        let base = samplers_off as usize + i * 52;
        let mut words = [0u32; 13];
        for (j, w) in words.iter_mut().enumerate() {
            let Some(v) = read_u32(rts, base + j * 4) else {
                return E_INVALIDARG;
            };
            *w = v;
        }
        samplers.push(RawStaticSampler { words });
    }

    let desc = Desc {
        parameter_count: n_params,
        parameters: if params.is_empty() {
            std::ptr::null()
        } else {
            params.as_ptr().cast()
        },
        sampler_count: n_samplers,
        samplers: if samplers.is_empty() {
            std::ptr::null()
        } else {
            samplers.as_ptr().cast()
        },
        flags,
    };

    let obj = Box::into_raw(Box::new(Deserializer {
        vtbl: &DESER_VTBL,
        refs: AtomicU32::new(1),
        desc,
        _params: params,
        _ranges: ranges,
        _samplers: samplers,
    }));
    let hr = deser_query(obj, iid, out);
    deser_release(obj);
    hr
}
