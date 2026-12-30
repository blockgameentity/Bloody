//! Keys and imports for `VK_KHR_pipeline_binary`.

use std::ffi::c_void;
use std::ops::Deref;

use ash::vk;
use smallvec::SmallVec;
use victory_pipeline::{Binary, Entry};

use super::{Shared, reclaim, share};
use crate::device::Device;

/// Fixed-capacity stack buffer for a `VkPipelineBinaryKeyKHR` (at most 32 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PipelineKey {
    bytes: [u8; vk::MAX_PIPELINE_BINARY_KEY_SIZE_KHR],
    len: usize,
}

impl PipelineKey {
    pub(super) fn from_vk(key: &vk::PipelineBinaryKeyKHR<'_>) -> Result<Self, String> {
        let size = key.key_size as usize;
        if size == 0 || size > vk::MAX_PIPELINE_BINARY_KEY_SIZE_KHR {
            return Err(format!("a pipeline binary key of {size} bytes"));
        }
        let mut bytes = [0u8; vk::MAX_PIPELINE_BINARY_KEY_SIZE_KHR];
        bytes[..size].copy_from_slice(&key.key[..size]);
        Ok(Self { bytes, len: size })
    }
}

impl Deref for PipelineKey {
    type Target = [u8];

    #[inline(always)]
    fn deref(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

/// A `VkPipelineBinaryKeyKHR` holding `bytes` (at most 32).
pub(super) fn key_of(bytes: &[u8]) -> vk::PipelineBinaryKeyKHR<'static> {
    let mut key = vk::PipelineBinaryKeyKHR { key_size: bytes.len() as u32, ..Default::default() };
    key.key[..bytes.len()].copy_from_slice(bytes);
    key
}

/// The extension's global key (`vkGetPipelineKeyKHR` with no create info):
/// what every stored binary of this device is valid under.
pub(super) fn global_key(device: &Device, api: &ash::khr::pipeline_binary::Device) -> Result<Vec<u8>, String> {
    let mut key = vk::PipelineBinaryKeyKHR::default();
    // SAFETY: a null create info asks for the global key; `key` outlives the call.
    let result = unsafe { (api.fp().get_pipeline_key_khr)(device.device().handle(), std::ptr::null(), &mut key) };
    if result != vk::Result::SUCCESS {
        return Err(format!("vkGetPipelineKeyKHR (global): {result}"));
    }
    PipelineKey::from_vk(&key).map(|k| k.to_vec())
}

/// The driver's key for the pipeline `create_info` describes (its chain must
/// be the ordinary one: no binaries, no capture flag).
pub(super) fn pipeline_key(
    device: &Device,
    api: &ash::khr::pipeline_binary::Device,
    create_info: &vk::PipelineCreateInfoKHR<'_>,
) -> Result<PipelineKey, String> {
    let mut key = vk::PipelineBinaryKeyKHR::default();
    // SAFETY: `create_info` points at a live create info of this device; the
    // key outlives the call.
    let result = unsafe { (api.fp().get_pipeline_key_khr)(device.device().handle(), create_info, &mut key) };
    if result != vk::Result::SUCCESS {
        return Err(format!("vkGetPipelineKeyKHR: {result}"));
    }
    PipelineKey::from_vk(&key)
}

/// Makes `entry`'s binaries, then the pipeline from them: `make` gets a
/// `VkPipelineBinaryInfoKHR` (chained before `p_next`) and must use no cache.
/// A large binary comes from the shelf when sharing is on ([`super::share`]);
/// every other handle is destroyed whatever the create answers.
pub(super) fn create_from(
    device: &Device,
    shared: &Shared,
    entry: Entry,
    p_next: *const c_void,
    make: &mut dyn FnMut(*const c_void, bool) -> Result<Vec<vk::Pipeline>, String>,
) -> Result<Vec<vk::Pipeline>, String> {
    let began = std::time::Instant::now();
    let imported_bytes: u64 = entry.binaries.iter().map(|b| b.data.len() as u64).sum();
    // The import takes mutable data pointers: the entry is ours, so its own
    // buffers are handed over.
    let mut binaries = entry.binaries;
    let shelf = shared.shelf.as_ref().filter(|s| !s.off());
    let made = match shelf {
        None => {
            let owned = make_binaries_all(device, shared, &mut binaries);
            // `vkCreatePipelineBinariesKHR` consumed the bytes; release them (often ~2 MiB
            // per concurrent import thread) before the driver allocates its pipeline memory.
            reclaim::release_binaries(binaries);
            owned.and_then(|handles| create_with_handles(device, shared, None, handles, p_next, make))
        }
        Some(shelf) => {
            if share::boot_warm_fast() && !share::any_at_least_min(&binaries) {
                let owned = make_binaries_all(device, shared, &mut binaries);
                reclaim::release_binaries(binaries);
                owned.and_then(|handles| create_with_handles(device, shared, None, handles, p_next, make))
            } else {
                let ids = share::ids(&binaries);
                if ids.iter().all(Option::is_none) {
                    // No shareable driver dictionaries in this entry (the common case under
                    // `__GL_SHADER_DISK_CACHE=0`): drop the binary bytes before creating the pipeline.
                    let owned = make_binaries_all(device, shared, &mut binaries);
                    reclaim::release_binaries(binaries);
                    owned.and_then(|handles| create_with_handles(device, shared, None, handles, p_next, make))
                } else {
                    let result = share::with_fallback(Some(shelf), |shelf| {
                        let (handles, owned, used) = match shelf {
                            Some(shelf) => match shelf.assemble(&ids, |missing| make_binaries(device, shared, &mut binaries, missing)) {
                                Ok(set) => (Some(set.handles), set.owned, set.shared),
                                Err(why) => return (Err(why), true),
                            },
                            None => match make_binaries_all(device, shared, &mut binaries) {
                                Ok(all) => (None, all, false),
                                Err(why) => return (Err(why), false),
                            },
                        };
                        let made = create_with_handles(device, shared, handles.as_deref(), owned, p_next, make);
                        (made, used)
                    });
                    reclaim::release_binaries(binaries);
                    result
                }
            }
        }
    };
    shared.stats.import_us.fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    if made.is_ok() {
        super::note_import_bytes(imported_bytes);
    }
    made
}

fn create_with_handles(
    device: &Device,
    shared: &Shared,
    borrowed_handles: Option<&[vk::PipelineBinaryKHR]>,
    owned: SmallVec<[vk::PipelineBinaryKHR; 4]>,
    p_next: *const c_void,
    make: &mut dyn FnMut(*const c_void, bool) -> Result<Vec<vk::Pipeline>, String>,
) -> Result<Vec<vk::Pipeline>, String> {
    let guard = Handles { device, api: &shared.api, handles: owned };
    let handles = borrowed_handles.unwrap_or(&guard.handles);
    let mut info = vk::PipelineBinaryInfoKHR::default().pipeline_binaries(handles);
    info.p_next = p_next;
    let made = make(std::ptr::from_ref(&info).cast::<c_void>(), false);
    drop(guard);
    match made {
        Ok(p) if p.first().is_some_and(|p| *p != vk::Pipeline::null()) => Ok(p),
        Ok(_) => Err("the create from binaries made nothing".to_owned()),
        Err(why) => Err(why),
    }
}

/// One `vkCreatePipelineBinariesKHR` for every binary in `binaries`.
fn make_binaries_all(
    device: &Device,
    shared: &Shared,
    binaries: &mut [Binary],
) -> Result<SmallVec<[vk::PipelineBinaryKHR; 4]>, String> {
    let keys: SmallVec<[vk::PipelineBinaryKeyKHR<'_>; 4]> =
        binaries.iter().map(|b| key_of(&b.key)).collect();
    let data: SmallVec<[vk::PipelineBinaryDataKHR<'_>; 4]> = binaries
        .iter_mut()
        .map(|b| vk::PipelineBinaryDataKHR::default().data(&mut b.data))
        .collect();
    create_binary_handles(device, shared, &keys, &data)
}

/// One `vkCreatePipelineBinariesKHR` for the binaries at `indices` (ascending): their handles, or
/// nothing made.
fn make_binaries(
    device: &Device,
    shared: &Shared,
    binaries: &mut [Binary],
    indices: &[usize],
) -> Result<SmallVec<[vk::PipelineBinaryKHR; 4]>, String> {
    let keys: SmallVec<[vk::PipelineBinaryKeyKHR<'_>; 4]> =
        indices.iter().map(|&i| key_of(&binaries[i].key)).collect();
    let mut data: SmallVec<[vk::PipelineBinaryDataKHR<'_>; 4]> =
        SmallVec::with_capacity(indices.len());
    let mut next_idx = 0usize;
    for (i, b) in binaries.iter_mut().enumerate() {
        if let Some(&want) = indices.get(next_idx)
            && i == want
        {
            data.push(vk::PipelineBinaryDataKHR::default().data(&mut b.data));
            next_idx += 1;
        }
    }
    debug_assert_eq!(next_idx, indices.len(), "indices must be strictly ascending and in bounds");
    create_binary_handles(device, shared, &keys, &data)
}

fn create_binary_handles(
    device: &Device,
    shared: &Shared,
    keys: &[vk::PipelineBinaryKeyKHR<'_>],
    data: &[vk::PipelineBinaryDataKHR<'_>],
) -> Result<SmallVec<[vk::PipelineBinaryKHR; 4]>, String> {
    let keys_and_data = vk::PipelineBinaryKeysAndDataKHR::default()
        .pipeline_binary_keys(keys)
        .pipeline_binary_data(data);
    let making = vk::PipelineBinaryCreateInfoKHR::default().keys_and_data_info(&keys_and_data);
    let mut handles: SmallVec<[vk::PipelineBinaryKHR; 4]> =
        smallvec::smallvec![vk::PipelineBinaryKHR::null(); keys.len()];
    let result = {
        let mut output = vk::PipelineBinaryHandlesInfoKHR::default().pipeline_binaries(&mut handles);
        // SAFETY: every array and struct lives across the call; the keys are
        // the ones this driver gave for these data (same global key).
        unsafe {
            (shared.api.fp().create_pipeline_binaries_khr)(device.device().handle(), &making, std::ptr::null(), &mut output)
        }
    };
    let mut guard = Handles { device, api: &shared.api, handles };
    if result != vk::Result::SUCCESS {
        return Err(format!("vkCreatePipelineBinariesKHR (import): {result}"));
    }
    if guard.handles.iter().any(|h| *h == vk::PipelineBinaryKHR::null()) {
        return Err("vkCreatePipelineBinariesKHR left a binary null".to_owned());
    }
    Ok(std::mem::take(&mut guard.handles))
}

/// Binary handles destroyed when dropped.
pub(super) struct Handles<'a> {
    pub(super) device: &'a Device,
    pub(super) api: &'a ash::khr::pipeline_binary::Device,
    pub(super) handles: SmallVec<[vk::PipelineBinaryKHR; 4]>,
}

impl Drop for Handles<'_> {
    fn drop(&mut self) {
        for &handle in &self.handles {
            if handle != vk::PipelineBinaryKHR::null() {
                // SAFETY: each non-null handle was made by this device's
                // `vkCreatePipelineBinariesKHR` and nothing borrows it now.
                unsafe { (self.api.fp().destroy_pipeline_binary_khr)(self.device.device().handle(), handle, std::ptr::null()) };
            }
        }
    }
}
