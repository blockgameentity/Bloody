//! Keys and imports for `VK_KHR_pipeline_binary`.

use std::ffi::c_void;

use ash::vk;
use victory_pipeline::Entry;

use super::Shared;
use crate::device::Device;

/// The bytes of a `VkPipelineBinaryKeyKHR`.
fn key_bytes(key: &vk::PipelineBinaryKeyKHR<'_>) -> Result<Vec<u8>, String> {
    let size = key.key_size as usize;
    if size == 0 || size > vk::MAX_PIPELINE_BINARY_KEY_SIZE_KHR {
        return Err(format!("a pipeline binary key of {size} bytes"));
    }
    Ok(key.key[..size].to_vec())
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
    key_bytes(&key)
}

/// The driver's key for the pipeline `create_info` describes (its chain must
/// be the ordinary one: no binaries, no capture flag).
pub(super) fn pipeline_key(
    device: &Device,
    api: &ash::khr::pipeline_binary::Device,
    create_info: &vk::PipelineCreateInfoKHR<'_>,
) -> Result<Vec<u8>, String> {
    let mut key = vk::PipelineBinaryKeyKHR::default();
    // SAFETY: `create_info` points at a live create info of this device; the
    // key outlives the call.
    let result = unsafe { (api.fp().get_pipeline_key_khr)(device.device().handle(), create_info, &mut key) };
    if result != vk::Result::SUCCESS {
        return Err(format!("vkGetPipelineKeyKHR: {result}"));
    }
    key_bytes(&key)
}

/// Makes `entry`'s binaries, then the pipeline from them: `make` gets a
/// `VkPipelineBinaryInfoKHR` (chained before `p_next`) and must use no cache.
/// The binary handles are destroyed whatever the create answers.
pub(super) fn create_from(
    device: &Device,
    shared: &Shared,
    entry: Entry,
    p_next: *const c_void,
    make: &mut dyn FnMut(*const c_void, bool) -> Result<Vec<vk::Pipeline>, String>,
) -> Result<Vec<vk::Pipeline>, String> {
    let began = std::time::Instant::now();
    let imported_bytes: u64 = entry.binaries.iter().map(|b| b.data.len() as u64).sum();
    let keys: Vec<vk::PipelineBinaryKeyKHR<'_>> = entry.binaries.iter().map(|b| key_of(&b.key)).collect();
    // The import takes mutable data pointers: the entry is ours, so its own
    // buffers are handed over.
    let mut datas: Vec<Vec<u8>> = entry.binaries.into_iter().map(|b| b.data).collect();
    let data: Vec<vk::PipelineBinaryDataKHR<'_>> =
        datas.iter_mut().map(|d| vk::PipelineBinaryDataKHR::default().data(d)).collect();
    let keys_and_data = vk::PipelineBinaryKeysAndDataKHR::default().pipeline_binary_keys(&keys).pipeline_binary_data(&data);
    let making = vk::PipelineBinaryCreateInfoKHR::default().keys_and_data_info(&keys_and_data);
    let mut handles = vec![vk::PipelineBinaryKHR::null(); keys.len()];
    let result = {
        let mut output = vk::PipelineBinaryHandlesInfoKHR::default().pipeline_binaries(&mut handles);
        // SAFETY: every array and struct lives across the call; the keys are
        // the ones this driver gave for these data (same global key).
        unsafe {
            (shared.api.fp().create_pipeline_binaries_khr)(device.device().handle(), &making, std::ptr::null(), &mut output)
        }
    };
    let guard = Handles { device, api: &shared.api, handles };
    if result != vk::Result::SUCCESS {
        return Err(format!("vkCreatePipelineBinariesKHR (import): {result}"));
    }
    if guard.handles.iter().any(|h| *h == vk::PipelineBinaryKHR::null()) {
        return Err("vkCreatePipelineBinariesKHR left a binary null".to_owned());
    }
    let mut info = vk::PipelineBinaryInfoKHR::default().pipeline_binaries(&guard.handles);
    info.p_next = p_next;
    let made = make(std::ptr::from_ref(&info).cast::<c_void>(), false);
    drop(guard);
    shared.stats.import_us.fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    match made {
        Ok(p) if p.first().is_some_and(|p| *p != vk::Pipeline::null()) => {
            super::note_import_bytes(imported_bytes);
            Ok(p)
        }
        Ok(_) => Err("the create from binaries made nothing".to_owned()),
        Err(why) => Err(why),
    }
}

/// Binary handles destroyed when dropped.
pub(super) struct Handles<'a> {
    pub(super) device: &'a Device,
    pub(super) api: &'a ash::khr::pipeline_binary::Device,
    pub(super) handles: Vec<vk::PipelineBinaryKHR>,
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
