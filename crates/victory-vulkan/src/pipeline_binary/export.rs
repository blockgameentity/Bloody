//! Export of a captured pipeline's binaries (`VK_KHR_pipeline_binary`).
//!
//! A pipeline created with `VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR` holds
//! its binaries until `vkReleaseCapturedPipelineDataKHR`; [`entry`] copies
//! them out (every binary, with the key the import will need), and
//! [`release`] lets the driver drop them right after.

use std::ffi::c_void;

use ash::vk;
use victory_pipeline::{Binary, Entry};

use super::Shared;
use super::import::Handles;
use crate::device::Device;

/// The store entry of a captured `pipeline` whose pipeline key is `key`.
pub(super) fn entry(device: &Device, shared: &Shared, pipeline: vk::Pipeline, key: &[u8]) -> Result<Entry, String> {
    let dev = device.device().handle();
    let fp = shared.api.fp();
    let creating = vk::PipelineBinaryCreateInfoKHR::default().pipeline(pipeline);
    let mut count = vk::PipelineBinaryHandlesInfoKHR::default();
    // SAFETY: with no handle array the call only counts the binaries.
    let result = unsafe { (fp.create_pipeline_binaries_khr)(dev, &creating, std::ptr::null(), &mut count) };
    if result != vk::Result::SUCCESS {
        return Err(format!("vkCreatePipelineBinariesKHR (count): {result}"));
    }
    if count.pipeline_binary_count == 0 {
        return Err("the pipeline has no binaries".to_owned());
    }
    let mut handles: smallvec::SmallVec<[vk::PipelineBinaryKHR; 4]> =
        smallvec::smallvec![vk::PipelineBinaryKHR::null(); count.pipeline_binary_count as usize];
    let result = {
        let mut output = vk::PipelineBinaryHandlesInfoKHR::default().pipeline_binaries(&mut handles);
        // SAFETY: `handles` has room for the count the driver just gave.
        unsafe { (fp.create_pipeline_binaries_khr)(dev, &creating, std::ptr::null(), &mut output) }
    };
    let guard = Handles { device, api: &shared.api, handles };
    if result != vk::Result::SUCCESS {
        return Err(format!("vkCreatePipelineBinariesKHR (export): {result}"));
    }
    let mut binaries = Vec::with_capacity(guard.handles.len());
    for &binary in &guard.handles {
        if binary == vk::PipelineBinaryKHR::null() {
            return Err("vkCreatePipelineBinariesKHR left a binary null".to_owned());
        }
        binaries.push(data_of(device, shared, binary)?);
    }
    Ok(Entry { pipeline_key: key.to_vec(), binaries })
}

/// One binary's key and data.
fn data_of(device: &Device, shared: &Shared, binary: vk::PipelineBinaryKHR) -> Result<Binary, String> {
    let dev = device.device().handle();
    let info = vk::PipelineBinaryDataInfoKHR::default().pipeline_binary(binary);
    let mut key = vk::PipelineBinaryKeyKHR::default();
    let mut size = 0usize;
    // SAFETY: a null data pointer asks for the size (and the key).
    let result =
        unsafe { (shared.api.fp().get_pipeline_binary_data_khr)(dev, &info, &mut key, &mut size, std::ptr::null_mut()) };
    if result != vk::Result::SUCCESS {
        return Err(format!("vkGetPipelineBinaryDataKHR (size): {result}"));
    }
    if size == 0 {
        return Err("vkGetPipelineBinaryDataKHR gave 0 bytes".to_owned());
    }
    let mut data = Vec::<u8>::with_capacity(size);
    let capacity = size;
    // SAFETY: `data` has spare capacity for `size` bytes and outlives the call;
    // `vkGetPipelineBinaryDataKHR` initializes `0..size` when returning `SUCCESS`.
    let result = unsafe {
        (shared.api.fp().get_pipeline_binary_data_khr)(dev, &info, &mut key, &mut size, data.as_mut_ptr().cast::<c_void>())
    };
    if result != vk::Result::SUCCESS {
        return Err(format!("vkGetPipelineBinaryDataKHR (data): {result}"));
    }
    if size > capacity {
        return Err(format!("vkGetPipelineBinaryDataKHR returned {size} > {capacity}"));
    }
    // SAFETY: driver reported `SUCCESS` and wrote `size <= capacity` bytes.
    unsafe { data.set_len(size) };
    let size = key.key_size as usize;
    if size == 0 || size > vk::MAX_PIPELINE_BINARY_KEY_SIZE_KHR {
        return Err(format!("a binary key of {size} bytes"));
    }
    Ok(Binary { key: key.key[..size].to_vec(), data })
}

/// Lets the driver drop what it captured for `pipeline` (the pipeline stays).
pub(super) fn release(device: &Device, shared: &Shared, pipeline: vk::Pipeline) {
    let info = vk::ReleaseCapturedPipelineDataInfoKHR::default().pipeline(pipeline);
    // SAFETY: `pipeline` belongs to `device`, was made with capture, and its
    // data has not been released before.
    let result =
        unsafe { (shared.api.fp().release_captured_pipeline_data_khr)(device.device().handle(), &info, std::ptr::null()) };
    if result != vk::Result::SUCCESS {
        tracing::debug!(?result, "vkReleaseCapturedPipelineDataKHR did not succeed");
    }
}
