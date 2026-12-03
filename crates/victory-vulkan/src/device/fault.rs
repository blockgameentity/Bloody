//! What the driver says about a lost device: `VK_EXT_device_fault`
//! (`docs/vulkan-1.4.md` step 3).
//!
//! AGENTS.md's BLIND verdict is a device lost with no VUID. The fault info is
//! the one thing the driver can add: a description, and addresses (the page
//! that faulted, with a precision) when it fills them. It may be asked for
//! once the device is lost; the call is made at the code that already logs
//! "the commands in flight when the card went away".

use std::ffi::CStr;

use ash::vk;

use super::Device;

impl Device {
    /// The driver's account of the fault that lost the device, or `None` when
    /// `VK_EXT_device_fault` is not enabled or has nothing to say.
    ///
    /// One line per fact: the description, then each address with its type
    /// and precision, then each vendor code.
    pub fn fault_report(&self) -> Option<Vec<String>> {
        if !self.extensions.extras.device_fault {
            return None;
        }
        let loader = ash::ext::device_fault::Device::load(self.instance(), self.device());
        let get = loader.fp().get_device_fault_info_ext;
        let mut counts = vk::DeviceFaultCountsEXT::default();
        // SAFETY: the extension is enabled on this device (checked above), and
        // `counts` is a local the call fills; a null info asks for the counts.
        let first = unsafe { get(self.device().handle(), &mut counts, std::ptr::null_mut()) };
        if first != vk::Result::SUCCESS && first != vk::Result::INCOMPLETE {
            return Some(vec![format!("vkGetDeviceFaultInfoEXT (counts): {first:?}")]);
        }
        let mut addresses =
            vec![vk::DeviceFaultAddressInfoKHR::default(); counts.address_info_count as usize];
        let mut vendors =
            vec![vk::DeviceFaultVendorInfoKHR::default(); counts.vendor_info_count as usize];
        let mut info = vk::DeviceFaultInfoEXT::default();
        info.p_address_infos = addresses.as_mut_ptr();
        info.p_vendor_infos = vendors.as_mut_ptr();
        // No vendor binary: `deviceFaultVendorBinary` is not enabled.
        counts.vendor_binary_size = 0;
        // SAFETY: as above; the arrays hold the counts the first call named.
        let second = unsafe { get(self.device().handle(), &mut counts, &mut info) };
        let mut out = Vec::new();
        // SAFETY: the driver wrote a NUL-terminated description into the array.
        let description = unsafe { CStr::from_ptr(info.description.as_ptr()) }.to_string_lossy();
        out.push(format!("device fault: {description} ({second:?})"));
        for a in &addresses {
            out.push(format!(
                "device fault: address {:#x} (+/- {:#x}) type {:?}",
                a.reported_address, a.address_precision, a.address_type
            ));
        }
        for v in &vendors {
            // SAFETY: as the description.
            let text = unsafe { CStr::from_ptr(v.description.as_ptr()) }.to_string_lossy();
            out.push(format!(
                "device fault: vendor {:#x}/{:#x} {text}",
                v.vendor_fault_code, v.vendor_fault_data
            ));
        }
        Some(out)
    }
}

impl Device {
    /// Logs [`fault_report`](Self::fault_report) at ERROR, once per process,
    /// and writes it to `VICTORY_DEVICE_FAULT=<file>` for the soak report
    /// (which prints it under the BLIND verdict).
    pub fn log_fault(&self) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let Some(lines) = self.fault_report() else {
                tracing::warn!("the device was lost and has no VK_EXT_device_fault to say why");
                return;
            };
            for line in &lines {
                tracing::error!("{line}");
            }
            if let Some(path) = std::env::var_os("VICTORY_DEVICE_FAULT") {
                let _ = std::fs::write(path, lines.join("\n"));
            }
        });
    }
}

/// A compute shader that stores through the address `0xdead0000`
/// (`spirv-as` of an `OpConvertUToPtr` + `OpStore`, validated with
/// `spirv-val --target-env vulkan1.3`).
const STORE_TO_GARBAGE: [u32; 78] = [
    0x07230203, 0x00010600, 0x00070000, 0x0000000b, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x0000000b, 0x00020011, 0x000014e3, 0x0009000a, 0x5f565053, 0x5f52484b, 0x73796870, 0x6c616369,
    0x6f74735f, 0x65676172, 0x6675625f, 0x00726566, 0x0003000e, 0x000014e4, 0x00000001, 0x0005000f,
    0x00000005, 0x00000001, 0x6e69616d, 0x00000000, 0x00060010, 0x00000001, 0x00000011, 0x00000001,
    0x00000001, 0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015,
    0x00000004, 0x00000020, 0x00000000, 0x00040015, 0x00000005, 0x00000040, 0x00000000, 0x00040020,
    0x00000006, 0x000014e5, 0x00000004, 0x0005002b, 0x00000005, 0x00000007, 0xdead0000, 0x00000000,
    0x0004002b, 0x00000004, 0x00000008, 0x00000001, 0x00050036, 0x00000002, 0x00000001, 0x00000000,
    0x00000003, 0x000200f8, 0x00000009, 0x00040078, 0x00000006, 0x0000000a, 0x00000007, 0x0005003e,
    0x0000000a, 0x00000008, 0x00000002, 0x00000004, 0x000100fd, 0x00010038,
];

impl Device {
    /// Diagnostic: submits a dispatch that stores through `0xdead0000`, which
    /// loses the device, and answers the wait's result. `VICTORY_FAULT_TEST=1`
    /// runs it from the queue; it exists to *measure* what `VK_EXT_device_fault`
    /// names, because no healthy run ever fills the report.
    ///
    /// The probe's Vulkan objects are leaked: on a lost device that is the only
    /// safe cleanup.
    pub fn provoke_fault(&self) -> Result<(), String> {
        let raw = self.device();
        let module_info = vk::ShaderModuleCreateInfo::default().code(&STORE_TO_GARBAGE);
        let _queue = self.queue_access.lock();
        // SAFETY: the code is a validated SPIR-V module; every object below is
        // made on this device by this call alone and the submission is waited.
        unsafe {
            let module = raw
                .create_shader_module(&module_info, None)
                .map_err(|e| format!("create_shader_module: {e}"))?;
            let layout = raw
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
                .map_err(|e| format!("create_pipeline_layout: {e}"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let pipeline_info = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)];
            let pipeline = raw
                .create_compute_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
                .map_err(|(_, e)| format!("create_compute_pipelines: {e}"))?[0];
            let pool_info =
                vk::CommandPoolCreateInfo::default().queue_family_index(self.queue_family());
            let pool = raw
                .create_command_pool(&pool_info, None)
                .map_err(|e| format!("create_command_pool: {e}"))?;
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1);
            let buffer = raw
                .allocate_command_buffers(&alloc)
                .map_err(|e| format!("allocate_command_buffers: {e}"))?[0];
            raw.begin_command_buffer(buffer, &vk::CommandBufferBeginInfo::default())
                .map_err(|e| format!("begin: {e}"))?;
            raw.cmd_bind_pipeline(buffer, vk::PipelineBindPoint::COMPUTE, pipeline);
            raw.cmd_dispatch(buffer, 1, 1, 1);
            raw.end_command_buffer(buffer)
                .map_err(|e| format!("end: {e}"))?;
            let buffers = [buffer];
            let submit = [vk::SubmitInfo::default().command_buffers(&buffers)];
            let fence = raw
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("create_fence: {e}"))?;
            raw.queue_submit(self.queue(), &submit, fence)
                .map_err(|e| format!("queue_submit: {e}"))?;
            raw.wait_for_fences(&[fence], true, 10_000_000_000)
                .map_err(|e| format!("{e}"))
        }
    }
}

#[cfg(test)]
mod tests {
    /// Provokes a real GPU fault and asks what the driver says. The point is
    /// the measurement (printed with `--no-capture`): whether NVIDIA names an
    /// address. The assertion is only that the loss is reported at all.
    #[test]
    fn a_store_to_garbage_names_itself() {
        let Ok(Some(device)) = crate::device::create(c"victory-fault-test", &[]) else {
            return;
        };
        if !device.extensions.extras.device_fault || !device.extensions.buffer_device_address {
            return;
        }
        let waited = device.provoke_fault();
        eprintln!("wait after the bad store: {waited:?}");
        assert!(waited.is_err(), "the store to 0xdead0000 did not lose the device");
        let report = device.fault_report().expect("device_fault is enabled");
        for line in &report {
            eprintln!("{line}");
        }
        assert!(!report.is_empty());
    }
}
