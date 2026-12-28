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
        if self.extensions.extras.device_fault_khr {
            return self.fault_report_khr();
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
        let mut info = vk::DeviceFaultInfoEXT {
            p_address_infos: addresses.as_mut_ptr(),
            p_vendor_infos: vendors.as_mut_ptr(),
            ..Default::default()
        };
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

/// One SPIR-V instruction: word count and opcode, then the operands.
fn op(out: &mut Vec<u32>, code: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | code);
    out.extend_from_slice(operands);
}

/// A compute shader that stores through the address `0xdead0000`: an
/// `OpConvertUToPtr` of a constant and an `OpStore`. Built here rather than
/// embedded as words (the asset policy refuses long hex runs); validated once
/// with `spirv-val --target-env vulkan1.3`.
///
/// **This is the only form `spirv-val` accepts.** An earlier version used a
/// `%6 ptr PhysicalStorageBuffer u32` *constant* as the store's pointer, which
/// the serialised module global output refuses -- it is neither a typed
/// constant (only scalar, vector and null pointer constants exist) nor a pointee
/// a constant could name -- so the probe never built. The pointer is the
/// `OpConvertUToPtr` result, as it must be, and the store's `Aligned` operand is
/// a constant `u32`, not a literal, which is the other shape the assembler
/// rejects.
fn store_to_garbage() -> Vec<u32> {
    let mut m = vec![0x0723_0203, 0x0001_0600, 0x0007_0000, 11, 0];
    op(&mut m, 17, &[1]); // Capability Shader
    op(&mut m, 17, &[11]); // Int64
    op(&mut m, 17, &[5347]); // PhysicalStorageBufferAddresses
    let name = b"SPV_KHR_physical_storage_buffer\0";
    let words: Vec<u32> = name
        .chunks(4)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(0, |w, (i, b)| w | u32::from(*b) << (8 * i))
        })
        .collect();
    op(&mut m, 10, &words); // Extension
    op(&mut m, 14, &[5348, 1]); // MemoryModel PhysicalStorageBuffer64 GLSL450
    op(&mut m, 15, &[5, 1, u32::from_le_bytes(*b"main"), 0]); // EntryPoint GLCompute %1
    op(&mut m, 16, &[1, 17, 1, 1, 1]); // ExecutionMode LocalSize 1 1 1
    op(&mut m, 19, &[2]); // %2 void
    op(&mut m, 33, &[3, 2]); // %3 void()
    op(&mut m, 21, &[4, 32, 0]); // %4 u32
    op(&mut m, 21, &[5, 64, 0]); // %5 u64
    op(&mut m, 43, &[4, 6, 4]); // %6 = 4 u32, the word the store writes
    op(&mut m, 32, &[7, 5349, 4]); // %7 ptr PhysicalStorageBuffer u32
    op(&mut m, 43, &[5, 8, 0xdead_0000, 0]); // %8 = 0xdead0000, as a u64
    op(&mut m, 43, &[4, 9, 4]); // %9 = 4 u32, the store's alignment
    op(&mut m, 54, &[2, 1, 0, 3]); // Function %1
    op(&mut m, 248, &[10]); // Label
    op(&mut m, 120, &[7, 11, 8]); // %11 = ConvertUToPtr %7 %8
    op(&mut m, 62, &[11, 6, 2, 9]); // Store %11 %6 Aligned %9
    op(&mut m, 253, &[]); // Return
    op(&mut m, 56, &[]); // FunctionEnd
    m
}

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
        let code = store_to_garbage();
        let module_info = vk::ShaderModuleCreateInfo::default().code(&code);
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
    ///
    /// **Opt-in** (`VICTORY_GATES=fault`), like every other device test that
    /// touches the card: the store loses the device on purpose, and every such
    /// loss is an Xid 31 the guard counts. This boot's kernel log has 28 of
    /// them, 24 at `0x1813fe_000dead0` -- this probe's own address -- from plain
    /// `cargo nextest run -p victory-vulkan`, which buried the one fault the
    /// investigation was about (`0x1813f8_009262ff`, the title's).
    #[test]
    #[ignore = "loses the device on purpose: it counts as a GPU strike and buries a real fault's history"]
    fn a_store_to_garbage_names_itself() {
        let Ok(Some(device)) = crate::device::create(c"victory-fault-test", &[]) else {
            return;
        };
        if !device.extensions.extras.device_fault || !device.extensions.buffer_device_address {
            return;
        }
        let waited = device.provoke_fault();
        eprintln!("wait after the bad store: {waited:?}");
        assert!(
            waited.is_err(),
            "the store to 0xdead0000 did not lose the device"
        );
        let report = device.fault_report().expect("device_fault is enabled");
        for line in &report {
            eprintln!("{line}");
        }
        assert!(!report.is_empty());
        // Both forms name the garbage store's address (measured on NVIDIA 620.73).
        assert!(
            report
                .iter()
                .any(|l| l.contains("0xdead0000") && l.contains("WRITE_INVALID")),
            "the write to 0xdead0000 is not named: {report:?}"
        );
    }
}
