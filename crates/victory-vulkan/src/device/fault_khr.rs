//! The `VK_KHR_device_fault` form of [`super::fault`]: `vkGetDeviceFaultReportsKHR`
//! returns one report per fault group (flags, a group id, the faulting
//! address, the instruction address and a vendor code), where the EXT form
//! returns one description and two arrays.

use std::ffi::CStr;

use ash::vk;

use super::Device;

/// `vkGetDeviceFaultReportsKHR`'s timeout: the driver may need a moment to
/// collect the report after the loss (the spec lets it wait).
const REPORT_TIMEOUT_NS: u64 = 2_000_000_000;

fn flags_text(flags: vk::DeviceFaultFlagsKHR) -> String {
    let names = [
        (vk::DeviceFaultFlagsKHR::FLAG_DEVICE_LOST, "DEVICE_LOST"),
        (
            vk::DeviceFaultFlagsKHR::FLAG_MEMORY_ADDRESS,
            "MEMORY_ADDRESS",
        ),
        (
            vk::DeviceFaultFlagsKHR::FLAG_INSTRUCTION_ADDRESS,
            "INSTRUCTION_ADDRESS",
        ),
        (vk::DeviceFaultFlagsKHR::FLAG_VENDOR, "VENDOR"),
        (
            vk::DeviceFaultFlagsKHR::FLAG_WATCHDOG_TIMEOUT,
            "WATCHDOG_TIMEOUT",
        ),
        (vk::DeviceFaultFlagsKHR::FLAG_OVERFLOW, "OVERFLOW"),
    ];
    let on: Vec<&str> = names
        .iter()
        .filter(|(bit, _)| flags.contains(*bit))
        .map(|(_, name)| *name)
        .collect();
    if on.is_empty() {
        "none".to_owned()
    } else {
        on.join("|")
    }
}

fn address_line(what: &str, a: &vk::DeviceFaultAddressInfoKHR) -> String {
    format!(
        "device fault: {what} {:#x} (+/- {:#x}) type {:?}",
        a.reported_address, a.address_precision, a.address_type
    )
}

impl Device {
    /// The `VK_KHR_device_fault` report lines, or `None` when that extension
    /// is not enabled. One block per report: flags and group id, the
    /// description, the memory address (with its precision and type), the
    /// instruction address, the vendor code and data.
    pub(super) fn fault_report_khr(&self) -> Option<Vec<String>> {
        if !self.extensions.extras.device_fault_khr {
            return None;
        }
        let loader = ash::khr::device_fault::Device::load(self.instance(), self.device());
        let get = loader.fp().get_device_fault_reports_khr;
        let mut count = 0_u32;
        // SAFETY: the extension is enabled on this device (checked above); a
        // null info array asks for the number of reports.
        let first = unsafe {
            get(
                self.device().handle(),
                REPORT_TIMEOUT_NS,
                &mut count,
                std::ptr::null_mut(),
            )
        };
        if first != vk::Result::SUCCESS && first != vk::Result::INCOMPLETE {
            return Some(vec![format!(
                "vkGetDeviceFaultReportsKHR (count): {first:?}"
            )]);
        }
        let mut reports = vec![vk::DeviceFaultInfoKHR::default(); count as usize];
        // SAFETY: `reports` holds the `count` entries the first call named.
        let second = unsafe {
            get(
                self.device().handle(),
                REPORT_TIMEOUT_NS,
                &mut count,
                reports.as_mut_ptr(),
            )
        };
        let mut out = vec![format!(
            "device fault: KHR {count} report(s) ({second:?}, count call {first:?})"
        )];
        for (i, r) in reports.iter().take(count as usize).enumerate() {
            // SAFETY: the driver wrote NUL-terminated descriptions into the arrays.
            let description = unsafe { CStr::from_ptr(r.description.as_ptr()) }.to_string_lossy();
            let vendor =
                unsafe { CStr::from_ptr(r.vendor_info.description.as_ptr()) }.to_string_lossy();
            out.push(format!(
                "device fault: report {i} group {} flags {} {description}",
                r.group_id,
                flags_text(r.flags)
            ));
            if r.flags
                .contains(vk::DeviceFaultFlagsKHR::FLAG_MEMORY_ADDRESS)
            {
                out.push(address_line("address", &r.fault_address_info));
            }
            if r.flags
                .contains(vk::DeviceFaultFlagsKHR::FLAG_INSTRUCTION_ADDRESS)
            {
                out.push(address_line("address", &r.instruction_address_info));
            }
            if r.flags.contains(vk::DeviceFaultFlagsKHR::FLAG_VENDOR) {
                out.push(format!(
                    "device fault: vendor {:#x}/{:#x} {vendor}",
                    r.vendor_info.vendor_fault_code, r.vendor_info.vendor_fault_data
                ));
            }
            // Raw, whatever the flags say: a driver that leaves a flag clear
            // but fills the field is a fact worth seeing during bring-up.
            out.push(format!(
                "device fault: raw report {i} fault {:#x}/{:#x}/{:?} instr {:#x}/{:#x}/{:?} vendor {:#x}/{:#x}",
                r.fault_address_info.reported_address,
                r.fault_address_info.address_precision,
                r.fault_address_info.address_type,
                r.instruction_address_info.reported_address,
                r.instruction_address_info.address_precision,
                r.instruction_address_info.address_type,
                r.vendor_info.vendor_fault_code,
                r.vendor_info.vendor_fault_data,
            ));
        }
        Some(out)
    }
}
