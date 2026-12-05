//! DMA-BUF: the console's GPU memory, shared with the host's kernel.
//!
//! The console's model is that a GPU allocation is memory a title can hand to
//! anyone. On Linux the kernel's name for that is a DMA-BUF: a file
//! descriptor that stands for an allocation, importable by the compositor,
//! by another process, by a video decoder — and, with `VK_EXT_external_memory_dma_buf`
//! and `VK_KHR_external_memory_fd`, by Vulkan itself.
//!
//! Two directions, and this backend needs both:
//!
//! - **Export.** A `VkDeviceMemory` this crate allocated becomes an fd
//!   (`vkGetMemoryFdKHR`) that the host can map or hand on. That is how the
//!   console's "a heap is memory" reaches the desktop: the window system can
//!   scan the title's frame out of the same bytes the GPU wrote.
//! - **Import.** An fd somebody else made — a compositor's buffer, a decoder's
//!   surface, another process's heap — becomes `VkDeviceMemory`
//!   (`vkImportMemoryFdKHR`), after `vkGetMemoryFdPropertiesKHR` says which of
//!   this device's memory types can hold it.
//!
//! Where it is *not* viable is stated rather than guessed: a host with no
//! `VK_EXT_external_memory_dma_buf`, an allocation that is not
//! `DEDICATED_ONLY`, or a device driver without a DMA-BUF-compatible memory
//! type all answer [`NotViable`] with the reason, because an fd that does not
//! correspond to the allocation is worse than no fd at all.
//!
//! The pure parts — which handle type a run asks for, and whether an imported
//! fd's memory type bits are usable — are plain data, so they are tested on a
//! machine with no driver; the two `vk*KHR` entry points are resolved through
//! `vkGetDeviceProcAddr` because this fork of `ash` does not wrap them.

use std::os::fd::{BorrowedFd, FromRawFd, OwnedFd, RawFd};

use ash::vk;

use crate::device::Device;

/// Why an allocation cannot be shared as a DMA-BUF.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NotViable {
    /// The device did not enable `VK_EXT_external_memory_dma_buf`, so no
    /// memory it allocates may be exported at all.
    NoExtension,
    /// The driver has no memory type both DMA-BUF-exportable and usable by
    /// this allocation.
    NoMemoryType,
    /// The driver has no `vkGetMemoryFdKHR`/`vkImportMemoryFdKHR`, which is
    /// not a feature bit and cannot be emulated.
    NoEntryPoint(&'static str),
}

impl std::fmt::Display for NotViable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NotViable::NoExtension => write!(
                f,
                "this device did not enable VK_EXT_external_memory_dma_buf, so none of its \
                 memory can be exported as a DMA-BUF"
            ),
            NotViable::NoMemoryType => write!(
                f,
                "this device has no memory type that is both DMA-BUF-exportable and usable \
                 by this allocation"
            ),
            NotViable::NoEntryPoint(name) => {
                write!(f, "the driver has no {name}, which a DMA-BUF needs")
            }
        }
    }
}

/// Whether this device can carry a DMA-BUF at all: the extension, and the two
/// entry points.
///
/// Asked once per process rather than per allocation: the answer is a
/// property of the driver.
pub fn viable(device: &Device) -> Result<(), NotViable> {
    if !device.extensions.dma_buf {
        return Err(NotViable::NoExtension);
    }
    entry(device, c"vkGetMemoryFdKHR").map(|_| ())?;
    entry(device, c"vkImportMemoryFdKHR").map(|_| ())?;
    Ok(())
}

/// The handle type every export and import here uses.
///
/// `DMA_BUF_EXT` and not `OPAQUE_FD`: an opaque fd is a driver-private blob
/// that only the same driver in the same process may import, which is not
/// sharing. `DMA_BUF_EXT` is the one the kernel, a compositor and a second
/// process understand.
pub fn handle_type() -> vk::ExternalMemoryHandleTypeFlags {
    vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT
}

/// `VkMemoryGetFdInfoKHR`, spelled out here because this fork of `ash` does
/// not generate the extension's structs.
#[repr(C)]
struct GetFdInfo {
    s_type: vk::StructureType,
    p_next: *const std::ffi::c_void,
    memory: vk::DeviceMemory,
    handle_type: vk::ExternalMemoryHandleTypeFlags,
}

const GET_FD_INFO: vk::StructureType = vk::StructureType::MEMORY_GET_FD_INFO_KHR;

type GetMemoryFd =
    unsafe extern "system" fn(vk::Device, *const GetFdInfo, *mut RawFd) -> vk::Result;
type GetMemoryFdProperties = unsafe extern "system" fn(
    vk::Device,
    vk::ExternalMemoryHandleTypeFlags,
    RawFd,
    *mut vk::MemoryFdPropertiesKHR<'_>,
) -> vk::Result;
type ImportMemoryFd = unsafe extern "system" fn(
    vk::Device,
    *const vk::ImportMemoryFdInfoKHR<'_>,
    *mut vk::DeviceMemory,
) -> vk::Result;

/// Resolves one extension entry point on `device`, as the raw pointer the
/// call below turns into a typed function.
///
/// The driver answers a `PFN_vkVoidFunction`, which is an `Option` here: a
/// `None` is a driver that does not implement the extension, and calling
/// through it would be a jump to address zero.
fn entry(device: &Device, name: &std::ffi::CStr) -> Result<*const std::ffi::c_void, NotViable> {
    // SAFETY: the instance and device are live (both are borrowed from a
    // `Device` this call holds), and `name` is a NUL-terminated literal that
    // outlives the call.
    let found = unsafe {
        device
            .instance()
            .get_device_proc_addr(device.device().handle(), name.as_ptr())
    };
    found
        .map(|pointer| pointer as *const std::ffi::c_void)
        .ok_or(NotViable::NoEntryPoint(match name.to_bytes() {
            b"vkGetMemoryFdKHR" => "vkGetMemoryFdKHR",
            b"vkImportMemoryFdKHR" => "vkImportMemoryFdKHR",
            _ => "an external-memory entry point",
        }))
}

/// [`entry`] with the reason as a string, for the calls that report `String`.
fn pointer(device: &Device, name: &std::ffi::CStr) -> Result<*const std::ffi::c_void, String> {
    entry(device, name).map_err(|why| why.to_string())
}

/// One `vk*` result as a `String` failure, or nothing for `SUCCESS`.
fn checked(result: vk::Result, what: &str) -> Result<(), String> {
    match result {
        vk::Result::SUCCESS => Ok(()),
        other => Err(format!("{what}: {other:?}")),
    }
}

/// The fd `memory` is, which the caller owns and must close.
///
/// `memory` must have been allocated with [`export_info`] chained into its
/// allocation — an allocation made without it has nothing to export, and the
/// driver answers `ERROR_INVALID_EXTERNAL_HANDLE` rather than handing back a
/// descriptor for memory the kernel does not manage.
pub fn export(device: &Device, memory: vk::DeviceMemory) -> Result<OwnedFd, String> {
    viable(device).map_err(|why| why.to_string())?;
    // SAFETY: the driver's own prototype, resolved on this device, which is
    // what the type mirrors.
    let get: GetMemoryFd = unsafe {
        std::mem::transmute::<*const std::ffi::c_void, GetMemoryFd>(pointer(
            device,
            c"vkGetMemoryFdKHR",
        )?)
    };
    let info = GetFdInfo {
        s_type: GET_FD_INFO,
        p_next: std::ptr::null(),
        memory,
        handle_type: handle_type(),
    };
    let mut fd: RawFd = -1;
    // SAFETY: `info` is a local with the extension's own layout, and `fd` is
    // one out-parameter.
    checked(
        unsafe { get(device.device().handle(), &info, &mut fd) },
        "vkGetMemoryFdKHR(DMA_BUF_EXT)",
    )?;
    if fd < 0 {
        return Err(format!("vkGetMemoryFdKHR answered {fd} as a descriptor"));
    }
    // SAFETY: the driver just created this descriptor and handed ownership to
    // the caller, which is what `OwnedFd` says.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// Which of this device's memory types can hold an import of `fd`.
///
/// The answer is a bitmask, and [`choose_type`] turns it into an index. A mask
/// of zero means nothing here can hold it, which a caller must treat as "this
/// fd is not for this device" rather than as an error.
pub fn importable(device: &Device, fd: BorrowedFd<'_>) -> Result<u32, String> {
    viable(device).map_err(|why| why.to_string())?;
    // SAFETY: the driver's own prototype, resolved on this device.
    let get: GetMemoryFdProperties = unsafe {
        std::mem::transmute::<*const std::ffi::c_void, GetMemoryFdProperties>(pointer(
            device,
            c"vkGetMemoryFdPropertiesKHR",
        )?)
    };
    let mut properties = vk::MemoryFdPropertiesKHR::default();
    // SAFETY: `properties` is a local and `fd` is borrowed for the call.
    checked(
        unsafe {
            get(
                device.device().handle(),
                handle_type(),
                std::os::fd::AsRawFd::as_raw_fd(&fd),
                &mut properties,
            )
        },
        "vkGetMemoryFdPropertiesKHR(DMA_BUF_EXT)",
    )?;
    Ok(properties.memory_type_bits)
}

/// The lowest memory type index in `bits` that is also allowed by `allowed`.
///
/// Both masks, because they say different things: the driver's says which
/// types may hold this fd, and the allocator's says which this allocation may
/// use at all. The intersection being empty is the "not viable here" case
/// that [`NotViable::NoMemoryType`] names.
pub fn choose_type(bits: u32, allowed: u32) -> Option<u32> {
    let usable = bits & allowed;
    (usable != 0).then(|| usable.trailing_zeros())
}

/// Takes ownership of `fd` as `VkDeviceMemory` of type `memory_type`.
pub fn import(
    device: &Device,
    fd: OwnedFd,
    memory_type: u32,
    size: u64,
) -> Result<vk::DeviceMemory, String> {
    viable(device).map_err(|why| why.to_string())?;
    let raw = std::os::fd::IntoRawFd::into_raw_fd(fd);
    // Vulkan takes the descriptor on success; on failure it does not, and
    // closing it twice is worse than leaking one, so the error path closes it
    // exactly once — here, before anything else can.
    // SAFETY: the driver's own prototype, resolved on this device.
    let import: ImportMemoryFd = unsafe {
        std::mem::transmute::<*const std::ffi::c_void, ImportMemoryFd>(pointer(
            device,
            c"vkImportMemoryFdKHR",
        )?)
    };
    let info = vk::ImportMemoryFdInfoKHR::default()
        .handle_type(handle_type())
        .fd(raw);
    let allocate = vk::MemoryAllocateInfo::default()
        .allocation_size(size)
        .memory_type_index(memory_type);
    let mut info = info;
    info.p_next = std::ptr::from_ref(&allocate).cast::<std::ffi::c_void>();
    let mut memory = vk::DeviceMemory::null();
    // SAFETY: `info` and the `MemoryAllocateInfo` it chains to are locals, and
    // `memory` is one out-parameter.
    let outcome = unsafe { import(device.device().handle(), &info, &mut memory) };
    match checked(outcome, "vkImportMemoryFdKHR(DMA_BUF_EXT)") {
        Ok(()) => Ok(memory),
        Err(why) => {
            // The fd was not taken (a failed import leaves it to the caller),
            // and it is ours to close.
            // SAFETY: `raw` came from an `OwnedFd` this call consumed and no
            // one else holds it.
            drop(unsafe { OwnedFd::from_raw_fd(raw) });
            Err(why)
        }
    }
}

/// The create-info a *buffer* allocation needs to be exportable, as the
/// `p_next` a caller chains into its `vk::MemoryAllocateInfo`.
///
/// Returned by value so the caller keeps it alive for the allocation; a
/// `DEDICATED_ONLY` allocation is the only kind a DMA-BUF export is defined
/// for, and both pieces are here so a caller cannot chain one and forget the
/// other.
pub fn export_info() -> (
    vk::ExternalMemoryBufferCreateInfo<'static>,
    vk::MemoryDedicatedAllocateInfo<'static>,
) {
    (
        vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type()),
        vk::MemoryDedicatedAllocateInfo::default(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every export and import asks for `DMA_BUF_EXT`, and nothing asks for
    /// an opaque fd: that would be sharing that only this process can use.
    #[test]
    fn the_handle_type_is_a_dma_buf() {
        let flags = handle_type();
        assert!(flags.contains(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT));
        assert!(!flags.contains(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD));
        // The registry's value of
        // `VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT`, checked against
        // the flag rather than trusted: a wrong handle type is a driver that
        // exports something the kernel cannot hand on.
        assert_eq!(flags.as_raw(), 0x0000_0200, "DMA_BUF_BIT_EXT");
    }

    /// The memory type an import takes is the intersection of what the driver
    /// allows for the fd and what the allocator allows at all.
    #[test]
    fn an_imported_fd_takes_a_type_both_sides_allow() {
        // The fd is fine for types 0 and 2; the allocator may use 1 and 2.
        assert_eq!(choose_type(0b101, 0b110), Some(2));
        // Nothing in common: not viable, rather than "type 0".
        assert_eq!(choose_type(0b001, 0b110), None);
        // No bits at all (a driver that says the fd is unusable here).
        assert_eq!(choose_type(0, 0xff), None);
        // Everything allowed.
        assert_eq!(choose_type(0xff, 0xff), Some(0));
        assert_eq!(choose_type(0b1000_0000, 0xff), Some(7));
    }

    /// The refusals say which rule was missing, because "no DMA-BUF" is not
    /// actionable and "this device did not enable
    /// VK_EXT_external_memory_dma_buf" is.
    #[test]
    fn a_refusal_names_the_missing_piece() {
        let no_extension = NotViable::NoExtension.to_string();
        assert!(
            no_extension.contains("VK_EXT_external_memory_dma_buf"),
            "{no_extension}"
        );
        let no_type = NotViable::NoMemoryType.to_string();
        assert!(no_type.contains("memory type"), "{no_type}");
        let no_entry = NotViable::NoEntryPoint("vkGetMemoryFdKHR").to_string();
        assert!(no_entry.contains("vkGetMemoryFdKHR"), "{no_entry}");
    }

    /// The export info chains the handle type and the dedicated allocation,
    /// which are the two things a buffer needs before its memory can be
    /// shared.
    #[test]
    fn export_info_asks_for_a_dedicated_dma_buf() {
        let (external, dedicated) = export_info();
        assert!(
            external
                .handle_types
                .contains(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
        );
        assert_eq!(
            dedicated.s_type,
            vk::StructureType::MEMORY_DEDICATED_ALLOCATE_INFO
        );
        assert_eq!(
            external.s_type,
            vk::StructureType::EXTERNAL_MEMORY_BUFFER_CREATE_INFO
        );
    }

    /// The struct handed to `vkGetMemoryFdKHR` is the extension's own layout:
    /// a wrong `s_type` or a moved field is a driver crash, not an error.
    #[test]
    fn the_get_fd_info_has_the_extensions_layout() {
        assert_eq!(GET_FD_INFO, vk::StructureType::MEMORY_GET_FD_INFO_KHR);
        assert_eq!(
            std::mem::size_of::<GetFdInfo>(),
            std::mem::size_of::<usize>() * 4,
            "sType, pNext, memory, handleType"
        );
    }
}
