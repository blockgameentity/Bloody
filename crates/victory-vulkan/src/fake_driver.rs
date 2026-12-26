//! The memory calls of a Vulkan driver, over host memory: what `Heap` and `Mirror` make, map and free,
//! without a card. Test-only; `victory-gpu`'s tests include this file by path. Every other device call
//! of the returned [`ash::Device`] panics. State is per thread.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::ffi::{c_char, c_void};

use ash::vk;

thread_local! {
    /// Live `VkDeviceMemory` handles and their bytes. `u64` words keep the mapping aligned.
    static LIVE: RefCell<BTreeMap<u64, Vec<u64>>> = const { RefCell::new(BTreeMap::new()) };
    static NEXT: Cell<u64> = const { Cell::new(1) };
    static REFUSE_MAP: Cell<bool> = const { Cell::new(false) };
}

/// How many `VkDeviceMemory` this thread's driver holds.
pub fn live() -> usize {
    LIVE.with_borrow(BTreeMap::len)
}

/// Makes `vkMapMemory` fail, as it does once BAR1 is full.
#[allow(dead_code)]
pub fn refuse_map(refuse: bool) {
    REFUSE_MAP.set(refuse);
}

fn next() -> u64 {
    NEXT.replace(NEXT.get() + 1)
}

unsafe extern "system" fn allocate(
    _: vk::Device,
    info: *const vk::MemoryAllocateInfo<'_>,
    _: *const c_void,
    out: *mut vk::DeviceMemory,
) -> vk::Result {
    use vk::Handle as _;
    let id = next();
    // SAFETY: the caller passes a live info and room for the handle.
    unsafe {
        LIVE.with_borrow_mut(|l| l.insert(id, vec![0; (*info).allocation_size.div_ceil(8) as usize]));
        out.write(vk::DeviceMemory::from_raw(id));
    }
    vk::Result::SUCCESS
}

unsafe extern "system" fn free(_: vk::Device, memory: vk::DeviceMemory, _: *const c_void) {
    use vk::Handle as _;
    assert!(LIVE.with_borrow_mut(|l| l.remove(&memory.as_raw())).is_some(), "a second free");
}

unsafe extern "system" fn map(
    _: vk::Device,
    memory: vk::DeviceMemory,
    _: u64,
    _: u64,
    _: vk::MemoryMapFlags,
    out: *mut *mut c_void,
) -> vk::Result {
    use vk::Handle as _;
    if REFUSE_MAP.get() {
        return vk::Result::ERROR_MEMORY_MAP_FAILED;
    }
    let pointer = LIVE.with_borrow_mut(|l| l.get_mut(&memory.as_raw()).expect("live memory").as_mut_ptr());
    // SAFETY: the caller passes room for the pointer.
    unsafe { out.write(pointer.cast()) };
    vk::Result::SUCCESS
}

unsafe extern "system" fn unmap(_: vk::Device, _: vk::DeviceMemory) {}

unsafe extern "system" fn create_buffer(
    _: vk::Device,
    _: *const vk::BufferCreateInfo<'_>,
    _: *const c_void,
    out: *mut vk::Buffer,
) -> vk::Result {
    use vk::Handle as _;
    // SAFETY: the caller passes room for the handle.
    unsafe { out.write(vk::Buffer::from_raw(next())) };
    vk::Result::SUCCESS
}

unsafe extern "system" fn destroy_buffer(_: vk::Device, _: vk::Buffer, _: *const c_void) {}

unsafe extern "system" fn bind(_: vk::Device, _: vk::Buffer, _: vk::DeviceMemory, _: u64) -> vk::Result {
    vk::Result::SUCCESS
}

unsafe extern "system" fn address(_: vk::Device, info: *const vk::BufferDeviceAddressInfo<'_>) -> u64 {
    use vk::Handle as _;
    // SAFETY: the caller passes a live info.
    unsafe { (*info).buffer.as_raw() << 32 }
}

/// A device whose memory calls are the ones above.
pub fn device() -> ash::Device {
    use vk::Handle as _;
    let load = |name: &std::ffi::CStr| -> *const c_void {
        match name.to_bytes() {
            b"vkAllocateMemory" => allocate as *const c_void,
            b"vkFreeMemory" => free as *const c_void,
            b"vkMapMemory" => map as *const c_void,
            b"vkUnmapMemory" => unmap as *const c_void,
            b"vkCreateBuffer" => create_buffer as *const c_void,
            b"vkDestroyBuffer" => destroy_buffer as *const c_void,
            b"vkBindBufferMemory" => bind as *const c_void,
            b"vkGetBufferDeviceAddress" => address as *const c_void,
            _ => std::ptr::null::<c_char>().cast(),
        }
    };
    // SAFETY: each pointer has the signature of the command it is loaded as; the others are null and
    // `ash` replaces them with a panic.
    unsafe { ash::Device::load_with(load, vk::Device::from_raw(0xfa4e)) }
}
