//! One copy of a device's function table for all objects made on it.
//!
//! `ash::Device` is the device handle and 204 function pointers by value: 1,640 bytes. Every buffer, module, pipeline,
//! fence and import kept a clone of it to destroy itself with, and whatever holds such an object inline paid for it
//! (a title resource placed in a heap was 1,848 bytes, 24 of them its backing). They keep this reference now.
//!
//! The table is found by its content, handle included, so two devices never share one. It is never freed: `ash::Device`
//! has no destructor, and a process makes one device (tests a few).

use parking_lot::RwLock;

const WORDS: usize = std::mem::size_of::<ash::Device>() / 8;
const _: () = assert!(std::mem::size_of::<ash::Device>() == WORDS * 8 && std::mem::align_of::<ash::Device>() == 8);

static TABLES: RwLock<Vec<&'static ash::Device>> = RwLock::new(Vec::new());

/// The function table of a device, shared by every object on it: 8 bytes.
#[derive(Clone, Copy)]
pub(crate) struct DeviceTable(&'static ash::Device);

fn words(device: &ash::Device) -> &[usize; WORDS] {
    // SAFETY: a handle and function pointers, all eight bytes wide: the size asserted above leaves no padding.
    unsafe { &*std::ptr::from_ref(device).cast() }
}

impl DeviceTable {
    pub(crate) fn of(device: &ash::Device) -> Self {
        let find = |tables: &[&'static ash::Device]| {
            tables.iter().copied().find(|&t| std::ptr::eq(t, device) || words(t) == words(device))
        };
        if let Some(table) = find(&TABLES.read()) {
            return Self(table);
        }
        let mut tables = TABLES.write();
        if let Some(table) = find(&tables) {
            return Self(table);
        }
        let table: &'static ash::Device = Box::leak(Box::new(device.clone()));
        tables.push(table);
        Self(table)
    }
}

impl std::ops::Deref for DeviceTable {
    type Target = ash::Device;

    #[inline]
    fn deref(&self) -> &ash::Device {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::{self, Handle as _};

    fn device(raw: u64) -> ash::Device {
        // SAFETY: nothing is called through it; `ash` puts a panic behind each null.
        unsafe { ash::Device::load_with(|_| std::ptr::null(), vk::Device::from_raw(raw)) }
    }

    #[test]
    fn objects_of_one_device_share_a_table_and_two_devices_do_not() {
        let (a, b) = (device(0x71_0001), device(0x71_0002));
        let first = DeviceTable::of(&a);
        assert!(std::ptr::eq(first.0, DeviceTable::of(&a.clone()).0));
        assert!(std::ptr::eq(first.0, DeviceTable::of(&first).0), "a table finds itself");
        assert!(!std::ptr::eq(first.0, DeviceTable::of(&b).0));
        assert_eq!((first.handle(), DeviceTable::of(&b).handle()), (a.handle(), b.handle()));
        assert_eq!(words(&first), words(&a));
    }

    #[test]
    fn threads_that_race_get_the_same_table() {
        let a = device(0x71_0003);
        let got: Vec<usize> = std::thread::scope(|s| {
            let all: Vec<_> = (0..8).map(|_| s.spawn(|| std::ptr::from_ref(DeviceTable::of(&a).0) as usize)).collect();
            all.into_iter().map(|t| t.join().unwrap()).collect()
        });
        assert!(got.iter().all(|&p| p == got[0]));
    }

    /// Bytes an object lost: `ash::Device` by value (1,640) against a reference (8).
    #[test]
    fn objects_hold_a_reference_not_the_table() {
        use std::mem::size_of;
        const CUT: usize = 1632;
        assert_eq!(size_of::<ash::Device>() - size_of::<DeviceTable>(), CUT);
        assert_eq!(size_of::<crate::buffer::Buffer>(), 1688 - CUT);
        assert_eq!(size_of::<crate::mirror::Mirror>(), 1704 - CUT);
        assert_eq!(size_of::<crate::mirror::Held>(), 1672 - CUT);
        assert_eq!(size_of::<crate::device::ShaderModule>(), 1688 - CUT);
        assert_eq!(size_of::<crate::pipeline::Pipeline>(), 1680 - CUT);
        assert_eq!(size_of::<crate::pipeline::Layout>(), 1680 - CUT);
        assert_eq!(size_of::<crate::sync::Fence>(), 1648 - CUT);
        assert_eq!(size_of::<crate::sync::Timeline>(), 1664 - CUT);
    }
}
