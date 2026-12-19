//! The shadow's window against the real import table and the pointer guard's table: byte-granular priority
//! over the covering host import, with no device.

use victory_vulkan::sanitize::ImportTable;

use crate::resource::{device_address_of, devmem_publish, devmem_retract, hold_import, import_covers, retire_imports, root_device_address, stamp_device_address};

const HOST_DEV: u64 = 0xd100_0000_0000;
const SHADOW_DEV: u64 = 0xe000_0000_0100;

#[test]
fn a_window_answers_exactly_its_bytes_over_the_host_import_and_the_tail_keeps_its_own_address() {
    let _serial = crate::test_serial::lock();
    let base = 0x6200_0000_0000u64;
    hold_import(base, 4 << 20, 7, HOST_DEV);
    let (s, len) = (base + 0x1500, 0x20000u64);
    devmem_publish(s, len, 9, SHADOW_DEV, 0x100);
    let host = |a: u64| HOST_DEV + (a - base);
    assert_eq!(device_address_of(s - 1), host(s - 1), "the byte before: the host import");
    assert_eq!(device_address_of(s), SHADOW_DEV, "the first byte: the shadow");
    assert_eq!(device_address_of(s + len - 1), SHADOW_DEV + len - 1, "the last byte: the shadow");
    assert_eq!(device_address_of(s + len), host(s + len), "one past: the host import, at its own device address");
    assert_eq!(device_address_of(s + 0x4_0000), host(s + 0x4_0000), "the tail far past the window is not shifted");
    // A stamp (descriptor) and a root pointer resolve the same way.
    assert_eq!(stamp_device_address(s + 0x40, 64), SHADOW_DEV + 0x40);
    assert_eq!(root_device_address(s + 0x80).1, SHADOW_DEV + 0x80);
    assert_eq!(root_device_address(s + len + 0x80).1, host(s + len + 0x80));
    // A bind that reaches past the window's end is told by how much (`import_covers`).
    assert_eq!(import_covers(s + len - 4, 8), Some((len - 4, 4)));
    assert_eq!(import_covers(s, 16), None);
    // Home: the window goes, the neighbours keep their addresses, the range is a hole to import again.
    devmem_retract(s, len, true);
    assert_eq!(device_address_of(s - 1), host(s - 1));
    assert_eq!(device_address_of(s + len), host(s + len));
    assert_eq!(device_address_of(s + 8), s + 8, "no import: the title's pointer until the host pages are imported again");
    retire_imports(base, base + (4 << 20));
}

#[test]
fn the_guard_admits_the_shadow_buffer_and_refuses_what_runs_off_its_end() {
    // The shadow's heap registers its own device range (`DeviceHeap::make`); title addresses never reach the
    // table, so the byte-granular priority is the import table's and the guard needs nothing else.
    let len = 0x20000u64;
    let table = ImportTable::of([(HOST_DEV, 4 << 20), (SHADOW_DEV - 0x100, len + 0x100 + 256)]);
    assert!(table.contains(SHADOW_DEV, len));
    assert!(table.contains(SHADOW_DEV + len - 4, 4));
    assert!(!table.contains(SHADOW_DEV + len + 256 - 4, 8), "past the heap");
    assert!(!table.contains(SHADOW_DEV - 0x100 - 16, 32), "before the heap");
    assert_eq!(table.len(), 2);
    // A shadow made next to the host import must not merge into it: adjacency is overlap for the guard.
    let adjacent = ImportTable::of([(HOST_DEV, 4 << 20), (HOST_DEV + (4 << 20), len)]);
    assert_eq!(adjacent.len(), 1);
}
