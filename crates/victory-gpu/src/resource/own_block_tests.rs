//! Title memory against a driver that refuses, with the real `Heap`, `Mirror` and `Memory` over
//! `fake_driver`.

use victory_vulkan::heap::Heap;
use victory_vulkan::mirror::Mirror;
use victory_vulkan::resource::Class;

use super::*;

#[path = "../../../victory-vulkan/src/fake_driver.rs"]
mod fake_driver;

const MIB: u64 = 1 << 20;

fn mirror(bytes: u64) -> Result<Mirror, String> {
    let device = fake_driver::device();
    // SAFETY: the fake driver takes any memory type; `Mirror` owns the heap.
    let heap = unsafe { Heap::new(&device, 0, Class::Upload, bytes, true) }?;
    Mirror::over(&device, heap)
}

fn info(size: u64) -> AllocationInfo {
    AllocationInfo { size, alignment: KIB_64 }
}

/// The leak of 2026-12-26: refused once, the driver gave a mapping at the second try, which stood beside
/// a block of ours. `Drop` saw a mapping and left the block.
#[test]
fn a_refusal_followed_by_a_mapping_leaks_nothing_and_holds_the_bytes_once() {
    let _serial = crate::test_serial::lock();
    let before = own_block::live();
    let mut tries = 0;
    let memory = Memory::new_with(info(2 * MIB), &mut |bytes| {
        tries += 1;
        if tries == 1 { Err("refused".to_owned()) } else { mirror(bytes) }
    })
    .ok()
    .expect("memory");
    let held = own_block::live().1 - before.1 + fake_driver::live() as u64 * 2 * MIB;
    let address = memory.address();
    drop(memory);
    assert_eq!(own_block::live(), before, "the block of ours is freed");
    assert_eq!(fake_driver::live(), 0);
    assert_eq!(held, 2 * MIB, "one copy of the bytes");
    assert_eq!(span_cache::mirrors_lookup(address), None);
}

#[test]
fn a_mapping_is_the_memory_and_leaves_with_it() {
    let _serial = crate::test_serial::lock();
    let before = own_block::live();
    let memory = Memory::new_with(info(2 * MIB), &mut mirror).ok().expect("memory");
    assert_eq!(own_block::live(), before, "no block of ours beside it");
    assert_eq!(memory.device().map(|d| d.pointer as u64), Some(memory.address()), "the device reads what the title writes");
    drop(memory);
    assert_eq!(fake_driver::live(), 0);
}

#[test]
fn memory_of_ours_is_zeroed_counted_and_given_back() {
    let _serial = crate::test_serial::lock();
    let before = own_block::live();
    let memory = Memory::new_with(info(MIB), &mut |_| Err("refused".to_owned())).ok().expect("memory");
    assert_eq!(own_block::live(), (before.0 + 1, before.1 + MIB));
    // SAFETY: a live block of 1 MiB.
    assert!(unsafe { std::slice::from_raw_parts(memory.address() as *const u8, MIB as usize) }.iter().all(|b| *b == 0));
    drop(memory);
    assert_eq!(own_block::live(), before);
    assert!(Memory::new_with(info(0), &mut |_| Err("refused".to_owned())).is_err());
}
