//! The creation gates and the choice of a block.

use super::*;
use ash::vk::Handle as _;

#[test]
fn create_gates_are_independent_per_memory_type() {
    let g0 = create_gate_for(0);
    let g1 = create_gate_for(1);
    assert!(!std::ptr::eq(g0, g1));
    assert!(std::ptr::eq(g0, create_gate_for(0)));
    assert!(std::ptr::eq(
        create_gate_for(vk::MAX_MEMORY_TYPES as u32 + 4),
        create_gate_for(vk::MAX_MEMORY_TYPES as u32 - 1)
    ));
}

#[test]
fn try_place_existing_picks_tightest_fit_and_skips_other_types() {
    let mut pool = Pool::default();
    let k_big = Key { memory_type: 1, id: 0 };
    let k_tight = Key { memory_type: 1, id: 1 };
    let k_other = Key { memory_type: 2, id: 2 };
    let mut big = Block::new(vk::DeviceMemory::from_raw(1), 8 * CLASS);
    let mut tight = Block::new(vk::DeviceMemory::from_raw(2), 4 * CLASS);
    let other = Block::new(vk::DeviceMemory::from_raw(3), 2 * CLASS);
    let req = Request {
        size: CLASS,
        alignment: 1,
        granularity: 1,
        kind: Kind::Optimal,
        dedicated_allocation: false,
        prefers_dedicated: false,
    };
    assert!(big.place(&req).is_some());
    assert!(tight.place(&req).is_some());
    pool.blocks.insert(k_big, big);
    pool.blocks.insert(k_tight, tight);
    pool.blocks.insert(k_other, other);

    let placed = try_place_existing(&mut pool, 1, CLASS, &req, policy::Order::Tightest).expect("placed");
    assert_eq!(placed.key, k_tight);
    let placed = try_place_existing(&mut pool, 1, CLASS, &req, policy::Order::Oldest).expect("placed");
    assert_eq!(placed.key, k_big, "the block made first");
}
