use super::super::{boxed, list_table, vulkan_stream};
use super::*;
use crate::free_hooks::{OFF, WAITING, WINDOW, force_mode};
use crate::object::slot;

// An optimised build may give one function two addresses (one per codegen unit), so this compares only in debug.
#[cfg(debug_assertions)]
#[test]
fn every_replaced_slot_holds_the_original_it_stands_for() {
    for newer in [false, true] {
        let original = list_table(newer);
        let (counted, free) = (table(newer, false), table(newer, true));
        let mut replaced = vec![place(9, newer).unwrap()];
        for hook in RECORDING {
            let Some(at) = place(hook.slot, newer) else {
                assert!(!newer && hook.slot >= OLD_SLOTS, "slot {} has no place", hook.slot);
                continue;
            };
            assert_eq!(original[at], hook.original, "slot {} (newer: {newer})", hook.slot);
            assert_eq!(counted[at], hook.counted);
            assert_eq!(free[at], hook.free);
            replaced.push(at);
        }
        for at in (0..160).filter(|at| !replaced.contains(at)) {
            assert_eq!(counted[at], original[at], "slot {at} moved (newer: {newer})");
            assert_eq!(free[at], original[at], "slot {at} moved (newer: {newer})");
        }
    }
}

#[test]
fn the_switch_picks_the_table() {
    force_mode(OFF);
    assert!(table_for(false).is_none(), "without the switch the original table stands");
    force_mode(WAITING);
    assert!(std::ptr::eq(table_for(false).unwrap(), &COUNTED));
    force_mode(WINDOW);
    assert!(std::ptr::eq(table_for(true).unwrap(), &FREE_NEWER));
}

fn pointer(list: &super::super::List) -> This {
    std::ptr::from_ref(list).cast()
}

/// A run of recording calls through the list's own table, the same for the same seed.
fn record_some(list: This, seed: u64) {
    let mut x = seed;
    let mut next = |n: u64| {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((x >> 33) % n) as u32
    };
    for _ in 0..200 {
        match next(9) {
            0 => slot::<extern "win64" fn(This, u32, u32, u32, u32)>(list, 12 * 8)(list, 3 + next(9), 1 + next(3), 0, 0),
            1 => slot::<extern "win64" fn(This, u32, u32, u32, i32, u32)>(list, 13 * 8)(list, 3 + next(9), 1, 0, 0, 0),
            2 => slot::<extern "win64" fn(This, u32, u32, u32)>(list, 14 * 8)(list, 1 + next(8), 1, 1),
            3 => slot::<extern "win64" fn(This, u32)>(list, 24 * 8)(list, next(255)),
            4 => {
                let view = [0.0, 0.0, 16.0 + next(64) as f32, 16.0, 0.0, 1.0];
                slot::<extern "win64" fn(This, u32, *const [f32; 6])>(list, 21 * 8)(list, 1, &view);
            }
            5 => {
                let rect = [0, 0, 1 + next(64) as i32, 8];
                slot::<extern "win64" fn(This, u32, *const [i32; 4])>(list, 22 * 8)(list, 1, &rect);
            }
            6 => {
                let uav = super::super::UAV_BARRIER;
                assert_eq!(slot::<extern "win64" fn(This, u32, *const Barrier) -> u32>(list, 26 * 8)(list, 1, &uav), 0);
            }
            7 => slot::<extern "win64" fn(This, u32, u32, u32)>(list, 37 * 8)(list, next(4), next(1000), 0),
            _ => slot::<extern "win64" fn(This, u32)>(list, 20 * 8)(list, 4),
        }
    }
}

/// Each command with what these calls put in it (`Command` has no `Debug`).
fn stream_of(list: This) -> String {
    use victory_vulkan::stream::Command;
    let described: Vec<String> = vulkan_stream(list)
        .expect("our list")
        .commands()
        .iter()
        .map(|command| match command {
            Command::SetStencilReference(v) => format!("stencil {v}"),
            Command::SetViewport(v) => format!("{v:?}"),
            Command::SetScissor(v) => format!("{v:?}"),
            Command::Dispatch { x, y, z } => format!("dispatch {x} {y} {z}"),
            Command::Draw { vertex_count, instance_count, .. } => format!("draw {vertex_count} {instance_count}"),
            other => other.name().to_owned(),
        })
        .collect();
    described.join("\n")
}

#[test]
fn counted_recording_is_the_original_recording() {
    let _serial = crate::test_serial::lock();
    for seed in [1, 7, 99] {
        force_mode(OFF);
        let plain = boxed(0, std::ptr::null(), false);
        force_mode(WAITING);
        let counted = boxed(0, std::ptr::null(), false);
        record_some(pointer(&plain), seed);
        record_some(pointer(&counted), seed);
        let text = stream_of(pointer(&plain));
        assert!(text.contains("stencil "), "the sequence records something");
        assert_eq!(stream_of(pointer(&counted)), text);
    }
}

#[test]
fn a_list_open_at_the_flip_records_to_its_end_and_is_free_after_its_reset() {
    let _serial = crate::test_serial::lock();
    force_mode(WAITING);
    let list = boxed(0, std::ptr::null(), false);
    let this = pointer(&list);
    // A call that records without a pipeline bound.
    let stencil = |v| slot::<extern "win64" fn(This, u32)>(this, 24 * 8)(this, v);
    stencil(3);
    force_mode(WINDOW);
    let before = stream_of(this);
    stencil(6);
    assert_ne!(stream_of(this), before, "an open list is never cut");
    let reset = slot::<extern "win64" fn(This, This, This) -> crate::object::HRESULT>(this, 10 * 8);
    // Any non-null allocator: reset frees nothing of it.
    assert_eq!(reset(this, this, std::ptr::null()), crate::object::S_OK);
    record_some(this, 5);
    assert!(vulkan_stream(this).unwrap().commands().is_empty(), "a free list records nothing");
    let close = slot::<extern "win64" fn(This) -> crate::object::HRESULT>(this, 9 * 8);
    assert_eq!(close(this), crate::object::S_OK);
}
