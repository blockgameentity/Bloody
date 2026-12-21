//! The w224 sequence on the import table, no device: two scratch shadows (`fa264909`'s buffers), then host imports
//! of their neighbours over the head and tail edge pages. The table answers the host there while the shadow plans
//! (`serves`) still say "served" -- the dispatch's views then stamp host addresses and the kernel stays at 4.1 ms/bind.

use super::scratch::{Stamped, classify};
use crate::resource::window_check::{Window, state_in, window_state};
use crate::resource::{device_address_of, device_room, devmem_publish, devmem_republish, devmem_retract, hold_import, hold_import_at, restore_window, retire_imports, stamp_device_address};

const HOST_DEV: u64 = 0xd200_0000_0000;
const SHADOW_A: u64 = 0xe100_0000_0100;
const SHADOW_B: u64 = 0xe200_0000_0100;
const CHUNK: u64 = 64 << 20;
/// w224's two ranges (`A` the SRV, `B` the UAV), 5,990,400 bytes each, their edges 0x5f0 / 0xf10 bytes.
const A: u64 = 0x7300_0000_0000 + 0x5a_b6a10;
const B: u64 = 0x7300_0000_0000 + 0x6d_a210 + 0x1_0000_0000;
const LEN: u64 = 5_990_400;

fn base_of(v: u64) -> u64 {
    v & !(CHUNK - 1)
}

#[test]
fn a_neighbour_import_over_the_edge_page_overwrites_a_shadow_window_and_republishing_puts_it_back() {
    let _serial = crate::test_serial::lock();
    let base = base_of(B);
    hold_import(base, CHUNK, 7, HOST_DEV);
    devmem_publish(B, LEN, 9, SHADOW_B, 0x100);
    assert_eq!(window_state(B, LEN, 9, SHADOW_B), Some(Window::Whole));
    assert_eq!(stamp_device_address(B, LEN), SHADOW_B);
    assert_eq!(device_room(B), Some(LEN));
    // The page B's tail shares with its neighbour: a host import (64 KiB-granular chunks start at the VMA, here at the page).
    let page = (B + LEN) & !0xfff;
    hold_import_at(page, 4 << 20, 8, HOST_DEV + 0x1000_0000, 0);
    let state = window_state(B, LEN, 9, SHADOW_B).unwrap();
    assert!(matches!(state, Window::Displaced { at, by: Some((a, _, 8, _)) } if at == page && a == page), "{state:?}");
    // What a stamp sees now: the shadow's start, a room cut short of the tail, and the host past it.
    assert_eq!(device_room(B), Some(page - B));
    assert_ne!(device_address_of(B + LEN - 1), SHADOW_B + LEN - 1);
    // The census's class: the table does not answer the shadow at `host` any more.
    assert_eq!(classify(HOST_DEV + (B - base), Some(SHADOW_B), device_address_of(B)), Stamped::HostStale, "the start still maps to the shadow");
    assert_eq!(classify(HOST_DEV + (B - base), Some(SHADOW_B), HOST_DEV + (B - base)), Stamped::HostTable);
    // Self-heal.
    devmem_republish(B, LEN, 9, SHADOW_B, 0x100);
    assert_eq!(window_state(B, LEN, 9, SHADOW_B), Some(Window::Whole));
    assert_eq!(device_room(B), Some(LEN));
    assert_eq!(device_address_of(B + LEN - 1), SHADOW_B + LEN - 1);
    assert_eq!(device_address_of(B + LEN), HOST_DEV + 0x1000_0000 + (B + LEN - page), "past the window the neighbour keeps its own address");
    assert_eq!(device_address_of(B - 1), HOST_DEV + (B - 1 - base), "before it, the old host import");
    devmem_retract(B, LEN, true);
    retire_imports(base, base + CHUNK + (4 << 20));
}

#[test]
fn both_w224_buffers_lose_an_edge_to_a_neighbour_and_come_back_whole() {
    let _serial = crate::test_serial::lock();
    let base = base_of(A);
    hold_import(base, CHUNK, 7, HOST_DEV);
    devmem_publish(A, LEN, 10, SHADOW_A, 0x100);
    // A's head page: an import that ends inside the window's first page.
    let head_page = A & !0xfff;
    hold_import_at(head_page - (2 << 20), (2 << 20) + 0x1000, 8, HOST_DEV + 0x2000_0000, 0);
    let a = window_state(A, LEN, 10, SHADOW_A).unwrap();
    assert!(matches!(a, Window::Displaced { at, .. } if at == A), "the head bytes are the neighbour's: {a:?}");
    // The kernel's other operand is still whole: one displaced operand is enough to keep 4.1 ms.
    let b_base = base_of(B);
    hold_import(b_base, CHUNK, 7, HOST_DEV);
    devmem_publish(B, LEN, 9, SHADOW_B, 0x100);
    assert_eq!(window_state(B, LEN, 9, SHADOW_B), Some(Window::Whole));
    devmem_republish(A, LEN, 10, SHADOW_A, 0x100);
    assert_eq!(window_state(A, LEN, 10, SHADOW_A), Some(Window::Whole));
    assert_eq!(stamp_device_address(A, LEN), SHADOW_A);
    assert_eq!(device_room(A), Some(LEN));
    devmem_retract(A, LEN, true);
    devmem_retract(B, LEN, true);
    retire_imports(base - (4 << 20), base + CHUNK);
    retire_imports(b_base, b_base + CHUNK);
}

#[test]
fn republishing_keeps_the_cut_recorded_at_creation_so_going_home_restores_the_host_import_not_the_neighbour() {
    let _serial = crate::test_serial::lock();
    let base = base_of(B);
    hold_import(base, CHUNK, 7, HOST_DEV);
    devmem_publish(B, LEN, 9, SHADOW_B, 0x100);
    let page = (B + LEN) & !0xfff;
    hold_import_at(page, 4 << 20, 8, HOST_DEV + 0x1000_0000, 0);
    devmem_republish(B, LEN, 9, SHADOW_B, 0x100);
    devmem_retract(B, LEN, true);
    restore_window(B, LEN, None);
    let mid = B + LEN / 2;
    assert_eq!(device_address_of(mid), HOST_DEV + (mid - base), "the window's interior is the host import again, mapped as it was");
    retire_imports(base, base + CHUNK + (4 << 20));
}

#[test]
fn the_state_walk_names_gaps_wrong_buffers_and_shifted_windows() {
    let (va, len, buf, first) = (0x1000u64, 0x4000u64, 3u64, 0x9000u64);
    let mut m = crate::resource::overlay_map_for_test();
    m.insert(va..va + len, (buf, first, 0));
    assert_eq!(state_in(&m, va, len, buf, first), Window::Whole);
    // A window of a bigger range: the entry may extend past either end.
    let mut wide = crate::resource::overlay_map_for_test();
    wide.insert(va - 0x1000..va + len + 0x1000, (buf, first - 0x1000, 0));
    assert_eq!(state_in(&wide, va, len, buf, first), Window::Whole);
    // A gap in the middle.
    let mut gap = m.clone();
    gap.remove(va + 0x1000..va + 0x2000);
    assert_eq!(state_in(&gap, va, len, buf, first), Window::Displaced { at: va + 0x1000, by: None });
    // The same device range under another buffer.
    assert!(matches!(state_in(&m, va, len, 4, first), Window::Displaced { at, by: Some((_, _, 3, _)) } if at == va));
    // A tail that starts at the wrong device address (equal values would merge into one range: this one is 16 bytes off).
    let mut shifted = m.clone();
    shifted.insert(va + 0x3000..va + len, (buf, first + 0x10, 0));
    assert!(matches!(state_in(&shifted, va, len, buf, first), Window::Displaced { at, .. } if at == va + 0x3000));
    // Nothing at all.
    let empty = crate::resource::overlay_map_for_test();
    assert_eq!(state_in(&empty, va, len, buf, first), Window::Displaced { at: va, by: None });
}

#[test]
fn the_audit_names_what_a_slot_was_stamped_with() {
    let shadow = Some(0xe100_0000_0100u64);
    assert_eq!(classify(0xe100_0000_0100, shadow, 0xe100_0000_0100), Stamped::Served);
    assert_eq!(classify(0xe100_0000_0100, shadow, 0xd2aa), Stamped::Served, "what the slot holds decides first");
    assert_eq!(classify(0xd2aa, shadow, 0xd2aa), Stamped::HostTable);
    assert_eq!(classify(0xd2aa, shadow, 0xe100_0000_0100), Stamped::HostStale);
    assert_eq!(classify(0xd2aa, None, 0xd2aa), Stamped::NoShadow);
}

/// w226's hair solver (`smh_sim_*`): two double-buffered 2,809,960-byte ranges, not scratch shadows, so the first window check never
/// looked at them. The table sequence is the same as `fa264909`'s; the audit classes (`vram_shadow/audit.rs`) say what a stamp held.
#[test]
fn the_hair_buffers_are_cut_by_a_neighbour_and_the_audit_calls_it_cut_then_served() {
    use super::audit::{Class, Where, classify};
    use super::window::{Mode, applies_in};
    assert!(applies_in(Mode::All, false), "a hair shadow is not scratch and is kept by default");
    let _serial = crate::test_serial::lock();
    let (hair_a, hair_b, len) = (0x7355_e1c580u64, 0x7356_0ca5f0u64, 2_809_960u64);
    let (dev_a, dev_b) = (0xe300_0000_0080u64, 0xe400_0000_00f0u64);
    let base_a = base_of(hair_a);
    let base_b = base_of(hair_b);
    hold_import(base_a, CHUNK, 7, HOST_DEV);
    hold_import(base_b, CHUNK, 7, HOST_DEV + 0x2000_0000);
    devmem_publish(hair_a, len, 11, dev_a, 0x80);
    devmem_publish(hair_b, len, 12, dev_b, 0xf0);
    let class = |host: u64, buffer: u64, first: u64, stamped: u64| {
        let state = window_state(host, len, buffer, first).unwrap();
        let table = crate::resource::device_address_for(host, len);
        classify(stamped, Where::Inside { expected: first }, table, matches!(state, Window::Displaced { .. }), false)
    };
    assert_eq!(class(hair_a, 11, dev_a, dev_a), Class::Served);
    assert_eq!(class(hair_b, 12, dev_b, dev_b), Class::Served);
    // Neighbours import the pages the two ranges share with their CPU neighbours (the title's per-frame hair constants, say).
    let (tail_a, head_b) = ((hair_a + len) & !0xfff, hair_b & !0xfff);
    hold_import_at(tail_a, 4 << 20, 8, HOST_DEV + 0x4000_0000, 0);
    hold_import_at(head_b - (1 << 20), (1 << 20) + 0x1000, 8, HOST_DEV + 0x5000_0000, 0);
    // The stamp still holds the shadow's address (the start byte maps to it) and the room is cut: served, short.
    assert_eq!(stamp_device_address(hair_a, len), dev_a);
    assert_eq!(class(hair_a, 11, dev_a, dev_a), Class::Cut);
    // The head of the other range now answers the neighbour: a slot stamped with it is a lost window, not a stale stamp.
    assert_eq!(class(hair_b, 12, dev_b, HOST_DEV + 0x5000_0000 + (1 << 20)), Class::HostTable);
    // The tick's republish puts both back; the same stamps are served.
    devmem_republish(hair_a, len, 11, dev_a, 0x80);
    devmem_republish(hair_b, len, 12, dev_b, 0xf0);
    assert_eq!(class(hair_a, 11, dev_a, dev_a), Class::Served);
    assert_eq!(device_room(hair_b), Some(len));
    assert_eq!(class(hair_b, 12, dev_b, HOST_DEV + 0x2000_0000 + (hair_b - base_b)), Class::HostStale, "the table answers the shadow again: the stale slot is for a restamp");
    devmem_retract(hair_a, len, true);
    devmem_retract(hair_b, len, true);
    retire_imports(base_a, base_a + CHUNK + (8 << 20));
    retire_imports(base_b - (2 << 20), base_b + CHUNK);
}
