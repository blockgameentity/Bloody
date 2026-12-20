//! A slice built in a stack copy (`VICTORY_SLICE_COMPOSE`) holds the bytes the in-place build holds.

use std::sync::atomic::Ordering::Relaxed;

use super::*;

/// A ring of normal memory standing in for the mapped block; leaked, the pointer is global.
fn ring() -> usize {
    static RING: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *RING.get_or_init(|| {
        let ring: &'static mut [u64] = Box::leak(vec![0xa5a5_a5a5_a5a5_a5a5u64; (PARAMETERS_BYTES / 8) as usize].into_boxed_slice());
        ring.as_mut_ptr() as usize
    })
}

fn slice_at(offset: u32) -> Vec<u8> {
    // SAFETY: inside the leaked ring.
    unsafe { std::slice::from_raw_parts((ring() + offset as usize) as *const u8, PARAMETERS_SLICE_BYTES as usize).to_vec() }
}

#[test]
fn the_composed_slice_holds_the_bytes_of_the_slice_built_in_place() {
    let words: Vec<(u32, u64)> = vec![
        (0, 0x1122_3344_5566_7788),
        (1, u64::MAX),
        (7, 0x10_0000_0000),
        (63, 5),
        (64, 0xdead_beef),
        (127, 9),
        (128, 0xffff), // past the slice: skipped
        (3, 0),
    ];
    PARAMETERS.set(ring());
    let mut made = Vec::new();
    for force in [1u8, 2] {
        COMPOSE_FORCE.store(force, Relaxed);
        let at = write_slice(&words);
        made.push(slice_at(at));
        // The same words again, on a slice that held other bytes first: no byte of the old slice survives.
        let other: Vec<(u32, u64)> = (0..128).map(|i| (i, 0x0101_0101_0101_0101 * u64::from(i + 1))).collect();
        write_slice(&other);
        let again = write_slice(&words);
        made.push(slice_at(again));
    }
    COMPOSE_FORCE.store(0, Relaxed);
    assert_eq!(made[0], made[1], "composed: a fresh slice and a slice after another");
    assert_eq!(made[0], made[2], "composed = in place");
    assert_eq!(made[2], made[3], "in place: twice");
    assert_eq!(&made[0][0..8], &0x1122_3344_5566_7788u64.to_le_bytes());
    assert!(made[0][24..32].iter().all(|&b| b == 0), "slot 3 written 0");
    assert!(made[0][32..56].iter().all(|&b| b == 0), "unwritten slots are zero");
}
