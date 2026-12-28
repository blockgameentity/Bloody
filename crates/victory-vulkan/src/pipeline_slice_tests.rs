//! A slice built in a stack copy (`VICTORY_SLICE_COMPOSE`) holds the bytes the in-place build holds.

use std::sync::atomic::Ordering::Relaxed;

use super::*;

/// A ring of normal memory standing in for the mapped block; leaked, the pointer is global.
static SERIAL: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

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
    let _serial = SERIAL.lock();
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

/// xorshift: no dependency, the same run every time.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 8) % n
    }
}

/// Writes `words` over slice `idx`, two laps on each time: a slice pending from the lap before would be skipped.
fn write_on(idx: u64, lap: &mut u64, words: &[(u32, u64)]) {
    PARAMETERS_RING.0.store(*lap * PARAMETERS_SLICES + idx, Relaxed);
    *lap += 2;
    assert_eq!(u64::from(write_slice(words)), idx * PARAMETERS_SLICE_BYTES, "the slice asked for was taken");
}

fn whole_bytes(words: &[(u32, u64)]) -> Vec<u8> {
    let mut staged = [0u64; slice_lines::WORDS];
    // SAFETY: `staged` holds a slice.
    unsafe { fill_slice(staged.as_mut_ptr(), words, 0, false, 0) };
    staged.iter().flat_map(|w| w.to_ne_bytes()).collect()
}

/// A slice as the recorder makes them: some roots, now and then the fixed slots, constants of any length.
fn random_words(rng: &mut Rng) -> Vec<(u32, u64)> {
    let mut words: Vec<(u32, u64)> = (0..rng.below(12) as u32).map(|s| (s, rng.next())).collect();
    for slot in [55, 60, 61, 62, 63] {
        if rng.below(2) == 0 {
            words.push((slot, rng.next()));
        }
    }
    words.extend((0..rng.below(65) as u32).map(|c| (64 + c, if rng.below(4) == 0 { 0 } else { rng.next() })));
    if rng.below(8) == 0 {
        words.push((rng.below(140) as u32, rng.next()));
    }
    words
}

#[test]
fn the_lines_write_leaves_the_bytes_of_the_whole_write() {
    let _serial = SERIAL.lock();
    PARAMETERS.set(ring());
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut lap = 0;
    let (mut skipped, mut events) = (0, [0u32; 5]);
    for round in 0..20_000 {
        let idx = rng.below(4);
        let entry = slice_lines::entry(idx as usize);
        // What may happen to a slice between two of its writes.
        match rng.below(12) {
            0 => {
                let words: Vec<(u32, u64)> = (0..1 + rng.below(4)).map(|_| (rng.below(64) as u32, rng.next())).collect();
                assert!(crate::table_mirror::patch_slice((idx * PARAMETERS_SLICE_BYTES) as u32, &words));
                events[0] += 1;
            }
            1 => {
                // Ends inside a slice: that one counts as covered too.
                let bytes: Vec<u8> = (0..1 + rng.below(4 * PARAMETERS_SLICE_BYTES)).map(|_| rng.next() as u8).collect();
                assert!(restore_parameters(&bytes));
                events[1] += 1;
            }
            2 => {
                // An overtaken writer left the slice in any state.
                // SAFETY: inside the leaked ring.
                unsafe { std::ptr::write_bytes((ring() as *mut u8).add((idx * PARAMETERS_SLICE_BYTES) as usize), 0x5a, 1024) };
                entry.store(slice_lines::BUSY, Relaxed);
                events[2] += 1;
            }
            _ => {}
        }
        // The other two ways of writing a slice, in between.
        let (compose, lines) = match rng.below(8) {
            0 => (2, 1),
            1 => (1, 2),
            _ => (1, 1),
        };
        COMPOSE_FORCE.store(compose, Relaxed);
        slice_lines::FORCE.store(lines, Relaxed);
        events[3] += u32::from(compose == 2);
        events[4] += u32::from(lines == 2);
        let before = entry.load(Relaxed);
        let words = random_words(&mut rng);
        write_on(idx, &mut lap, &words);
        assert_eq!(slice_at((idx * PARAMETERS_SLICE_BYTES) as u32), whole_bytes(&words), "round {round}, slice {idx}");
        let after = entry.load(Relaxed);
        if (compose, lines) == (1, 1) && before & slice_lines::BUSY == 0 {
            assert!(after < slice_lines::ALL + 1);
            skipped += u32::from(before | after != slice_lines::ALL);
        } else {
            assert_eq!(after, slice_lines::ALL, "a write that kept no mask, or one that met a busy entry");
        }
    }
    COMPOSE_FORCE.store(0, Relaxed);
    slice_lines::FORCE.store(0, Relaxed);
    assert!(events.iter().all(|&n| n > 100), "every case came up: {events:?}");
    assert!(skipped > 1000, "most writes leave lines out, or the test proves nothing: {skipped}");
}

#[test]
fn the_lines_write_touches_only_lines_of_the_old_or_the_new_slice() {
    let _serial = SERIAL.lock();
    PARAMETERS.set(ring());
    COMPOSE_FORCE.store(1, Relaxed);
    slice_lines::FORCE.store(1, Relaxed);
    let mut lap = 0;
    write_on(9, &mut lap, &[(0, 1), (64, 2)]); // lines 0 and 8
    // Marks in the ring behind the writer's back: a line that is written loses its mark.
    let at = 9 * PARAMETERS_SLICE_BYTES as usize;
    // SAFETY: inside the leaked ring.
    let mark = |line: usize| unsafe { ((ring() + at + line * 64 + 56) as *mut u64).write(0x77) };
    (0..16).for_each(mark);
    write_on(9, &mut lap, &[(0, 3), (127, 4)]); // lines 0 and 15
    let got = slice_at(at as u32);
    let kept: Vec<usize> = (0..16).filter(|l| got[l * 64 + 56] == 0x77).collect();
    COMPOSE_FORCE.store(0, Relaxed);
    slice_lines::FORCE.store(0, Relaxed);
    assert_eq!(kept, [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14], "written: 0 (both), 8 (old), 15 (new)");
}

#[test]
fn a_writer_overtaken_or_patched_meanwhile_leaves_nothing_known() {
    use slice_lines::{ALL, BUSY, entry, patched, settle, take};
    let e = entry(20);
    e.store(0b1, Relaxed);
    assert_eq!(take(20, 0b10), (0b11, 0b10));
    assert_eq!(take(20, 0b100), (ALL, ALL), "the second writer meets the first");
    settle(20, ALL);
    settle(20, 0b10);
    assert_eq!(e.load(Relaxed), ALL, "the overtaken writer ends last");

    e.store(0, Relaxed);
    let first = take(20, 0b1);
    patched(20 * 1024 + 64);
    assert_eq!(e.load(Relaxed), BUSY | 0b10);
    settle(20, first.1);
    assert_eq!(e.load(Relaxed), ALL, "a patch during the write is not lost");

    let entries: std::collections::HashSet<usize> = (0..PARAMETERS_SLICES as usize).map(|i| std::ptr::from_ref(entry(i)) as usize).collect();
    assert_eq!(entries.len(), PARAMETERS_SLICES as usize, "an entry a slice");
}
