//! One look a recording leaves no slot behind that a look at every flush would have repaired.
use super::super::*;
use super::TEST_ON;
use crate::descriptor::View;
use crate::list::{roots, table_cache, table_fill};
use crate::phys::vram_shadow::{counters, large_move};

const SLOTS: u64 = 8;
const TABLES: u64 = 4;
const SHADOW: u64 = 0x9900_0000;
const OTHER: u64 = 0x7310_0000_0000;

/// Tables below 2^40, as the title's: only their fills are told.
fn arena() -> u64 {
    static AT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *AT.get_or_init(|| {
        // SAFETY: a fresh private mapping, kept for the process.
        let at = unsafe { libc::mmap(0x61_0000_0000 as *mut _, 0x1_0000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) } as u64;
        assert!(at < 1 << 40, "{at:#x}");
        crate::resource::hold_import_at(at, 0x1_0000, 3, 0x7700_0000, 0);
        at
    })
}

struct Scene {
    list: crate::object::This,
    range: (u64, u64),
    _on: On,
}

/// The switch on this thread, until dropped.
struct On;

impl Drop for On {
    fn drop(&mut self) {
        TEST_ON.with(|t| t.set(None));
        *large_move::stand_in::SHADOW.lock() = None;
        roots::stamp_trace::PENDING.lock().clear();
    }
}

impl Scene {
    fn new(list: usize) -> Scene {
        TEST_ON.with(|t| t.set(Some(true)));
        crate::resource::NO_IMPORT_TEST.with(|n| n.set(true));
        let all: &'static mut [u8] = Box::leak(vec![0; (1 << 20) + 0x1_0000].into_boxed_slice());
        let range = ((all.as_ptr() as u64).next_multiple_of(0x1_0000), 1 << 20);
        counters::sighted(0x6000_0000, 256, 3_600_000);
        let s = Scene { list: list as crate::object::This, range, _on: On };
        s.look();
        roots::clear_list(s.list);
        // Whatever ran before: the hook is told of.
        (0..TABLES).for_each(|t| s.fill(t, 0));
        s
    }

    fn look(&self) {
        large_move::tests::begin_look(self.range.0, self.range.1);
    }

    fn table(&self, t: u64) -> u64 {
        arena() + t * 0x1000
    }

    /// A slot holds a view of the range, or (`None`) one of nothing watched.
    fn record(&self, t: u64, slot: u64, inside: Option<u64>) {
        let host = inside.map_or(OTHER + slot * 0x1000, |at| self.range.0 + at * 256);
        crate::descriptor::test_record(self.table(t) + slot * 32, View::Constant(host, 256));
    }

    /// The title fills the table: slot `s` is inside the range where bit `s` of `inside` is set.
    fn fill(&self, t: u64, inside: u64) {
        for s in 0..SLOTS {
            self.record(t, s, (inside >> s & 1 == 1).then_some(t * SLOTS + s));
        }
        table_fill::note_count(self.table(t), SLOTS);
    }

    fn stamp(&self, t: u64, size: u32, address: u32) {
        for s in 0..SLOTS {
            // SAFETY: the arena is this test's (they run one after another).
            unsafe { ((self.table(t) + s * 32 + 12) as *mut [u32; 3]).write_unaligned([size, address + s as u32 * 256, 0]) };
        }
    }

    fn set(&self, root: u32, t: u64) {
        roots::set_for(self.list, true, root, self.table(t), true);
    }

    fn flush(&self) {
        roots::flush_if_dirty(self.list, true);
    }

    fn slot(&self, t: u64, s: u64) -> u64 {
        // SAFETY: as in `stamp`.
        unsafe { ((self.table(t) + s * 32 + 16) as *const u64).read_unaligned() }
    }

    /// The range moves, and the list is issued.
    fn issue(&self) {
        *large_move::stand_in::SHADOW.lock() = Some((self.range, 8, SHADOW));
        crate::resource::devmem_publish(self.range.0, self.range.1, 8, SHADOW, 0);
        drop(roots::stamp_trace::before_submit(&roots::carry::of(&[self.list]), |_, _| false));
    }
}

/// Whether a flush makes samples, those of the flushes before set aside.
fn samples(s: &Scene) -> usize {
    let kept = std::mem::take(&mut *roots::stamp_trace::PENDING.lock());
    s.flush();
    let n = roots::stamp_trace::PENDING.lock().values().map(Vec::len).sum();
    let mut all = roots::stamp_trace::PENDING.lock();
    for (k, v) in kept {
        all.entry(k).or_default().extend(v);
    }
    n
}

#[test]
fn a_table_is_looked_at_again_only_for_a_reason() {
    let _serial = crate::test_serial::lock();
    let s = Scene::new(0x5e10);
    s.fill(0, 0b101);
    s.set(1, 0);
    s.stamp(0, 256, 0x1234_0000);
    assert_eq!(samples(&s), 2, "the first flush");
    assert_eq!(samples(&s), 0, "the table is known");
    roots::set_for(s.list, true, 2, s.table(1), false);
    assert_eq!(samples(&s), 0, "a new slice names the table of the old one");

    table_fill::note_count(s.table(0), SLOTS);
    assert_eq!(samples(&s), 2, "filled again");
    assert_eq!(samples(&s), 0);
    table_cache::bump_range(s.table(0) + 32, s.table(0) + 64);
    assert_eq!(samples(&s), 2, "a descriptor was written");
    table_cache::bump_range(s.table(2), s.table(2) + 32);
    assert_eq!(samples(&s), 0, "in another table");
    table_cache::bump_generation();
    assert_eq!(samples(&s), 2, "an import went");
    assert_eq!(samples(&s), 0);
    counters::sighted(0x6200_0000, 64, 3_600_000);
    assert_eq!(samples(&s), 2, "another range is watched");
    assert_eq!(samples(&s), 0);

    roots::reset_list(s.list);
    s.set(1, 0);
    s.stamp(0, 256, 0x1234_0000);
    assert_eq!(samples(&s), 2, "another recording");
}

#[test]
fn a_slot_without_a_stamp_keeps_its_table_open() {
    let _serial = crate::test_serial::lock();
    let s = Scene::new(0x5e20);
    s.fill(0, 0b1);
    s.set(1, 0);
    s.stamp(0, 0, 0);
    assert_eq!((samples(&s), samples(&s)), (0, 0));
    s.stamp(0, 256, 0x1234_0000);
    assert_eq!(samples(&s), 1, "stamped since, nothing told");
    // Without a watched record a missing stamp holds nothing up.
    s.fill(1, 0);
    s.set(1, 1);
    s.stamp(1, 0, 0);
    s.flush();
    s.fill(1, 0b1);
    s.stamp(1, 256, 0x1234_0000);
    assert_eq!(samples(&s), 1);
}

#[test]
fn a_slot_stamped_again_by_another_list_is_repaired_from_what_it_holds() {
    let _serial = crate::test_serial::lock();
    let s = Scene::new(0x5e30);
    s.fill(0, 0b10);
    s.set(1, 0);
    s.stamp(0, 256, 0x1234_0000);
    s.flush();
    s.stamp(0, 256, 0x4321_0000);
    s.issue();
    assert_eq!(s.slot(0, 1), SHADOW + 256);
    assert_eq!(s.slot(0, 0), 0x4321_0000, "not in the range");
}

/// Lists with tables set, filled, written, stamped again and flushed in any order: at the issue every slot of a table that was bound at a
/// flush after its last change shows the shadow, where it names the range, and nothing else is touched.
#[test]
fn any_recording_is_repaired_whole() {
    let _serial = crate::test_serial::lock();
    let s = Scene::new(0x5e40);
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 20) % n
    };
    let (mut repaired, mut quiet) = (0, 0);
    for round in 0..400 {
        s.look();
        roots::reset_list(s.list);
        let mut inside = [0u64; TABLES as usize];
        let mut bound = [None; 3];
        let mut seen = [false; TABLES as usize];
        for t in 0..TABLES {
            inside[t as usize] = next(256);
            s.fill(t, inside[t as usize]);
        }
        for _ in 0..4 + next(24) {
            let t = next(TABLES);
            match next(8) {
                0..3 => {
                    let r = next(3);
                    s.set(1 + r as u32, t);
                    bound[r as usize] = Some(t);
                }
                3 => {
                    inside[t as usize] = next(256);
                    s.fill(t, inside[t as usize]);
                    seen[t as usize] = false;
                }
                4 => {
                    let slot = next(SLOTS);
                    inside[t as usize] ^= 1 << slot;
                    s.record(t, slot, (inside[t as usize] >> slot & 1 == 1).then_some(t * SLOTS + slot));
                    table_cache::bump_range(s.table(t) + slot * 32, s.table(t) + slot * 32 + 32);
                    seen[t as usize] = false;
                }
                _ => {
                    // The hook's own stamps have no import to name here: the test's stand for them.
                    let to = 0x1000_0000 + next(16) as u32 * 0x10_0000;
                    (0..TABLES).for_each(|t| s.stamp(t, 256, to));
                    let n = samples(&s);
                    quiet += usize::from(n == 0);
                    bound.iter().flatten().for_each(|&t| seen[t as usize] = true);
                }
            }
        }
        (0..TABLES).for_each(|t| s.stamp(t, 256, 0x2000_0000));
        s.issue();
        for t in 0..TABLES {
            for slot in 0..SLOTS {
                let (got, named) = (s.slot(t, slot), inside[t as usize] >> slot & 1 == 1);
                let old = 0x2000_0000 + slot * 256;
                if seen[t as usize] && named {
                    assert_eq!(got, SHADOW + (t * SLOTS + slot) * 256, "round {round}, table {t}, slot {slot}");
                    repaired += 1;
                } else if !named {
                    assert_eq!(got, old, "round {round}, table {t}, slot {slot}");
                }
            }
        }
        *large_move::stand_in::SHADOW.lock() = None;
    }
    assert!(repaired > 1_000 && quiet > 100, "{repaired} repaired, {quiet} flushes without a look");
}
