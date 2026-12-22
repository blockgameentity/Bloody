//! The in-flight rule, against the real retire list (`crate::remap`) and the real import map's edits: random
//! maps, moves, device windows ("promotions") and unmaps while submissions that read tagged records are in
//! flight.
//!
//! What must hold for a submission until it completes: every record it was given that was current when it was
//! submitted (the import map answered what the table did) still translates to memory that is alive, listed in
//! the guard, and holds that title address. (A record whose entry was already behind the map at submit is as a
//! stale device stamp: the old bytes until the retire list drains.)

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use victory_vulkan::title_pages::{GRANULE, TitleTable, table_for_test};

use super::super::{IMPORTS, overlay};
use super::*;
use crate::remap::Unlist;

const BASE: u64 = victory_shader::emit::TITLE_WINDOW_BASE + 0x3_0000_0000;
/// Title granules the test maps over.
const PAGES: u64 = 24;

/// One import's memory: the title range it was made for, its device address, and what the guard and the
/// allocator think of it.
struct Memory {
    title: std::ops::Range<u64>,
    device: u64,
    listed: AtomicBool,
    alive: AtomicBool,
}

/// What `crate::remap` holds for a retired import.
struct Owner(Arc<Memory>);

impl Unlist for Owner {
    fn unlist(&self) -> bool {
        self.0.listed.store(false, Ordering::SeqCst);
        true
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        self.0.alive.store(false, Ordering::SeqCst);
    }
}

/// A small deterministic generator (xorshift).
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

struct Submission {
    value: u64,
    /// `(stamped word, title address)` of the records that translated when it was submitted.
    reads: Vec<(u64, u64)>,
}

struct World {
    table: &'static TitleTable,
    /// Every memory ever made (never dropped, so a check can ask about a freed one).
    memories: Vec<Arc<Memory>>,
    /// The memories the import map names now, to be retired when it stops.
    current: Vec<Arc<Memory>>,
    next_device: u64,
    records: Vec<(u64, u64, u64)>,
    in_flight: std::collections::VecDeque<Submission>,
    issued: u64,
    completed: u64,
}

impl World {
    /// Retires every current memory no part of the import map names.
    fn retire_unnamed(&mut self) {
        let named: Vec<u64> = IMPORTS.read().iter().map(|(_, v)| v.0).collect();
        self.current.retain(|m| {
            let keep = named.contains(&m.device);
            if !keep {
                crate::remap::retire_unlisted(Owner(Arc::clone(m)), 0);
            }
            keep
        });
    }

    /// Maps `pages` granules at `page` to new memory (a map or a move). The buffer id is the device address,
    /// which is what `retire_unnamed` looks for.
    fn map(&mut self, page: u64, pages: u64) {
        let title = BASE + page * GRANULE..BASE + (page + pages) * GRANULE;
        let device = self.next_device;
        self.next_device += 64 * GRANULE;
        let m = Arc::new(Memory { title: title.clone(), device, listed: AtomicBool::new(true), alive: AtomicBool::new(true) });
        self.memories.push(Arc::clone(&m));
        self.current.push(m);
        overlay::insert::<()>(&mut IMPORTS.write(), None, title.start, title.end, (device, device, 0));
        self.retire_unnamed();
    }

    fn unmap(&mut self, page: u64, pages: u64) {
        overlay::remove(&mut IMPORTS.write(), BASE + page * GRANULE, BASE + (page + pages) * GRANULE);
        self.retire_unnamed();
    }

    /// Stamps a record for the view at title address `title`, as the stamp does: the device address the import
    /// map answers, then [`word`].
    fn stamp(&mut self, title: u64, len: u64) {
        let device = IMPORTS.read().get_key_value(&title).map(|(r, v)| v.1 + (title - r.start));
        let Some(device) = device else { return };
        let stamped = word(title, device, len);
        if stamped & TITLE_ADDR_TAG != 0 {
            self.records.push((stamped, title, len));
        }
    }

    /// The memory the address `device` lies in.
    fn memory_at(&self, device: u64) -> Option<&Arc<Memory>> {
        self.memories.iter().find(|m| (m.device..m.device + (m.title.end - m.title.start)).contains(&device))
    }

    /// The one memory `word` reads now, checked: alive, listed, and holding `title` there.
    fn read(&self, word: u64, title: u64) -> Result<(), String> {
        let device = self.table.translate(word);
        if device == 0 {
            return Err(format!("{title:#x}: no entry"));
        }
        let m = self.memory_at(device).ok_or_else(|| format!("{title:#x}: {device:#x} is nobody's"))?;
        if !m.alive.load(Ordering::SeqCst) || !m.listed.load(Ordering::SeqCst) {
            return Err(format!("{title:#x}: {device:#x} is freed or refused"));
        }
        if m.device + (title - m.title.start) != device {
            return Err(format!("{title:#x}: {device:#x} holds another address"));
        }
        Ok(())
    }

    fn submit(&mut self) {
        let reads = self
            .records
            .iter()
            .filter(|&&(word, title, _)| {
                let now = IMPORTS.read().get_key_value(&title).map(|(r, v)| v.1 + (title - r.start));
                now == Some(self.table.translate(word)) && self.read(word, title).is_ok()
            })
            .map(|&(word, title, _)| (word, title))
            .collect();
        self.issued += 1;
        crate::remap::note_issued(self.issued);
        self.in_flight.push_back(Submission { value: self.issued, reads });
    }

    fn check(&self) -> Result<(), String> {
        for s in &self.in_flight {
            for &(word, title) in &s.reads {
                self.read(word, title).map_err(|e| format!("submission {}: {e}", s.value))?;
            }
        }
        Ok(())
    }

    /// The GPU finishes up to `lag` submissions behind; the retire list is emptied as the submission path does
    /// it. `wait = false` takes the retirement wait out.
    fn complete(&mut self, lag: u64, wait: bool) {
        self.completed = self.completed.max(self.issued.saturating_sub(lag));
        while self.in_flight.front().is_some_and(|s| s.value <= self.completed) {
            self.in_flight.pop_front();
        }
        crate::remap::release_with_compute(if wait { self.completed } else { u64::MAX }, u64::MAX);
    }
}

fn run(seed: u64, wait: bool) -> Result<(u64, u64), String> {
    crate::remap::reset_for_test();
    let table = table_for_test(0x7900_0000);
    let table: &'static TitleTable = Box::leak(Box::new(table));
    set_test_table(Some(table));
    let mut w = World {
        table,
        memories: Vec::new(),
        current: Vec::new(),
        next_device: 0x5_0000_0000 + (seed << 32),
        records: Vec::new(),
        in_flight: Default::default(),
        issued: 0,
        completed: 0,
    };
    IMPORTS.write().remove(BASE..BASE + PAGES * GRANULE);
    let mut rng = Rng(seed * 2 + 1);
    let (mut checked, mut moved) = (0, 0);
    let result = (|| {
        for _ in 0..3000 {
            let page = rng.below(PAGES);
            let pages = 1 + rng.below((PAGES - page).min(6));
            match rng.below(12) {
                0 => {
                    w.map(page, pages);
                    moved += 1;
                }
                1 => w.unmap(page, pages),
                // A device window over part of the range, and back: the entry must follow or go.
                2 => {
                    w.map(page, pages);
                    window(BASE + page * GRANULE, pages * GRANULE, true);
                    w.stamp(BASE + page * GRANULE, 64);
                    window(BASE + page * GRANULE, pages * GRANULE, false);
                }
                3..=6 => w.stamp(BASE + page * GRANULE + 4 * rng.below(64), 1 + rng.below(pages * GRANULE)),
                _ => w.submit(),
            }
            if w.records.len() > 64 {
                w.records.drain(..32);
            }
            w.check()?;
            w.complete(rng.below(8), wait);
            w.check()?;
            checked += w.in_flight.iter().map(|s| s.reads.len() as u64).sum::<u64>();
        }
        Ok((checked, moved))
    })();
    set_test_table(None);
    IMPORTS.write().remove(BASE..BASE + PAGES * GRANULE);
    crate::remap::reset_for_test();
    result
}

#[test]
fn submissions_in_flight_read_live_memory_while_the_map_changes() {
    let _serial = crate::test_serial::lock();
    for seed in 1..9 {
        let (checked, moved) = run(seed, true).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        assert!(checked > 1000 && moved > 50, "seed {seed} tested nothing: {checked} reads, {moved} maps");
    }
}

#[test]
fn without_the_retirement_wait_the_same_run_breaks() {
    let _serial = crate::test_serial::lock();
    let broke = (1..9).filter(|&seed| run(seed, false).is_err()).count();
    assert_eq!(broke, 8, "the check does not see a missing wait");
}

#[test]
fn a_tagged_word_stands_for_its_translation_only() {
    let _serial = crate::test_serial::lock();
    let table: &'static TitleTable = Box::leak(Box::new(table_for_test(0x7900_0000)));
    set_test_table(Some(table));
    let stamped = table.publish(&(BASE..BASE + GRANULE), 0x6_0000_0000, BASE + 32, 16).expect("published");
    assert!(stands_for(stamped, 0x6_0000_0020));
    assert!(!stands_for(stamped, 0x6_0000_0040));
    assert!(!stands_for(0x6_0000_0020, 0x6_0000_0020), "an untagged word is compared as itself");
    set_test_table(None);
    assert!(!stands_for(stamped, 0x6_0000_0020), "no table: nothing is tagged");
}
