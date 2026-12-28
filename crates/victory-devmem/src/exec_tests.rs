use std::cell::RefCell;
use std::collections::BTreeSet;

use super::*;
use crate::policy::Policy;

const BASE: u64 = 0x1_0000_0000;
const ALIAS: u64 = 0x9_0000_0000;
const HEAP: u64 = 8 * GRANULE;

#[derive(Default)]
struct World {
    /// Title pages, indexed from BASE.
    pages: Vec<u8>,
    vram: Vec<Vec<u8>>,
    protected: BTreeSet<(u64, u64)>,
    log: Vec<String>,
    fail_upload: bool,
    published: BTreeSet<u64>,
    /// The slot each published granule names (heap, offset).
    slot_of: std::collections::BTreeMap<u64, (u32, u64)>,
    issued: u64,
    epoch: u64,
    /// Start epochs of lists recorded and not reset yet.
    open_lists: Vec<u64>,
    /// The GPU has finished every submission up to this value.
    done: u64,
}

struct Mock(RefCell<World>);

impl Mock {
    fn new(granules: u64) -> Mock {
        let w = World {
            pages: (0..granules * GRANULE).map(|i| (i % 251) as u8).collect(),
            done: u64::MAX,
            ..World::default()
        };
        Mock(RefCell::new(w))
    }
    fn log(&self) -> Vec<String> {
        self.0.borrow().log.clone()
    }
}

impl Host for Mock {
    fn views(&self, va: u64, len: u64) -> Vec<(u64, u64)> {
        vec![(va, len), (va - BASE + ALIAS, len)]
    }
    fn protect_none(&self, r: &[(u64, u64)]) -> Result<(), String> {
        let mut w = self.0.borrow_mut();
        w.log.push("protect".into());
        for &(a, l) in r {
            w.protected.extend((a..a + l).step_by(GRANULE as usize).map(|g| (g, GRANULE)));
        }
        Ok(())
    }
    fn unprotect(&self, r: &[(u64, u64)]) -> Result<(), String> {
        let mut w = self.0.borrow_mut();
        w.log.push("unprotect".into());
        for &(a, l) in r {
            for g in (a..a + l).step_by(GRANULE as usize) {
                w.protected.remove(&(g, GRANULE));
            }
        }
        Ok(())
    }
    fn upload(&self, va: u64, len: u64, s: Slot) -> Result<(), String> {
        let mut w = self.0.borrow_mut();
        w.log.push("upload".into());
        if w.fail_upload {
            return Err("boom".into());
        }
        while w.vram.len() <= s.heap as usize {
            w.vram.push(vec![0; HEAP as usize]);
        }
        let src = w.pages[(va - BASE) as usize..(va - BASE + len) as usize].to_vec();
        w.vram[s.heap as usize][s.offset as usize..(s.offset + len) as usize].copy_from_slice(&src);
        Ok(())
    }
    fn readback(&self, s: Slot, va: u64, len: u64) -> Result<(), String> {
        let mut w = self.0.borrow_mut();
        w.log.push("readback".into());
        let src = w.vram[s.heap as usize][s.offset as usize..(s.offset + len) as usize].to_vec();
        w.pages[(va - BASE) as usize..(va - BASE + len) as usize].copy_from_slice(&src);
        Ok(())
    }
    fn publish(&self, va: u64, len: u64, s: Slot) {
        let mut w = self.0.borrow_mut();
        w.log.push("publish".into());
        for g in (va..va + len).step_by(GRANULE as usize) {
            w.published.insert(g);
            w.slot_of.insert(g, (s.heap, s.offset + (g - va)));
        }
    }
    fn retract(&self, va: u64, len: u64, may_wait: bool) {
        let mut w = self.0.borrow_mut();
        w.log.push(if may_wait { "retract" } else { "retract-nowait" }.into());
        for g in (va..va + len).step_by(GRANULE as usize) {
            w.published.remove(&g);
        }
    }
    fn mark(&self) -> Mark {
        let mut w = self.0.borrow_mut();
        w.issued += 1;
        w.epoch += 1;
        Mark { lanes: [w.issued, 0], epoch: w.epoch, drained: false }
    }
    fn wait(&self, _: Mark) {
        self.0.borrow_mut().log.push("wait".into());
    }
    fn reached(&self, m: &mut Mark) -> bool {
        let w = self.0.borrow();
        if !m.drained {
            if w.open_lists.iter().any(|&e| e < m.epoch) {
                return false;
            }
            m.drained = true;
            m.lanes[0] = m.lanes[0].max(w.issued);
        }
        m.lanes[0] <= w.done
    }
}

fn exec(granules: u64, max_demotions: u32, storm: u32) -> Executor<Mock> {
    let p = Policy { budget: 4 * HEAP, max_demotions, ..Policy::default() };
    Executor::new(Mock::new(granules), &p, HEAP, storm)
}

fn gpu_writes(e: &Executor<Mock>, va: u64, byte: u8) {
    let (slot, _) = e.arena_lookup(va).expect("placed");
    let mut w = e.host().0.borrow_mut();
    w.vram[slot.heap as usize][slot.offset as usize] = byte;
}

#[test]
fn promote_protects_every_view_before_the_copy_and_publishes_after() {
    let mut e = exec(8, 2, 100);
    let moved = e.run_plan(std::slice::from_ref(&(BASE..BASE + 4 * GRANULE)));
    assert_eq!(moved, 4 * GRANULE);
    assert_eq!(e.host().log(), ["protect", "upload", "publish", "publish"], "the range, then its alias");
    let w = e.host().0.borrow();
    assert_eq!(w.protected.len(), 8, "four granules, the range and its alias");
    assert_eq!(&w.vram[0][..16], &w.pages[..16]);
    drop(w);
    assert_eq!(e.resident_granules(), 4);
    assert_eq!(e.stats.upload_bytes, 4 * GRANULE);
}

#[test]
fn a_touch_brings_the_gpu_written_bytes_home_before_the_cpu_resumes() {
    let mut e = exec(8, 2, 100);
    e.run_plan(std::slice::from_ref(&(BASE..BASE + 4 * GRANULE)));
    gpu_writes(&e, BASE + GRANULE, 0xEE);
    e.host().0.borrow_mut().log.clear();
    assert!(e.on_fault(BASE + GRANULE + 100, false));
    assert_eq!(e.host().log(), ["retract", "retract", "wait", "readback", "unprotect"], "every view is retracted first");
    let w = e.host().0.borrow();
    assert_eq!(w.pages[GRANULE as usize], 0xEE, "the CPU sees what the GPU wrote");
    assert!(!w.published.contains(&(BASE + GRANULE)) && w.published.contains(&BASE));
    drop(w);
    assert_eq!(e.resident_granules(), 3);
    assert_eq!(e.quarantined(), 1, "the slot is not reusable until the GPU is waited for");
    e.tick();
    assert_eq!(e.quarantined(), 0);
    assert!(e.on_fault(BASE + GRANULE + 8, false), "a second thread on the same granule retries");
    assert_eq!((e.stats.faults_served, e.stats.demoted_granules), (1, 1));
}

#[test]
fn a_fault_outside_the_placed_ranges_is_a_real_fault() {
    let mut e = exec(8, 2, 100);
    e.run_plan(std::slice::from_ref(&(BASE..BASE + 2 * GRANULE)));
    assert!(!e.on_fault(BASE + 5 * GRANULE, false));
    assert_eq!(e.stats.faults_foreign, 0, "a Host granule is simply not ours");
}

#[test]
fn a_granule_that_came_home_twice_is_never_placed_again() {
    let mut e = exec(8, 2, 100);
    for _ in 0..2 {
        assert!(e.run_plan(std::slice::from_ref(&(BASE..BASE + 4 * GRANULE))) > 0);
        assert!(e.on_fault(BASE, false));
        e.tick();
    }
    // granule 0 is pinned: the third plan moves the other three only
    let moved = e.run_plan(std::slice::from_ref(&(BASE..BASE + 4 * GRANULE)));
    assert_eq!(moved, 0, "1..4 are still resident, 0 is pinned");
    assert_eq!(e.state(BASE), State::Pinned);
}

#[test]
fn a_failed_upload_leaves_no_trace() {
    let mut e = exec(8, 2, 100);
    e.host().0.borrow_mut().fail_upload = true;
    assert_eq!(e.run_plan(std::slice::from_ref(&(BASE..BASE + 2 * GRANULE))), 0);
    assert_eq!(e.host().log(), ["protect", "upload", "unprotect"]);
    let w = e.host().0.borrow();
    assert!(w.protected.is_empty() && w.published.is_empty());
    drop(w);
    assert_eq!((e.placed_bytes(), e.resident_granules(), e.stats.promote_failed), (0, 0, 1));
    assert_eq!(e.state(BASE), State::Host);
}

#[test]
fn a_fault_storm_trips_the_breaker_and_tick_evacuates_everything() {
    let mut e = exec(16, 5, 2);
    e.run_plan(std::slice::from_ref(&(BASE..BASE + 8 * GRANULE)));
    e.new_frame(1);
    gpu_writes(&e, BASE + 7 * GRANULE, 0x77);
    for g in 0..3 {
        assert!(e.on_fault(BASE + g * GRANULE, false));
    }
    assert!(e.disabled());
    e.tick();
    assert_eq!(e.resident_granules(), 0);
    assert_eq!(e.host().0.borrow().pages[(7 * GRANULE) as usize], 0x77, "evacuation reads back too");
    assert_eq!(e.stats.evacuated, 5);
    assert_eq!(e.run_plan(std::slice::from_ref(&(BASE..BASE + GRANULE))), 0, "off for the run");
}

#[test]
fn the_budget_bounds_what_is_placed() {
    let p = Policy { budget: HEAP, ..Policy::default() };
    let mut e = Executor::new(Mock::new(32), &p, HEAP, 100);
    let moved = e.run_plan(std::slice::from_ref(&(BASE..BASE + 32 * GRANULE)));
    assert_eq!(moved, HEAP, "one heap is the whole budget");
    assert_eq!(e.placed_bytes(), HEAP);
}

#[test]
fn a_remap_brings_only_the_remapped_granules_home() {
    let mut e = exec(8, 2, 100);
    e.run_plan(std::slice::from_ref(&(BASE..BASE + 6 * GRANULE)));
    gpu_writes(&e, BASE + 2 * GRANULE, 0x42);
    let n = e.evacuate_range(BASE + 2 * GRANULE + 10, BASE + 4 * GRANULE);
    assert_eq!(n, 2);
    assert_eq!(e.host().0.borrow().pages[(2 * GRANULE) as usize], 0x42);
    assert_eq!(e.resident_granules(), 4);
    assert_eq!(e.state(BASE + 2 * GRANULE), State::Host, "a remap is not the title's fault: no demotion counted");
    assert_eq!(e.stats.demoted_granules, 0);
}

#[test]
fn demotions_are_reported_to_the_ledger_once() {
    let mut e = exec(8, 2, 100);
    e.run_plan(std::slice::from_ref(&(BASE..BASE + 4 * GRANULE)));
    e.on_fault(BASE + GRANULE, false);
    e.on_fault(BASE + 3 * GRANULE, false);
    assert_eq!(e.take_demoted(), vec![BASE / GRANULE + 1, BASE / GRANULE + 3]);
    assert!(e.take_demoted().is_empty());
}

#[test]
fn a_slot_stays_quarantined_until_the_gpu_passes_the_mark_taken_at_its_retract() {
    let mut e = exec(8, 2, 100);
    e.run_plan(std::slice::from_ref(&(BASE..BASE + 2 * GRANULE)));
    e.host().0.borrow_mut().done = 0; // nothing has finished
    assert!(e.on_fault(BASE + 5, false));
    assert_eq!(e.quarantined(), 1);
    e.tick();
    assert_eq!(e.quarantined(), 1, "the GPU has not reached the mark: tick must not block or free");
    e.host().0.borrow_mut().done = u64::MAX;
    e.tick();
    assert_eq!(e.quarantined(), 0);
}

#[test]
fn a_fault_from_a_thread_holding_the_table_lock_never_waits_for_it() {
    let mut e = exec(8, 2, 100);
    e.run_plan(std::slice::from_ref(&(BASE..BASE + 2 * GRANULE)));
    e.host().0.borrow_mut().log.clear();
    assert!(e.on_fault(BASE + 7, true));
    assert_eq!(e.host().log(), ["retract-nowait", "retract-nowait", "wait", "readback", "unprotect"]);
    assert_eq!(e.stats.faults_held, 1);
    // The bytes are home even though the table change may still be deferred.
    assert_eq!(e.state(BASE), State::Host);
}

#[test]
fn a_list_recorded_before_a_retract_and_submitted_after_it_keeps_the_slot_until_it_is_gone_and_done() {
    let mut e = exec(8, 2, 100);
    e.run_plan(std::slice::from_ref(&(BASE..BASE + 2 * GRANULE)));
    // A list begins recording (epoch 0) and stamps the VRAM address.
    e.host().0.borrow_mut().open_lists.push(0);
    // The granule comes home; the GPU has finished everything issued so far.
    assert!(e.on_fault(BASE + 1, false));
    assert_eq!(e.quarantined(), 1);
    e.tick();
    assert_eq!(e.quarantined(), 1, "the old list is still alive: its submission may name the slot");
    // The list is submitted later (a value beyond the mark) and the title resets it.
    {
        let mut w = e.host().0.borrow_mut();
        w.open_lists.clear();
        w.issued += 5; // its submission
        w.done = 0; // not finished
    }
    e.tick();
    assert_eq!(e.quarantined(), 1, "drained, but the submission has not completed");
    e.host().0.borrow_mut().done = u64::MAX;
    e.tick();
    assert_eq!(e.quarantined(), 0);
}

#[test]
fn a_read_hot_buffer_is_placed_serves_the_gpu_and_comes_home_on_a_cpu_touch() {
    use crate::ledger::Ledger;
    use crate::policy::hot_candidates;
    let mut e = exec(8, 2, 100);
    let p = Policy { hot_heat16: 4 * 16, ..Policy::default() };
    let mut l = Ledger::default();
    for f in 1..=30 {
        l.note_read_heat(BASE, 2 * GRANULE, f, 6); // read 6x a frame
        l.note_read_heat(BASE + 4 * GRANULE, GRANULE, f, 1); // warm
    }
    assert!(!e.in_vram(BASE), "reads over PCIe until placed");
    let plan = hot_candidates(&l, &p, 31, u64::MAX, &|_| false);
    assert_eq!(plan, vec![BASE..BASE + 2 * GRANULE]);
    e.run_plan(&plan);
    assert!(e.in_vram(BASE) && e.in_vram(BASE + GRANULE) && !e.in_vram(BASE + 4 * GRANULE));
    // The title writes the buffer: the same bytes come home, the plan no longer offers it.
    assert!(e.on_fault(BASE + 10, false));
    assert!(!e.in_vram(BASE) && e.in_vram(BASE + GRANULE));
    for g in e.take_demoted() {
        l.note_cpu(g * GRANULE, 1, 31);
    }
    let again = hot_candidates(&l, &p, 32, u64::MAX, &|_| false);
    assert!(!again.iter().any(|r| r.start <= BASE && BASE < r.end), "the touched granule is not re-offered while the CPU is active");
}

#[test]
fn every_alias_is_published_to_the_same_vram_bytes() {
    let mut e = exec(8, 2, 100);
    e.run_plan(std::slice::from_ref(&(BASE..BASE + 3 * GRANULE)));
    let w = e.host().0.borrow();
    for i in 0..3 {
        let (g, a) = (BASE + i * GRANULE, ALIAS + i * GRANULE);
        assert!(w.published.contains(&a), "alias {i} published");
        assert_eq!(w.slot_of[&g], w.slot_of[&a], "alias {i} names the primary's VRAM bytes, not a copy");
    }
    drop(w);
    assert_eq!((e.stats.alias_windows, e.stats.alias_granules), (1, 3), "three consecutive aliases, one window");
    assert_eq!(e.resident_granules(), 3, "aliases are not granules of their own");
    assert_eq!(e.placed_bytes(), 3 * GRANULE, "one VRAM copy");
    assert!(e.in_vram(ALIAS + GRANULE), "an alias reports its primary's state");
}

#[test]
fn a_fault_on_an_alias_brings_the_primary_home_and_retracts_every_view() {
    let mut e = exec(8, 2, 100);
    e.run_plan(std::slice::from_ref(&(BASE..BASE + 2 * GRANULE)));
    gpu_writes(&e, BASE + GRANULE, 0xAB);
    e.host().0.borrow_mut().log.clear();
    assert!(e.on_fault(ALIAS + GRANULE + 4, false), "the alias is ours");
    let w = e.host().0.borrow();
    assert_eq!(w.pages[GRANULE as usize], 0xAB, "the CPU reading through the alias sees the GPU's write");
    assert!(!w.published.contains(&(BASE + GRANULE)) && !w.published.contains(&(ALIAS + GRANULE)));
    assert!(w.published.contains(&BASE) && w.published.contains(&ALIAS), "the other granule stays placed");
    assert!(!w.protected.contains(&(ALIAS + GRANULE, GRANULE)) && !w.protected.contains(&(BASE + GRANULE, GRANULE)));
    drop(w);
    assert_eq!(e.state(ALIAS + GRANULE), State::Host);
    assert!(!e.aliases().contains_key(&((ALIAS + GRANULE) / GRANULE)));
    assert_eq!(e.stats.demoted_granules, 1);
}

#[test]
fn a_plan_naming_an_alias_of_a_placed_granule_moves_nothing() {
    let mut e = exec(8, 2, 100);
    e.run_plan(std::slice::from_ref(&(BASE..BASE + 2 * GRANULE)));
    let before = e.placed_bytes();
    assert_eq!(e.run_plan(std::slice::from_ref(&(ALIAS..ALIAS + 2 * GRANULE))), 0, "a second copy of the same pages is never made");
    assert_eq!(e.placed_bytes(), before);
}

#[test]
fn a_remap_of_an_alias_range_brings_the_primary_home() {
    let mut e = exec(8, 2, 100);
    e.run_plan(std::slice::from_ref(&(BASE..BASE + 2 * GRANULE)));
    assert_eq!(e.evacuate_range(ALIAS, ALIAS + GRANULE), 1);
    assert_eq!(e.state(BASE), State::Host);
    assert!(e.in_vram(BASE + GRANULE));
}
