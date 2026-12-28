//! The yield rule on the real registry, the bytes against a reference model, and the readback of an open page on a real mapping.

use super::*;
use crate::phys::vram_tiles::seam_model::SeamPage;
use victory_devmem::GRANULE;

const KEY: PageKey = (1, 7);

fn va(key: PageKey) -> u64 {
    0x10_0000_0000 + key.1 * GRANULE
}

/// A registry with the seam tiles `keys`, trapped, as `cover_view` and a promotion leave them.
fn registry(keys: &[PageKey]) -> TileRegistry<()> {
    let mut reg = TileRegistry::default();
    for &k in keys {
        promote(&mut reg, k);
    }
    reg
}

fn promote(reg: &mut TileRegistry<()>, k: PageKey) {
    reg.mark_seam(k);
    reg.insert_tile(k, (), &[va(k)], true);
}

/// The fault path for one trapped access: `true` = the tile went home, as `demote_entry` sends it.
fn fault(book: &mut Book, reg: &mut TileRegistry<()>, k: PageKey, now: u64) -> bool {
    if !trapped_in(book, reg, k, now, BURST) {
        return false;
    }
    assert!(reg.demote_page_cooldown(k, now, 30, 1000, false).is_some());
    demoted_in(book, reg, k, now);
    true
}

/// `(faults, faults before the first yield, frames as a tile)` of a page a fault hits every `every` frames; its view asks for it each frame.
fn storm(every: u64, frames: u64) -> (u64, Option<u64>, u64) {
    let (mut book, mut reg) = (Book::new(), registry(&[KEY]));
    let (mut faults, mut first, mut resident) = (0, None, 0);
    for now in 1..=frames {
        if reg.get(KEY).is_none() && book.held_until(KEY, now).is_none() {
            promote(&mut reg, KEY);
        }
        if reg.get(KEY).is_some() {
            resident += 1;
            if now % every == 0 {
                faults += 1;
                if fault(&mut book, &mut reg, KEY, now) {
                    first.get_or_insert(faults);
                }
            }
        }
    }
    (faults, first, resident)
}

#[test]
fn a_hot_page_yields_in_under_ten_faults_and_its_retries_stay_few() {
    // A fault a frame, and the mean of r200-seam-fast (75 faults a page in some 1,100 frames: one in 15), which 30-frame windows never saw.
    for (every, frames) in [(1, 1100), (15, 1100), (1, 20_000), (15, 20_000), (60, 20_000)] {
        let (faults, first, _) = storm(every, frames);
        assert!(first.is_some_and(|f| f < 10), "every {every}: first yield after {first:?}");
        assert!(faults * 2 < frames / every, "every {every}: {faults} faults of {}", frames / every);
        if frames == 1100 {
            assert!(faults <= 28, "every {every}: {faults} faults");
        }
        eprintln!("a fault in {every} frames for {frames}: {} -> {faults}, first yield after {first:?}", frames / every);
    }
    let mut old = crate::phys::vram_tiles::seam_model::SeamBudget::new();
    assert!((15..1100).step_by(15).all(|now| !old.record_trapped_write(KEY, now, BURST)), "the 30-frame window does not see this storm");
}

#[test]
fn a_cold_page_stays_a_tile_for_good() {
    for every in [LEAK, 300, 5000] {
        let (faults, first, resident) = storm(every, 200_000);
        assert_eq!((faults, first, resident), (200_000 / every, None, 200_000));
    }
}

#[test]
fn only_the_hot_page_goes_home_and_it_stays_there_until_its_hold_ends() {
    let cold: Vec<PageKey> = (100..164).map(|p| (1, p)).collect();
    let mut keys = cold.clone();
    keys.push(KEY);
    let (mut book, mut reg) = (Book::new(), registry(&keys));
    let mut home = None;
    for now in 1..=400 {
        if home.is_none() && fault(&mut book, &mut reg, KEY, now) {
            home = Some(now);
        }
        if now % 100 == 0 {
            for &k in &cold {
                assert!(!fault(&mut book, &mut reg, k, now));
            }
        }
    }
    let home = home.unwrap();
    let until = home + HOLD;
    assert_eq!(book.held_until(KEY, home), Some(until));
    assert!(reg.get(KEY).is_none() && !reg.is_seam(KEY));
    // Neither a seam mark nor an ordinary promotion takes it back before (30 frames is the cooldown the fault alone gives).
    assert!(book.held_until(KEY, until - 1).is_some() && reg.is_host_or_cooling(KEY, until - 1) && reg.is_cpu_hostile(KEY, until - 1));
    assert!(book.held_until(KEY, until).is_none() && !reg.is_host_or_cooling(KEY, until));
    assert!(cold.iter().all(|&k| reg.get(k).is_some() && reg.is_seam(k)));
}

#[test]
fn holds_double_up_to_a_limit_and_a_long_quiet_time_forgives() {
    let mut book = Book::new();
    let mut yields = |mut now: u64| loop {
        if let Some(until) = book.charge(KEY, now, BURST) {
            return (until, until - now);
        }
        now += 1;
    };
    let mut at = 0;
    for want in [240, 480, 960, 1920, 3840, 3840] {
        let (until, hold) = yields(at);
        assert_eq!(hold, want);
        at = until;
    }
    assert_eq!(yields(at + 4 * HOLD_MOST).1, HOLD);
}

#[test]
fn a_thread_that_waited_for_the_gate_does_not_reopen_a_page_that_yielded() {
    let (mut book, mut reg) = (Book::new(), registry(&[KEY]));
    while !trapped_in(&mut book, &mut reg, KEY, 5, BURST) {}
    assert!(!reg.is_seam(KEY));
    let until = book.held_until(KEY, 5);
    assert!(trapped_in(&mut book, &mut reg, KEY, 6, BURST));
    assert_eq!(book.held_until(KEY, 6), until, "no second charge");
}

/// One page: the CPU owns `[0, SPLIT)`, a GPU view the rest. `logical` is what every reader must see.
struct Model {
    logical: Vec<u8>,
    host: Vec<u8>,
    /// `None` = the page is at home and the GPU uses the host bytes.
    vram: Option<Vec<u8>>,
    seam: SeamPage,
    /// What the CPU may do without a fault.
    read: bool,
    write: bool,
}
const SIZE: usize = 256;
const SPLIT: usize = 100;

impl Model {
    fn snapshot(&mut self) {
        let v = self.vram.as_ref().unwrap();
        self.host = self.seam.merge_readback(v, &self.host).unwrap_or_else(|| v.clone());
        (self.read, self.write) = (true, false);
    }
    /// The demotion's readback; the page is closed first.
    fn go_home(&mut self) {
        self.snapshot();
        self.seam = SeamPage::default();
        self.vram = None;
        (self.read, self.write) = (true, true);
    }
    fn flush(&mut self) {
        if let Some(v) = self.vram.as_mut() {
            for (a, b) in self.seam.deltas(&self.host) {
                v[a..b].copy_from_slice(&self.host[a..b]);
            }
            self.seam.synced();
            (self.read, self.write) = (false, false);
        }
    }
}

#[test]
fn every_reader_sees_the_latest_write_through_yields_holds_and_promotions() {
    let mut total = (0, 0, 0);
    for seed in 1..=60u64 {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut rnd = move |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        let (mut book, mut reg) = (Book::new(), registry(&[KEY]));
        let init: Vec<u8> = (0..SIZE).map(|_| rnd(256) as u8).collect();
        let mut m = Model { logical: init.clone(), host: init.clone(), vram: Some(init), seam: SeamPage::default(), read: false, write: false };
        let busy = 1 + rnd(6);
        for now in 1..=3000u64 {
            // The view asks for its page again.
            if m.vram.is_none() && book.held_until(KEY, now).is_none() && rnd(4) == 0 {
                promote(&mut reg, KEY);
                (m.vram, m.read, m.write) = (Some(m.host.clone()), false, false);
                total.1 += 1;
            }
            for _ in 0..rnd(busy) {
                let write = rnd(2) == 0;
                let (a, b) = if write { let a = rnd(SPLIT); (a, a + 1 + rnd(SPLIT - a)) } else { let a = rnd(SIZE); (a, a + 1 + rnd(SIZE - a)) };
                if m.vram.is_some() && !m.read {
                    if fault(&mut book, &mut reg, KEY, now) {
                        m.go_home();
                        total.0 += 1;
                    } else {
                        m.snapshot();
                    }
                }
                if write && !m.write {
                    m.seam.begin_write(&m.host);
                    m.write = true;
                }
                if write {
                    for i in a..b {
                        let v = rnd(256) as u8;
                        (m.host[i], m.logical[i]) = (v, v);
                    }
                } else {
                    assert_eq!(m.host[a..b], m.logical[a..b], "seed {seed} frame {now}: CPU read {a}..{b}");
                }
            }
            // A mixed view over the page sends it home while it may be open and dirty.
            if m.vram.is_some() && rnd(200) == 0 {
                assert!(reg.demote_page_hold(KEY, now + 5).is_some());
                reg.unmark_seam(KEY);
                m.go_home();
                total.2 += 1;
            }
            m.flush();
            let gpu = m.vram.as_mut().unwrap_or(&mut m.host);
            assert_eq!(*gpu, m.logical, "seed {seed} frame {now}: GPU read");
            let a = SPLIT + rnd(SIZE - SPLIT);
            for i in a..a + 1 + rnd(SIZE - a) {
                let v = rnd(256) as u8;
                (gpu[i], m.logical[i]) = (v, v);
            }
        }
    }
    assert!(total.0 > 60 && total.1 > 60 && total.2 > 60, "yields, promotions, view demotions: {total:?}");
}

/// A store that comes after the merge read the host bytes and before the merged page is written over them.
#[cfg(target_os = "linux")]
#[test]
fn a_store_during_the_readback_of_an_open_page_is_not_lost() {
    use super::super::{DIRTY, REG, SEAMS, TileState, close_for_merge};
    use crate::phys::{PhysRun, backing_io, vram_ready::Ready};
    use std::sync::Arc;
    const G: usize = GRANULE as usize;
    // SAFETY: our own memfds and one aligned shared mapping, for the life of the test process.
    let (base, fd, side) = unsafe {
        let fd = libc::memfd_create(c"seam-merge".as_ptr(), libc::MFD_CLOEXEC);
        let side = libc::memfd_create(c"seam-side".as_ptr(), libc::MFD_CLOEXEC);
        assert!(fd >= 0 && side >= 0 && libc::ftruncate(fd, G as i64) == 0);
        let r = libc::mmap(std::ptr::null_mut(), 2 * G, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
        let base = (r as u64).next_multiple_of(GRANULE);
        let rw = libc::PROT_READ | libc::PROT_WRITE;
        assert_eq!(libc::mmap(base as *mut _, G, rw, libc::MAP_SHARED | libc::MAP_FIXED, fd, 0) as u64, base);
        (base, fd, side)
    };
    // One CPU store of a byte through the title's view; `false` = it faulted.
    let store = |off: u64, v: u8| unsafe {
        assert_eq!(libc::pwrite(side, (&raw const v).cast(), 1, 0), 1);
        libc::pread(side, (base + off) as *mut _, 1, 0) == 1
    };
    let host = || backing_io::read_with(fd, 0, GRANULE, |b| b.to_vec()).unwrap();
    let run = PhysRun { va: base, offset: 0, len: GRANULE, backing: 9, fd, size: GRANULE, keep: Arc::new(()) };
    let ready = Ready::pending();
    ready.set(true);
    let tile = Arc::new(TileState {
        slot: victory_vulkan::sparse_window::slabs::TileSlot {
            slab_id: 0, slot_idx: 0, memory: Default::default(), memory_type: 0, memory_offset: 0, buffer: Default::default(),
        },
        keep: Arc::downgrade(&run.keep),
        fd: crate::devmem::backing::Held::of(&run).unwrap(),
        ready, dead: false.into(), gpu_writable: true.into(), wrote: false.into(), upload_failed: false.into(), punched: false.into(),
        gate: Mutex::new(()), snapshot_started: true.into(), guest_snapshots: 0.into(), born: [0; 2], born_frame: 0,
    });
    let key = (9, 0);
    REG.lock().insert_tile(key, tile.clone(), &[base], false);
    let mut vram = vec![0u8; G];
    vram[G - 1] = 77; // the GPU's byte
    for closes in [false, true] {
        SEAMS.lock().entry(key).or_default().begin_write(&host());
        DIRTY.store(1, Relaxed);
        assert!(store(10, 1 + u8::from(closes)));
        if closes {
            close_for_merge(key, &tile);
        }
        let merged = super::super::merge_readback(key, &tile, &vram).expect("a delta");
        let closed = closes || enabled();
        let landed = store(20, 5 + u8::from(closed));
        assert_eq!(landed, !closed, "the closed page faults the store, which then waits for the gate");
        assert!(backing_io::write(fd, 0, &merged));
        crate::phys::vram_host::open_pages(&[(base, GRANULE)]).unwrap();
        if !landed {
            assert!(store(20, 6), "the store runs again once the demotion opened the page");
        }
        let h = host();
        assert_eq!((h[10], h[G - 1]), (1 + u8::from(closes), 77));
        assert_eq!(h[20], if closed { 6 } else { 0 }, "without the close the store is overwritten");
        SEAMS.lock().remove(&key);
    }
}

#[test]
fn v2_switch_defaults_on_and_honors_opt_out() {
    for off in [Some("0"), Some(" 0 "), Some("false"), Some("FALSE"), Some("off"), Some("OFF")] {
        assert!(!parse_v2(off), "{off:?}");
    }
    for on in [None, Some(""), Some("1"), Some(" 1 "), Some("on"), Some("ON"), Some("true"), Some("True")] {
        assert!(parse_v2(on), "{on:?}");
    }
}

#[test]
fn v2_yields_on_second_trapped_access_and_keeps_cold_pages_resident() {
    let (mut book, mut reg) = (Book::new(), registry(&[KEY]));
    // First trapped access is allowed so a one-off write keeps its seam tile.
    assert!(!trapped_with(&mut book, &mut reg, KEY, 10, V2_POLICY));
    assert!(reg.is_seam(KEY));
    // Second trapped access inside V2_LEAK yields immediately before another GPU wait.
    assert!(trapped_with(&mut book, &mut reg, KEY, 20, V2_POLICY));
    assert!(!reg.is_seam(KEY));
    assert_eq!(book.held_until(KEY, 20), Some(20 + V2_HOLD));
    assert!(reg.demote_page_cooldown(KEY, 20, 30, 1000, false).is_some());
    demoted_in(&book, &mut reg, KEY, 20);
    assert!(reg.is_host_or_cooling(KEY, 20 + V2_HOLD - 1) && reg.is_cpu_hostile(KEY, 20 + V2_HOLD - 1));
    assert!(!reg.is_host_or_cooling(KEY, 20 + V2_HOLD));

    // A cold page touched once every V2_LEAK frames stays a seam tile forever.
    let cold = (1, 99);
    promote(&mut reg, cold);
    let mut cold_book = Book::new();
    for i in 0..20u64 {
        assert!(!trapped_with(&mut cold_book, &mut reg, cold, i * V2_LEAK, V2_POLICY), "step {i}");
        assert!(reg.is_seam(cold));
    }
}

#[test]
fn v2_holds_escalate_4x_and_stale_yield_unmarks_immediately() {
    let mut book = Book::new();
    let mut at = 0u64;
    for want in [600u64, 2400, 9600, 9600] {
        let until = book.yield_now(KEY, at, V2_POLICY);
        assert_eq!(until - at, want);
        at = until;
    }
    assert_eq!(book.yield_now(KEY, at + 4 * V2_HOLD_MOST, V2_POLICY) - (at + 4 * V2_HOLD_MOST), V2_HOLD);

    let (mut book2, mut reg) = (Book::new(), registry(&[KEY]));
    assert!(yield_now_in(&mut book2, &mut reg, KEY, 100, V2_POLICY));
    assert!(!reg.is_seam(KEY));
    assert_eq!(book2.held_until(KEY, 100), Some(100 + V2_HOLD));
    // A second thread arriving after yield sees the mark gone and does not extend the hold.
    assert!(yield_now_in(&mut book2, &mut reg, KEY, 105, V2_POLICY));
    assert_eq!(book2.held_until(KEY, 105), Some(100 + V2_HOLD));
}
