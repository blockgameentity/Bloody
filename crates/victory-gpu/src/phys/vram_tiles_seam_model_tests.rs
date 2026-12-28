//! Reference-model tests for the seam page rules: random CPU/GPU read/write sequences on one page with a
//! CPU-written neighbour and two adjacent GPU views; every reader must see the latest write.

use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Prot {
    None,
    Read,
    Rw,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn range(&mut self, lo: usize, hi: usize) -> (usize, usize) {
        let a = lo + self.below(hi - lo);
        let b = a + 1 + self.below((hi - a).min(24));
        (a, b)
    }
}

/// One seam page: CPU neighbour `[0, v1)`, GPU view A `[v1, v2)`, GPU view B `[v2, size)`.
struct Page {
    logical: Vec<u8>,
    vram: Vec<u8>,
    mem: Vec<u8>,
    seam: SeamPage,
    prot: Prot,
    gpu_writable: bool,
    v1: usize,
    v2: usize,
    stamp: u8,
    flushes: usize,
    faults: usize,
}

impl Page {
    fn new(size: usize, v1: usize, v2: usize, gpu_writable: bool, rng: &mut Rng) -> Page {
        let init: Vec<u8> = (0..size).map(|_| rng.next() as u8).collect();
        Page {
            logical: init.clone(), vram: init.clone(), mem: init, seam: SeamPage::default(),
            prot: if gpu_writable { Prot::None } else { Prot::Read }, gpu_writable, v1, v2, stamp: 1, flushes: 0, faults: 0,
        }
    }

    fn fresh(&mut self) -> u8 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 { self.stamp = 1 }
        self.stamp
    }

    /// A CPU read or write fault on a trapped page: the readback of the real `snapshot_tile_to_read`.
    fn snapshot(&mut self) {
        let merged = self.seam.merge_readback(&self.vram, &self.mem);
        self.mem = merged.unwrap_or_else(|| self.vram.clone());
        self.prot = Prot::Read;
    }

    fn cpu_read(&mut self, a: usize, b: usize) {
        if self.prot == Prot::None {
            self.snapshot();
        }
        assert_eq!(&self.mem[a..b], &self.logical[a..b], "cpu read {a}..{b} prot {:?}", self.prot);
    }

    fn cpu_write(&mut self, a: usize, b: usize) {
        if self.prot == Prot::None {
            self.faults += 1;
            self.snapshot();
        }
        if self.prot == Prot::Read {
            self.faults += 1;
            self.seam.begin_write(&self.mem);
            self.prot = Prot::Rw;
        }
        for i in a..b {
            let v = self.fresh();
            self.mem[i] = v;
            self.logical[i] = v;
        }
    }

    /// `flush_dirty`: deltas to VRAM, then the page is clean and protected for what the GPU may do next.
    fn flush(&mut self) {
        if !self.seam.is_dirty() {
            return;
        }
        self.flushes += 1;
        self.prot = if self.gpu_writable { Prot::None } else { Prot::Read };
        for (a, b) in self.seam.deltas(&self.mem) {
            self.vram[a..b].copy_from_slice(&self.mem[a..b]);
        }
        self.seam.synced();
    }

    /// One submission: flush, the GPU reads its views (`vram == logical` there), the GPU writes inside
    /// its views, the CPU may write its neighbour while it runs, then the issue-time flush and rearm.
    fn submit(&mut self, rng: &mut Rng) {
        self.flush();
        let (v1, v2, size) = (self.v1, self.v2, self.logical.len());
        assert_eq!(&self.vram[v1..size], &self.logical[v1..size], "gpu read of its views");
        if self.gpu_writable {
            for _ in 0..rng.below(4) {
                let (lo, hi) = if rng.below(2) == 0 { (v1, v2) } else { (v2, size) };
                let (a, b) = rng.range(lo, hi);
                for i in a..b {
                    let v = self.fresh();
                    self.vram[i] = v;
                    self.logical[i] = v;
                }
            }
        }
        if rng.below(2) == 0 {
            let (a, b) = rng.range(0, v1);
            self.cpu_write(a, b);
        }
        self.flush();
        if self.prot == Prot::Read && self.gpu_writable {
            self.prot = Prot::None;
        }
    }
}

fn run(seed: u64, size: usize, gpu_writable: bool, steps: usize) -> (usize, usize) {
    let mut rng = Rng(seed | 1);
    let v1 = size / 4 + rng.below(size / 8);
    let v2 = v1 + (size - v1) / 2;
    let mut p = Page::new(size, v1, v2, gpu_writable, &mut rng);
    for _ in 0..steps {
        match rng.below(6) {
            0 | 1 => p.submit(&mut rng),
            2 => {
                let (a, b) = rng.range(0, size);
                p.cpu_read(a, b);
            }
            3 => {
                let (a, b) = rng.range(0, v1);
                p.cpu_write(a, b);
            }
            4 => {
                // The CPU initialises bytes of a GPU view (an upload), then the GPU reads them.
                let (a, b) = rng.range(v1, size);
                p.cpu_write(a, b);
            }
            _ => {
                let (a, b) = rng.range(0, size);
                p.cpu_read(a, b);
                if rng.below(3) == 0 {
                    // A demotion: the whole page is read back into the host file; the host copy is the page.
                    p.snapshot();
                    p.flush();
                    assert_eq!(p.mem, p.logical, "host file after a demotion readback");
                }
            }
        }
    }
    p.cpu_read(0, size);
    (p.flushes, p.faults)
}

#[test]
fn every_reader_sees_the_latest_write() {
    let mut flushes = 0;
    let mut faults = 0;
    for seed in 1..300u64 {
        for writable in [true, false] {
            let (f, t) = run(seed * 0x9E37_79B9, 512, writable, 400);
            flushes += f;
            faults += t;
        }
    }
    assert!(flushes > 5_000 && faults > 5_000, "the sequences must exercise the protocol: {flushes} flushes, {faults} faults");
}

#[test]
fn a_full_size_page_survives_a_long_sequence() {
    run(0xC0FFEE, 64 << 10, true, 3_000);
    run(0xBADF00D, 64 << 10, false, 3_000);
}

#[test]
fn deltas_are_exact_and_never_cover_equal_bytes() {
    let shadow = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18];
    let mut mem = shadow;
    mem[0] = 0;
    mem[5] = 0;
    mem[6] = 0;
    mem[17] = 0;
    assert_eq!(delta_ranges(&shadow, &mem), [(0, 1), (5, 7), (17, 18)]);
    assert!(delta_ranges(&shadow, &shadow).is_empty());
}

#[test]
fn a_cpu_write_that_races_the_gpu_is_merged_not_overwritten() {
    // The CPU writes byte 2 (neighbour); the GPU writes byte 100 (its view); the readback must keep both.
    let mut page = SeamPage::default();
    let mut mem = vec![0u8; 128];
    let mut vram = vec![0u8; 128];
    page.begin_write(&mem);
    mem[2] = 7;
    vram[100] = 9;
    let merged = page.merge_readback(&vram, &mem).expect("a delta is pending");
    assert_eq!((merged[2], merged[100]), (7, 9));
    // The delta is still pending (VRAM lacks it), and uploads exactly byte 2.
    assert_eq!(page.deltas(&merged), [(2, 3)]);
    page.synced();
    assert!(page.merge_readback(&vram, &merged).is_none());
}

#[test]
fn a_clean_page_has_no_shadow_and_costs_nothing() {
    let mut page = SeamPage::default();
    assert!(!page.is_dirty());
    assert!(page.deltas(&[0; 64]).is_empty());
    assert!(page.capture_deltas(&[0; 64]).is_empty());
    assert!(page.merge_readback(&[1; 64], &[0; 64]).is_none());
    assert!(page.begin_write(&[0; 64]));
    assert!(!page.begin_write(&[9; 64]), "a second fault keeps the first shadow");
    page.resync(8, &[5; 8]);
    let mut mem = [0u8; 64];
    mem[8..16].fill(5);
    assert!(page.deltas(&mem).is_empty(), "a DMA write uploaded whole is not a delta");
    assert!(page.capture_deltas(&mem).is_empty());
}

#[test]
fn capture_deltas_matches_delta_ranges_in_one_flat_buffer() {
    let mut page = SeamPage::default();
    let shadow = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18];
    let mut mem = shadow;
    mem[0] = 99;
    mem[5] = 88;
    mem[6] = 77;
    mem[17] = 66;
    page.begin_write(&shadow);
    let flat = page.capture_deltas(&mem);
    let items = flat.as_items();
    assert_eq!(items.len(), 3);
    assert_eq!(items[0], (0, &[99][..]));
    assert_eq!(items[1], (5, &[88, 77][..]));
    assert_eq!(items[2], (17, &[66][..]));
    assert_eq!(flat.total_bytes(), 4);
}

#[test]
fn apply_synced_keeps_concurrent_writes_that_raced_the_upload() {
    let mut page = SeamPage::default();
    let mut mem = vec![0u8; 64];
    let mut vram = vec![0u8; 64];
    page.begin_write(&mem);
    page.set_open(true);
    // CPU writes byte 4 = 10 before capture.
    mem[4] = 10;
    let captured = page.capture_deltas(&mem);
    // While upload is in flight, CPU overwrites byte 4 = 20 and writes byte 12 = 30.
    mem[4] = 20;
    mem[12] = 30;
    // Upload finishes with the captured bytes (10, not 20!).
    for (off, bytes) in captured.as_items() {
        let o = off as usize;
        vram[o..o + bytes.len()].copy_from_slice(bytes);
    }
    page.apply_synced(&captured);
    assert!(page.is_open() && page.is_dirty());
    // Next flush MUST still see both concurrent writes (4: 10->20, 12: 0->30)!
    let next = page.capture_deltas(&mem);
    assert_eq!(next.as_items(), vec![(4, &[20][..]), (12, &[30][..])]);
    for (off, bytes) in next.as_items() {
        let o = off as usize;
        vram[o..o + bytes.len()].copy_from_slice(bytes);
    }
    page.apply_synced(&next);
    assert_eq!((vram[4], vram[12]), (20, 30));
    assert!(page.capture_deltas(&mem).is_empty());
    // Even if the CPU writes the original value 0 back to byte 4, it is detected as a delta!
    mem[4] = 0;
    let revert = page.capture_deltas(&mem);
    assert_eq!(revert.as_items(), vec![(4, &[0][..])]);
}

#[test]
fn failed_upload_leaves_shadow_untouched_for_retry() {
    let mut page = SeamPage::default();
    let mut mem = vec![0u8; 64];
    page.begin_write(&mem);
    page.set_open(true);
    mem[7] = 42;
    let first = page.capture_deltas(&mem);
    assert_eq!(first.as_items(), vec![(7, &[42][..])]);
    // Upload fails: do NOT call `apply_synced`.
    let retry = page.capture_deltas(&mem);
    assert_eq!(retry, first);
    page.apply_synced(&retry);
    assert!(page.capture_deltas(&mem).is_empty());
}

/// Reference-model proof of `VICTORY_VRAM_TILES_SEAM_FAST`: stay-open `!gpu_writable` pages cut
/// write faults sharply while surviving random concurrent mid-flush CPU writes, DMA resyncs,
/// idle closes (with racing writes), `gpu_writable` flips `false -> true`, and demotion readbacks.
fn run_fast(seed: u64, size: usize, start_writable: bool, idle_max: u32, steps: usize) -> (usize, usize) {
    let mut rng = Rng(seed | 1);
    let v1 = size / 4 + rng.below(size / 8);
    let v2 = v1 + (size - v1) / 2;
    let mut p = Page::new(size, v1, v2, start_writable, &mut rng);

    let fast_flush = |p: &mut Page, rng: &mut Rng, allow_race: bool| {
        if !p.seam.is_dirty() {
            return;
        }
        let must_close = p.gpu_writable;
        if !must_close {
            let captured = p.seam.capture_deltas(&p.mem);
            if captured.is_empty() {
                if p.seam.note_idle() >= idle_max {
                    // Close page to PROT_READ, simulate a racing CPU write just before close finished.
                    if allow_race && rng.below(4) == 0 {
                        let (a, b) = rng.range(0, p.v1);
                        for i in a..b {
                            let v = p.fresh();
                            p.mem[i] = v;
                            p.logical[i] = v;
                        }
                    }
                    p.prot = Prot::Read;
                    let final_cut = p.seam.capture_deltas(&p.mem);
                    if !final_cut.is_empty() {
                        p.flushes += 1;
                        for (off, bytes) in final_cut.as_items() {
                            let o = off as usize;
                            p.vram[o..o + bytes.len()].copy_from_slice(bytes);
                        }
                    }
                    p.seam.synced();
                }
                return;
            }
            // Simulate a concurrent CPU write while `upload_deltas` is in flight!
            if allow_race && rng.below(3) == 0 {
                let (a, b) = rng.range(0, p.v1);
                for i in a..b {
                    let v = p.fresh();
                    p.mem[i] = v;
                    p.logical[i] = v;
                }
            }
            // Upload succeeds (or fails 1 in 8 times, leaving shadow untouched for retry).
            if !allow_race || rng.below(8) != 0 {
                p.flushes += 1;
                for (off, bytes) in captured.as_items() {
                    let o = off as usize;
                    p.vram[o..o + bytes.len()].copy_from_slice(bytes);
                }
                p.seam.apply_synced(&captured);
            }
            return;
        }
        // `gpu_writable`: close to PROT_NONE, then cut final deltas and upload.
        p.prot = Prot::None;
        let final_cut = p.seam.capture_deltas(&p.mem);
        if !final_cut.is_empty() {
            p.flushes += 1;
            for (off, bytes) in final_cut.as_items() {
                let o = off as usize;
                p.vram[o..o + bytes.len()].copy_from_slice(bytes);
            }
        }
        p.seam.synced();
    };

    for _ in 0..steps {
        match rng.below(10) {
            0 | 1 | 2 => {
                // Submission: flush, check GPU views, optionally write if gpu_writable.
                fast_flush(&mut p, &mut rng, true);
                // After a flush where `gpu_writable` is false, a CPU write that raced `upload_deltas`
                // stays pending for the next flush — so check `vram == logical` only when closed or no delta left.
                if p.gpu_writable || p.seam.capture_deltas(&p.mem).is_empty() {
                    assert_eq!(&p.vram[v1..size], &p.logical[v1..size], "gpu read of its views");
                }
                if p.gpu_writable {
                    for _ in 0..rng.below(4) {
                        let (lo, hi) = if rng.below(2) == 0 { (v1, v2) } else { (v2, size) };
                        let (a, b) = rng.range(lo, hi);
                        for i in a..b {
                            let v = p.fresh();
                            p.vram[i] = v;
                            p.logical[i] = v;
                        }
                    }
                    if p.prot == Prot::Read {
                        p.prot = Prot::None;
                    }
                }
            }
            3 | 4 | 5 => {
                let (a, b) = rng.range(0, v1);
                p.cpu_write(a, b);
            }
            6 => {
                let (a, b) = rng.range(0, size);
                p.cpu_read(a, b);
            }
            7 => {
                // Simulate `on_backing_written` DMA upload of a slice (updates mem, vram, shadow).
                let (a, b) = rng.range(0, size);
                for i in a..b {
                    let v = p.fresh();
                    p.mem[i] = v;
                    p.vram[i] = v;
                    p.logical[i] = v;
                }
                p.seam.resync(a, &p.mem[a..b]);
            }
            8 => {
                // Flip `gpu_writable` from false -> true (a pool alias arrived: `arm_and_bind` traps it
                // and `flush_dirty` closes any dirty stay-open page to `Prot::None` and uploads its deltas).
                if !p.gpu_writable && rng.below(12) == 0 {
                    p.gpu_writable = true;
                    if p.seam.is_dirty() {
                        fast_flush(&mut p, &mut rng, true);
                    } else {
                        p.prot = Prot::None;
                    }
                    assert_eq!(p.prot, Prot::None);
                    assert_eq!(&p.vram[v1..size], &p.logical[v1..size], "gpu read after flip");
                }
            }
            _ => {
                // Demotion readback: merges pending deltas on top of VRAM, closes cleanly.
                p.snapshot();
                fast_flush(&mut p, &mut rng, true);
                if p.seam.is_dirty() {
                    fast_flush(&mut p, &mut rng, false);
                }
                assert_eq!(p.mem, p.logical, "host file after demotion readback");
            }
        }
    }
    // Final drain (no new racing writes, uploads succeed): every byte in VRAM and host matches logical.
    fast_flush(&mut p, &mut rng, false);
    p.cpu_read(0, size);
    assert_eq!(p.vram, p.logical, "vram matches logical after final drain");
    (p.flushes, p.faults)
}

#[test]
fn fast_stay_open_preserves_every_byte_under_races_and_flips() {
    let mut flushes = 0;
    let mut faults = 0;
    for seed in 1..300u64 {
        for start_writable in [false, true] {
            let (f, t) = run_fast(seed * 0x517C_C1B7, 512, start_writable, 4, 400);
            flushes += f;
            faults += t;
        }
    }
    assert!(flushes > 5_000 && faults > 500, "exercised: {flushes} flushes, {faults} faults");
    run_fast(0xFACE_B00C, 64 << 10, false, 8, 2_000);
    run_fast(0xDEAD_C0DE, 64 << 10, true, 8, 2_000);
}

#[test]
fn fast_stay_open_cuts_write_faults_dramatically_on_ro_seam_pages() {
    let run_workload = |fast: bool| {
        let mut rng = Rng(0x1234_5678);
        let mut p = Page::new(4096, 1024, 2560, false, &mut rng);
        for _ in 0..200 {
            let (a, b) = rng.range(0, 1024);
            p.cpu_write(a, b);
            if fast {
                let cut = p.seam.capture_deltas(&p.mem);
                for (off, bytes) in cut.as_items() {
                    let o = off as usize;
                    p.vram[o..o + bytes.len()].copy_from_slice(bytes);
                }
                p.seam.apply_synced(&cut);
            } else {
                p.flush();
            }
        }
        assert_eq!(p.vram, p.logical);
        p.faults
    };
    let legacy_faults = run_workload(false);
    let fast_faults = run_workload(true);
    assert_eq!(legacy_faults, 200);
    assert_eq!(fast_faults, 1, "stay-open handles 200 write-flush cycles with a single write fault");
}

#[test]
fn seam_budget_triggers_only_inside_window_and_resets_after_quiet() {
    let mut b = SeamBudget::new();
    let k = (1, 9);
    // Budget of 3: faults 1..=3 pass, 4 exceeds.
    assert!(!b.record_trapped_write(k, 100, 3));
    assert!(!b.record_trapped_write(k, 105, 3));
    assert!(!b.record_trapped_write(k, 110, 3));
    assert!(b.record_trapped_write(k, 115, 3));
    // After exceeding, counter resets; a quiet gap resets window too.
    assert!(!b.record_trapped_write(k, 116, 3));
    assert!(!b.record_trapped_write(k, 116 + BUDGET_WINDOW_FRAMES, 3));
    assert!(!b.record_trapped_write(k, 117 + BUDGET_WINDOW_FRAMES, 3));
    assert!(!b.record_trapped_write(k, 118 + BUDGET_WINDOW_FRAMES, 3));
    assert!(b.record_trapped_write(k, 119 + BUDGET_WINDOW_FRAMES, 3));
    // Limit 0 never triggers; forget clears state.
    assert!(!b.record_trapped_write(k, 200, 0));
    b.record_trapped_write(k, 200, 1);
    b.forget(k);
    assert!(!b.record_trapped_write(k, 201, 1));
}

#[test]
fn blood_delta_ranges_matches_scalar_rust_reference() {
    let mut rng = Rng(0xDEAD_BEEF_1234_5678);
    for &size in &[0usize, 1, 17, 31, 32, 33, 127, 128, 129, 4096, 65536] {
        let shadow = vec![0x5Au8; size];
        let mut mem = shadow.clone();
        for _ in 0..(size / 32).min(200) {
            let a = rng.below(size.max(1));
            let len = 1 + rng.below((size - a).min(48).max(1));
            if a < size {
                for b in &mut mem[a..(a + len).min(size)] {
                    *b ^= 0xFF;
                }
            }
        }
        assert_eq!(delta_ranges(&shadow, &mem), delta_ranges_rust(&shadow, &mem), "size={size}");
    }
}
