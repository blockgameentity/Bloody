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
    assert!(page.merge_readback(&[1; 64], &[0; 64]).is_none());
    assert!(page.begin_write(&[0; 64]));
    assert!(!page.begin_write(&[9; 64]), "a second fault keeps the first shadow");
    page.resync(8, &[5; 8]);
    let mut mem = [0u8; 64];
    mem[8..16].fill(5);
    assert!(page.deltas(&mem).is_empty(), "a DMA write uploaded whole is not a delta");
}
