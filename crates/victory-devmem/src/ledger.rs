//! Per 64 KiB granule: what the GPU did to it and what the title's CPU did,
//! by frame. The census half of the design: classification is a pure function
//! of this record.

use std::collections::BTreeMap;

use crate::GRANULE;

/// Cache class of the title's reservation (`XMemVirtualAlloc` protection).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Class {
    /// 0x400: the title writes it from the CPU and never reads it (upload heaps, descriptors).
    WriteCombined,
    #[default]
    Cached,
    /// Not an XMem reservation (heaps, stacks).
    Other,
    /// The title's alias pool (`title::is_gpu_pool`, `VICTORY_DEVMEM_POOL=1`): write-combined by its
    /// protection, but no CPU code reads or writes it. GPU-only on its first GPU access.
    GpuPool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Granule {
    pub class: Class,
    /// Submissions that wrote it through a UAV / root UAV / copy destination.
    pub gpu_writes: u32,
    /// Submissions that only read it.
    pub gpu_reads: u32,
    pub last_gpu_write: u64,
    /// Frame of the last CPU touch seen (write fault, soft-dirty, our own host read); 0 = never.
    pub last_cpu_touch: u64,
    pub cpu_touches: u32,
    /// Read heat: reads in `reads_frame` so far, and a per-frame average (x16) of the frames before.
    pub reads_frame: u64,
    pub reads_cur: u32,
    pub reads_ema16: u32,
    /// Bytes of reads that landed in this granule, total and as of the last `drain_read_bytes`.
    pub read_bytes: u64,
    pub read_bytes_acct: u64,
}

impl Granule {
    /// Reads per frame (x16) as of `now`, without mutating: the average of the closed frames,
    /// decayed 7/8 per frame, plus the open one when it is `now`.
    pub fn heat16(&self, now: u64) -> u32 {
        let gap = now.saturating_sub(self.reads_frame);
        let mut ema = self.reads_ema16;
        ema = ema - ema / 8 + self.reads_cur.saturating_mul(2);
        for _ in 1..gap.min(48) {
            ema -= ema / 8;
        }
        ema
    }

    /// Closes the open frame into the average once `frame` moves on. While a frame is open the
    /// average already contains its reads so far (see `note_read_heat`).
    fn roll(&mut self, frame: u64) {
        if frame == self.reads_frame {
            return;
        }
        self.reads_ema16 = self.heat16(frame);
        self.reads_cur = 0;
        self.reads_frame = frame;
    }
}

/// How a granule is used, as far as it has been observed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Never seen by the GPU.
    Cold,
    /// GPU writes, CPU quiet: VRAM at its own addresses.
    GpuOnly,
    /// GPU reads, the CPU writes it every so often: dirty-range uploads.
    CpuWritten,
    /// Both write: stays zero-copy.
    Shared,
    /// GPU only reads, CPU never touched since: placed once.
    ReadMostly,
}

#[derive(Default)]
pub struct Ledger {
    g: BTreeMap<u64, Granule>,
}

pub fn granules(base: u64, len: u64) -> impl Iterator<Item = u64> {
    let first = base / GRANULE;
    let last = (base + len.max(1) - 1) / GRANULE;
    first..=last
}

impl Ledger {
    pub fn note_gpu(&mut self, base: u64, len: u64, write: bool, frame: u64, class: Class) {
        for n in granules(base, len) {
            let e = self.g.entry(n).or_default();
            e.class = class;
            if write {
                e.gpu_writes += 1;
                e.last_gpu_write = frame;
            }
        }
        if !write {
            self.note_read_heat(base, len, frame, 1);
        }
    }

    /// `weight` reads (a sampled draw stands for several) of `base..base+len` in `frame`: heat and
    /// byte accounting. `note_gpu(.., false, ..)` calls it with weight 1.
    pub fn note_read_heat(&mut self, base: u64, len: u64, frame: u64, weight: u32) {
        let end = base + len.max(1);
        for n in granules(base, len) {
            let e = self.g.entry(n).or_default();
            e.roll(frame);
            e.gpu_reads += 1;
            e.reads_cur = e.reads_cur.saturating_add(weight);
            let (s, t) = (base.max(n * GRANULE), end.min((n + 1) * GRANULE));
            e.read_bytes += (t - s) * u64::from(weight);
        }
    }

    /// Read bytes accounted since the last call, per granule: `f(granule, bytes)`.
    pub fn drain_read_bytes(&mut self, mut f: impl FnMut(u64, u64)) {
        for (&n, e) in self.g.iter_mut() {
            if e.read_bytes > e.read_bytes_acct {
                f(n, e.read_bytes - e.read_bytes_acct);
                e.read_bytes_acct = e.read_bytes;
            }
        }
    }

    /// Runs of consecutive granules the GPU never wrote whose read heat is at least `min_heat16`:
    /// what the CPU-write scan must also watch before they are promoted.
    pub fn hot_runs(&self, now: u64, min_heat16: u32) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = Vec::new();
        for (&n, e) in &self.g {
            if e.gpu_writes != 0 || e.heat16(now) < min_heat16 {
                continue;
            }
            match out.last_mut() {
                Some((va, len)) if *va + *len == n * GRANULE => *len += GRANULE,
                _ => out.push((n * GRANULE, GRANULE)),
            }
        }
        out
    }

    pub fn note_cpu(&mut self, base: u64, len: u64, frame: u64) {
        for n in granules(base, len) {
            let e = self.g.entry(n).or_default();
            e.last_cpu_touch = frame;
            e.cpu_touches += 1;
        }
    }

    pub fn get(&self, granule: u64) -> Option<&Granule> {
        self.g.get(&granule)
    }

    pub fn len(&self) -> usize {
        self.g.len()
    }

    pub fn is_empty(&self) -> bool {
        self.g.is_empty()
    }

    /// Classification at frame `now`: a CPU touch older than `quiet` frames
    /// does not count against GpuOnly (a one-off init write).
    pub fn kind(&self, granule: u64, now: u64, quiet: u64) -> Kind {
        let Some(e) = self.g.get(&granule) else { return Kind::Cold };
        let cpu_recent = e.cpu_touches > 0 && now.saturating_sub(e.last_cpu_touch) < quiet;
        if e.class == Class::GpuPool && !cpu_recent && e.gpu_writes + e.gpu_reads > 0 {
            // Declared GPU-only by the title: a read is enough (the census cannot see every bindless write).
            return Kind::GpuOnly;
        }
        match (e.gpu_writes > 0, cpu_recent || e.class == Class::WriteCombined && e.cpu_touches > 0) {
            (true, false) if e.class != Class::WriteCombined => Kind::GpuOnly,
            (true, _) => Kind::Shared,
            (false, true) => Kind::CpuWritten,
            (false, false) if e.gpu_reads > 0 => Kind::ReadMostly,
            _ => Kind::Cold,
        }
    }

    /// Bytes per kind, for the census line.
    pub fn census(&self, now: u64, quiet: u64) -> BTreeMap<&'static str, u64> {
        let mut out = BTreeMap::new();
        for &n in self.g.keys() {
            let k = match self.kind(n, now, quiet) {
                Kind::Cold => "cold",
                Kind::GpuOnly => "gpu_only",
                Kind::CpuWritten => "cpu_written",
                Kind::Shared => "shared",
                Kind::ReadMostly => "read_mostly",
            };
            *out.entry(k).or_insert(0) += GRANULE;
        }
        out
    }

    /// Runs of consecutive granules the GPU has written: what the CPU-write scan must watch
    /// (a granule only read by the GPU is never a promotion candidate).
    pub fn written_runs(&self) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = Vec::new();
        for (&n, e) in &self.g {
            if e.gpu_writes == 0 {
                continue;
            }
            match out.last_mut() {
                Some((va, len)) if *va + *len == n * GRANULE => *len += GRANULE,
                _ => out.push((n * GRANULE, GRANULE)),
            }
        }
        out
    }

    pub fn iter(&self) -> impl Iterator<Item = (u64, &Granule)> {
        self.g.iter().map(|(k, v)| (*k, v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_only_until_the_cpu_touches() {
        let mut l = Ledger::default();
        l.note_gpu(0x10_0000, 3 * GRANULE, true, 5, Class::Cached);
        assert_eq!(l.len(), 3);
        let n = 0x10_0000 / GRANULE;
        assert_eq!(l.kind(n, 10, 60), Kind::GpuOnly);
        l.note_cpu(0x10_0000, 1, 8);
        assert_eq!(l.kind(n, 10, 60), Kind::Shared);
        assert_eq!(l.kind(n, 100, 60), Kind::GpuOnly, "an old init write is forgiven");
        assert_eq!(l.kind(n + 1, 10, 60), Kind::GpuOnly);
    }

    #[test]
    fn write_combined_never_gpu_only() {
        let mut l = Ledger::default();
        l.note_gpu(0, GRANULE, true, 1, Class::WriteCombined);
        assert_eq!(l.kind(0, 2, 60), Kind::Shared);
    }

    #[test]
    fn unaligned_ranges_cover_every_granule_they_touch() {
        let v: Vec<_> = granules(GRANULE - 1, 2).collect();
        assert_eq!(v, vec![0, 1]);
        assert_eq!(granules(0, 0).count(), 1);
    }

    #[test]
    fn heat_is_reads_per_frame_and_decays() {
        let mut l = Ledger::default();
        for f in 1..=40 {
            for _ in 0..6 {
                l.note_gpu(0, 100, false, f, Class::Cached);
            }
        }
        let h = l.get(0).unwrap().heat16(40);
        assert!((85..=100).contains(&h), "6 reads/frame ~ 96, got {h}");
        assert!(l.get(0).unwrap().heat16(60) < 16, "20 idle frames decay it below one read per frame");
        assert_eq!(l.get(0).unwrap().read_bytes, 40 * 6 * 100);
    }

    #[test]
    fn read_bytes_split_across_granules_and_drain_once() {
        let mut l = Ledger::default();
        l.note_read_heat(GRANULE - 10, 30, 1, 4);
        let mut got = vec![];
        l.drain_read_bytes(|n, b| got.push((n, b)));
        assert_eq!(got, vec![(0, 40), (1, 80)]);
        l.drain_read_bytes(|_, _| panic!("drained twice"));
        l.note_read_heat(0, 1, 2, 1);
        let mut n = 0;
        l.drain_read_bytes(|_, b| n += b);
        assert_eq!(n, 1);
    }

    #[test]
    fn hot_runs_skip_written_and_cold() {
        let mut l = Ledger::default();
        for f in 1..=30 {
            for _ in 0..8 {
                l.note_read_heat(0, 2 * GRANULE, f, 1);
            }
            l.note_read_heat(5 * GRANULE, 1, f, 1);
        }
        l.note_gpu(GRANULE, 1, true, 30, Class::Cached);
        assert_eq!(l.hot_runs(30, 4 * 16), vec![(0, GRANULE)]);
    }

    #[test]
    fn read_only_and_cpu_written() {
        let mut l = Ledger::default();
        l.note_gpu(0, GRANULE, false, 1, Class::Cached);
        assert_eq!(l.kind(0, 2, 60), Kind::ReadMostly);
        l.note_cpu(0, 1, 2);
        assert_eq!(l.kind(0, 3, 60), Kind::CpuWritten);
        let c = l.census(3, 60);
        assert_eq!(c["cpu_written"], GRANULE);
    }
}
