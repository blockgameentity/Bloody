//! `VICTORY_PTR_PAGEDIR` proof on captured frames: the capture's own guard table
//! (`Meta::pointer_check_ranges`, what the capturing process had published) and the directory
//! the host builds from the capture's live imports (`Meta::guard_imports`), served to a
//! retranslated module; what the directory decides alone and what falls to the scan.
//!
//! `ARCHDIFF_GUARD=real` in `capture_wg` / `capture_cs` installs them ([`Captured::install_real`]);
//! run once with the switch off and once with `VICTORY_PTR_PAGEDIR=1` (both with
//! `ARCHDIFF_RETRANSLATE=1 VICTORY_PTR_COUNT=1`, so a refusal is a visible event) and compare
//! the printed `digest` lines: identical data loads, stores and refusals per invocation.
//!
//! Event classes, per invocation (the per-access scan, `VICTORY_GUARD_TABLE_REGS` unset):
//! a directory word load opens an access; the scan's load of the header's table pointer is a
//! scan (after a directory load: a PARTIAL page); the refusal counter's atomic is a refusal;
//! the next data load or store closes the access as admitted.

use std::collections::{BTreeMap, HashMap};

use victory_shader::emit::{PAGEDIR_PAGE_BITS, PAGEDIR_PRESENT};
use victory_vulkan::ptr_pagedir::{self, Decision};

use super::capture::Captured;

/// What the open access of one invocation has done so far.
#[derive(Clone, Copy)]
enum Open {
    Dir,
    Scan { after_dir: bool },
}

/// Counters and digests of one run on captured memory.
#[derive(Default)]
pub(super) struct Probe {
    /// The real directory: `(device address, words, header word)`.
    pub(super) dir: Option<(u64, Vec<u32>, u64)>,
    /// Merged live imports the directory was built from (for the finer-page estimate).
    pub(super) extents: Vec<(u64, u64)>,
    open: HashMap<usize, Open>,
    pub(super) dir_loads: u64,
    pub(super) dir_admit: u64,
    pub(super) dir_refuse: u64,
    pub(super) admit_mismatch: u64,
    pub(super) partial: u64,
    pub(super) partial_admit: u64,
    pub(super) partial_refuse: u64,
    /// PARTIAL accesses (admitted by the scan) whose 4 KiB page is wholly inside one extent.
    pub(super) partial_fine_full: u64,
    pub(super) partial_pages: BTreeMap<u64, u64>,
    pub(super) alone: u64,
    pub(super) alone_admit: u64,
    pub(super) alone_refuse: u64,
    pub(super) alone_straddle: u64,
    pub(super) alone_far: u64,
    pub(super) refuse_bare: u64,
    pub(super) unguarded: u64,
    /// Per invocation: order-sensitive hash of its data loads `(address, bytes)` and stores
    /// `(address, bytes, value)`, and its refusals.
    pub(super) loads: HashMap<usize, u64>,
    pub(super) stores: HashMap<usize, u64>,
    pub(super) refusals: HashMap<usize, u64>,
    /// `VICTORY_VIEW_BOUNDED_LOADS` census ([`Probe::loaded`]): the job running now, each
    /// invocation's view slot being read `(slot, len, dev lo)` and its last resolved view
    /// `(slot, dev, len)`.
    pub(super) job: String,
    view_read: HashMap<usize, (u64, u32, u64)>,
    last_view: HashMap<usize, (u64, u64, u32)>,
    /// Loads past a view's stamped length, by `(job, dev, len)`: `(loads, furthest end, slot)`.
    pub(super) past_len: BTreeMap<(String, u64, u32), (u64, u64, u64)>,
    /// Data loads attributed to a resolved view (inside or past it).
    pub(super) view_loads: u64,
}

/// How far past a view's base a load is still taken as that view's (an import window).
const VIEW_REACH: u64 = 64 << 20;

fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(29) ^ 0x9e37_79b9_7f4a_7c15
}

/// An order-independent fold of per-invocation values.
fn fold(m: &HashMap<usize, u64>) -> u64 {
    m.iter().fold(0u64, |acc, (k, v)| acc.wrapping_add(mix(mix(0, *k as u64), *v)))
}

impl Probe {
    /// The directory serves `bytes` at `address`, if it holds it.
    fn serve(&self, address: u64, bytes: u32) -> Option<u64> {
        let (base, words, _) = self.dir.as_ref()?;
        let len = 4 * words.len() as u64;
        if address < *base || address >= base + len {
            return None;
        }
        let at = address - base;
        Some((0..u64::from(bytes.min(8))).fold(0u64, |v, k| {
            let i = at + k;
            let w = words.get((i / 4) as usize).copied().unwrap_or(0);
            v | u64::from((w >> (8 * (i % 4))) as u8) << (8 * k)
        }))
    }

    fn data(&mut self, inv: usize, address: u64, bytes: u32) {
        match self.open.remove(&inv) {
            Some(Open::Dir) => {
                self.dir_admit += 1;
                if let Some((_, words, hw)) = &self.dir {
                    // The data access may be a part of the guarded span: its first byte's page
                    // must be FULL whatever the span was.
                    if ptr_pagedir::decide(words, *hw, address, 1) != Decision::Admit {
                        self.admit_mismatch += 1;
                    }
                }
            }
            Some(Open::Scan { after_dir: true }) => {
                self.partial_admit += 1;
                *self.partial_pages.entry(address >> PAGEDIR_PAGE_BITS).or_default() += 1;
                let lo = address & !0xfff;
                let at = self.extents.partition_point(|r| r.1 <= lo);
                if self.extents.get(at).is_some_and(|r| r.0 <= lo && r.1 >= lo + 0x1000) {
                    self.partial_fine_full += 1;
                }
            }
            Some(Open::Scan { after_dir: false }) => {
                self.alone_admit += 1;
                let page = 1u64 << PAGEDIR_PAGE_BITS;
                if address >> 40 != 0 {
                    self.alone_far += 1;
                } else if (address & (page - 1)) + u64::from(bytes) > page {
                    self.alone_straddle += 1;
                }
            }
            None => self.unguarded += 1,
        }
    }

    /// A load the hooks saw: `header` is the guard header (0 = no guard installed).
    /// Answers the directory's bytes when the address is in it.
    pub(super) fn load(&mut self, inv: usize, header: u64, address: u64, bytes: u32, data: bool) -> Option<u64> {
        if let Some(v) = self.serve(address, bytes) {
            self.dir_loads += 1;
            self.open.insert(inv, Open::Dir);
            return Some(v);
        }
        if header != 0 && address == header {
            let after_dir = matches!(self.open.get(&inv), Some(Open::Dir));
            if after_dir {
                self.partial += 1;
            } else {
                self.alone += 1;
            }
            self.open.insert(inv, Open::Scan { after_dir });
        } else if header != 0 && address == header + 8 {
            *self.refusals.entry(inv).or_default() += 1;
            match self.open.remove(&inv) {
                Some(Open::Dir) => self.dir_refuse += 1,
                Some(Open::Scan { after_dir: true }) => self.partial_refuse += 1,
                Some(Open::Scan { after_dir: false }) => self.alone_refuse += 1,
                None => self.refuse_bare += 1,
            }
        } else if data {
            self.data(inv, address, bytes);
            let h = self.loads.entry(inv).or_default();
            *h = mix(mix(*h, address), u64::from(bytes));
        }
        None
    }

    /// A data load and the value it read: follows the view resolve (`resolve_table_address`
    /// reads the slot's tag at `+0`, length at `+12`, address at `+16`/`+20`) and attributes
    /// the invocation's next loads near that address to the view; one ending past a non-zero
    /// length is what `VICTORY_VIEW_BOUNDED_LOADS=1` turns into zero.
    pub(super) fn loaded(&mut self, inv: usize, address: u64, bytes: u32, value: u64) {
        if bytes == 4 && value == u64::from(super::super::memory_guard::VIEW_TAG) {
            self.view_read.insert(inv, (address, 0, 0));
            return;
        }
        if let Some(r) = self.view_read.get_mut(&inv) {
            match address.wrapping_sub(r.0) {
                12 => return r.1 = value as u32,
                16 => return r.2 = value & 0xffff_ffff,
                20 => {
                    let (slot, len, lo) = *r;
                    self.view_read.remove(&inv);
                    self.last_view.insert(inv, (slot, lo | (value << 32), len));
                    return;
                }
                _ => {}
            }
        }
        let Some(&(slot, dev, len)) = self.last_view.get(&inv) else { return };
        if address < dev || address - dev >= VIEW_REACH {
            return;
        }
        self.view_loads += 1;
        let end = address - dev + u64::from(bytes);
        if len != 0 && end > u64::from(len) {
            let e = self.past_len.entry((self.job.clone(), dev, len)).or_insert((0, 0, slot));
            e.0 += 1;
            e.1 = e.1.max(end);
        }
    }

    /// The census of [`Probe::loaded`].
    pub(super) fn report_views(&self, what: &str) {
        let past: u64 = self.past_len.values().map(|v| v.0).sum();
        println!(
            "views {what}: {} loads through resolved views, {past} past the stamped length in {} views",
            self.view_loads,
            self.past_len.len()
        );
        let mut v: Vec<_> = self.past_len.iter().collect();
        v.sort_by_key(|(_, e)| std::cmp::Reverse(e.0));
        for ((job, dev, len), (n, end, slot)) in v.iter().take(30) {
            println!("  {job} view {dev:#x} len {len:#x} (slot {slot:#x}): {n} loads past it, reading up to byte {end:#x}");
        }
    }

    /// A store the hooks saw (not the refusal counter's).
    pub(super) fn store(&mut self, inv: usize, address: u64, bytes: u32, value: u64) {
        self.data(inv, address, bytes);
        let h = self.stores.entry(inv).or_default();
        *h = mix(mix(mix(*h, address), u64::from(bytes)), value);
    }

    /// `[directory decided, PARTIAL -> scan, scan without the directory, refused past 2^40]`.
    pub(super) fn brief(&self) -> [u64; 4] {
        [self.dir_admit + self.dir_refuse, self.partial, self.alone, self.refuse_bare]
    }

    /// The `digest` line (equal on both sides of the A/B) and the decision shares.
    pub(super) fn report(&self, what: &str) {
        println!(
            "digest {what}: loads {:016x} ({} invocations) stores {:016x} ({}) refusals {} in {} invocations ({:016x})",
            fold(&self.loads),
            self.loads.len(),
            fold(&self.stores),
            self.stores.len(),
            self.refusals.values().sum::<u64>(),
            self.refusals.len(),
            fold(&self.refusals)
        );
        let guarded = self.dir_loads + self.alone + self.refuse_bare;
        let pct = |n: u64| if guarded == 0 { 0.0 } else { 100.0 * n as f64 / guarded as f64 };
        println!(
            "pagedir {what}: {guarded} guarded accesses; directory decides {} ({:.2}%: admit {}, refuse {}), PARTIAL -> scan {} ({:.2}%: admit {}, refuse {}), scan without the directory {} ({:.2}%: admit {}, refuse {}; straddles {}, past 2^40 {}), refused past 2^40 alone {}; {} unguarded data accesses; admit-check mismatches {}",
            self.dir_admit + self.dir_refuse,
            pct(self.dir_admit + self.dir_refuse),
            self.dir_admit,
            self.dir_refuse,
            self.partial,
            pct(self.partial),
            self.partial_admit,
            self.partial_refuse,
            self.alone,
            pct(self.alone),
            self.alone_admit,
            self.alone_refuse,
            self.alone_straddle,
            self.alone_far,
            self.refuse_bare,
            self.unguarded,
            self.admit_mismatch,
        );
        if self.partial_admit > 0 {
            let top: Vec<String> = {
                let mut v: Vec<(&u64, &u64)> = self.partial_pages.iter().collect();
                v.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
                v.iter().take(8).map(|(p, n)| format!("{:#x}:{n}", **p << PAGEDIR_PAGE_BITS)).collect()
            };
            println!(
                "pagedir {what}: PARTIAL admits in {} distinct 64 KiB pages; {} of {} ({:.1}%) would be FULL with 4 KiB pages; busiest {}",
                self.partial_pages.len(),
                self.partial_fine_full,
                self.partial_admit,
                100.0 * self.partial_fine_full as f64 / self.partial_admit as f64,
                top.join(" ")
            );
        }
    }
}

impl Captured {
    /// The capture's own guard table at `header`, and with `VICTORY_PTR_PAGEDIR=1` the directory
    /// the host builds from the capture's live imports (`ARCHDIFF_PAGEDIR_FROM=table`: from the
    /// table's ranges only, for an exact-equality proof when the table dropped imports).
    /// Falls back to the captured memory ranges when the capture recorded no table.
    pub(super) fn install_real(&mut self, header: u64) {
        let meta = &self.open.meta;
        let mut table = meta.pointer_check_ranges.clone();
        let mut imports = meta.guard_imports.clone();
        if table.is_empty() {
            println!("guard: the capture recorded no table; using its memory ranges");
            imports = self.ranges.iter().map(|r| (r.0, r.1)).collect();
            table = ptr_pagedir::merged(imports.iter().copied()).into_iter().map(|(b, e)| (b, e - b)).collect();
        }
        // `ARCHDIFF_TABLE_CLIP=<bytes>`: every range and import cut to its first `bytes` (hex or
        // decimal): refusals and import edges inside pages on the same real accesses.
        if let Some(clip) = std::env::var("ARCHDIFF_TABLE_CLIP").ok().and_then(|v| match v.strip_prefix("0x") {
            Some(h) => u64::from_str_radix(h, 16).ok(),
            None => v.parse().ok(),
        }) {
            table.iter_mut().chain(imports.iter_mut()).for_each(|r| r.1 = r.1.min(clip));
            println!("guard: every range clipped to {clip:#x} bytes");
        }
        let from_table = std::env::var("ARCHDIFF_PAGEDIR_FROM").is_ok_and(|v| v == "table");
        let source: Vec<(u64, u64)> = if from_table || imports.is_empty() { table.clone() } else { imports };
        let extents = ptr_pagedir::merged(source.iter().copied());
        let outside = uncovered(&extents, &ptr_pagedir::merged(table.iter().copied().take(256)));
        println!(
            "guard: table {} ranges (installed {}), directory from {} ({} extents, {} bytes outside the installed table), switch {}",
            table.len(),
            table.len().min(256),
            if from_table { "the table" } else { "the live imports" },
            extents.len(),
            outside,
            if ptr_pagedir::requested() { "on" } else { "off" }
        );
        self.install_table(header, &table);
        if ptr_pagedir::requested() {
            let at = super::fake::FAKE_DIR;
            let words = ptr_pagedir::build(&extents);
            let hw = ptr_pagedir::header_word(at, &extents);
            assert!(hw & PAGEDIR_PRESENT != 0);
            let poke = header + u64::from(victory_shader::emit::PAGEDIR_HEADER_AT);
            (0..8).for_each(|k| { let _ = self.pokes.insert(poke + k, (hw >> (8 * k)) as u8); });
            self.pd.dir = Some((at, words, hw));
        }
        self.pd.extents = extents;
    }
}

/// Bytes of `a` (merged, sorted, half-open) that no extent of `b` (likewise) covers.
pub(super) fn uncovered(a: &[(u64, u64)], b: &[(u64, u64)]) -> u64 {
    let mut out = 0;
    for &(lo, hi) in a {
        let mut at = lo;
        let first = b.partition_point(|r| r.1 <= lo);
        for r in b[first..].iter().take_while(|r| r.0 < hi) {
            out += r.0.clamp(at, hi) - at;
            at = at.max(r.1).min(hi);
        }
        out += hi - at;
    }
    out
}

#[test]
fn uncovered_counts_the_gaps() {
    assert_eq!(uncovered(&[(0, 100)], &[]), 100);
    assert_eq!(uncovered(&[(0, 100)], &[(10, 20), (50, 200)]), 10 + 30);
    assert_eq!(uncovered(&[(0, 100), (300, 400)], &[(0, 100)]), 100);
    assert_eq!(uncovered(&[(10, 20)], &[(0, 15), (18, 30)]), 3);
}
