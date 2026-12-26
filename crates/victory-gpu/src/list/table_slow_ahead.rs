//! Prefetch for the slots the batch scan of a root table leaves to Rust (`VICTORY_STAMP_SLOW_AHEAD=1`; off).
//!
//! `stamp_table_with_fill` stamps those slots one after the other, and a slot the memo answers is a chain of
//! dependent loads (entry, its cold half, then the retire count and dirty word of each texture key). The scan's own
//! prefetch (`stamp_memo_ahead`) asks for the first lines only, and the two stages of `stamp_memo_prefetch` run only
//! in the Rust loop, which the batch scan replaced. This runs the same two stages over the slow slots, at the same
//! distances: the memo set [`FAR`] slots ahead, what its entry names [`NEAR`] ahead.
//!
//! w314 (whole run, 14.2M tables): of 86.9M slots stamped one by one 48.2M were answered by a run of
//! `stamp_cbv`, which reads no memo. That leaves at most ~2.7 memo slots a table, ~3.6k a frame on the critical path.
//! Constant views are left out (runs answer ~93 % of them); a placed buffer view a run answers is asked for in vain.
//!
//! The words read ahead are only hints: the loop reads each slot again when it stamps it, and the entry stage two
//! hands on (`prefetch::take_handoff`) passes every check of a looked-up one.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use super::super::stamp_memo::prefetch;

const FAR: usize = prefetch::AHEAD;
const NEAR: usize = FAR / 2;

/// Fewer slow slots than this have nothing to overlap.
const MIN_SLOTS: usize = 3;

const VIEW_TAG: u32 = 0x4549_5676;

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides the switch on this thread.
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Slots asked for by each stage on this thread.
    static ASKED: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
}

#[inline]
fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_STAMP_SLOW_AHEAD").is_some_and(|v| v == "1");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// The slow slots of one table, asked for ahead of the loop that stamps them.
pub(super) struct Ahead<'a> {
    table: u64,
    /// Empty when there is nothing to do.
    slow: &'a [u32],
}

impl<'a> Ahead<'a> {
    /// Starts both stages for the first slots of `slow`; the loop calls [`Self::step`] before each stamp.
    ///
    /// # Safety
    /// `table + i * 32..+32` must stay readable for every `i` in `slow` while this lives.
    #[inline]
    pub(super) unsafe fn begin(table: u64, slow: &'a [u32]) -> Self {
        let slow = if slow.len() >= MIN_SLOTS && enabled() { slow } else { &[] };
        let this = Self { table, slow };
        for n in 0..FAR.min(slow.len()) {
            this.sets(n);
        }
        for n in 0..NEAR.min(slow.len()) {
            this.deps(n);
        }
        this
    }

    /// The loop is about to stamp the `n`th slow slot.
    #[inline]
    pub(super) fn step(&self, n: usize) {
        if self.slow.is_empty() {
            return;
        }
        self.sets(n + FAR);
        self.deps(n + NEAR);
    }

    #[inline]
    fn sets(&self, n: usize) {
        if let Some(w) = self.words(n) {
            prefetch::sets(w);
            #[cfg(test)]
            ASKED.with(|a| a.set([a.get()[0] + 1, a.get()[1]]));
        }
    }

    #[inline]
    fn deps(&self, n: usize) {
        if let Some(w) = self.words(n) {
            prefetch::deps(w);
            #[cfg(test)]
            ASKED.with(|a| a.set([a.get()[0], a.get()[1] + 1]));
        }
    }

    /// The record of the `n`th slow slot if the memo is likely to be asked for it.
    #[inline]
    fn words(&self, n: usize) -> Option<[u32; 3]> {
        let at = self.table + u64::from(*self.slow.get(n)?) * 32;
        // SAFETY: `begin`'s contract.
        let w = unsafe { (at as *const [u32; 3]).read_unaligned() };
        (w[0] == VIEW_TAG && matches!(w[2] >> 30, 0 | 2)).then_some(w)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{stamp_memo, stamp_witness};
    use super::*;
    use crate::descriptor::View;
    use crate::resource::{ResourceDesc, hold_import, retire_imports};
    use crate::target::Plane;

    const CB: u64 = 0x6b00_0000_0000;
    const CB_SIZE: u64 = 16 << 20;
    const TEX: u64 = 0x74_0000_0000;
    const CB_DEV: [u64; 2] = [0xea00_0000_0000, 0xeb00_0000_0000];
    const TEX_DEV: u64 = 0xec00_0000_0000;
    const MOST: usize = 24;

    /// One descriptor slot, aligned as the title's are (the batch scan leaves an unaligned table to Rust whole).
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    #[repr(C, align(32))]
    struct Slot([u32; 8]);

    const EMPTY: Slot = Slot([0; 8]);

    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    /// Records of constant views, placed textures and `objects` textures of resource objects.
    struct World {
        constants: Vec<Slot>,
        placed: Vec<Slot>,
        entries: Vec<Slot>,
        objects: Vec<usize>,
        textures: u64,
    }

    fn record(view: View) -> Slot {
        let mut slot = EMPTY;
        crate::descriptor::test_record(std::ptr::from_mut(&mut slot) as u64, view);
        // SAFETY: `slot` is alive; the record was written through its address.
        unsafe { std::ptr::read_volatile(&slot) }
    }

    impl World {
        fn new(textures: u64, objects: u32) -> Self {
            hold_import(CB, CB_SIZE, 31, CB_DEV[0]);
            hold_import(TEX, textures << 16, 32, TEX_DEV);
            let desc = ResourceDesc::sampled(28, 64, 64);
            // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
            let res: [u32; 14] = unsafe { std::mem::transmute(desc) };
            let placed = (0..textures)
                .map(|k| {
                    let at = TEX + (k << 16);
                    let slot = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + k as u32;
                    crate::pipeline::vulkan::test_seed_placed_slot(at, &desc, 0, 28, slot);
                    let mut view = [0u32; 16];
                    (view[0], view[1]) = (28, 4);
                    (view[10], view[11]) = (at as u32, (at >> 32) as u32);
                    record(View::Placed(false, res, view))
                })
                .collect();
            let objects: Vec<usize> = (0..objects)
                .map(|k| {
                    let t = crate::resource::test_committed(ResourceDesc::sampled(28, 64, 64));
                    let mem = crate::resource::texture_memory(t).map(|(p, d)| (p as usize, d));
                    crate::pipeline::vulkan::test_seed_sampled_slot_with(t as usize, Plane::Default, 0, 1 + k, mem);
                    t as usize
                })
                .collect();
            Self {
                constants: (0..512).map(|k| record(View::Constant(CB + k * 512, 256))).collect(),
                placed,
                entries: objects.iter().map(|&t| record(View::Shader(t, None))).collect(),
                objects,
                textures,
            }
        }
    }

    impl Drop for World {
        fn drop(&mut self) {
            for &t in &self.objects {
                crate::pipeline::vulkan::forget_texture_slots(t);
                crate::descriptor::forget(t);
            }
            retire_imports(CB, CB + CB_SIZE);
            retire_imports(TEX, TEX + (self.textures << 16));
            TEST_ON.with(|t| t.set(None));
            stamp_memo::TEST_ON.with(|t| t.set(None));
            stamp_memo::blood::TEST_ON.with(|t| t.set(None));
            stamp_memo::blood::TEST_BATCH.with(|t| t.set(None));
            stamp_witness::TEST_ON.with(|t| t.set(None));
            stamp_memo::clear();
        }
    }

    /// The batch scan's path, from an empty memo.
    fn batch_path() {
        stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
        stamp_memo::blood::TEST_ON.with(|t| t.set(Some(true)));
        stamp_memo::blood::TEST_BATCH.with(|t| t.set(Some(true)));
        stamp_witness::TEST_ON.with(|t| t.set(Some(false)));
        stamp_memo::clear();
        ASKED.with(|a| a.set([0; 2]));
    }

    fn pick(rng: &mut Rng, from: &[Slot]) -> Slot {
        from[rng.below(from.len() as u64) as usize]
    }

    /// What every step of a random run left: the table's bytes, the scan's length and whether it settled.
    fn run(world: &World, seed: u64, on: bool) -> Vec<(Vec<Slot>, u64, bool)> {
        batch_path();
        TEST_ON.with(|t| t.set(Some(on)));
        let mut rng = Rng(seed);
        let mut dev = 0;
        let mut table = vec![EMPTY; MOST];
        let mut out = Vec::new();
        for step in 0..600 {
            match rng.below(6) {
                // Every remembered address is older than the tables now: the batch scan leaves its slot.
                0 | 1 => stamp_memo::note_import_retired(),
                2 => {
                    dev ^= 1;
                    retire_imports(CB, CB + CB_SIZE);
                    hold_import(CB, CB_SIZE, 31, CB_DEV[dev]);
                    stamp_memo::note_import_retired();
                }
                3 => crate::list::table_cache::bump_texture((TEX + (rng.below(world.textures) << 16)) as usize),
                4 => crate::frame::test_advance(),
                _ => {}
            }
            // A bind of the same table again now and then.
            if step == 0 || rng.below(4) != 0 {
                for slot in &mut table {
                    *slot = match rng.below(40) {
                        0 | 1 => EMPTY,
                        2 => Slot([0x3f80_0000; 8]),
                        3..=14 => pick(&mut rng, &world.constants),
                        15..=29 => pick(&mut rng, &world.placed),
                        _ => pick(&mut rng, &world.entries),
                    };
                }
            }
            let n = 1 + rng.below(MOST as u64);
            let scanned = super::super::stamp_table(table.as_mut_ptr() as u64, n);
            // SAFETY: `table` is alive; the stamps went through its address.
            let bytes = (0..MOST).map(|i| unsafe { std::ptr::read_volatile(table.as_ptr().add(i)) }).collect();
            out.push((bytes, scanned.len, scanned.settled));
        }
        if dev != 0 {
            retire_imports(CB, CB + CB_SIZE);
            hold_import(CB, CB_SIZE, 31, CB_DEV[0]);
        }
        out
    }

    #[test]
    fn random_tables_hold_the_same_bytes_with_and_without() {
        let _serial = crate::test_serial::lock();
        let world = World::new(32, 8);
        for seed in [0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344, 0xa409_3822_299f_31d0] {
            let off = run(&world, seed, false);
            assert_eq!(ASKED.with(std::cell::Cell::get), [0; 2], "off asks for nothing");
            let on = run(&world, seed, true);
            let [sets, deps] = ASKED.with(std::cell::Cell::get);
            assert!(sets > 500, "the slow loop hardly ran: {sets}");
            assert_eq!(sets, deps, "both stages see every slot");
            for (step, (a, b)) in on.iter().zip(&off).enumerate() {
                assert_eq!(a, b, "seed {seed:#x} step {step}");
            }
        }
    }

    #[test]
    fn each_stage_asks_once_for_every_memo_slot_in_the_list() {
        let _serial = crate::test_serial::lock();
        TEST_ON.with(|t| t.set(Some(true)));
        // Kinds 0, 1 and 2 in turn, and a slot between them that is not in the list.
        let table: Vec<Slot> = (0..48u32)
            .map(|i| Slot([VIEW_TAG, 0x3_f000 + i, ((i / 2 % 3) << 30) | 7, 0, 0, 0, 0, 0]))
            .collect();
        for len in 0..=table.len() / 2 {
            let slow: Vec<u32> = (0..len as u32).map(|i| i * 2).collect();
            ASKED.with(|a| a.set([0; 2]));
            // SAFETY: every index of `slow` is inside `table`.
            let ahead = unsafe { Ahead::begin(table.as_ptr() as u64, &slow) };
            (0..len).for_each(|n| ahead.step(n));
            let want = if len < MIN_SLOTS { 0 } else { (0..len).filter(|i| i % 3 != 1).count() as u64 };
            assert_eq!(ASKED.with(std::cell::Cell::get), [want; 2], "{len} slow slots");
        }
        TEST_ON.with(|t| t.set(None));
    }

    /// Tables of 4 constant views and 4 of 4,096 placed textures whose remembered addresses are a generation old.
    /// The sides take turns table by table (ABBA) on one memo, so both meet the same machine and the same records.
    ///
    /// `cargo nextest run -p victory-gpu --release --run-ignored only bench_slow_ahead --no-capture`
    #[test]
    #[ignore = "timing: ns per table with and without the slow slots' prefetch, warm and cold"]
    fn bench_slow_ahead() {
        let _serial = crate::test_serial::lock();
        let world = World::new(4096, 0);
        batch_path();
        TEST_ON.with(|t| t.set(Some(false)));
        let mut table = vec![EMPTY; 8];
        for chunk in world.placed.chunks(8) {
            table[..chunk.len()].copy_from_slice(chunk);
            super::super::stamp_table(table.as_mut_ptr() as u64, chunk.len() as u64);
        }
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for (mib, tables) in [(0usize, 40_000usize), (4, 8_000), (48, 1_600)] {
            let cold = vec![1u64; mib << 17];
            let mut took = [Vec::new(), Vec::new()];
            ASKED.with(|a| a.set([0; 2]));
            for t in 0..tables {
                if t % 256 == 0 {
                    stamp_memo::note_import_retired();
                }
                let side = usize::from(matches!(t % 4, 1 | 2));
                std::hint::black_box(cold.iter().step_by(8).sum::<u64>());
                for (i, slot) in table.iter_mut().enumerate() {
                    *slot = pick(&mut rng, if i % 2 == 0 { &world.constants } else { &world.placed });
                }
                TEST_ON.with(|s| s.set(Some(side == 1)));
                let start = std::time::Instant::now();
                std::hint::black_box(super::super::stamp_table(table.as_mut_ptr() as u64, 8));
                took[side].push(start.elapsed().as_nanos() as u64);
            }
            let asked = ASKED.with(std::cell::Cell::get)[0] as f64 / took[1].len() as f64;
            let [off, on] = took.map(|mut v| {
                v.sort_unstable();
                let kept = &v[..v.len() - v.len() / 100];
                (v[v.len() / 2], kept.iter().sum::<u64>() as f64 / kept.len() as f64)
            });
            println!(
                "cold {mib:>2} MiB: off p50 {} mean {:.0} ns/table | on p50 {} mean {:.0} | mean x{:.3} | {asked:.1} memo slots asked a table",
                off.0, off.1, on.0, on.1, off.1 / on.1
            );
            assert!(asked > 1.0, "the slow loop hardly ran");
        }
    }
}
