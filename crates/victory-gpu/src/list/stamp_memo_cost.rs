//! What the two backends of the stamp memo cost on the same work: the Rust sets of two (`VICTORY_BLOOD_STAMP_MEMO=0`)
//! against the Blood table (default), paired block by block, with the bytes each one allocates.
//!
//! `bench_blood_stamp_*` runs one backend after the other and lets each fill its memo as it goes, so frequency drift and
//! evictions are in its ratios. Here both memos hold the same records, a load names only records *both* kept, the arms
//! alternate in ABBA order, and every timed pass must be answered whole. Before a case is timed each arm runs it alone,
//! with the other backend's memo not even allocated, and the counters must say that memo answered every slot.
//!
//! "Blood" is not one thing (`Layer::runs`): the scan of a table stamped for the shared table cache, which is the way of
//! a run, reads the Blood table with a scanner written in Rust. Only the scan without recording calls the batch kernel.
//!
//! Records are placed textures (2 of 3) and table entries (1 of 3). Constant views are left out: a run answers them from
//! `stamp_cbv` before the memo, which is off in tests. Their stamp words are in place, as in 92 % of a run's hits; the
//! path that writes is compared, not timed, by the test below.
//!
//! `scripts/shell taskset -c 2 cargo nextest run -p victory-gpu --release --run-ignored only --no-capture bench_stamp_memo_cost`
//! (build with `--no-run` first, or the compiler is pinned to that core too)

use std::mem::{offset_of, size_of, size_of_val};
use std::time::{Duration, Instant};

use super::super::*;
use super::{COLD_MIB, Rng, Slots, cool};
use crate::list::table_cache::stamp_table;
use crate::list::{heap_transient, stamp, stamp_witness, table_shared};

const TAG: u32 = 0x4549_5676;
/// Slots of a table (a title table holds ~11).
const LEN: usize = 12;
/// `stamp_witness_counts::C_SKIP`.
const WITNESS_SKIP: usize = 0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arm {
    Rust,
    Blood,
}

const ARMS: [Arm; 2] = [Arm::Rust, Arm::Blood];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Layer {
    /// The lookup and its checks alone (`peek`): no slot is looked at.
    Peek,
    /// One slot at a time (`hit`).
    Hit,
    /// A table (`stamp_table`). `witness`: the slot witnesses are on, as in a run; they answer before the Rust memo.
    Scan { recording: bool, witness: bool },
}

const LAYERS: [Layer; 5] = [
    Layer::Peek,
    Layer::Hit,
    Layer::Scan { recording: false, witness: false },
    Layer::Scan { recording: true, witness: false },
    Layer::Scan { recording: true, witness: true },
];

impl Layer {
    /// The code that answers, for the report.
    fn runs(self, arm: Arm) -> &'static str {
        match (self, arm) {
            (Layer::Peek, Arm::Rust) => "policy::peek, set of 2 [Rust]",
            (Layer::Peek, Arm::Blood) => "blood::peek_raw [Rust] -> stamp_memo_find [Blood kernel]",
            (Layer::Hit, Arm::Rust) => "stamp_memo::hit, set of 2 [Rust]",
            (Layer::Hit, Arm::Blood) => "stamp_memo::hit [Rust] -> stamp_memo_find [Blood kernel]",
            (Layer::Scan { witness: false, .. }, Arm::Rust) => "slot loop -> stamp_memo::hit [Rust]",
            (Layer::Scan { witness: true, .. }, Arm::Rust) => "slot loop -> stamp_witness, then hit [Rust]",
            (Layer::Scan { recording: false, .. }, Arm::Blood) => "stamp_scan_batch [Blood kernel]",
            (Layer::Scan { recording: true, .. }, Arm::Blood) => "scan_batch_record_fast_raw [Rust, over the Blood table]",
        }
    }
}

/// The switches of this thread, put back when dropped.
struct Switches;

impl Switches {
    fn new() -> Self {
        TEST_ON.with(|t| t.set(Some(true)));
        TEST_KIND0.with(|t| t.set(Some(true)));
        TEST_SHARED.with(|t| t.set(Some(false)));
        blood::TEST_BATCH.with(|t| t.set(Some(true)));
        stamp_witness::TEST_ON.with(|t| t.set(Some(false)));
        forget();
        Self
    }
}

impl Drop for Switches {
    fn drop(&mut self) {
        TEST_ON.with(|t| t.set(None));
        TEST_KIND0.with(|t| t.set(None));
        TEST_SHARED.with(|t| t.set(None));
        TEST_TOUCH.with(|t| t.set(None));
        blood::TEST_ON.with(|t| t.set(None));
        blood::TEST_BATCH.with(|t| t.set(None));
        stamp_witness::TEST_ON.with(|t| t.set(None));
        COLD_MIB.with(|c| c.set(0));
        table_shared::set_recording_for_test(false);
        forget();
    }
}

fn forget() {
    clear();
    stamp_witness::clear();
}

fn select(arm: Arm) {
    blood::TEST_ON.with(|t| t.set(Some(arm == Arm::Blood)));
    prefetch::clear_handoff();
}

/// A remembered record and the 32 bytes its stamp left in a slot.
#[derive(Clone, Copy)]
struct Rec {
    memo: Memo,
    slot: [u32; 8],
}

impl Rec {
    fn words(&self) -> [u32; 3] {
        [self.slot[0], self.slot[1], self.slot[2]]
    }
}

fn records(n: usize, rng: &mut Rng) -> Vec<Rec> {
    let mut seen = std::collections::HashSet::new();
    (0..n)
        .map(|i| {
            let placed = i % 3 != 2;
            let words = if placed {
                // The low word of a view's address: 256-byte steps, no order. (A shape number no view has.)
                let mut at = rng.next() as u32 & !0xff;
                while !seen.insert(at) {
                    at = rng.next() as u32 & !0xff;
                }
                [at, 2 << 30 | 0x2fff_0000]
            } else {
                [i as u32, 0x2aaa_0001]
            };
            let target = 0x72_0000_0000 + ((i as u64) << 16);
            let dev = 0xd900_0000_0000 + ((i as u64) << 16);
            let key = target as usize;
            let keys = match (placed, i % 8) {
                (false, _) => [0, 0],
                (true, 0) => [key, key + 64],
                (true, _) => [key, 0],
            };
            let size = if placed { 0 } else { 256 };
            let word6 = if placed { 1 + i as u32 } else { 0 };
            let memo = Memo {
                words,
                frees: if placed { 0 } else { crate::descriptor::entry_frees(words[0]) },
                has_target: true,
                volatile: false,
                keys,
                epochs: keys.map(|k| if k == 0 { 0 } else { table_shared::key_epoch(k) }),
                frame: crate::frame::current(),
                gens: gens_now(),
                target,
                dev,
                owner_note: if placed { target } else { 0 },
                size,
                full: 0,
                word6,
                tile: None,
                tex: if placed { word6 } else { 0 },
            };
            let seal = stamp::seal_of(words[0], words[1]);
            let slot = [TAG, words[0], words[1], size, dev as u32, (dev >> 32) as u32, word6, seal];
            Rec { memo, slot }
        })
        .collect()
}

/// Puts every record in the memo of `arm`, the way a whole stamp does.
fn fill(arm: Arm, recs: &[Rec]) {
    select(arm);
    for r in recs {
        l1_put(set(r.words()), r.memo);
    }
}

fn fill_both(recs: &[Rec]) {
    for arm in ARMS {
        fill(arm, recs);
    }
}

/// The records both memos still hold (a set of two evicts long before the table is full).
fn kept_by_both(recs: &[Rec]) -> (usize, usize, Vec<Rec>) {
    let rust = |r: &Rec| {
        let s = set(r.words());
        MEMO.with(|m| m.borrow().as_ref().is_some_and(|t| t[s].iter().any(|m| m.words == r.memo.words)))
    };
    let blood = |r: &Rec| blood::lookup(r.memo.words).is_some();
    let n = |f: &dyn Fn(&Rec) -> bool| recs.iter().filter(|r| f(r)).count();
    (n(&rust), n(&blood), recs.iter().filter(|r| rust(r) && blood(r)).copied().collect())
}

/// Bytes a thread's memo has allocated, by what a hit reads: tags, the line it checks, the rest.
#[derive(Debug)]
struct Bytes {
    slots: usize,
    live: usize,
    tags: usize,
    hot: usize,
    cold: usize,
}

fn bytes(arm: Arm) -> Bytes {
    match arm {
        Arm::Rust => MEMO.with(|m| {
            let m = m.borrow();
            let t = m.as_deref().expect("the Rust memo is filled");
            assert_eq!((size_of::<Memo>(), offset_of!(Memo, dev)), (128, 64), "one line of checks, one of stamp words");
            let slots = t.len() * 2;
            assert_eq!(slots, (policy::l1_mask() + 1) * 2);
            assert_eq!(size_of_val(t), slots * 128);
            let live = t.iter().flatten().filter(|m| m.words != [0; 2]).count();
            Bytes { slots, live, tags: 0, hot: slots * 64, cold: slots * 64 }
        }),
        Arm::Blood => {
            use victory_blood::stamp_memo::{StampCold, StampHot};
            let (slots, live, all, hot_and_tags) = blood::memory_stats();
            let b = Bytes {
                slots,
                live,
                tags: slots + 16,
                hot: slots * size_of::<StampHot>(),
                cold: slots * size_of::<StampCold>(),
            };
            assert_eq!((b.tags + b.hot, b.tags + b.hot + b.cold), (hot_and_tags, all));
            b
        }
    }
}

fn read(slot: u64) -> [u32; 8] {
    // SAFETY: a 32-byte slot of the caller's own buffer.
    unsafe { (slot as *const [u32; 8]).read_volatile() }
}

fn write(slot: u64, to: [u32; 8]) {
    // SAFETY: as `read`.
    unsafe { (slot as *mut [u32; 8]).write_volatile(to) };
}

/// Fills `tables` tables with records of `from`. The first slot holds a placed view: made-up table entries name no live
/// view, and four of them in front would not look like a table to the Rust scan.
fn lay_out(from: &[Rec], tables: usize, rng: &mut Rng) -> Slots {
    let slots = Slots::new(tables * LEN);
    for i in 0..tables * LEN {
        let r = loop {
            let r = &from[rng.below(from.len() as u64) as usize];
            if i % LEN != 0 || r.slot[2] >> 30 == 2 {
                break r;
            }
        };
        write(slots.at(i), r.slot);
    }
    slots
}

fn snapshot(slots: &Slots, tables: usize) -> Vec<[u32; 8]> {
    (0..tables * LEN).map(|i| read(slots.at(i))).collect()
}

/// Runs `layer` over `n` tables from `first`; how many slots were answered.
#[inline(never)]
fn pass(layer: Layer, slots: &Slots, first: usize, n: usize) -> u64 {
    // SAFETY: a slot of the bench's own buffer.
    let words = |at: u64| unsafe { (at as *const [u32; 3]).read() };
    let each = (first * LEN..(first + n) * LEN).map(|i| slots.at(i));
    match layer {
        Layer::Peek => {
            let (frame, world) = (crate::frame::current(), gens_now());
            each.map(|at| u64::from(std::hint::black_box(peek(words(at), frame, world)).is_ok())).sum()
        }
        Layer::Hit => each.map(|at| u64::from(hit(at, words(at), None) == Some(Stamp::Done))).sum(),
        Layer::Scan { recording, .. } => (first..first + n)
            .map(|t| {
                if recording {
                    table_shared::set_recording_for_test(true);
                }
                let s = stamp_table(slots.at(t * LEN), LEN as u64);
                if recording {
                    // Also empties the list of textures, as the table cache does after each table.
                    table_shared::set_recording_for_test(false);
                }
                if s.settled { s.len } else { 0 }
            })
            .sum(),
    }
}

/// Runs the case with `arm` alone and fails unless its memo, through the path `Layer::runs` names, answered every slot.
fn prove(layer: Layer, arm: Arm, recs: &[Rec], slots: &Slots, tables: usize) {
    forget();
    fill(arm, recs);
    match arm {
        Arm::Rust => assert_eq!(blood::memory_stats(), (0, 0, 0, 0), "no Blood table exists"),
        Arm::Blood => assert!(MEMO.with(|m| m.borrow().is_none()), "no Rust sets exist"),
    }
    let all = (tables * LEN) as u64;
    // The first pass marks the pages the tables name (`UNINDEXED`), without which the batch scan declines a slot.
    assert_eq!(pass(layer, slots, 0, tables), all);
    let (memo, witness) = (totals(), stamp_witness::totals_all());
    assert_eq!(pass(layer, slots, 0, tables), all, "{layer:?} {arm:?}: a slot went unanswered");
    let now = totals();
    let d = |c: C| now[c as usize] - memo[c as usize];
    let skipped = stamp_witness::totals_all()[WITNESS_SKIP] - witness[WITNESS_SKIP];
    let missed = d(C::MissAbsent) + d(C::MissFrame) + d(C::MissKey) + d(C::MissEntry) + d(C::Readdress);
    assert_eq!((missed, d(C::Fill)), (0, 0), "{layer:?} {arm:?}");
    if layer != Layer::Peek {
        assert_eq!(d(C::Hit) + skipped, all, "{layer:?} {arm:?}: something else answered");
        assert_eq!(d(C::Unwritten), d(C::Hit), "{layer:?} {arm:?}: a slot was written");
    }
    if let (Layer::Scan { recording, .. }, Arm::Blood) = (layer, arm) {
        assert_eq!(skipped, 0, "the batch scan comes before the witnesses");
        assert!(blood::record_batch_enabled(), "VICTORY_BLOOD_STAMP_RECORD_BATCH=0 is another path");
        for t in 0..tables {
            let (at, mut slow) = (slots.at(t * LEN), [0u32; LEN]);
            // SAFETY: a whole table, and room for each of its slots.
            let st = unsafe {
                if recording {
                    blood::scan_table_record_raw(at, LEN, slow.as_mut_ptr(), LEN)
                } else {
                    blood::scan_table_raw(at, LEN, slow.as_mut_ptr(), LEN)
                }
            }
            .expect("the batch scan ran");
            assert_eq!((st.hits, st.slow_count), (LEN as u64, 0), "the batch scan alone answers the table");
            // Only the recording scanner names textures, and every table starts with one.
            assert_eq!(st.tex_count != 0, recording);
        }
        table_shared::set_recording_for_test(false);
    }
    println!("    {arm:?} {} (memo {}, witness {skipped} of {all})", layer.runs(arm), d(C::Hit));
}

#[derive(Clone, Copy)]
struct Case {
    label: &'static str,
    records: usize,
    tables: usize,
    cold: bool,
}

const COLD_TABLES: usize = 32;

/// ns a slot of one block of `arm`.
fn block(layer: Layer, arm: Arm, slots: &Slots, case: Case, round: usize) -> f64 {
    select(arm);
    let (mut spent, mut answered, mut done) = (Duration::ZERO, 0, 0);
    if case.cold {
        let first = round * COLD_TABLES % case.tables;
        for t in first..first + COLD_TABLES {
            cool();
            // The title has just written the table: its lines are warm, the memo's are not.
            std::hint::black_box((0..LEN).fold(0, |a, k| a ^ read(slots.at(t * LEN + k))[0]));
            let at = Instant::now();
            answered += pass(layer, slots, t, 1);
            spent += at.elapsed();
            done += LEN as u64;
        }
    } else {
        // Untimed: the other arm's block has left its own memo in the caches.
        pass(layer, slots, 0, case.tables);
        let at = Instant::now();
        for _ in 0..(4096 / case.tables).max(1) {
            answered += pass(layer, slots, 0, case.tables);
            done += (case.tables * LEN) as u64;
        }
        spent = at.elapsed();
    }
    assert_eq!(answered, done, "{layer:?} {arm:?}: a timed slot went unanswered");
    spent.as_nanos() as f64 / done as f64
}

/// The 10th, 50th and 90th percentile.
fn spread(mut v: Vec<f64>) -> [f64; 3] {
    v.sort_unstable_by(f64::total_cmp);
    [10, 50, 90].map(|p| v[(v.len() - 1) * p / 100])
}

fn verdict([lo, _, hi]: [f64; 3]) -> &'static str {
    if lo > 1.0 {
        "Blood faster"
    } else if hi < 1.0 {
        "Rust faster"
    } else {
        "not told apart"
    }
}

fn measure(layer: Layer, slots: &Slots, case: Case) {
    let mut ns = [Vec::new(), Vec::new()];
    let mut ratios = Vec::new();
    for round in 0..if case.cold { 8 } else { 24 } {
        let (a, b) = if round % 2 == 0 { (Arm::Rust, Arm::Blood) } else { (Arm::Blood, Arm::Rust) };
        for pair in [[a, b], [b, a]] {
            let mut took = [0.0; 2];
            for arm in pair {
                took[arm as usize] = block(layer, arm, slots, case, round);
            }
            ns[0].push(took[0]);
            ns[1].push(took[1]);
            ratios.push(took[0] / took[1]);
        }
    }
    let pairs = ratios.len();
    let [rust, blood] = ns.map(|v| spread(v)[1]);
    let r = spread(ratios);
    println!(
        "    => Rust {rust:7.2} | Blood {blood:7.2} ns/slot | Rust/Blood x{:.2} [{:.2}, {:.2}] over {pairs} pairs: {}",
        r[1],
        r[0],
        r[2],
        verdict(r)
    );
}

type Peeked = Result<([usize; 2], [u32; 2], bool, u32, u64, u32, u32), NoPeek>;

fn peeked(arm: Arm, words: [u32; 3]) -> Peeked {
    select(arm);
    peek(words, crate::frame::current(), gens_now())
        .map(|p| (p.keys, p.epochs, p.volatile, p.frees, p.dev, p.size, p.word6))
}

#[test]
#[ignore = "timing: Rust and Blood stamp memo paired on the same tables, with their bytes"]
fn bench_stamp_memo_cost() {
    if cfg!(debug_assertions) {
        panic!("a debug build says nothing about cost: run it with --release");
    }
    let _serial = crate::test_serial::lock();
    let _switches = Switches::new();
    println!(
        "avx2 {} | prefetch {} | title addresses {}",
        std::arch::is_x86_feature_detected!("avx2"),
        prefetch::enabled(),
        crate::resource::title_stamp::fast_enabled()
    );
    for case in [
        Case { label: "small", records: 256, tables: 32, cold: false },
        Case { label: "middle", records: 4_096, tables: 1_024, cold: false },
        Case { label: "wide", records: 12_288, tables: 4_096, cold: false },
        Case { label: "wide, caches cold", records: 12_288, tables: 1_024, cold: true },
    ] {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ case.records as u64);
        let recs = records(case.records, &mut rng);
        let world = (gens_now(), crate::frame::current());
        forget();
        fill_both(&recs);
        let (rust, blood, both) = kept_by_both(&recs);
        println!("\n== {}: {} records, {} tables of {LEN} ==", case.label, case.records, case.tables);
        println!("  kept: Rust {rust}, Blood {blood}, by both (used) {}", both.len());
        for arm in ARMS {
            let b = bytes(arm);
            let all = b.tags + b.hot + b.cold;
            println!(
                "  {arm:?} {} slots, {} live: tags {} + hot {} + cold {} = {all} B ({:.0} B a live record)",
                b.slots,
                b.live,
                b.tags,
                b.hot,
                b.cold,
                all as f64 / b.live as f64
            );
        }
        for r in &both {
            let rust = peeked(Arm::Rust, r.words());
            assert!(rust.is_ok());
            assert_eq!(rust, peeked(Arm::Blood, r.words()));
        }
        let slots = lay_out(&both, case.tables, &mut rng);
        assert!(!heap_transient::indexed(slots.at(0)), "a root table's slots, not the heap's");
        let before = snapshot(&slots, case.tables);
        for layer in LAYERS {
            let witness = matches!(layer, Layer::Scan { witness: true, .. });
            // (`Some(true)` would turn the batch scan off: on is asked of the environment, as in a run.)
            stamp_witness::TEST_ON.with(|t| t.set(if witness { None } else { Some(false) }));
            assert_eq!(stamp_witness::enabled(), witness, "VICTORY_SLOT_WITNESS must be unset");
            println!("  {layer:?}");
            for arm in ARMS {
                prove(layer, arm, &recs, &slots, case.tables);
                assert!(snapshot(&slots, case.tables) == before, "{layer:?} {arm:?} changed a table");
            }
            forget();
            fill_both(&recs);
            // The marks `forget` cleared, and the witnesses.
            for arm in ARMS {
                select(arm);
                pass(Layer::Hit, &slots, 0, case.tables);
                pass(layer, &slots, 0, case.tables);
            }
            COLD_MIB.with(|c| c.set(if case.cold { 48 } else { 0 }));
            measure(layer, &slots, case);
            assert!(snapshot(&slots, case.tables) == before, "{layer:?}: a timed pass changed a table");
        }
        assert_eq!((gens_now(), crate::frame::current()), world, "the world moved under the bench");
    }
}

/// Records gone stale in every way the memo checks without asking the import tables, in slots whose stamp words are
/// missing, wrong or not ours: both backends give the same answer and leave the same bytes, slot by slot and by table.
#[test]
fn rust_and_blood_answer_a_random_stream_alike() {
    let _serial = crate::test_serial::lock();
    let _switches = Switches::new();
    // A texture's image exists: the first stamp of a frame is a touch.
    TEST_TOUCH.with(|t| t.set(Some(true)));
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut recs = records(2_048, &mut rng);
    for r in &mut recs {
        let m = &mut r.memo;
        match (rng.below(8), m.keys[0] != 0) {
            (0, true) => m.frame = m.frame.wrapping_add(1),
            (1, true) => m.epochs[0] = m.epochs[0].wrapping_add(1),
            (2, true) => (m.frame, m.volatile) = (m.frame.wrapping_add(1), true),
            (0..=2, false) => m.frees = m.frees.wrapping_add(1),
            _ => {}
        }
    }
    fill_both(&recs);
    let (_, _, both) = kept_by_both(&recs);
    assert!(both.len() > 1_500, "{} records left", both.len());
    for r in &both {
        assert_eq!(peeked(Arm::Rust, r.words()), peeked(Arm::Blood, r.words()));
    }
    let spoil = |slot: &mut [u32; 8], how: u64| match how {
        0 => (slot[4], slot[5]) = (0, 0),
        1 => slot[3] ^= 1,
        2 => slot[6] ^= 1,
        3 => slot[7] ^= 1,
        // Another record by the time the stamp looks again.
        4 => slot[2] ^= 1,
        _ => {}
    };

    let one = Slots::new(1);
    let (mut missed, mut done, mut nothing) = (0, 0, 0);
    for i in 0..20_000 {
        let r = both[rng.below(both.len() as u64) as usize];
        let mut slot = r.slot;
        spoil(&mut slot, rng.below(10));
        let [rust, blood] = ARMS.map(|arm| {
            select(arm);
            write(one.at(0), slot);
            (hit(one.at(0), r.words(), None), read(one.at(0)))
        });
        assert_eq!(rust, blood, "step {i}: {slot:x?}");
        match rust.0 {
            None => missed += 1,
            Some(Stamp::Done) => done += 1,
            Some(Stamp::Nothing) => nothing += 1,
            other => panic!("step {i}: {other:?}"),
        }
    }
    assert!(missed > 1_000 && done > 1_000 && nothing > 1_000, "{missed} {done} {nothing}");

    // Stale again, for the scans' own frame renewal.
    fill_both(&recs);
    const TABLES: usize = 500;
    for recording in [false, true] {
        let slots = lay_out(&both, TABLES, &mut rng);
        for i in 0..TABLES * LEN {
            let mut slot = read(slots.at(i));
            // (Not 4: the scan reads the words itself.)
            spoil(&mut slot, [0, 1, 2, 3, 9, 9, 9, 9, 9, 9][rng.below(10) as usize]);
            write(slots.at(i), slot);
        }
        let before = snapshot(&slots, TABLES);
        let [rust, blood] = ARMS.map(|arm| {
            select(arm);
            before.iter().enumerate().for_each(|(i, s)| write(slots.at(i), *s));
            let answered: Vec<u64> =
                (0..TABLES).map(|t| pass(Layer::Scan { recording, witness: false }, &slots, t, 1)).collect();
            (answered, snapshot(&slots, TABLES))
        });
        assert_eq!(rust.0, blood.0, "recording {recording}");
        if let Some(i) = (0..rust.1.len()).find(|&i| rust.1[i] != blood.1[i]) {
            panic!("recording {recording}, slot {i}: {:x?} / {:x?}", rust.1[i], blood.1[i]);
        }
        assert!(rust.1 != before, "the scans had something to write");
    }
}

#[test]
fn a_verdict_needs_nine_pairs_of_ten() {
    let of = |faster: usize| spread((0..100).map(|i| if i < faster { 1.5 } else { 0.9 }).collect());
    assert_eq!(verdict(of(95)), "Blood faster");
    assert_eq!(verdict(of(50)), "not told apart");
    assert_eq!(verdict(of(5)), "Rust faster");
}
