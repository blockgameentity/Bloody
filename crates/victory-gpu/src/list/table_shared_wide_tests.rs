use super::super::*;
use super::{TEST, counts};
use crate::list::{table_cache, table_store};

struct On(bool);

impl On {
    fn set(on: bool) -> Self {
        let was = TEST_ON.with(Cell::get);
        test_on(true);
        table_store::clear();
        TEST.with(|t| t.set(Some(on)));
        Self(was)
    }
}

impl Drop for On {
    fn drop(&mut self) {
        TEST.with(|t| t.set(None));
        table_store::clear();
        test_on(self.0);
    }
}

/// `n` tables of `slots` 32-byte slots above 2^40, where the fill hook tells of none.
fn tables(n: usize, slots: usize) -> (Vec<[u64; 4]>, Vec<u64>) {
    let mem: Vec<[u64; 4]> = (0..n * slots).map(|i| [i as u64 * 0x9E37_79B9 + 1, 2, 3, i as u64]).collect();
    let bases = (0..n).map(|k| mem.as_ptr() as u64 + (k * slots * 32) as u64).collect();
    (mem, bases)
}

/// What a stamp that used `keys` would leave.
fn entry(table: u64, slots: usize, keys: &[usize], volatile: bool, frame: u64) -> Entry {
    Entry {
        hash: content_hash(table, slots as u64),
        len: slots as u16,
        max: table_cache::max_slots_at(table).unwrap() as u16,
        meaning_gen: table_cache::meaning_generation(),
        frame,
        tex: keys.iter().map(|&key| Tex { key, epoch: key_epoch(key), volatile }).collect(),
    }
}

fn hit(table: u64, frame: u64) -> bool {
    matches!(lookup(table, frame), Lookup::Done)
}

/// A table with `keys`, stamped and answered once by the store.
fn settled(table: u64, slots: usize, keys: &[usize], frame: u64) {
    table_store::put_with_fill(table, entry(table, slots, keys, false, frame), 0);
    assert!(hit(table, frame));
}

#[test]
fn a_repeated_table_is_answered_here_until_anything_the_store_checks_changes() {
    let _serial = crate::test_serial::lock();
    let _on = On::set(true);
    let (mut mem, bases) = tables(1, 40);
    let table = bases[0];
    assert!(crate::list::table_fill::fill_gen_at(table).is_none());
    let keys: Vec<usize> = (0..24).map(|i| 0x7_0000_0000 + i * 0x1000).collect();
    let answered = |frame| {
        let before = counts();
        let hit = hit(table, frame);
        let after = counts();
        (hit, after.0 - before.0, after.1 - before.1)
    };
    settled(table, 40, &keys, 7);
    assert_eq!(answered(7), (true, 1, 0), "the store's answer is remembered");
    assert_eq!(answered(8), (true, 1, 0), "a new frame looks at the textures and holds");
    // A retire elsewhere is looked through, one of its own textures is a miss.
    bump_key(0x9_1234_5000);
    assert_eq!(answered(8), (true, 1, 0));
    bump_key(keys[23]);
    assert_eq!(answered(8), (false, 0, 1));
    // The bytes.
    settled(table, 40, &keys, 8);
    assert_eq!(answered(8), (true, 1, 0));
    mem[39][3] ^= 1 << 40;
    assert_eq!(answered(8), (false, 0, 1));
    // The meaning log: elsewhere, then under the last slot.
    settled(table, 40, &keys, 8);
    table_cache::bump_meaning_range(0x1000, 0x2000);
    assert_eq!(answered(8), (true, 1, 0));
    table_cache::bump_meaning_range(table + 39 * 32, table + 40 * 32);
    assert_eq!(answered(8), (false, 0, 1));
    // Off: the store answers every time.
    settled(table, 40, &keys, 8);
    TEST.with(|t| t.set(Some(false)));
    assert_eq!(answered(8), (true, 0, 0));
}

#[test]
fn a_cpu_rewritten_or_dirty_texture_is_stamped_again_in_a_new_frame() {
    let _serial = crate::test_serial::lock();
    let _on = On::set(true);
    let (_mem, bases) = tables(1, 12);
    let table = bases[0];
    let keys: Vec<usize> = (0..12).map(|i| 0x8_0000_0000 + i * 0x1000).collect();
    table_store::put_with_fill(table, entry(table, 12, &keys, true, 20), 0);
    assert!(hit(table, 20) && hit(table, 20), "the frame of the stamp");
    assert!(!hit(table, 21), "volatile");
    settled(table, 12, &keys, 21);
    assert!(hit(table, 22));
    // Another thread that remembers the table need not look at its textures again in the same frame.
    std::thread::spawn(move || {
        test_on(true);
        TEST.with(|t| t.set(Some(true)));
        assert!(hit(table, 22), "the store's answer");
        let before = counts().0;
        assert!(hit(table, 22) && hit(table, 23));
        assert_eq!(counts().0 - before, 2);
    })
    .join()
    .unwrap();
}

/// More such tables than the level holds: every one is still answered, by the store if not here, and never by another's entry.
#[test]
fn many_tables_push_each_other_out_and_none_is_answered_for_another() {
    let _serial = crate::test_serial::lock();
    let _on = On::set(true);
    let (mut mem, bases) = tables(600, 12);
    let keys = |k: usize| (0..9).map(|i| 0xA_0000_0000 + (k * 16 + i) * 0x1000).collect::<Vec<_>>();
    for (k, &t) in bases.iter().enumerate() {
        table_store::put_with_fill(t, entry(t, 12, &keys(k), false, 1), 0);
    }
    for _ in 0..3 {
        assert!(bases.iter().all(|&t| hit(t, 1)));
    }
    // Every third table changes, every third loses a texture.
    for k in 0..600 {
        match k % 3 {
            0 => mem[k * 12 + 5][1] ^= 4,
            1 => bump_key(keys(k)[4]),
            _ => {}
        }
    }
    let gone: Vec<usize> = (0..600).filter(|k| k % 3 == 1).map(|k| bucket(keys(k)[4])).collect();
    for (k, &t) in bases.iter().enumerate() {
        // (A retire count is shared by the keys of a bucket.)
        let holds = k % 3 != 0 && !keys(k).iter().any(|&x| gone.contains(&bucket(x)));
        assert_eq!(hit(t, 1), holds, "table {k}");
    }
}

/// A table the title's fill hook tells of, with more textures than the Blood level's entry holds: its generations are what is
/// checked, so a refill or a descriptor write over it is a miss though the bytes are the same.
#[test]
fn a_hooked_table_with_many_textures_holds_until_it_is_filled_or_written_again() {
    let _serial = crate::test_serial::lock();
    let _on = On::set(true);
    const TABLE: u64 = 0x7a_c000_0000;
    // SAFETY: an anonymous mapping at a free low address (the fill hook's books hold 40 bits), left to the process.
    let at = unsafe {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE;
        libc::mmap(TABLE as *mut libc::c_void, 4096, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0)
    };
    assert_eq!(at as u64, TABLE);
    let keys: Vec<usize> = (0..9).map(|i| 0xC_0000_0000 + i * 0x1000).collect();
    let settle = |frame| {
        crate::list::table_fill::note_count(TABLE, 12);
        let fill = current_fill_gen(TABLE, 12);
        assert_ne!(fill, 0);
        table_store::put_with_fill(TABLE, Entry { hash: 0, ..entry(TABLE, 12, &keys, false, frame) }, fill);
        assert!(hit(TABLE, frame), "the store's answer");
    };
    let (hits, fills) = (counts().0, FILL_HITS.get());
    settle(3);
    assert!(hit(TABLE, 3) && hit(TABLE, 4));
    assert_eq!((counts().0 - hits, FILL_HITS.get() - fills), (2, 3));
    crate::list::table_fill::note_count(TABLE, 12);
    assert!(!hit(TABLE, 4), "filled again");
    settle(4);
    table_cache::bump_range(TABLE + 32, TABLE + 64);
    assert!(!hit(TABLE, 4), "a descriptor written");
    settle(4);
    bump_key(keys[8]);
    assert!(!hit(TABLE, 4), "a texture retired");
}

/// CPU nanoseconds of the calling thread.
fn cpu_ns() -> f64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `t` is a live timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut t) };
    t.tv_sec as f64 * 1e9 + t.tv_nsec as f64
}

/// The look-up of a table bound again, level off and on: 48 slots and 24 textures, 64 tables, each bound `BINDS` times a frame a thread.
#[test]
#[ignore = "timing"]
fn bench_table_wide() {
    let _serial = crate::test_serial::lock();
    let _on = On::set(true);
    const N: usize = 64;
    const BINDS: usize = 3;
    let (_mem, bases) = tables(N, 48);
    static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    fn probe(at: u64) -> crate::maps::Probe {
        let (lo, hi) = (RANGE[0].load(Ordering::Relaxed), RANGE[1].load(Ordering::Relaxed));
        if (lo..hi).contains(&at) { crate::maps::Probe::Readable(hi) } else { crate::maps::Probe::Unknown }
    }
    RANGE[0].store(bases[0], Ordering::Relaxed);
    RANGE[1].store(bases[0] + (N * 48 * 32) as u64, Ordering::Relaxed);
    crate::maps::set_title_memory_readable(probe);
    // As `victory-hle` registers them: the generations a hit compares instead of asking again.
    crate::maps::set_title_memory_readable_snapshots(
        || 1,
        || (1, vec![(RANGE[0].load(Ordering::Relaxed), RANGE[1].load(Ordering::Relaxed))]),
        || 1,
        || (1, Vec::new()),
    );
    assert!(crate::list::indirect_stats::readable_gens_quiescent().is_some());
    for (k, &t) in bases.iter().enumerate() {
        let keys: Vec<usize> = (0..24).map(|i| 0xB_0000_0000 + (k * 24 + i) * 0x1000).collect();
        table_store::put_with_fill(t, entry(t, 48, &keys, false, 1), 0);
    }
    let t0 = cpu_ns();
    (0..200_000).for_each(|i| _ = std::hint::black_box(content_hash(bases[i % N], 48)));
    println!("the bytes' hash alone, 48 slots: {:.0} ns", (cpu_ns() - t0) / 200_000.0);
    let frame = AtomicU64::new(2);
    for threads in [1usize, 5] {
        for on in [false, true, false, true, false, true] {
            let first = frame.fetch_add(1000, Ordering::Relaxed);
            let ns: Vec<[f64; 2]> = std::thread::scope(|s| {
                let hs: Vec<_> = (0..threads)
                    .map(|t| {
                        let (bases, frame) = (&bases, first);
                        s.spawn(move || {
                            crate::list::roots::bench::pin(t);
                            test_on(true);
                            TEST.with(|t| t.set(Some(on)));
                            let mut frames: [Vec<f64>; 2] = Default::default();
                            for f in 0..400 {
                                let mut at = cpu_ns();
                                for bind in 0..BINDS {
                                    assert!(bases.iter().all(|&t| hit(t, frame + f)));
                                    if bind == 0 || bind == BINDS - 1 {
                                        let now = cpu_ns();
                                        let binds = if bind == 0 { 1 } else { BINDS - 1 };
                                        frames[usize::from(bind != 0)].push((now - at) / (binds * N) as f64);
                                        at = now;
                                    }
                                }
                            }
                            frames.map(|mut f| {
                                f.sort_by(f64::total_cmp);
                                f[200]
                            })
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mean = |i: usize| ns.iter().map(|n| n[i]).sum::<f64>() / ns.len() as f64;
            println!("table bound again, {threads} thread(s), wide {on}: first of a frame {:.0} ns, later {:.0} ns", mean(0), mean(1));
        }
    }
}
