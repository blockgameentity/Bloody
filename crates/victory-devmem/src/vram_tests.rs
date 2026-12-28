use std::cell::RefCell;
use std::collections::HashMap;

use super::*;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> + use<> {
    let m: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    move |k| m.get(k).cloned()
}

#[test]
fn on_when_asked_on_a_discrete_gpu_and_never_on_unified_memory() {
    let env = |p: &[(&str, &str)]| {
        let mut all = vec![("VICTORY_VRAM_POOL", "1")];
        all.extend_from_slice(p);
        self::env(&all)
    };
    assert_eq!(configure(&self::env(&[]), Some(false), 24 * GIB), Err(Off::Switch), "off by default");
    let c = configure(&env(&[]), Some(false), 24 * GIB).unwrap();
    assert_eq!(c.budget, 6 * GIB, "a quarter of a 24 GiB card");
    assert_eq!(c.max_demotions, DEFAULT_MAX_DEMOTIONS);
    // A 6 GB card (GTX 1060): 1.5 GiB for title buffers, the rest stays for render targets and textures.
    assert_eq!(configure(&env(&[]), Some(false), 6 * GIB).unwrap().budget, 6 * GIB / 4);
    // Steam Deck / any APU: zero-copy stays, whatever the switch says.
    assert_eq!(configure(&env(&[("VICTORY_VRAM_POOL", "1")]), Some(true), 16 * GIB), Err(Off::Uma));
    assert_eq!(configure(&env(&[]), None, 0), Err(Off::NoDevice));
    assert_eq!(configure(&env(&[]), Some(false), 512 * MIB).unwrap().budget, MIN_BUDGET);
}

#[test]
fn switches_that_turn_it_off() {
    let off = |pairs: &[(&str, &str)]| {
        let mut all = vec![("VICTORY_VRAM_POOL", "1")];
        all.extend_from_slice(pairs);
        configure(&env(&all), Some(false), 24 * GIB).err()
    };
    assert_eq!(off(&[("VICTORY_VRAM_POOL", "0")]), Some(Off::Switch));
    assert_eq!(off(&[("VICTORY_VRAM_POOL", "off")]), Some(Off::Switch));
    assert_eq!(off(&[("VICTORY_PHYS_IMPORT", "0")]), Some(Off::NoPhysImport));
    assert_eq!(off(&[("VICTORY_PHYS_IMPORT", "check")]), Some(Off::NoPhysImport));
    assert_eq!(off(&[("VICTORY_CAPTURE", "auto")]), Some(Off::Capture));
    assert_eq!(off(&[("VICTORY_CAPTURE", "0")]), None);
    assert_eq!(off(&[("VICTORY_SPARSE_WINDOW", "1")]), Some(Off::SparseWindow));
    assert_eq!(off(&[("VICTORY_SPARSE_WINDOW", "1"), ("VICTORY_VRAM_SPARSE", "1")]), None, "VICTORY_VRAM_SPARSE composes the pool with the window");
    assert_eq!(off(&[("VICTORY_VRAM_SPARSE", "1")]), None);
    let exec = [("VICTORY_DEVMEM", "1"), ("VICTORY_DEVMEM_EXEC", "1"), ("VICTORY_DEVMEM_POOL", "1")];
    assert_eq!(off(&exec), Some(Off::ExecutorOwnsPool));
    assert_eq!(off(&exec[..2]), None, "the executor without the pool switch leaves the pool to us");
    let c = configure(&env(&[("VICTORY_VRAM_POOL", "1"), ("VICTORY_VRAM_POOL_MAX_MIB", "300"), ("VICTORY_VRAM_POOL_DEMOTIONS", "2")]), Some(false), 24 * GIB).unwrap();
    assert_eq!((c.budget, c.max_demotions), (300 * MIB, 2));
}

const POOL: (u64, u64) = (0xf0_86c0_0000, 3_542_286_336);
fn in_pool(va: u64, len: u64) -> bool {
    va >= POOL.0 && va + len <= POOL.0 + POOL.1
}

fn cfg() -> Config {
    Config { budget: 512 * MIB, max_demotions: 2, pressure_margin_pct: 5 }
}

fn none() -> Vec<(u64, u64)> {
    Vec::new()
}

#[test]
fn a_chunk_goes_to_vram_only_when_every_view_is_in_a_gpu_only_reservation() {
    let book: Book<u32> = Book::default();
    let views = vec![(POOL.0, 64 << 10), (POOL.0 + 0x100_0000, 128 << 10)];
    let ask = Ask { len: 256 * MIB, host_chunk: false, driver_fits: true };
    assert_eq!(decide(&cfg(), &book, 7, 0, &ask, &|| views.clone(), &in_pool), Ok(views.clone()));
    // One alias in the write-combined upload heap: the CPU writes there.
    let shared = || vec![(POOL.0, 64 << 10), (0xf2_0000_0000, 64 << 10)];
    assert_eq!(decide(&cfg(), &book, 7, 0, &ask, &shared, &in_pool), Err(Refuse::SharedView));
    assert!(Refuse::SharedView.lasting() && !Refuse::Budget.lasting());
    // Pages shown nowhere yet are fine: a later view is protected when it is mapped.
    assert_eq!(decide(&cfg(), &book, 7, 0, &ask, &none, &in_pool), Ok(vec![]));
    assert_eq!(decide(&cfg(), &book, 7, 0, &Ask { host_chunk: true, ..ask }, &none, &in_pool), Err(Refuse::HostFirst));
    assert_eq!(decide(&cfg(), &book, 7, 0, &Ask { driver_fits: false, ..ask }, &none, &in_pool), Err(Refuse::DriverBudget));
    // The books are not walked for a chunk that cannot go anyway.
    let walked = std::cell::Cell::new(false);
    let views_walk = || {
        walked.set(true);
        vec![]
    };
    let _ = decide(&cfg(), &book, 7, 0, &Ask { len: GIB, ..ask }, &views_walk, &in_pool);
    assert!(!walked.get());
}

#[test]
fn the_budget_counts_live_chunks_and_a_demoted_chunk_is_freed_from_it() {
    let mut book: Book<u32> = Book::default();
    let ask = Ask { len: 256 * MIB, host_chunk: false, driver_fits: true };
    book.insert((7, 0), 1, 256 * MIB);
    book.insert((7, 256 * MIB), 2, 256 * MIB);
    assert_eq!(decide(&cfg(), &book, 8, 0, &ask, &none, &in_pool), Err(Refuse::Budget));
    let m = Mock::default();
    assert_eq!(demote(&mut book, (7, 0), Cause::Pressure, false, &m), Outcome::Moved { written: 128 * MIB });
    assert_eq!(decide(&cfg(), &book, 8, 0, &ask, &none, &in_pool), Ok(vec![]));
    // The demoted chunk itself never comes back this run (no ping-pong).
    assert_eq!(decide(&cfg(), &book, 7, 0, &ask, &none, &in_pool), Err(Refuse::Demoted));
    assert_eq!(book.cpu_demotions, 0, "pressure is not a broken declaration");
}

#[derive(Default)]
struct Mock {
    log: RefCell<Vec<String>>,
    fail_read: bool,
}

impl Mover<u32> for Mock {
    fn retract(&self, c: &u32, held: bool) {
        self.log.borrow_mut().push(format!("retract {c} held={held}"));
    }
    fn wait_gpu(&self) {
        self.log.borrow_mut().push("wait".into());
    }
    fn readback(&self, c: &u32, backing: u64, start: u64, len: u64) -> Result<u64, String> {
        self.log.borrow_mut().push(format!("readback {c} {backing} {start:#x} {len:#x}"));
        if self.fail_read { Err("device lost".into()) } else { Ok(len / 2) }
    }
    fn unprotect(&self, r: &[(u64, u64)]) {
        self.log.borrow_mut().push(format!("unprotect {r:x?}"));
    }
    fn forget(&self, r: &[(u64, u64)]) {
        self.log.borrow_mut().push(format!("forget {r:x?}"));
    }
    fn retire(&self, c: u32) {
        self.log.borrow_mut().push(format!("retire {c}"));
    }
}

#[test]
fn a_cpu_touch_demotes_in_order_and_every_alias_is_unprotected() {
    let mut book: Book<u32> = Book::default();
    book.insert((7, 0), 1, 256 * MIB);
    let a = POOL.0;
    let b = POOL.0 + 0x4000_0000;
    // Two aliases of the same pages (the pool maps one page under several resources).
    assert_eq!(book.add_views((7, 0), &[(a, 128 << 10), (b, 64 << 10)]), vec![(a, 128 << 10), (b, 64 << 10)]);
    assert!(book.add_views((7, 0), &[(a, 64 << 10)]).is_empty(), "already protected: not counted twice");
    assert_eq!(book.owner(b + 100), Some((7, 0)));
    let m = Mock::default();
    assert_eq!(demote(&mut book, (7, 0), Cause::Cpu, true, &m), Outcome::Moved { written: 128 * MIB });
    assert_eq!(
        *m.log.borrow(),
        vec![
            "retract 1 held=true".to_string(),
            "wait".into(),
            format!("readback 1 7 0x0 {:#x}", 256 * MIB),
            format!("unprotect [({a:x}, 20000), ({b:x}, 10000)]"),
            "retire 1".into(),
        ]
    );
    assert_eq!(book.owner(a), None);
    assert!(book.was_freed(b), "a second thread parked on the alias retries");
    assert_eq!((book.cpu_demotions, book.placed_bytes, book.len()), (1, 0, 0));
    assert_eq!(demote(&mut book, (7, 0), Cause::Cpu, false, &m), Outcome::Missing);
}

#[test]
fn a_lost_vram_copy_keeps_the_views_protected() {
    let mut book: Book<u32> = Book::default();
    book.insert((7, 0), 1, 256 * MIB);
    book.add_views((7, 0), &[(POOL.0, 64 << 10)]);
    let m = Mock { fail_read: true, ..Mock::default() };
    assert_eq!(demote(&mut book, (7, 0), Cause::Cpu, false, &m), Outcome::Lost);
    assert!(!m.log.borrow().iter().any(|l| l.starts_with("unprotect")), "never shows zeros");
    assert!(book.is_lost(POOL.0) && !book.was_freed(POOL.0));
}

#[test]
fn a_freed_backing_is_retired_without_a_readback() {
    let mut book: Book<u32> = Book::default();
    book.insert((7, 0), 1, 256 * MIB);
    book.insert((9, 0), 2, 256 * MIB);
    book.add_views((9, 0), &[(POOL.0, 64 << 10)]);
    assert_eq!(book.dead(&|c| *c == 2), vec![(9, 0)]);
    let m = Mock::default();
    assert_eq!(demote(&mut book, (9, 0), Cause::Dead, false, &m), Outcome::Moved { written: 0 });
    assert!(!m.log.borrow().iter().any(|l| l.starts_with("readback") || l == "wait"));
    assert!(m.log.borrow().iter().any(|l| l.starts_with("forget")), "the trap forgets the views");
    assert!(!m.log.borrow().iter().any(|l| l.starts_with("unprotect")), "an address of a freed backing may show other memory now");
}

/// A span import or a texture read never crosses from host memory into a protected view, nor from a
/// protected view into whatever lies after it.
#[test]
fn a_readable_span_stops_at_the_edge_of_protected_views() {
    let mut book: Book<u32> = Book::default();
    let g = 64u64 << 10;
    let base = POOL.0;
    book.insert((7, 0), 1, MIB);
    book.add_views((7, 0), &[(base + 4 * g, 3 * g), (base + 10 * g, g)]);
    let far = base + 64 * g;
    assert_eq!(book.readable_end(base, far), base + 4 * g, "host memory before the view");
    assert_eq!(book.readable_end(base + 4 * g + 100, far), base + 7 * g, "the protected stretch");
    assert_eq!(book.readable_end(base + 7 * g, far), base + 10 * g, "the next view");
    assert_eq!(book.readable_end(base + 11 * g, far), far, "nothing after");
    assert_eq!(book.readable_end(base, base + 2 * g), base + 2 * g, "the asked end wins");
}

/// The published-ranges form answers exactly as the book does, for every start and end.
#[test]
fn the_published_ranges_answer_like_the_book() {
    let mut book: Book<u32> = Book::default();
    let g = 64u64 << 10;
    let base = POOL.0;
    book.insert((7, 0), 1, MIB);
    book.add_views((7, 0), &[(base + 4 * g, 3 * g), (base + 10 * g, g), (base + 12 * g, g)]);
    let ranges = book.owner_ranges();
    assert_eq!(ranges.len(), 3);
    for s in (0..20 * g).step_by(g as usize / 4) {
        for e in [s + 1, s + g, s + 5 * g, 30 * g] {
            let (va, end) = (base + s, base + e);
            assert_eq!(readable_end_in(&ranges, va, end), book.readable_end(va, end), "va +{s:#x} end +{e:#x}");
        }
    }
    assert_eq!(readable_end_in(&[], base, base + g), base + g);
}

#[test]
fn an_aborted_chunk_gives_its_views_back_without_touching_the_backing() {
    let mut book: Book<u32> = Book::default();
    book.insert((7, 0), 1, MIB);
    book.add_views((7, 0), &[(POOL.0, 64 << 10)]);
    let m = Mock::default();
    assert_eq!(demote(&mut book, (7, 0), Cause::Abort, false, &m), Outcome::Moved { written: 0 });
    let log = m.log.borrow();
    assert!(!log.iter().any(|l| l.starts_with("readback") || l == "wait"), "zero VRAM must not overwrite the backing");
    assert!(log.iter().any(|l| l.starts_with("unprotect")));
    assert_eq!(book.cpu_demotions, 0);
}

#[test]
fn the_breaker_stops_new_chunks_after_too_many_cpu_touches() {
    let mut book: Book<u32> = Book::default();
    let m = Mock::default();
    for i in 0..2 {
        book.insert((i, 0), i as u32, MIB);
        demote(&mut book, (i, 0), Cause::Cpu, false, &m);
    }
    let ask = Ask { len: MIB, host_chunk: false, driver_fits: true };
    assert_eq!(decide(&cfg(), &book, 50, 0, &ask, &none, &in_pool), Err(Refuse::Breaker));
}

#[test]
fn a_remap_drops_the_views_it_replaced_and_lookup_is_by_backing_offset() {
    let mut book: Book<u32> = Book::default();
    book.insert((7, 0), 1, 256 * MIB);
    book.insert((7, 256 * MIB), 2, 214 * MIB);
    assert_eq!(book.chunk_for(7, 256 * MIB + 5), Some((7, 256 * MIB)));
    assert_eq!(book.chunk_for(7, 255 * MIB), Some((7, 0)));
    assert_eq!(book.chunk_for(7, 470 * MIB), None, "past the last chunk");
    assert_eq!(book.chunk_for(8, 0), None);
    book.add_views((7, 0), &[(POOL.0, 4 * GRANULE)]);
    let gone = book.drop_views_in(POOL.0 + GRANULE, POOL.0 + 3 * GRANULE);
    assert_eq!(gone, vec![POOL.0 + GRANULE, POOL.0 + 2 * GRANULE]);
    assert_eq!(book.protected_granules(), 2);
    assert_eq!(book.get((7, 0)).unwrap().granules.len(), 2);
}

#[test]
fn the_coldest_chunk_is_the_pressure_victim() {
    let mut book: Book<u32> = Book::default();
    book.insert((1, 0), 1, MIB);
    book.tick = 5;
    book.insert((2, 0), 2, MIB);
    book.tick = 9;
    book.touch((1, 0));
    assert_eq!(book.coldest(), Some((2, 0)));
    assert!(under_pressure(1000, 960, 5));
    assert!(!under_pressure(1000, 900, 5));
    assert!(!under_pressure(0, 900, 5), "no budget figure: never pressure");
}

#[test]
fn readback_skips_zero_blocks_over_holes_only() {
    let block = 4;
    let mut vram = vec![0u8; 16];
    vram[5] = 9; // block 1 non-zero
    // Backing: block 2 holds data (old bytes the GPU zeroed), blocks 0 and 3 are holes.
    let hole = |off: u64, _len: u64| off != 0x1000 + 8;
    assert_eq!(blocks_to_write(&vram, 0x1000, block, &hole), vec![(4, 8)]);
    assert!(blocks_to_write(&[0u8; 16], 0, block, &|_, _| true).is_empty(), "an all-zero chunk over holes writes nothing");
}

#[test]
fn initial_data_segments_are_clipped_to_the_chunk() {
    let data = [(0, 0x1000), (0x3000, 0x2000), (0x4800, 0x100), (0x9000, 0x1000)];
    assert_eq!(upload_segments(&data, 0x2000, 0x6000), vec![(0x1000, 0x2000)]);
    assert!(upload_segments(&[], 0, 0x1000).is_empty(), "a fresh backing is all holes: zero fill only");
}

#[test]
fn blood_devmem_ops_match_rust_for_blocks_and_upload_segments() {
    let mut vram = vec![0u8; 4 * 4096 + 37];
    vram[4096 + 1024] = 0x42;
    vram[3 * 4096 + 4095] = 1;
    let hole = |off: u64, _len: u64| off != 0x2000;
    assert_eq!(
        blocks_to_write(&vram, 0, 4096, &hole),
        blocks_to_write_rust(&vram, 0, 4096, &hole)
    );
    let data = [(0, 0x1000), (0x2000, 0x1000), (0x3000, 0x2000), (0x4800, 0x1000), (0x9000, 0x1000)];
    assert_eq!(
        upload_segments(&data, 0x1800, 0x8000),
        upload_segments_rust(&data, 0x1800, 0x8000)
    );
    // Unsorted falls back and still matches Rust.
    let unsorted = [(0x5000, 0x1000), (0x2000, 0x1000), (0x2800, 0x1000)];
    assert_eq!(
        upload_segments(&unsorted, 0x1000, 0x8000),
        upload_segments_rust(&unsorted, 0x1000, 0x8000)
    );
}
