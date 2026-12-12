//! The chunk translation against what the per-mapping import means: a title
//! address shows the bytes of one (backing, offset), and every device address
//! the plan hands out must resolve to that same (backing, offset).

use super::*;

const PAGE: u64 = 64 << 10;

fn run(va: u64, backing: u64, offset: u64, pages: u64, size_pages: u64) -> PhysRun {
    PhysRun { va, offset, len: pages * PAGE, backing, fd: -1, size: size_pages * PAGE, keep: Arc::new(()) }
}

/// What the old import means: the title shows these runs, so the bytes at
/// `address` are the bytes of `(backing, offset)`.
fn physical_of(runs: &[PhysRun], address: u64) -> Option<(u64, u64)> {
    runs.iter()
        .find(|r| address >= r.va && address < r.va + r.len)
        .map(|r| (r.backing, r.offset + (address - r.va)))
}

/// A device address space for the model: chunk `(backing, index)` gets a base
/// that is the same on every ask and distinct from every other chunk's.
fn device_of(backing: u64, chunk: u64) -> u64 {
    0x4000_0000_0000 + backing * (1 << 36) + chunk * (1 << 32) + 0x1_2340
}

/// The inverse of the model device space: which (backing, offset) a device
/// address reads, given the chunk starts that were handed out.
fn resolve(device: u64, plan: &Plan, backing: u64) -> Option<(u64, u64)> {
    let base = device_of(backing, plan.chunk);
    (device >= base && device - base < plan.len).then(|| (backing, plan.start + (device - base)))
}

/// Every address of every run, sampled: the plan's device address reads the
/// same physical byte the title address does, the window is one chunk and one
/// run, and it is physically contiguous.
fn check_layout(runs: &[PhysRun], chunk: u64, align: u64, max: u64) {
    for r in runs {
        let mut at = r.va;
        while at < r.va + r.len {
            for probe in [at, at + 4095.min(PAGE - 1), at + PAGE / 2] {
                if probe >= r.va + r.len {
                    continue;
                }
                let Some(p) = plan(r, probe, chunk, align, max) else {
                    // Served by the old path: only the tail the alignment cannot cover.
                    assert!(
                        r.offset + (probe - r.va) >= r.size & !(align - 1),
                        "refused {probe:#x} of {:#x}+{:#x}",
                        r.offset,
                        r.len
                    );
                    continue;
                };
                assert!(p.va_lo <= probe && probe < p.va_hi, "the window holds the address");
                assert!(p.va_lo >= r.va && p.va_hi <= r.va + r.len, "the window is inside the run");
                assert!(p.into + (p.va_hi - p.va_lo) <= p.len, "the window is inside the chunk");
                assert_eq!(p.start % (chunk.min(max) & !(align - 1)), 0, "chunks start on their size");
                // The address the shader would be given for `probe`.
                let device = device_of(r.backing, p.chunk) + p.into + (probe - p.va_lo);
                assert_eq!(
                    resolve(device, &p, r.backing),
                    physical_of(runs, probe),
                    "title {probe:#x} must read what the chunk device address {device:#x} reads"
                );
                // The device address is linear over the whole window.
                for edge in [p.va_lo, p.va_hi - 1] {
                    let d = device_of(r.backing, p.chunk) + p.into + (edge - p.va_lo);
                    assert_eq!(resolve(d, &p, r.backing), physical_of(runs, edge));
                }
            }
            at += 3 * PAGE + PAGE / 4;
        }
    }
}

#[test]
fn a_run_inside_one_chunk_is_one_linear_window() {
    let _serial = crate::test_serial::lock();
    let r = run(0x7000_0000_0000, 1, 4 * PAGE, 8, 64);
    let p = plan(&r, 0x7000_0000_0000 + 3 * PAGE, 16 * PAGE, 4096, 1 << 30).unwrap();
    assert_eq!((p.chunk, p.start, p.len), (0, 0, 16 * PAGE));
    assert_eq!((p.va_lo, p.va_hi, p.into), (r.va, r.va + 8 * PAGE, 4 * PAGE));
}

#[test]
fn a_run_across_chunk_boundaries_gives_adjacent_windows_without_gap_or_overlap() {
    let _serial = crate::test_serial::lock();
    // Chunks of 4 pages; the run starts 2 pages into the backing and is 9 long.
    let r = run(0x5000_0000_0000, 7, 2 * PAGE, 9, 40);
    let mut covered = Vec::new();
    for k in 0..9 {
        let p = plan(&r, r.va + k * PAGE, 4 * PAGE, 4096, u64::MAX).unwrap();
        covered.push((p.chunk, p.va_lo, p.va_hi, p.into));
    }
    let windows: std::collections::BTreeSet<_> = covered.iter().copied().collect();
    let mut next = r.va;
    for (_, lo, hi, _) in &windows {
        assert_eq!(*lo, next, "no gap or overlap between windows");
        next = *hi;
    }
    assert_eq!(next, r.va + 9 * PAGE, "the windows add up to the run");
    assert_eq!(windows.iter().map(|w| w.0).collect::<Vec<_>>(), vec![0, 1, 2], "pages 2..11 of 4-page chunks");
    check_layout(&[r], 4 * PAGE, 4096, u64::MAX);
}

#[test]
fn scattered_runs_of_several_backings_resolve_like_the_old_path() {
    let _serial = crate::test_serial::lock();
    // The same backing shown in two places (an alias), another backing, and
    // a run whose pages sit at the end of a backing with an odd tail.
    let runs = [
        run(0x6000_0000_0000, 1, 0, 6, 24),
        run(0x6000_0100_0000, 1, 3 * PAGE, 6, 24), // pages 3..9 of backing 1: overlaps the first's 3..6
        run(0x6000_0200_0000, 2, 17 * PAGE, 7, 24),
        run(0x6000_0300_0000, 3, 5 * PAGE, 1, 6),
    ];
    for chunk in [2 * PAGE, 4 * PAGE, 5 * PAGE, 64 * PAGE] {
        check_layout(&runs, chunk, 4096, u64::MAX);
        check_layout(&runs, chunk, PAGE, u64::MAX);
        check_layout(&runs, chunk, 4096, 3 * PAGE);
    }
}

#[test]
fn the_tail_the_alignment_cannot_cover_and_addresses_outside_the_run_fall_back() {
    let _serial = crate::test_serial::lock();
    // A 100 KiB backing with a 64 KiB import alignment: the last 36 KiB are
    // not served (old path), the first 64 KiB are.
    let r = PhysRun { va: 0x4000_0000, offset: 0, len: 100 << 10, backing: 9, fd: -1, size: 100 << 10, keep: Arc::new(()) };
    assert!(plan(&r, r.va, 1 << 20, PAGE, u64::MAX).is_some());
    assert!(plan(&r, r.va + (80 << 10), 1 << 20, PAGE, u64::MAX).is_none());
    assert!(plan(&r, r.va - 1, 1 << 20, 4096, u64::MAX).is_none(), "before the run");
    assert!(plan(&r, r.va + r.len, 1 << 20, 4096, u64::MAX).is_none(), "after the run");
    assert!(plan(&r, r.va, 1 << 20, 3000, u64::MAX).is_none(), "an alignment that is not a power of two");
    assert!(plan(&r, r.va, 1 << 20, 4096, 1000).is_none(), "an adapter that allows less than one aligned unit");
}

#[test]
fn an_adapter_that_allows_less_gets_smaller_chunks_not_wrong_ones() {
    let _serial = crate::test_serial::lock();
    // A card with a 1 MiB allocation limit and 64 KiB alignment (the chunk
    // shrinks, every address is still served, each by a window inside it).
    let r = run(0x7100_0000_0000, 5, 0, 100, 100);
    check_layout(&[r.clone()], CHUNK, PAGE, 1 << 20);
    let p = plan(&r, r.va + 50 * PAGE, CHUNK, PAGE, 1 << 20).unwrap();
    assert_eq!(p.len, 1 << 20);
}


/// The import table answers a chunk window exactly as it answers a plain
/// import of the same bytes: the buffer, the offset into it (which every
    /// bind computes as `address - imported_base`), the device address a shader
    /// is given and how far the import reaches; a remap removes the window.
    #[test]
    fn a_chunk_window_in_the_import_table_answers_like_a_plain_import() {
        let _serial = crate::test_serial::lock();
        use crate::resource::{device_address_of, device_place, hold_chunk, hold_import, import_covers, imported_base, retire_imports};
        // A plain import: buffer 0xA0, device address 0x9000_0000 for its base.
        let plain = 0x7a00_0000_0000_u64;
        hold_import(plain, 8 * PAGE, 0xA0, 0x9000_0000);
        // The same 8 pages as a window 5 pages into a chunk of buffer 0xB0
        // whose device address is 0xC000_0000.
        let window = 0x7b00_0000_0000_u64;
        let into = 5 * PAGE;
        hold_chunk(&Place { va_lo: window, va_hi: window + 8 * PAGE, buffer: 0xB0, device: 0xC000_0000 + into, into });
        for k in [0, 1, PAGE - 1, 3 * PAGE + 17, 8 * PAGE - 1] {
            let (a, b) = (plain + k, window + k);
            let (pa, pb) = (device_place(a).unwrap(), device_place(b).unwrap());
            assert_eq!((pa.0, pa.1), (0xA0, k), "the plain import");
            assert_eq!((pb.0, pb.1), (0xB0, into + k), "the window: offset in the chunk's buffer");
            assert_eq!(b - imported_base(b).unwrap(), pb.1, "a bind's `address - base` is that offset");
            assert_eq!(a - imported_base(a).unwrap(), pa.1);
            assert_eq!(device_address_of(a) - 0x9000_0000, k);
            assert_eq!(device_address_of(b) - 0xC000_0000, into + k, "the device address of the chunk byte");
            assert_eq!(import_covers(a, 4 * PAGE), import_covers(b, 4 * PAGE), "the reach from the same offset");
        }
        // Reach: both end after 8 pages (a bind past it is told how far it goes).
        assert_eq!(import_covers(plain + 6 * PAGE, 4 * PAGE), Some((6 * PAGE, 2 * PAGE)));
        assert_eq!(import_covers(window + 6 * PAGE, 4 * PAGE), Some((6 * PAGE, 2 * PAGE)));
        assert_eq!(import_covers(window + 2 * PAGE, 4 * PAGE), None);
        // A remap of one page inside the window removes the window and nothing else.
        assert_eq!(retire_imports(window + 3 * PAGE, window + 4 * PAGE), 1);
        assert!(device_place(window).is_none());
        assert!(device_place(plain).is_some());
    }

    #[test]
    fn scattered_aliases_resolve_to_equal_phys_backing() {
        let _serial = crate::test_serial::lock();
        fn mock_lookup(addr: u64) -> Option<PhysRun> {
            let runs = [
                // VA1: two non-contiguous backing pages (page 5 of b=1, page 2 of b=1)
                run(0x1000_0000, 1, 5 * PAGE, 1, 16),
                run(0x1000_0000 + PAGE, 1, 2 * PAGE, 1, 16),
                // VA2: same two physical pages at a different virtual address
                run(0x2000_0000, 1, 5 * PAGE, 1, 16),
                run(0x2000_0000 + PAGE, 1, 2 * PAGE, 1, 16),
                // VA3: contiguous 2-page run
                run(0x3000_0000, 2, 3 * PAGE, 2, 16),
            ];
            runs.into_iter()
                .find(|r| addr >= r.va && addr < r.va + r.len)
        }

        let b1 = backing::backing_of_with(mock_lookup, 0x1000_0000 + 512, 2 * PAGE - 512).unwrap();
        let b2 = backing::backing_of_with(mock_lookup, 0x2000_0000 + 512, 2 * PAGE - 512).unwrap();
        assert_eq!(b1, b2);
        assert!(matches!(b1, PhysBacking::Scatter { first_offset: 512, .. }));

        // A gap beyond mapped pages must fail cleanly.
        assert!(backing::backing_of_with(mock_lookup, 0x1000_0000, 3 * PAGE).is_none());

        // Single contiguous run uses the zero-alloc Contiguous variant.
        let c = backing::backing_of_with(mock_lookup, 0x3000_0000 + 64, 2 * PAGE - 64).unwrap();
        assert_eq!(
            c,
            PhysBacking::Contiguous {
                backing: 2,
                offset: 3 * PAGE + 64
            }
        );

        let mut visited = Vec::new();
        c.for_each_page(2 * PAGE - 64, |p| visited.push(p));
        assert_eq!(visited, vec![(2, 3 * PAGE), (2, 4 * PAGE)]);

        let written = backing::pages_in_range_with(mock_lookup, 0x1000_0000 + 512, 0x1000_0000 + 2 * PAGE);
        assert_eq!(written, vec![(1, 5 * PAGE), (1, 2 * PAGE)]);
    }

    #[test]
    fn prewarm_physical_backing_skips_small_or_dead_or_invalid_fd_cleanly() {
        let _serial = crate::test_serial::lock();
        let dead: Weak<dyn Any + Send + Sync> = Weak::<()>::new();
        // Below 16 MiB threshold, invalid fd, and already-dropped Weak must be
        // safe no-ops even without a Vulkan device.
        prewarm_physical_backing(1, -1, 64 << 20, dead.clone());
        prewarm_physical_backing(2, 0, 1 << 20, dead.clone());
        let live: Arc<dyn Any + Send + Sync> = Arc::new(());
        prewarm_physical_backing(3, 999_999, 32 << 20, Arc::downgrade(&live));
        drop(live);
    }

/// `VICTORY_VRAM_POOL`: two aliases of one VRAM chunk resolve to the same device bytes in the import
/// table, the guard table built from the heap's range admits every access inside it, and a demotion
/// (retract + `retired_at`) takes both the windows and the guard range out.
#[test]
fn a_vram_chunk_resolves_in_the_import_table_and_the_guard_for_every_alias() {
    let _serial = crate::test_serial::lock();
    use crate::resource::{device_address_of, device_place, devmem_retract, hold_chunk};
    use victory_vulkan::sanitize;
    // A 256 MiB chunk of backing 9 starting at backing byte 256 MiB, in VRAM at 0x6_0000_0000.
    let (start, len, buffer, vram) = (CHUNK, CHUNK, 0xD0, 0x6_0000_0000_u64);
    sanitize::imported(vram, len); // what `DeviceHeap::make` does
    let a = run(0x7c00_0000_0000, 9, CHUNK + 3 * PAGE, 4, 2 * CHUNK / PAGE);
    let b = run(0x7d00_0000_0000, 9, CHUNK + 4 * PAGE, 2, 2 * CHUNK / PAGE);
    for r in [&a, &b] {
        let p = vram::window(r, start, len, buffer, vram).expect("inside the chunk");
        assert_eq!((p.va_lo, p.va_hi), (r.va, r.va + r.len));
        hold_chunk(&p);
    }
    // Backing byte CHUNK + 4 pages + 17 is shown by both.
    let (in_a, in_b) = (a.va + PAGE + 17, b.va + 17);
    assert_eq!(device_address_of(in_a), vram + 4 * PAGE + 17);
    assert_eq!(device_address_of(in_b), device_address_of(in_a), "one copy for every alias");
    assert_eq!(device_place(in_b).map(|p| p.0), Some(buffer));
    let guard = sanitize::ImportTable::of(sanitize::imports());
    assert!(guard.contains(device_address_of(in_a), 16) && guard.contains(vram + len - 16, 16));
    assert!(!guard.contains(vram + len - 8, 16), "the guard bounds the access by the chunk");
    // Demotion: windows out, then the heap's guard range.
    devmem_retract(a.va, a.len, true);
    devmem_retract(b.va, b.len, true);
    sanitize::retired_at(vram);
    assert!(device_place(in_a).is_none() && device_place(in_b).is_none());
    assert!(!sanitize::ImportTable::of(sanitize::imports()).contains(vram + 4 * PAGE, 16));
}
