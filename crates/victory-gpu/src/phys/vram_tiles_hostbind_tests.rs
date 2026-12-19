use super::*;
use victory_devmem::vram_tiles::TileRegistry;

const P: u64 = GRANULE;

#[test]
fn seam_pages_are_the_pages_the_view_starts_or_ends_inside() {
    let (start, len) = (0x739a7a6500u64, 6_291_456u64);
    let head = start & !(P - 1);
    let tail = (start + len - 1) & !(P - 1);
    assert!(is_seam(start, len, head) && is_seam(start, len, tail));
    assert!(!is_seam(start, len, head + P) && !is_seam(start, len, tail - P));
    // An aligned view has no seam; a view ending exactly on a page edge has only the head.
    assert!(!is_seam(0x10 * P, 4 * P, 0x10 * P) && !is_seam(0x10 * P, 4 * P, 0x13 * P));
    assert!(is_seam(0x10 * P + 8, 2 * P - 8, 0x10 * P) && !is_seam(0x10 * P + 8, 2 * P - 8, 0x11 * P));
    // One page holds both ends.
    assert!(is_seam(0x10 * P + 4, 100, 0x10 * P));
}

fn pages(spec: &[Page], first: u64) -> Vec<(u64, Page)> {
    spec.iter().enumerate().map(|(i, &p)| (first + i as u64 * P, p)).collect()
}

#[test]
fn the_plan_binds_only_free_seam_pages_and_keeps_a_tile() {
    use Page::*;
    let (start, len) = (0x100 * P + 0x500, 3 * P);
    let first = 0x100 * P; // pages 0x100..0x104: the view ends inside page 0x103
    let ok = pages(&[Free(true), Tile, Tile, Free(true)], first);
    assert_eq!(plan(Mode::Seam, start, len, &ok, 8), Some(vec![first, first + 3 * P]));
    assert_eq!(plan(Mode::Off, start, len, &ok, 8), None);
    assert_eq!(plan(Mode::Seam, start, len, &ok, 1), None, "over the pin cap");
    let interior = pages(&[Free(true), Free(true), Tile, Free(true)], first);
    assert_eq!(plan(Mode::Seam, start, len, &interior, 8), None, "an interior page is `all` only");
    assert_eq!(plan(Mode::All, start, len, &interior, 8), Some(vec![first, first + P, first + 3 * P]));
    for bad in [Pending, Free(false)] {
        assert_eq!(plan(Mode::All, start, len, &pages(&[Tile, bad, Tile, Tile], first), 8), None);
    }
    assert_eq!(plan(Mode::Seam, start, len, &pages(&[Free(true), Bound, Bound, Free(true)], first), 8), None, "no tile left: a host import serves it");
    assert_eq!(plan(Mode::Seam, start, len, &pages(&[Bound, Tile, Tile, Tile], first), 8), None, "nothing to bind");
}

#[test]
fn modes_parse_and_default_off() {
    assert_eq!(parse_mode(None), Mode::Off);
    assert_eq!(parse_mode(Some("0")), Mode::Off);
    assert_eq!(parse_mode(Some("1")), Mode::Seam);
    assert_eq!(parse_mode(Some("seam")), Mode::Seam);
    assert_eq!(parse_mode(Some("all")), Mode::All);
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Reference model of page ownership. `truth` is the latest value any side wrote to a page; a tile keeps it in
/// VRAM (host copy stale until a readback), a host or host-bound page keeps it in the memfd. Whatever the plan
/// binds must be a page with no tile, so a bind never replaces VRAM data nobody read back, and a CPU or GPU read
/// of a host-bound page always sees `truth`.
#[test]
fn host_binding_never_loses_or_stales_a_write() {
    let mut rng = Rng(0xfeed_5eed_u64 ^ 0x1234_5678);
    for round in 0..300 {
        let mut reg: TileRegistry<u32> = TileRegistry::default();
        let n = 6u64;
        let first = 0x400 * P;
        let (start, len) = (first + 0x300, n * P - 0x700); // seams on pages 0 and n-1
        // memfd copy, VRAM copy, truth per physical page (key = (1, i), va = first + i * P).
        let mut host = vec![0u64; n as usize];
        let mut vram = vec![0u64; n as usize];
        let mut truth = vec![0u64; n as usize];
        let mut tile = vec![false; n as usize];
        for i in 1..n - 1 {
            reg.insert_tile((1, i), 0, &[first + i * P], true);
            tile[i as usize] = true;
        }
        // The GPU wrote the interior tiles while they were in VRAM.
        for i in 1..n as usize - 1 {
            vram[i] = 100 + i as u64;
            truth[i] = vram[i];
        }
        for step in 0..60 {
            // CPU writes a seam page (the hot page): host copy and truth move together.
            let seam = if rng.next() & 1 == 0 { 0 } else { n as usize - 1 };
            host[seam] = round * 1000 + step;
            truth[seam] = host[seam];
            if step == 10 {
                let map = reg.snapshot_map(1 << 40, 0, 512 << 30);
                let view: Vec<(u64, Page)> = (0..n)
                    .map(|i| {
                        let va = first + i * P;
                        let p = if map.owns_ready(va, P) { Page::Tile } else if reg.host_bound_key(va).is_some() { Page::Bound } else { Page::Free(true) };
                        (va, p)
                    })
                    .collect();
                let bind = plan(Mode::Seam, start, len, &view, 16).expect("both seams free, interior tiled");
                assert_eq!(bind, [first, first + (n - 1) * P]);
                for va in bind {
                    let i = ((va - first) / P) as usize;
                    assert!(!tile[i], "a tile page must never be host-bound");
                    assert!(reg.bind_host_va(va, (1, i as u64)));
                }
                let m = reg.snapshot_map(1 << 40, 0, 512 << 30);
                assert_eq!(m.device_room(start), Some(n * P - 0x300), "one device-contiguous run");
                assert!(!m.owns_any(first, P) && !m.owns_prot_none(first, P), "the seam page stays unprotected");
            }
            if step > 10 {
                // GPU writes through the window: a host-bound page lands in the memfd, a tile in VRAM.
                let i = (rng.next() % n) as usize;
                let v = 5000 + round * 100 + step;
                if reg.host_bound_key(first + i as u64 * P).is_some() { host[i] = v } else { vram[i] = v }
                truth[i] = v;
                // Every read through the window sees truth: tile pages from VRAM, host-bound from the memfd.
                for j in 0..n as usize {
                    let seen = if tile[j] { vram[j] } else { host[j] };
                    assert_eq!(seen, truth[j], "round {round} step {step} page {j}");
                }
            }
        }
        // Readback of the tiles (a CPU snapshot) restores the CPU's view of the interior.
        for i in 1..n as usize - 1 {
            host[i] = vram[i];
            assert_eq!(host[i], truth[i]);
        }
        // A remap drops the bindings and lifts the exclusion: the seam pages can be tiles again.
        let gone = reg.take_host_bound_in(first, first + n * P);
        assert_eq!(gone.len(), 2);
        assert!(!reg.is_va_excluded(first));
    }
}
