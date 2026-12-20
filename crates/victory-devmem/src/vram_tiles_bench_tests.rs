use super::*;

const P: u64 = GRANULE;

/// The registry work one promote batch does under `REG` at the shape of w215 (9.9k batches of ~4 tiles, ~2.5 aliases a tile, backing
/// pages scattered, views contiguous in VA, a live set of ~16k tiles): insert the tiles pending and publish, set them ready and
/// publish, evict as many cold tiles and publish. `old` = a full `snapshot_map` for the first two publishes (what `publish` did),
/// `new` = `snapshot_map_light` for all three. Both end on the same registry state; prints mean / p99 / max per batch.
/// `cargo nextest run -p victory-devmem --cargo-profile release --run-ignored only reg_hold --no-capture`
#[test]
#[ignore = "bench: prints timings"]
fn reg_hold_per_batch_light_publish_against_full_at_w215_shape() {
    fn run(light: bool) -> (Vec<u64>, TileMap) {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let mut reg: TileRegistry<u64> = TileRegistry::default();
        let mut live: std::collections::VecDeque<PageKey> = Default::default();
        let (base, origin, size) = (0x5e_0000_0000, 0, 1u64 << 47);
        let mut next_key = 0u64;
        let mut next_view = 0x10_0000_0000u64;
        let mut prev = reg.snapshot_map(base, origin, size);
        let mut times = Vec::new();
        for batch in 0..12_000u32 {
            let t = std::time::Instant::now();
            // A view of 4 pages (contiguous VAs, scattered backing keys), most of them a second alias elsewhere.
            let view = next_view;
            next_view += (4 + rnd(6)) * P; // gaps between views: fragmented spans
            let keys: Vec<PageKey> = (0..4).map(|_| { next_key += 1 + rnd(40); (1 + rnd(3), next_key) }).collect();
            for (i, &key) in keys.iter().enumerate() {
                let mut vas = vec![view + i as u64 * P];
                if rnd(3) != 0 { vas.push(0x40_0000_0000 + rnd(1 << 22) * P); }
                reg.insert_tile(key, u64::from(batch), &vas, rnd(4) == 0);
                reg.set_pending(key, true);
            }
            prev = if light { reg.snapshot_map_light(&prev).expect("light") } else { reg.snapshot_map(base, origin, size) };
            for &key in &keys { reg.set_pending(key, false); }
            prev = if light { reg.snapshot_map_light(&prev).expect("light") } else { reg.snapshot_map(base, origin, size) };
            live.extend(keys);
            while live.len() > 16_000 {
                reg.demote_page_cooldown(live.pop_front().unwrap(), 0, 30, 3, false);
            }
            prev = reg.snapshot_map_light(&prev).unwrap_or_else(|| reg.snapshot_map(base, origin, size));
            times.push(t.elapsed().as_nanos() as u64);
        }
        assert_eq!(prev, reg.snapshot_map_reference(base, origin, size));
        (times, prev)
    }
    let (mut old, old_map) = run(false);
    let (mut new, new_map) = run(true);
    assert_eq!(old_map, new_map, "same registry, same map");
    for (name, t) in [("old", &mut old), ("new", &mut new)] {
        let tail = t.split_off(2_000); // the live set is full from here on
        let mut s = tail.clone();
        s.sort_unstable();
        let mean = s.iter().sum::<u64>() / s.len() as u64;
        eprintln!("{name}: per batch mean {} us, p50 {} us, p99 {} us, max {} us ({} batches)", mean / 1000, s[s.len() / 2] / 1000, s[s.len() * 99 / 100] / 1000, s[s.len() - 1] / 1000, s.len());
    }
}
