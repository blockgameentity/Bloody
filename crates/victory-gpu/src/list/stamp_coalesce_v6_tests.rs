//! Parity, invalidation, and pinned-core benchmark tests for `VICTORY_STAMP_COALESCE_V6=1`.

use super::*;
use crate::list::{table_cache, table_fill, table_shared, table_store};
use crate::list::table_shared::key_epoch;

struct V6Guard;
impl Drop for V6Guard {
    fn drop(&mut self) {
        TEST_ON.with(|t| t.set(None));
        table_shared::test_on(false);
        clear_all();
    }
}

#[test]
fn env_parsing_and_default_off() {
    for on in ["1", " 1 ", "on", "ON", "On", "true", "TRUE", " True "] {
        assert!(parse_on(on), "expected true for {on:?}");
    }
    for off in ["", "0", "off", "false", "yes", "2"] {
        assert!(!parse_on(off), "expected false for {off:?}");
    }
    // Without env var or test override, default is OFF.
    if std::env::var_os("VICTORY_STAMP_COALESCE_V6").is_none() {
        TEST_ON.with(|t| t.set(None));
        assert!(!enabled());
    }
}

#[test]
fn frame_table_cache_enforces_all_invalidation_rules() {
    let _serial = crate::test_serial::lock();
    let _g = V6Guard;
    TEST_ON.with(|t| t.set(Some(true)));
    clear_all();

    let table = 0x7000_0010_0000u64;
    let fg_hi = 77u64;
    let frame = crate::frame::current();
    let mg = table_cache::meaning_generation();
    let kg = keys_generation();
    let wg = table_cache::write_gen_for(table, 4 * 32);
    let fill_gen = (fg_hi << 32) | u64::from(wg);

    // Untracked (`fill_gen == 0`), empty (`len == 0`), and volatile entries are never cached.
    table_put(table, 0, 4, mg, kg, frame, false);
    assert!(!table_hit(table, fg_hi, frame));
    table_put(table, fill_gen, 0, mg, kg, frame, false);
    assert!(!table_hit(table, fg_hi, frame));
    table_put(table, fill_gen, 4, mg, kg, frame, true);
    assert!(!table_hit(table, fg_hi, frame));

    // Valid non-volatile entry hits on exact match.
    table_put(table, fill_gen, 4, mg, kg, frame, false);
    assert!(table_hit(table, fg_hi, frame));

    // Wrong fill generation misses.
    assert!(!table_hit(table, fg_hi + 1, frame));
    // Wrong frame misses.
    assert!(!table_hit(table, fg_hi, frame + 1));

    // Descriptor write overlapping table invalidates and evicts entry.
    table_cache::bump_range(table, table + 32);
    assert!(!table_hit(table, fg_hi, frame));

    // Re-insert with updated write_gen, then verify meaning_gen invalidation.
    let wg2 = table_cache::write_gen_for(table, 4 * 32);
    let mg2 = table_cache::meaning_generation();
    let kg2 = keys_generation();
    table_put(table, (fg_hi << 32) | u64::from(wg2), 4, mg2, kg2, frame, false);
    assert!(table_hit(table, fg_hi, frame));
    table_cache::bump_meaning_range(table, table + 32);
    assert!(!table_hit(table, fg_hi, frame));

    // Re-insert, then verify texture retire (`keys_gen`) invalidation.
    let wg3 = table_cache::write_gen_for(table, 4 * 32);
    let mg3 = table_cache::meaning_generation();
    let kg3 = keys_generation();
    table_put(table, (fg_hi << 32) | u64::from(wg3), 4, mg3, kg3, frame, false);
    assert!(table_hit(table, fg_hi, frame));
    table_shared::bump_key(0x5555_0000);
    assert!(!table_hit(table, fg_hi, frame));
}

#[test]
fn frame_table_cache_two_way_lru_and_eviction() {
    let _serial = crate::test_serial::lock();
    let _g = V6Guard;
    TEST_ON.with(|t| t.set(Some(true)));
    clear_all();

    let frame = crate::frame::current();
    let mg = table_cache::meaning_generation();
    let kg = keys_generation();
    let base = 0x7100_0000_0000u64;
    let target_set = table_set(base);
    let mut same_set = Vec::new();
    let mut cand = base;
    while same_set.len() < 3 {
        if table_set(cand) == target_set {
            same_set.push(cand);
        }
        cand += 32;
    }

    let put_one = |t: u64, fg: u64| {
        let wg = table_cache::write_gen_for(t, 4 * 32);
        table_put(t, (fg << 32) | u64::from(wg), 4, mg, kg, frame, false);
    };
    let before = counters_snapshot();
    put_one(same_set[0], 1);
    put_one(same_set[1], 2);
    // Touch way 1 (`same_set[0]`) so `same_set[1]` becomes the LRU victim.
    assert!(table_hit(same_set[0], 1, frame));
    put_one(same_set[2], 3);
    assert!(table_hit(same_set[0], 1, frame));
    assert!(table_hit(same_set[2], 3, frame));
    assert!(!table_hit(same_set[1], 2, frame));
    let after = counters_snapshot();
    assert!(after[2] > before[2], "expected frame_table_evict > 0");
}

#[test]
fn note_texture_pair_known_matches_v6_off_exactly() {
    let _serial = crate::test_serial::lock();
    let _g = V6Guard;

    let run = |v6: bool| -> Vec<(usize, u32, bool)> {
        TEST_ON.with(|t| t.set(Some(v6)));
        USED.with(|u| u.borrow_mut().clear());
        RECORDING.with(|r| r.set(true));

        let k_zero = 0;
        let base = 0x4200_0000_0000usize;
        let e = |k: usize| key_epoch(k);

        // Empty pair.
        note_texture_pair_known(k_zero, 0, k_zero, 0, false);
        // Single key.
        note_texture_pair_known(base, e(base), 0, 0, false);
        // Duplicate last key.
        note_texture_pair_known(base, e(base), base, e(base), true);
        // Distinct pair.
        let k1 = base + 0x100;
        let k2 = base + 0x200;
        note_texture_pair_known(k1, e(k1), k2, e(k2), true);
        // Push past BLOOM_AT (16) with interleaved duplicates.
        for i in 0..32usize {
            let a = base + (i + 3) * 0x100;
            let b = base + ((i / 2) + 3) * 0x100;
            note_texture_pair_known(a, e(a), b, e(b), (i & 1) != 0);
        }

        RECORDING.with(|r| r.set(false));
        let out = USED.with(|u| u.borrow().items.iter().map(|t| (t.key, t.epoch, t.volatile)).collect());
        USED.with(|u| u.borrow_mut().clear());
        out
    };

    let off = run(false);
    let on = run(true);
    assert_eq!(on, off);
    assert_eq!(on.len(), 3 + 32);
}

#[test]
fn shared_put_coalescing_tracks_every_field() {
    let _serial = crate::test_serial::lock();
    let _g = V6Guard;
    TEST_ON.with(|t| t.set(Some(true)));
    clear_all();

    let words = [11u32, 0x4000_0022];
    let now = 50u64;
    let frees = 3u32;
    let epochs = [7u32, 8u32];
    let size = 64u32;
    let full = 128u32;
    let dev = 0xd000_0000_1000u64;

    assert!(should_put_shared(words, now, frees, epochs, size, full, dev));
    note_shared_sent(words, now, frees, epochs, size, full, dev);
    assert!(!should_put_shared(words, now, frees, epochs, size, full, dev));

    // Any changed field must force a new put check.
    assert!(should_put_shared([12, words[1]], now, frees, epochs, size, full, dev));
    assert!(should_put_shared(words, now + 1, frees, epochs, size, full, dev));
    assert!(should_put_shared(words, now, frees + 1, epochs, size, full, dev));
    assert!(should_put_shared(words, now, frees, [epochs[0] + 1, epochs[1]], size, full, dev));
    assert!(should_put_shared(words, now, frees, epochs, size + 16, full, dev));
    assert!(should_put_shared(words, now, frees, epochs, size, full + 16, dev));
    assert!(should_put_shared(words, now, frees, epochs, size, full, dev + 0x100));
}

#[cfg(target_os = "linux")]
struct LowPage {
    ptr: u64,
    len: usize,
}

#[cfg(target_os = "linux")]
impl LowPage {
    fn new(len: usize) -> Self {
        let len = (len + 4095) & !4095;
        // SAFETY: anonymous private mapping for unit tests.
        let p = unsafe {
            libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_32BIT, -1, 0)
        };
        assert_ne!(p, libc::MAP_FAILED, "mmap MAP_32BIT failed");
        Self { ptr: p as u64, len }
    }

    fn write_cbv(&self, slot: usize, target: u64, size: u32) {
        crate::descriptor::test_record(
            self.ptr + (slot * 32) as u64,
            crate::descriptor::View::Constant(target, size),
        );
    }

    fn read_slots(&self, slots: usize) -> Vec<u8> {
        // SAFETY: mapped readable for `self.len`.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, slots * 32).to_vec() }
    }
}

#[cfg(target_os = "linux")]
impl Drop for LowPage {
    fn drop(&mut self) {
        // SAFETY: owns this mapping.
        unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len) };
    }
}

#[cfg(target_os = "linux")]
#[test]
fn table_shared_ensure_parity_v6_off_vs_on_across_invalidations() {
    use crate::resource::{hold_import, retire_imports};
    let _serial = crate::test_serial::lock();
    let _g = V6Guard;
    table_shared::test_on(true);

    let buf_a = 0x6f00_1000_0000u64;
    let dev_a1 = 0xd100_1000_0000u64;
    let dev_a2 = 0xd100_2000_0000u64;
    let slots = 8usize;

    let run = |v6: bool| -> Vec<Vec<u8>> {
        table_store::clear();
        clear_all();
        TEST_ON.with(|t| t.set(Some(v6)));
        hold_import(buf_a, 4096, 8, dev_a1);

        let page = LowPage::new(4096);
        for s in 0..slots {
            page.write_cbv(s, buf_a + (s * 64) as u64, 64);
        }
        table_fill::note_count(page.ptr, slots as u64);

        let mut snaps = Vec::new();
        // 1. Cold miss + fill_rec reuse (not admitted to FRAME_TABLES on 1st bind).
        let before = counters_snapshot();
        table_shared::ensure(page.ptr);
        snaps.push(page.read_slots(slots));
        // 2. 2nd bind hits table_store and admits to FRAME_TABLES; 3rd+ binds hit FRAME_TABLES.
        table_shared::ensure(page.ptr);
        table_shared::ensure(page.ptr);
        table_shared::ensure(page.ptr);
        let after = counters_snapshot();
        if v6 {
            assert!(after[0] >= before[0] + 2, "expected frame_table_hit >= 2");
            assert!(after[3] > before[3], "expected fill_rec_reused > 0");
        }
        snaps.push(page.read_slots(slots));

        // 3. Rewrite slot 2 + bump_range -> re-stamped with new offset.
        page.write_cbv(2, buf_a + 1024, 64);
        table_cache::bump_range(page.ptr + 64, page.ptr + 96);
        table_shared::ensure(page.ptr);
        snaps.push(page.read_slots(slots));

        // 4. Import moved (retire + re-import + bump_meaning_range) -> re-stamped to dev_a2.
        retire_imports(buf_a, buf_a + 4096);
        hold_import(buf_a, 4096, 8, dev_a2);
        table_cache::bump_meaning_range(page.ptr, page.ptr + (slots * 32) as u64);
        table_shared::ensure(page.ptr);
        snaps.push(page.read_slots(slots));

        // 5. Refill table with new layout -> re-stamped cleanly.
        page.write_cbv(0, buf_a + 2048, 64);
        table_fill::note_count(page.ptr, slots as u64);
        table_shared::ensure(page.ptr);
        snaps.push(page.read_slots(slots));

        retire_imports(buf_a, buf_a + 4096);
        snaps
    };

    let off = run(false);
    let on = run(true);
    assert_eq!(on.len(), off.len());
    for (i, (a, b)) in off.iter().zip(&on).enumerate() {
        assert_eq!(a, b, "stamped bytes mismatch at step {i}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn stamp_late_coalesces_proven_frame_table_hit() {
    use crate::resource::{hold_import, retire_imports};
    let _serial = crate::test_serial::lock();
    let _g = V6Guard;
    table_shared::test_on(true);
    table_store::clear();
    clear_all();
    TEST_ON.with(|t| t.set(Some(true)));

    let buf = 0x6f00_2000_0000u64;
    let dev = 0xd200_1000_0000u64;
    hold_import(buf, 4096, 8, dev);

    let page = LowPage::new(4096);
    for s in 0..4usize {
        page.write_cbv(s, buf + (s * 64) as u64, 64);
    }
    table_fill::note_count(page.ptr, 4);
    // 1st bind stamps; 2nd bind proves reuse and admits into V6 FRAME_TABLES.
    table_shared::ensure(page.ptr);
    table_shared::ensure(page.ptr);

    let before = counters_snapshot();
    crate::list::stamp_late::TEST_ON.with(|t| t.set(Some(true)));
    crate::list::stamp_late::ensure(page.ptr);
    crate::list::stamp_late::TEST_ON.with(|t| t.set(None));
    let after = counters_snapshot();
    assert!(after[8] > before[8], "expected stamp_late late_coalesced > 0");
    assert!(after[0] > before[0], "expected frame_table_hit > 0");

    retire_imports(buf, buf + 4096);
}

#[cfg(target_os = "linux")]
#[test]
fn non_hooked_wide_tables_hit_v6_coalesce_touch_and_invalidate() {
    let _serial = crate::test_serial::lock();
    let _g = V6Guard;
    table_shared::test_on(true);
    table_store::clear();
    clear_all();
    TEST_ON.with(|t| t.set(Some(true)));

    // Tables above 2^40 are non-hooked (`fill_gen == 0`), matching 99.88% of live hits.
    let mut mem: Vec<[u64; 4]> = (0..2 * 16).map(|i| [i as u64 * 0x9E37 + 7, 2, 3, i as u64]).collect();
    let t0 = mem.as_ptr() as u64;
    let t1 = t0 + 16 * 32;
    assert!(table_fill::fill_gen_at(t0).is_none());

    // 10 shared texture keys (> INLINE_TEX=8 so both live in `maps` and `wide`).
    let keys: Vec<usize> = (0..10).map(|i| 0x7_2000_0000 + i * 0x1000).collect();
    let make_entry = |tbl: u64, frame: u64| table_shared::Entry {
        hash: table_shared::content_hash(tbl, 16),
        len: 16,
        max: table_cache::max_slots_at(tbl).unwrap() as u16,
        meaning_gen: table_cache::meaning_generation(),
        frame,
        tex: keys.iter().map(|&k| Tex::new(k, key_epoch(k), false)).collect(),
    };
    table_store::put_with_fill(t0, make_entry(t0, 10), 0);
    table_store::put_with_fill(t1, make_entry(t1, 10), 0);

    let before = counters_snapshot();
    // 1st bind hits `maps` and populates both `wide` and V6's standby victim cache.
    assert!(matches!(table_shared::lookup(t0, 10), table_shared::Lookup::Done));
    assert!(matches!(table_shared::lookup(t1, 10), table_shared::Lookup::Done));
    // While resident in `wide`, V6 yields `Miss` so `wide_hit` is never suppressed.
    assert_eq!(table_hit_any(t0, None, 10), TableHit::Miss);
    assert_eq!(table_hit_any(t1, None, 10), TableHit::Miss);
    assert!(matches!(table_shared::lookup(t0, 10), table_shared::Lookup::Done));
    assert!(matches!(table_shared::lookup(t0, 10), table_shared::Lookup::Done));
    assert!(matches!(table_shared::lookup(t1, 10), table_shared::Lookup::Done));
    let mid = counters_snapshot();
    assert!(mid[1] >= before[1] + 2, "expected non-hooked frame_table_put >= 2, got {}", mid[1] - before[1]);
    assert_eq!(mid[0], before[0], "wide-resident tables must hit wide, not V6");

    // Advance frame: V6 yields -> `wide::unmoved` runs `touch_coalesced`.
    // Unregistered test keys make `target::touch` return `false`, so they must miss and NOT be cached.
    assert!(matches!(table_shared::lookup(t0, 11), table_shared::Lookup::Done));
    assert!(matches!(table_shared::lookup(t1, 11), table_shared::Lookup::Done));
    let after_f = counters_snapshot();
    assert!(after_f[5] >= mid[5] + 20, "expected touch_miss >= 20 from wide::unmoved");
    assert_eq!(after_f[4], mid[4], "missing target must not be cached as touch_hit");

    // Evict t0 from `wide_tags` shadow (simulating 3-way set overflow) so V6 victim cache serves it.
    TLS.with(|c| {
        if let Some(st) = c.borrow_mut().as_deref_mut() {
            let ws = tables::wide_set(t0);
            st.wide_tags[ws] = 0;
            st.wide_tags[ws + 1] = 0;
        }
    });
    assert!(matches!(table_hit_any(t0, None, 11), TableHit::Hit));

    // Byte mutation returns `StaleHash` and invalidates lookup.
    mem[5][2] ^= 0x10;
    let stale_hash = table_shared::content_hash(t0, 16);
    assert_eq!(table_hit_any(t0, None, 11), TableHit::StaleHash { len: 16, hash: stale_hash });
    table_store::put_with_fill(t0, make_entry(t0, 11), 0);
    assert!(matches!(table_shared::lookup(t0, 11), table_shared::Lookup::Done));

    // Meaning bump + texture retire invalidate both `wide` and V6 cleanly.
    table_cache::bump_meaning_range(t0, t0 + 32);
    assert_eq!(table_hit_any(t0, None, 11), TableHit::Miss);
    assert!(matches!(table_shared::lookup(t0, 11), table_shared::Lookup::Stamp(_)));
    table_store::put_with_fill(t0, make_entry(t0, 11), 0);
    assert!(matches!(table_shared::lookup(t0, 11), table_shared::Lookup::Done));
    table_shared::bump_key(keys[3]);
    assert_eq!(table_hit_any(t0, None, 11), TableHit::Miss);
    assert!(matches!(table_shared::lookup(t0, 11), table_shared::Lookup::Stamp(_)));

    // Seed a proven touched entry to verify `touch_hit`, unrelated `keys_gen` refresh, and invalidation.
    let (tk, te) = (keys[0], key_epoch(keys[0]));
    TLS.with(|c| {
        let mut g = c.borrow_mut();
        let st = g.get_or_insert_with(TlsState::new);
        st.touched[touch_idx(tk)] = TouchEntry { key: tk, frame: 11, keys_gen: keys_generation(), epoch: te, _pad: 0 };
    });
    assert!(touch_coalesced(tk, te, 11));
    table_shared::bump_key(0x9_9999_0000);
    assert!(touch_coalesced(tk, te, 11), "unrelated retire preserves touch_hit via KEY_EPOCH");
    let after_t = counters_snapshot();
    assert!(after_t[4] >= after_f[4] + 2, "expected touch_hit >= 2");
    assert!(!touch_coalesced(tk, te, 12), "frame change must miss touch_coalesced");
    table_shared::bump_key(tk);
    assert!(!touch_coalesced(tk, te, 11), "key retire must invalidate touch_coalesced");
}

#[cfg(target_os = "linux")]
#[test]
fn recent_fast_put_and_hooked_map_gate() {
    use crate::resource::{hold_import, retire_imports};
    let _serial = crate::test_serial::lock();
    let _g = V6Guard;
    table_shared::test_on(true);
    table_store::clear();
    clear_all();
    TEST_ON.with(|t| t.set(Some(true)));

    let buf = 0x6f00_3000_0000u64;
    let dev = 0xd300_1000_0000u64;
    hold_import(buf, 4096, 8, dev);
    let page = LowPage::new(4096);
    for s in 0..4usize {
        page.write_cbv(s, buf + (s * 64) as u64, 64);
    }
    table_fill::note_count(page.ptr, 4);
    let before = counters_snapshot();
    table_shared::ensure(page.ptr);
    let after = counters_snapshot();
    assert!(after[9] > before[9], "expected recent_fast_put > 0 on hooked <=8-tex miss_new");
    assert!(matches!(table_shared::lookup(page.ptr, crate::frame::current()), table_shared::Lookup::Done));
    retire_imports(buf, buf + 4096);
}

#[cfg(target_os = "linux")]
#[test]
#[ignore]
fn bench_stamp_coalesce_v6() {
    use crate::resource::{hold_import, retire_imports};
    use std::time::Instant;

    let _serial = crate::test_serial::lock();
    let _g = V6Guard;
    table_shared::test_on(true);

    let buf = 0x6f10_0000_0000u64;
    let dev = 0xd300_0000_0000u64;
    hold_import(buf, 1 << 20, 8, dev);

    // 256 active root tables (> set_fast's 64-entry direct-mapped cache) in one 64 KiB page group.
    let n_tables = 256usize;
    let slots = 8usize;
    let stride = 256usize;
    let page = LowPage::new(n_tables * stride);
    let addrs: Vec<u64> = (0..n_tables)
        .map(|i| {
            let tbl = page.ptr + (i * stride) as u64;
            for s in 0..slots {
                crate::descriptor::test_record(
                    tbl + (s * 32) as u64,
                    crate::descriptor::View::Constant(buf + (((i * 8 + s) * 64) as u64 & 0xF_FFC0), 64),
                );
            }
            table_fill::note_count(tbl, slots as u64);
            tbl
        })
        .collect();

    for (label, v6) in [("V6=0", false), ("V6=1", true)] {
        table_store::clear();
        clear_all();
        TEST_ON.with(|t| t.set(Some(v6)));
        // Warm twice so reused tables are admitted to V6 FRAME_TABLES (admit-on-reuse).
        for &a in &addrs {
            table_shared::ensure(a);
            table_shared::ensure(a);
        }
        let rounds = 200usize;
        let t0 = Instant::now();
        for _ in 0..rounds {
            for &a in &addrs {
                table_shared::ensure(a);
            }
        }
        let dt = t0.elapsed();
        let ops = (rounds * n_tables) as f64;
        println!(
            "\nbench repeat-bind ({n_tables} tables x {rounds}) {label}: {:.1} ns/call ({:.2} ms total)",
            dt.as_nanos() as f64 / ops,
            dt.as_secs_f64() * 1e3,
        );
    }

    // Scenario B: cold stamp_miss with fill_rec reuse on refilled tables.
    for (label, v6) in [("V6=0", false), ("V6=1", true)] {
        table_store::clear();
        clear_all();
        TEST_ON.with(|t| t.set(Some(v6)));
        let rounds = 60usize;
        let t0 = Instant::now();
        for r in 0..rounds {
            for &a in &addrs {
                table_fill::note_count(a, slots as u64);
                table_shared::ensure(a);
                let _ = r;
            }
        }
        let dt = t0.elapsed();
        let ops = (rounds * n_tables) as f64;
        println!(
            "bench refill-miss ({n_tables} tables x {rounds}) {label}: {:.1} ns/call ({:.2} ms total)",
            dt.as_nanos() as f64 / ops,
            dt.as_secs_f64() * 1e3,
        );
    }

    // Scenario C: fused note_texture_pair_known vs two note_texture calls.
    let k0 = 0x5100_0000_0000usize;
    let k1 = 0x5100_0000_0100usize;
    let e0 = key_epoch(k0);
    let e1 = key_epoch(k1);
    for (label, v6) in [("V6=0", false), ("V6=1", true)] {
        TEST_ON.with(|t| t.set(Some(v6)));
        RECORDING.with(|r| r.set(true));
        let iters = 200_000usize;
        let t0 = Instant::now();
        for i in 0..iters {
            if i & 63 == 0 {
                USED.with(|u| u.borrow_mut().clear());
            }
            let a = k0 + ((i & 7) * 0x100);
            let b = k1 + ((i & 7) * 0x100);
            note_texture_pair_known(a, e0, b, e1, false);
        }
        let dt = t0.elapsed();
        RECORDING.with(|r| r.set(false));
        USED.with(|u| u.borrow_mut().clear());
        println!(
            "bench note_texture_pair ({iters} calls) {label}: {:.1} ns/call ({:.2} ms total)",
            dt.as_nanos() as f64 / iters as f64,
            dt.as_secs_f64() * 1e3,
        );
    }

    // Scenario D: shared_put coalescing.
    let words = [11u32, 0x4000_0022];
    for (label, v6) in [("V6=0", false), ("V6=1", true)] {
        clear_all();
        TEST_ON.with(|t| t.set(Some(v6)));
        let iters = 200_000usize;
        let t0 = Instant::now();
        let mut kept = 0u64;
        for i in 0..iters {
            let w = [words[0] + (i & 31) as u32, words[1]];
            if should_put_shared(w, 100, 1, [2, 3], 64, 128, dev) {
                kept += 1;
                note_shared_sent(w, 100, 1, [2, 3], 64, 128, dev);
            }
        }
        let dt = t0.elapsed();
        println!(
            "bench should_put_shared ({iters} calls, kept={kept}) {label}: {:.1} ns/call ({:.2} ms total)",
            dt.as_nanos() as f64 / iters as f64,
            dt.as_secs_f64() * 1e3,
        );
    }

    retire_imports(buf, buf + (1 << 20));
}
