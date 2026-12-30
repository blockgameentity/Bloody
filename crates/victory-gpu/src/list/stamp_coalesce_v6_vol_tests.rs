//! Regression tests verifying V6 rejects volatile tables (preventing zombie misses in front
//! of `wide`), keeps `frame_table_hit + wide_hit` strictly additive, evicts stale entries
//! immediately, fires `touch_hit` via `refresh_keys_coalesced`, and keeps `shared_put_sent`
//! accurate via `note_shared_known`.

use super::*;
use crate::list::{table_cache, table_shared, table_store};
use crate::list::table_shared::key_epoch;

struct VolGuard;
impl Drop for VolGuard {
    fn drop(&mut self) {
        TEST_ON.with(|t| t.set(None));
        table_shared::test_on(false);
        clear_all();
    }
}

#[cfg(target_os = "linux")]
#[test]
fn volatile_non_hooked_tables_are_rejected_and_never_suppress_wide() {
    let _serial = crate::test_serial::lock();
    let _g = VolGuard;
    table_shared::test_on(true);
    table_store::clear();
    clear_all();
    TEST_ON.with(|t| t.set(Some(true)));

    // Non-hooked volatile table: must be served by `table_shared_wide`, never V6.
    let mut mem: Vec<[u64; 4]> = (0..16).map(|i| [i as u64 * 0x9E37 + 13, 4, 5, i as u64]).collect();
    let table = mem.as_ptr() as u64;
    let keys: Vec<usize> = (0..10).map(|i| 0x7_3000_0000 + i * 0x1000).collect();
    let entry = table_shared::Entry {
        hash: table_shared::content_hash(table, 16),
        len: 16,
        max: table_cache::max_slots_at(table).unwrap() as u16,
        meaning_gen: table_cache::meaning_generation(),
        frame: 42,
        tex: keys.iter().enumerate().map(|(i, &k)| Tex::new(k, key_epoch(k), i == 0)).collect(),
    };
    table_store::put_with_fill(table, entry, 0);

    let before = counters_snapshot();
    assert!(matches!(table_shared::lookup(table, 42), table_shared::Lookup::Done));
    assert!(matches!(table_shared::lookup(table, 42), table_shared::Lookup::Done));
    assert!(matches!(table_shared::lookup(table, 42), table_shared::Lookup::Done));
    let mid = counters_snapshot();
    assert_eq!(mid[C_TABLE_PUT], before[C_TABLE_PUT], "volatile table must not pollute V6");
    assert_eq!(mid[C_TABLE_HIT], before[C_TABLE_HIT], "volatile table must hit wide, not V6");

    // Frame advance (`42 -> 43`) still re-stamps cleanly via `wide`.
    assert!(matches!(table_shared::lookup(table, 43), table_shared::Lookup::Stamp(_)));

    // Hooked volatile table must also be rejected by both `table_put_any` and `table_hit`.
    let mg = table_cache::meaning_generation();
    let kg = keys_generation();
    let wg = table_cache::write_gen_for(table, 4 * 32);
    table_put_any(TablePut {
        table,
        fill_gen: (99u64 << 32) | u64::from(wg),
        hash: 0,
        len: 4,
        max: 4,
        readable: None,
        meaning_gen: mg,
        keys_gen: kg,
        frame: 43,
        has_volatile: true,
    });
    assert!(!table_hit(table, 99, 43), "stamp_late helper must reject volatile entries");
    assert_eq!(table_hit_any(table, Some(99), 43), TableHit::Miss);
    mem[0][0] ^= 1;
}

#[cfg(target_os = "linux")]
#[test]
fn wide_overflow_victim_hits_v6_additively_and_stale_evicts() {
    let _serial = crate::test_serial::lock();
    let _g = VolGuard;
    table_shared::test_on(true);
    table_store::clear();
    clear_all();
    TEST_ON.with(|t| t.set(Some(true)));

    // Allocate 3 non-hooked tables colliding in the exact same `wide` 2-way set.
    let stride = 32usize * 16; // 512 bytes per table
    let mut mem: Vec<[u64; 4]> = vec![[0; 4]; 16 * 512];
    let base = mem.as_ptr() as u64;
    let target_wset = tables::wide_set(base);
    let mut tables_3 = Vec::new();
    let mut off = 0usize;
    while tables_3.len() < 3 && off + 16 <= mem.len() {
        let addr = base + (off * 32) as u64;
        if tables::wide_set(addr) == target_wset {
            tables_3.push((off, addr));
            off += 16;
        } else {
            off += 1;
        }
    }
    assert_eq!(tables_3.len(), 3, "failed to find 3 colliding wide_set addresses");
    for (k, &(idx, _)) in tables_3.iter().enumerate() {
        for i in 0..16usize {
            mem[idx + i] = [(k * 1000 + i) as u64 * 0x9E37 + 7, 2, 3, i as u64];
        }
    }
    let _ = stride;
    let keys: Vec<usize> = (0..10).map(|i| 0x7_3500_0000 + i * 0x1000).collect();
    let put_store = |tbl: u64, frame: u64| {
        let e = table_shared::Entry {
            hash: table_shared::content_hash(tbl, 16),
            len: 16,
            max: table_cache::max_slots_at(tbl).unwrap() as u16,
            meaning_gen: table_cache::meaning_generation(),
            frame,
            tex: keys.iter().map(|&k| Tex::new(k, key_epoch(k), false)).collect(),
        };
        table_store::put_with_fill(tbl, e, 0);
    };
    let [(_, t0), (_, t1), (_, t2)] = [tables_3[0], tables_3[1], tables_3[2]];
    put_store(t0, 50);
    put_store(t1, 50);
    put_store(t2, 50);

    // Populate t0 & t1 in `wide` (2 ways full).
    assert!(matches!(table_shared::lookup(t0, 50), table_shared::Lookup::Done));
    assert!(matches!(table_shared::lookup(t1, 50), table_shared::Lookup::Done));
    let before = counters_snapshot();
    // Touch t0 while resident in `wide` -> V6 yields `Miss` so `wide_hit` serves it.
    assert_eq!(table_hit_any(t0, None, 50), TableHit::Miss);
    assert!(matches!(table_shared::lookup(t0, 50), table_shared::Lookup::Done));
    assert_eq!(counters_snapshot()[C_TABLE_HIT], before[C_TABLE_HIT], "wide-resident table must not suppress wide_hit");

    // Insert t2 -> evicts t1 (LRU) from `wide` and `wide_tags`.
    assert!(matches!(table_shared::lookup(t2, 50), table_shared::Lookup::Done));
    // Now t1 is evicted from `wide` and MUST hit V6 strictly additively!
    assert_eq!(table_hit_any(t1, None, 50), TableHit::Hit);
    let after_victim = counters_snapshot();
    assert_eq!(after_victim[C_TABLE_HIT], before[C_TABLE_HIT] + 1, "evicted wide victim must hit V6");

    // Frame advance must immediately evict t1 from `table_tags` (no lingering zombie).
    assert_eq!(table_hit_any(t1, None, 51), TableHit::Miss);
    let evicted = TLS.with(|c| {
        let g = c.borrow();
        let st = g.as_deref().unwrap();
        let s = table_set(t1);
        st.table_tags[s] != t1 && st.table_tags[s + 1] != t1
    });
    assert!(evicted, "stale entry must be evicted on frame mismatch");
}

#[test]
fn refresh_keys_coalesced_and_shared_known_does_not_inflate_sent() {
    let _serial = crate::test_serial::lock();
    let _g = VolGuard;
    TEST_ON.with(|t| t.set(Some(true)));
    clear_all();

    let k0 = 0x7_4000_0000usize;
    let k1 = 0x7_4000_1000usize;
    let e0 = key_epoch(k0);
    let e1 = key_epoch(k1);
    let frame = 100u64;

    assert_eq!(refresh_keys_coalesced(true, [k0, k1], [e0, e1], frame), None);
    TEST_ON.with(|t| t.set(Some(false)));
    assert_eq!(refresh_keys_coalesced(false, [k0, k1], [e0, e1], frame), None);
    TEST_ON.with(|t| t.set(Some(true)));

    TLS.with(|c| {
        let mut g = c.borrow_mut();
        let st = g.get_or_insert_with(TlsState::new);
        let kg = keys_generation();
        st.touched[touch_idx(k0)] = TouchEntry { key: k0, frame, keys_gen: kg, epoch: e0, _pad: 0 };
        st.touched[touch_idx(k1)] = TouchEntry { key: k1, frame, keys_gen: kg, epoch: e1, _pad: 0 };
    });
    let before = counters_snapshot();
    assert_eq!(refresh_keys_coalesced(false, [k0, k1], [e0, e1], frame), Some(true));
    assert_eq!(refresh_keys_coalesced(false, [k0, 0], [e0, 0], frame), Some(true));
    let after = counters_snapshot();
    assert!(after[C_TOUCH_HIT] >= before[C_TOUCH_HIT] + 3, "expected touch_hit >= 3");

    // `note_shared_known` suppresses redundant puts WITHOUT inflating `shared_put_sent`.
    let w_known = [8u32, 0x4000_00aa];
    assert!(should_put_shared(w_known, frame, 1, [e0, e1], 64, 128, 0xd000));
    note_shared_known(w_known, frame, 1, [e0, e1], 64, 128, 0xd000);
    assert!(!should_put_shared(w_known, frame, 1, [e0, e1], 64, 128, 0xd000));
    let after_k = counters_snapshot();
    assert_eq!(after_k[C_SHARED_SENT], before[C_SHARED_SENT], "note_shared_known must not bump shared_put_sent");
    assert!(after_k[C_SHARED_SKIP] > before[C_SHARED_SKIP]);

    // `note_shared_sent` (actual `shared::put`) does bump `shared_put_sent`.
    let w_sent = [7u32, 0x4000_0099];
    note_shared_sent(w_sent, frame, 1, [e0, e1], 64, 128, 0xd000);
    assert!(!should_put_shared(w_sent, frame, 1, [e0, e1], 64, 128, 0xd000));
    assert_eq!(counters_snapshot()[C_SHARED_SENT], after_k[C_SHARED_SENT] + 1);
}
