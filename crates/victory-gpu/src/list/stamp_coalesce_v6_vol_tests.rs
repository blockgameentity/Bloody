//! Regression tests verifying V6 admits same-frame volatile tables, fires `touch_hit`
//! via `refresh_keys_coalesced`, and skips duplicate `shared::put` via `should_put_shared`.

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
fn volatile_non_hooked_tables_fire_put_and_hit_same_frame_only() {
    let _serial = crate::test_serial::lock();
    let _g = VolGuard;
    table_shared::test_on(true);
    table_store::clear();
    clear_all();
    TEST_ON.with(|t| t.set(Some(true)));

    // Non-hooked table above 2^40 with >8 textures, including kind-0 `volatile = true` textures
    // (the dominant case in GTA6 that previously caused `frame_table_put == 0`).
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
    // 1st bind hits table_store and admits the volatile table into V6 for frame 42.
    assert!(matches!(table_shared::lookup(table, 42), table_shared::Lookup::Done));
    // 2nd & 3rd binds in the SAME frame hit V6 directly (`frame_table_hit`).
    assert!(matches!(table_shared::lookup(table, 42), table_shared::Lookup::Done));
    assert!(matches!(table_shared::lookup(table, 42), table_shared::Lookup::Done));
    let mid = counters_snapshot();
    assert!(mid[C_TABLE_PUT] > before[C_TABLE_PUT], "expected volatile frame_table_put > 0");
    assert!(mid[C_TABLE_HIT] >= before[C_TABLE_HIT] + 2, "expected volatile same-frame hit >= 2");

    // Frame advance (`42 -> 43`) MUST miss V6 so volatile tables re-check every new frame.
    assert_eq!(table_hit_any(table, None, 43), TableHit::Miss);
    assert!(matches!(table_shared::lookup(table, 43), table_shared::Lookup::Stamp(_)));

    // Mutate content bytes in the same frame -> must return StaleHash.
    let entry43 = table_shared::Entry {
        hash: table_shared::content_hash(table, 16),
        len: 16,
        max: table_cache::max_slots_at(table).unwrap() as u16,
        meaning_gen: table_cache::meaning_generation(),
        frame: 43,
        tex: keys.iter().enumerate().map(|(i, &k)| Tex::new(k, key_epoch(k), i == 0)).collect(),
    };
    table_store::put_with_fill(table, entry43, 0);
    assert!(matches!(table_shared::lookup(table, 43), table_shared::Lookup::Done));
    assert_eq!(table_hit_any(table, None, 43), TableHit::Hit);
    mem[2][1] ^= 0x55;
    let h = table_shared::content_hash(table, 16);
    assert_eq!(table_hit_any(table, None, 43), TableHit::StaleHash { len: 16, hash: h });

    // Hooked volatile table must still be rejected by `table_hit` (used by `stamp_late`).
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
    assert_eq!(table_hit_any(table, Some(99), 43), TableHit::Hit);
}

#[test]
fn refresh_keys_coalesced_and_shared_put_skip_fire() {
    let _serial = crate::test_serial::lock();
    let _g = VolGuard;
    TEST_ON.with(|t| t.set(Some(true)));
    clear_all();

    let k0 = 0x7_4000_0000usize;
    let k1 = 0x7_4000_1000usize;
    let e0 = key_epoch(k0);
    let e1 = key_epoch(k1);
    let frame = 100u64;

    // Volatile records always defer to caller (`None`).
    assert_eq!(refresh_keys_coalesced(true, [k0, k1], [e0, e1], frame), None);
    // Disabled V6 defers to caller (`None`).
    TEST_ON.with(|t| t.set(Some(false)));
    assert_eq!(refresh_keys_coalesced(false, [k0, k1], [e0, e1], frame), None);
    TEST_ON.with(|t| t.set(Some(true)));

    // Seed proven touched entries (no live GPU image in unit tests) and verify `touch_hit`.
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

    // Repeated `shared::put` in the same frame fires `shared_put_skipped`.
    let w = [7u32, 0x4000_0099];
    assert!(should_put_shared(w, frame, 1, [e0, e1], 64, 128, 0xd000));
    note_shared_sent(w, frame, 1, [e0, e1], 64, 128, 0xd000);
    assert!(!should_put_shared(w, frame, 1, [e0, e1], 64, 128, 0xd000));
    let after_s = counters_snapshot();
    assert!(after_s[C_SHARED_SENT] > before[C_SHARED_SENT]);
    assert!(after_s[C_SHARED_SKIP] > before[C_SHARED_SKIP]);
}
