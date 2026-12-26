use super::*;

const SHADOW: u64 = 0xe100_0000_0100;
const HOST: u64 = 0xd200_0000_0000;
const TILE: u64 = 0xf000_0000_0000;

fn inside() -> Where {
    Where::Inside { expected: SHADOW }
}

#[test]
fn a_slot_with_the_shadow_address_is_served_whatever_else_the_tables_say() {
    assert_eq!(classify(SHADOW, inside(), SHADOW, false, false), Class::Served);
    assert_eq!(classify(SHADOW, inside(), HOST, false, false), Class::Served);
    // ... unless the window is cut inside the view: served, short.
    assert_eq!(classify(SHADOW, inside(), SHADOW, true, false), Class::Cut);
}

#[test]
fn a_host_stamp_over_a_live_shadow_is_told_by_what_the_import_table_answers() {
    // The table answers the shadow: the stamp is old (a cache, a copied slot).
    assert_eq!(classify(HOST, inside(), SHADOW, false, false), Class::HostStale);
    // The window was overwritten by a host import: table and stamp agree on the host.
    assert_eq!(classify(HOST, inside(), HOST, true, false), Class::HostTable);
    // The window is whole yet another address wins (a tile ranks before the import table).
    assert_eq!(classify(TILE, inside(), TILE, false, true), Class::Outranked);
}

#[test]
fn a_view_with_no_shadow_is_a_tile_or_a_host_view_and_a_partial_one_is_neither() {
    assert_eq!(classify(TILE, Where::Outside, TILE, false, true), Class::Tile);
    assert_eq!(classify(HOST, Where::Outside, HOST, false, false), Class::Host);
    assert_eq!(classify(HOST, Where::Partial, HOST, false, false), Class::Partial);
    assert_eq!(classify(HOST, Where::Creating, HOST, false, false), Class::Creating);
}

#[test]
fn every_class_has_one_counter_slot_and_a_name() {
    let mut seen = std::collections::HashSet::new();
    for (i, &(c, name)) in CLASSES.iter().enumerate() {
        assert_eq!(slot(c), i);
        assert!(seen.insert(name));
    }
    assert_eq!(CLASSES.len(), BY_CLASS.len());
}

#[test]
fn class_kind_maps_to_shadow_tile_or_host() {
    assert_eq!(class_kind(Class::Served), "shadow");
    assert_eq!(class_kind(Class::Cut), "shadow");
    assert_eq!(class_kind(Class::Tile), "tile");
    for c in [Class::Host, Class::Partial, Class::Creating, Class::HostTable, Class::Outranked, Class::HostStale] {
        assert_eq!(class_kind(c), "host", "{c:?}");
    }
}

#[test]
fn audit_all_lifts_the_4kib_cap_and_default_keeps_it() {
    let _serial = crate::test_serial::lock();
    // Default (off): views smaller than 4096 bytes are dropped.
    AUDIT_ALL_FORCE.store(2, Relaxed);
    let a0 = C_AUDITED.load(Relaxed);
    let v0 = C_ALL_VIEWS.load(Relaxed);
    view("5c2aea34de44d827(Test:CS)", 0x100, 1, 1, 0x3000_0000, 64, 0x3000_0000, true);
    assert_eq!(C_AUDITED.load(Relaxed) - a0, 0);
    assert_eq!(C_ALL_VIEWS.load(Relaxed) - v0, 0);

    // Enabled: views smaller than 4096 bytes (e.g. root 1 slot 1, 64 bytes) are audited.
    AUDIT_ALL_FORCE.store(1, Relaxed);
    let a1 = C_AUDITED.load(Relaxed);
    let v1 = C_ALL_VIEWS.load(Relaxed);
    view("5c2aea34de44d827(Test:CS)", 0x100, 1, 1, 0x3000_0000, 64, 0x3000_0000, true);
    assert_eq!(C_AUDITED.load(Relaxed) - a1, 1);
    assert_eq!(C_ALL_VIEWS.load(Relaxed) - v1, 1);
    AUDIT_ALL_FORCE.store(0, Relaxed);
}
#[test]
fn deep_slots_from_used_keeps_only_named_table_slots_at_or_above_64() {
    use victory_shader::native::{ResourceType, RootType, UsedResource};
    let u = |kind, root, slot, dw| UsedResource {
        kind,
        root,
        table_offset_dwords: dw,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 0,
        slot,
    };
    let used = [
        u(ResourceType::Uav, RootType::Table, 0, 185 * 8),
        u(ResourceType::Uav, RootType::Table, 0, 185 * 8), // duplicate
        u(ResourceType::Srv, RootType::Table, 0, 63 * 8),  // below 64
        u(ResourceType::Uav, RootType::Table, 1, 1 * 8),   // below 64
        u(ResourceType::Sampler, RootType::Table, 0, 200 * 8), // sampler ignored
        u(ResourceType::Uav, RootType::Descriptor, 0, 190 * 8), // non-table ignored
        u(ResourceType::Srv, RootType::Table, 2, 70 * 8),
    ];
    assert_eq!(deep_slots_from_used(&used), vec![(0, 185), (2, 70)]);
}

#[test]
fn said_fast_matches_legacy_said_counts() {
    let _serial = crate::test_serial::lock();
    AUDIT_ALL_FORCE.store(2, Relaxed);
    let before_c = C_CHANGES.load(Relaxed);
    let before_a = C_AUDITED.load(Relaxed);
    crate::placement_kernels::AUDIT_LABEL_CACHE_FORCE.store(2, Relaxed);
    view("deadbeef(Test:CS)", 0x100, 0, 0, 0x2000_0000, 8192, 0x2000_0000, true);
    view("deadbeef(Test:CS)", 0x100, 0, 0, 0x2000_0000, 8192, 0x2000_0000, true);
    let old_changes = C_CHANGES.load(Relaxed) - before_c;
    let old_audited = C_AUDITED.load(Relaxed) - before_a;
    assert_eq!((old_audited, old_changes), (2, 1));

    let before_c2 = C_CHANGES.load(Relaxed);
    let before_a2 = C_AUDITED.load(Relaxed);
    crate::placement_kernels::AUDIT_LABEL_CACHE_FORCE.store(1, Relaxed);
    view("feedface(Test:CS)", 0x100, 0, 0, 0x2000_0000, 8192, 0x2000_0000, true);
    view("feedface(Test:CS)", 0x100, 0, 0, 0x2000_0000, 8192, 0x2000_0000, true);
    let new_changes = C_CHANGES.load(Relaxed) - before_c2;
    let new_audited = C_AUDITED.load(Relaxed) - before_a2;
    assert_eq!((new_audited, new_changes), (2, 1));
    crate::placement_kernels::AUDIT_LABEL_CACHE_FORCE.store(0, Relaxed);
    AUDIT_ALL_FORCE.store(0, Relaxed);
}

#[test]
#[ignore = "bench: cargo nextest run --release -p victory-gpu audit_view_bench --run-ignored all --no-capture"]
fn audit_view_bench() {
    let _serial = crate::test_serial::lock();
    AUDIT_ALL_FORCE.store(2, Relaxed);
    const ITERS: usize = 200_000;
    let label = "4105abc0ddf4ac32(smh_sim_3:CS_SolvePerVertConstraint)";
    for round in 0..4u32 {
        let order = if round % 2 == 0 { [2u8, 1u8] } else { [1u8, 2u8] };
        for mode in order {
            crate::placement_kernels::AUDIT_LABEL_CACHE_FORCE.store(mode, Relaxed);
            // Warm the single entry so we measure steady-state hits.
            view(label, 0x100, 0, 0, 0x2000_0000, 8192, 0x2000_0000, true);
            let t0 = std::time::Instant::now();
            for _ in 0..ITERS {
                view(label, 0x100, 0, 0, 0x2000_0000, 8192, 0x2000_0000, true);
            }
            let ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;
            println!("audit_view round={round} fast={}: {ns:.1} ns/call", mode == 1);
        }
    }
    crate::placement_kernels::AUDIT_LABEL_CACHE_FORCE.store(0, Relaxed);
    AUDIT_ALL_FORCE.store(0, Relaxed);
}
