use super::*;

fn a_card_copy_lands_after_the_give(rig: &mut Rig) {
    rig.step = "step 2, a copy on the card into a level without tiles";
    let format = DXGI_FORMAT_BC7_UNORM;
    let desc = Rig::desc(format, SIDE, LEVELS, true);
    let (texture, tiled) = rig.reserved(&desc);
    let layout = rig.footprints(&desc);
    // The last level with tiles of its own, and a texture of its size
    // with every byte 0x5a to copy from.
    let level = tiled.standard.len() as u32 - 1;
    let source_desc = Rig::desc(format, SIDE >> level, 1, false);
    let source_layout = rig.footprints(&source_desc);
    let source_bytes = rig.filled(&source_layout, |_| 0x5a);
    let mut made: Option<ID3D12Resource> = None;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // SAFETY: plain texture creation.
    unsafe {
        rig.device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &source_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made)
            .unwrap();
    }
    let source = made.unwrap();
    rig.run(|list| {
        // SAFETY: an open list and live resources.
        unsafe {
            list.CopyTextureRegion(&sub(&source, 0), 0, 0, 0, &placed(&source_bytes, source_layout.footprints[0]), None);
            list.ResourceBarrier(&[transition(&source, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            // No tiles yet: this copy goes nowhere.
            list.CopyTextureRegion(&sub(&texture, level), 0, 0, 0, &sub(&source, 0), None);
        }
    });
    let before = rig.round_trip(&texture, &layout, None);
    assert!(all(&before[level as usize], 0), "a copy into a level without tiles left {:?}", before[level as usize]);
    // As `texture.rs` `card_writes` has it: the give at the list's
    // submission, the copy in the list.
    assert_ne!(tiled.claim(tiled.with_level(level)), 0, "the level is new");
    rig.give(&tiled, &texture, tiled.with_level(level));
    rig.run(|list| {
        // SAFETY: as above.
        unsafe { list.CopyTextureRegion(&sub(&texture, level), 0, 0, 0, &sub(&source, 0), None) };
    });
    let after = rig.round_trip(&texture, &layout, None);
    assert!(all(&after[level as usize], 0x5a), "the copy after the give left {:?}", after[level as usize]);
    assert_eq!(tiled.claim(tiled.with_level(level)), 0, "claimed once");
}

/// (iii) Tiles a texture gave back go to the next one, which reads
/// what was written into it and zeros where it has no tiles; what a
/// level given and not written reads is printed (the reason no level
/// is given outside a list that writes it).
fn a_reused_tile_reads_as_written(rig: &mut Rig) {
    rig.step = "step 3, a reused tile";
    let desc = Rig::desc(DXGI_FORMAT_BC7_UNORM, SIDE, LEVELS, true);
    let layout = rig.footprints(&desc);
    let (first, first_tiles) = rig.reserved(&desc);
    let level = first_tiles.standard.len() as u32 - 1;
    rig.give(&first_tiles, &first, 1 << level);
    let upload = rig.filled(&layout, |_| 0xa5);
    let read = rig.round_trip(&first, &layout, Some(&upload));
    assert!(all(&read[level as usize], 0xa5));
    let runs = first_tiles.given.lock().runs.clone();
    drop(first_tiles);
    drop(first);
    let (second, second_tiles) = rig.reserved(&desc);
    rig.give(&second_tiles, &second, 1 << level);
    let reused = second_tiles.given.lock().runs == runs;
    let unwritten = rig.round_trip(&second, &layout, None);
    eprintln!(
        "a level given tiles and not written reads {:?} (its tiles are the first texture's: {reused})",
        &unwritten[level as usize][0][..4]
    );
    let upload = rig.filled(&layout, |_| 0x3c);
    let read = rig.round_trip(&second, &layout, Some(&upload));
    assert!(all(&read[level as usize], 0x3c), "the reused level reads {:?}", read[level as usize]);
    assert!(all(&read[0], 0), "level 0 has no tiles and reads {:?}", read[0]);
}

/// (iv) A level whose tiles come from several runs of the heap (single
/// free tiles between taken ones) reads as written in every tile.
fn a_level_on_several_ranges(rig: &mut Rig) {
    rig.step = "step 4, a level on several ranges of the heap";
    // Three single tiles; the first and the last go back, the middle
    // one stays taken.
    let singles: Vec<_> = (0..3).map(|_| take(&rig.device, 1).expect("a tile")).collect();
    give_back(singles[0].1, &singles[0].2);
    give_back(singles[2].1, &singles[2].2);
    let desc = Rig::desc(DXGI_FORMAT_BC7_UNORM, SIDE, LEVELS, true);
    let layout = rig.footprints(&desc);
    let (texture, tiled) = rig.reserved(&desc);
    // Level 1 of a 1024 texture: four tiles.
    assert!(tiled.standard.len() > 1 && tiled.standard[1] >= 2);
    rig.give(&tiled, &texture, 1 << 1);
    let runs = tiled.given.lock().runs.len();
    eprintln!("level 1 ({} tiles) was mapped on {runs} ranges", tiled.standard[1]);
    assert!(runs >= 2, "the single free tiles were not used first");
    let upload = rig.filled(&layout, |_| 0x77);
    let read = rig.round_trip(&texture, &layout, Some(&upload));
    assert!(all(&read[1], 0x77), "level 1 reads {:?}", read[1]);
    give_back(singles[1].1, &singles[1].2);
}

fn a_full_card_keeps_new_levels_waiting(rig: &mut Rig) {
    rig.step = "step 6, no room on the card: held levels wait, and get their tiles when asked again";
    let desc = Rig::desc(DXGI_FORMAT_BC7_UNORM, SIDE, LEVELS, true);
    let (texture, tiled) = rig.reserved(&desc);
    let layout = rig.footprints(&desc);
    let upload = rig.filled(&layout, |level| level as u8 + 1);
    let read_as_given = |rig: &mut Rig, what: &str| {
        let read = rig.round_trip(&texture, &layout, Some(&upload));
        for (level, bytes) in read.iter().enumerate() {
            let want = if tiled.has_tiles(level as u32) { level as u8 + 1 } else { 0 };
            assert!(all(bytes, want), "{what}: level {level} reads {bytes:?}, wanted {want}");
        }
    };
    // No room: nothing is given, the held levels are said to wait,
    // nothing is shown, every level reads zeros.
    let (changed, waiting) = tiled.uploaded_on(&rig.queue, &rig.device, &texture, from_level(3), false);
    rig.check("an upload without room");
    assert!(!changed && waiting, "without room: changed {changed}, waiting {waiting}");
    assert_eq!(tiled.given_bytes(), 0, "without room no tile is given");
    assert_eq!(tiled.first_shown(), None);
    read_as_given(rig, "without room");
    // Asked again with room: the same levels get theirs.
    let (changed, waiting) = tiled.uploaded_on(&rig.queue, &rig.device, &texture, from_level(3), true);
    rig.check("the upload again, with room");
    assert!(changed && !waiting, "with room: changed {changed}, waiting {waiting}");
    assert!(tiled.has_tiles(3) && !tiled.has_tiles(2));
    assert_eq!(tiled.first_shown(), Some(3));
    read_as_given(rig, "with room");
    // More levels held and no room again: the ones that have tiles
    // are brought up to date, the new ones wait, the view stays.
    let before = tiled.given_bytes();
    let (changed, waiting) = tiled.uploaded_on(&rig.queue, &rig.device, &texture, from_level(1), false);
    rig.check("more levels held, without room");
    assert!(!changed && waiting, "more levels without room: changed {changed}, waiting {waiting}");
    assert_eq!(tiled.given_bytes(), before);
    assert_eq!(tiled.first_shown(), Some(3));
    read_as_given(rig, "more levels without room");
    // The card's own write is not kept waiting, and brings only its
    // own level: level 1 still waits although it is held.
    assert_eq!(tiled.claim(1 << 0), 1 << 0);
    let changed = tiled.card_wrote_on(&rig.queue, &rig.device, &texture, 1 << 0);
    rig.check("the card's own write, without room");
    assert!(changed && tiled.has_tiles(0) && !tiled.has_tiles(1) && !tiled.has_tiles(2));
    assert_eq!(tiled.first_shown(), Some(0));
    assert_eq!(tiled.claim(1 << 0), 0, "a level with tiles is not claimed again");
    // With room everything held gets its tiles.
    let (_, waiting) = tiled.uploaded_on(&rig.queue, &rig.device, &texture, from_level(1), true);
    rig.check("the last upload, with room");
    assert!(!waiting && tiled.whole());
    read_as_given(rig, "everything given");
}

fn a_claim_given_up_is_made_again(rig: &mut Rig) {
    rig.step = "step 7, a claim whose zeros never landed is given up";
    let desc = Rig::desc(DXGI_FORMAT_BC7_UNORM, SIDE, LEVELS, true);
    let (_texture, tiled) = rig.reserved(&desc);
    let level = tiled.with_level(2);
    assert_eq!(tiled.claim(level), level, "the level is new");
    assert_eq!(tiled.claim(level), 0, "claimed once");
    // The list that claimed it was reset without being submitted.
    tiled.unclaim(level);
    assert_eq!(tiled.claim(level), level, "claimed again after it was given up");
    // The small levels the card packs together are claimed together.
    let small = tiled.with_level(u32::from(LEVELS) - 1);
    assert!(!rig.card || small.count_ones() > 1, "on the card a 1024 texture has several levels in one tile");
    assert_eq!(tiled.claim(1 << (u32::from(LEVELS) - 1)), 1 << (u32::from(LEVELS) - 1));
    tiled.unclaim(small);
    assert_eq!(tiled.claim(small), small);
}

/// On the software adapter unless `VICTORY_TILES_TEST_CARD=1`.
#[test]
#[ignore = "on the card: run it by name with --ignored --nocapture"]
fn levels_on_demand_on_the_card() {
    let Some(mut rig) = Rig::new() else {
        eprintln!("no adapter with tiled resources of tier 2, or no debug layer for a run on the card; skipped");
        return;
    };
    rig.check("the device made");
    levels_arrive(&mut rig, DXGI_FORMAT_BC7_UNORM);
    levels_arrive(&mut rig, DXGI_FORMAT_BC3_UNORM);
    a_card_copy_lands_after_the_give(&mut rig);
    a_reused_tile_reads_as_written(&mut rig);
    a_level_on_several_ranges(&mut rig);
    a_full_card_keeps_new_levels_waiting(&mut rig);
    a_claim_given_up_is_made_again(&mut rig);
    for (min_lod, expected) in [(0.0, [32, 0]), (3.0, [64, 64])] {
        let Some(read) = sample_resident_views(&mut rig, min_lod) else {
            eprintln!("the view test's shader or objects could not be made; that part was skipped");
            break;
        };
        assert_eq!(read, expected, "resource minimum LOD {min_lod}");
    }
    rig.step = "the end";
    rig.check("every step done");
    eprintln!(
        "all steps passed {}",
        if rig.card { "ON THE CARD" } else { "on the software adapter; VICTORY_TILES_TEST_CARD=1 is the run on the card" }
    );
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    eprintln!(
        "{} calls of UpdateTileMappings took {} microseconds in all ({} a call); the pool's heaps {} MB, {} given back",
        s[6],
        s[7],
        s[7] / s[6].max(1),
        s[3] >> 20,
        s[8]
    );
}

#[test]
fn floor_saturates_instead_of_wrapping() {
    assert_eq!(parse_floor(None), 1 << 20);
    assert_eq!(parse_floor(Some("0")), 64 << 10);
    assert_eq!(parse_floor(Some("2048")), 2048 << 10);
    assert_eq!(parse_floor(Some(&(1u64 << 54).to_string())), u64::MAX);
    assert_eq!(parse_floor(Some(&u64::MAX.to_string())), u64::MAX);
}

#[test]
fn show_from_preserves_resource_min_lod_for_2d_and_2d_array() {
    let mut srv2d = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: 5768,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 12,
                PlaneSlice: 0,
                ResourceMinLODClamp: 3.5,
            },
        },
    };
    show_from(&mut srv2d, 3, 11);
    // SAFETY: `ViewDimension` is `TEXTURE2D`.
    let v2d = unsafe { srv2d.Anonymous.Texture2D };
    assert_eq!(v2d.MostDetailedMip, 3);
    // Clamped to remaining levels (11 - 3 = 8), not 12 - 3 = 9.
    assert_eq!(v2d.MipLevels, 8);
    assert_eq!(v2d.ResourceMinLODClamp, 3.5);

    let mut srv_arr = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        Shader4ComponentMapping: 5768,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: 0,
                MipLevels: 6,
                FirstArraySlice: 0,
                ArraySize: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 1.5,
            },
        },
    };
    show_from(&mut srv_arr, 2, 11);
    // SAFETY: `ViewDimension` is `TEXTURE2DARRAY`.
    let varr = unsafe { srv_arr.Anonymous.Texture2DArray };
    assert_eq!(varr.MostDetailedMip, 2);
    assert_eq!(varr.MipLevels, 4);
    assert_eq!(varr.ResourceMinLODClamp, 1.5);
}

#[test]
fn card_wrote_failure_does_not_poison_card_mask() {
    let Some(host) = host() else {
        return;
    };
    // A dummy live resource (never mapped because `take()` rejects `HEAP_TILES + 1`).
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = Rig::desc(DXGI_FORMAT_R8G8B8A8_UNORM, 64, 2, false);
    let mut tex: Option<ID3D12Resource> = None;
    // SAFETY: plain texture creation on the host device.
    unsafe {
        host.device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut tex,
            )
            .unwrap();
    }
    let tex = tex.unwrap();
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add(TILE, Ordering::Relaxed);
    let mut tiled = Tiled {
        // Level 0 demands > HEAP_TILES so `take()` fails deterministically.
        standard: vec![HEAP_TILES + 1, 1],
        packed: 0,
        levels: 2,
        full: TILE,
        given: Mutex::new(Given {
            levels: vec![false, false],
            packed: false,
            runs: Vec::new(),
        }),
        shown: AtomicU32::new(u32::MAX),
        held: AtomicU32::new(0),
        card: AtomicU32::new(0),
        claimed: AtomicU32::new(0),
    };
    assert_eq!(tiled.claim(1 << 0), 1 << 0);
    let changed = tiled.card_wrote_on(host.queue(), &host.device, &tex, 1 << 0);
    assert!(!changed);
    assert_eq!(tiled.card.load(Ordering::Relaxed), 0, "failed tile allocation must not poison `card`");
    assert_eq!(tiled.first_shown(), None);
    assert_eq!(tiled.claim(1 << 0), 1 << 0, "failed level must be unclaimed");
    // Even if level 0 later becomes allocatable, an upload with `room == false`
    // that does not hold level 0 must not treat level 0 as card-owned.
    tiled.standard[0] = 1;
    let (changed, waiting) = tiled.uploaded_on(host.queue(), &host.device, &tex, 1 << 1, false);
    assert!(!changed && waiting);
    assert!(!tiled.has_tiles(0));
    assert_eq!(tiled.given_bytes(), 0);
}
