use super::*;

/// On the software adapter unless `VICTORY_TILES_TEST_CARD=1`.
#[test]
#[ignore = "on the card: run it by name with --ignored --nocapture"]
fn levels_on_demand_on_the_card() {
    let Some(mut rig) = Rig::new() else {
        eprintln!(
            "no adapter with tiled resources of tier 2, or no debug layer for a run on the card; skipped"
        );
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
        if rig.card {
            "ON THE CARD"
        } else {
            "on the software adapter; VICTORY_TILES_TEST_CARD=1 is the run on the card"
        }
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
    assert_eq!(
        tiled.card.load(Ordering::Relaxed),
        0,
        "failed tile allocation must not poison `card`"
    );
    assert_eq!(tiled.first_shown(), None);
    assert_eq!(
        tiled.claim(1 << 0),
        1 << 0,
        "failed level must be unclaimed"
    );
    // Even if level 0 later becomes allocatable, an upload with `room == false`
    // that does not hold level 0 must not treat level 0 as card-owned.
    tiled.standard[0] = 1;
    let (changed, waiting) = tiled.uploaded_on(host.queue(), &host.device, &tex, 1 << 1, false);
    assert!(!changed && waiting);
    assert!(!tiled.has_tiles(0));
    assert_eq!(tiled.given_bytes(), 0);
}
