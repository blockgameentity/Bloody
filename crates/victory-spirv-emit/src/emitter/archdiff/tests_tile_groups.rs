//! The tiled-lighting tile kernels (`CS_MaterialTilesInitial`, `CS_MaterialTiles`) at workgroup
//! ids far from the origin: where each translated module writes its tile images. The lit HDR
//! target shows only a 512x512 square at the origin (32 x 32 groups of the 160x90 classifier
//! grid, 4 x 4 of the 20x12 reducer grid); a coordinate that wraps or clamps at a small group
//! id would show here.
//!
//! `ARCHDIFF_TILE_HASH=<hash,...>` `ARCHDIFF_TILE_GROUPS=x:y,x:y,...` (default a spread)
//! `ARCHDIFF_HOST=32` `ARCHDIFF_SEED=7`.

use super::archive;
use super::run::silence_panics;
use super::wg_ab::run_side_at;

fn groups() -> Vec<[u32; 3]> {
    let spec = std::env::var("ARCHDIFF_TILE_GROUPS").unwrap_or_else(|_| "0:0,3:5,31:31,32:32,40:60,100:70,159:89".into());
    spec.split(',')
        .filter_map(|g| {
            let (x, y) = g.split_once(':')?;
            Some([x.parse().ok()?, y.parse().ok()?, 0])
        })
        .collect()
}

#[test]
fn tile_kernels_write_their_own_group_coordinates() {
    let (Some(data), Ok(hashes)) = (archive::open(), std::env::var("ARCHDIFF_TILE_HASH")) else { return };
    silence_panics();
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("ARCHDIFF_HASH", &hashes) };
    let host = std::env::var("ARCHDIFF_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(32u32);
    let seed = std::env::var("ARCHDIFF_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(7u64);
    for e in archive::compute(&data, "", 16) {
        println!("== {} {}", e.hash, e.name);
        for g in groups() {
            match run_side_at(&e.program, seed, host, Some(g), &|| {}) {
                Ok(side) => {
                    let coords: Vec<[u32; 2]> = side.images.keys().copied().collect();
                    let shown: Vec<_> = coords.iter().take(12).collect();
                    println!("  group {:?}: {} texels written, first {shown:?}", &g[..2], coords.len());
                }
                Err(why) => println!("  group {:?}: {why}", &g[..2]),
            }
        }
    }
}
