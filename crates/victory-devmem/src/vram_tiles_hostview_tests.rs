use std::collections::BTreeSet;

use super::super::{TileMap, TileRegistry};
use super::HostViews;
use crate::GRANULE as P;

const VA: u64 = 0x40_0000_0000;

fn registry() -> (TileRegistry<u32>, &'static HostViews) {
    let views: &'static HostViews = Box::leak(Box::default());
    let mut reg = TileRegistry::default();
    reg.attach_host_views(views);
    (reg, views)
}

fn map(reg: &TileRegistry<u32>) -> TileMap {
    reg.snapshot_map(0, 0, 1 << 40)
}

#[test]
fn a_grant_is_on_every_alias_and_goes_to_new_ones() {
    let (mut reg, v) = registry();
    reg.insert_tile((1, 0), 0, &[VA, VA + 8 * P], false);
    reg.insert_tile((1, 1), 0, &[VA + P], false);
    let keys = reg.tiles_in(VA, VA + P);
    assert_eq!(keys, BTreeSet::from([(1, 0)]));
    assert_eq!(reg.grant_host_view(&keys), Some(true));
    assert_eq!(reg.grant_host_view(&keys), Some(false), "nothing new the second time");
    assert!(v.has(VA) && v.has(VA + 8 * P) && !v.has(VA + P));
    assert!(reg.host_viewed((1, 0)) && !reg.host_viewed((1, 1)));
    // A writer through the other alias finds it, whichever byte it writes; a neighbour does not.
    assert!(v.any(VA + 9 * P - 1, VA + 9 * P) && !v.any(VA + 9 * P, VA + 10 * P));
    assert_eq!(reg.host_viewed_in(VA + 8 * P + 5, VA + 8 * P + 6), vec![(1, 0)]);
    assert!(reg.add_alias((1, 0), VA + 20 * P) && v.has(VA + 20 * P));
    assert!(reg.add_alias((1, 1), VA + 21 * P) && !v.has(VA + 21 * P));
    // Before the alias is there: the bit first, the tile's next.
    assert!(reg.share_host_view((1, 0), VA + 30 * P) && v.has(VA + 30 * P));
    assert!(!reg.share_host_view((1, 1), VA + 31 * P) && !v.has(VA + 31 * P));
    reg.revoke_host_view(&keys);
    assert!(!reg.host_viewed((1, 0)) && !v.any(VA, VA + 21 * P));
}

#[test]
fn a_new_tile_over_a_granted_page_is_not_granted() {
    let (mut reg, v) = registry();
    reg.insert_tile((1, 0), 0, &[VA], false);
    reg.grant_host_view(&BTreeSet::from([(1, 0)]));
    reg.demote_page((1, 0), false, false);
    assert!(v.has(VA), "left for a writer that raced the demotion");
    assert!(!reg.host_viewed((1, 0)) && reg.host_viewed_in(VA, VA + P).is_empty());
    reg.insert_tile((1, 0), 1, &[VA], false);
    assert!(!v.has(VA) && !reg.host_viewed((1, 0)));
    // The same through a remap: the page shows another tile, then an alias of an ungranted one.
    reg.grant_host_view(&BTreeSet::from([(1, 0)]));
    reg.insert_tile((2, 0), 2, &[VA + 9 * P], false);
    reg.drop_views_in(VA, VA + P);
    assert!(v.has(VA) && reg.add_alias((2, 0), VA));
    assert!(!v.has(VA));
}

#[test]
fn a_grant_is_all_or_nothing() {
    let (mut reg, v) = registry();
    reg.insert_tile((1, 0), 0, &[VA], false);
    reg.insert_tile((1, 1), 0, &[VA + P, 1 << 41], false);
    assert_eq!(reg.grant_host_view(&BTreeSet::from([(1, 0), (7, 7)])), None, "no such tile");
    assert_eq!(reg.grant_host_view(&BTreeSet::from([(1, 0), (1, 1)])), None, "an alias past 2^40");
    assert!(!v.any(0, u64::MAX));
    assert!(!v.has(1 << 41));
    assert_eq!(TileRegistry::<u32>::default().grant_host_view(&BTreeSet::new()), None, "nothing attached");
}

/// The walk names the first tile page without a grant, over ready and pending tiles, against a page-by-page model.
#[test]
fn the_first_refused_page_is_the_models() {
    let (mut reg, v) = registry();
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    const N: u64 = 200;
    for i in 0..N {
        if rnd(3) != 0 {
            reg.insert_tile((1, i), 0, &[VA + i * P], false);
            if rnd(12) != 0 {
                reg.grant_host_view(&BTreeSet::from([(1, i)]));
            }
            reg.set_pending((1, i), rnd(4) == 0);
        }
    }
    let m = map(&reg);
    for _ in 0..4000 {
        let lo = VA + rnd(N * P);
        let hi = (lo + 1 + rnd(20 * P)).min(VA + N * P);
        let model = (lo / P..hi.div_ceil(P))
            .find(|&p| reg.owner(p * P).is_some() && !v.has(p * P))
            .map_or(hi, |p| (p * P).max(lo));
        assert_eq!(v.first_refused(&m, lo, hi), model, "{lo:#x}..{hi:#x}");
    }
}
