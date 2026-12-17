//! Protection of aliases added to a live VRAM tile. A pool view makes the tile
//! GPU-writable, so a readable tile that gains one goes back to `PROT_NONE` on
//! every alias. The caller holds the registry lock and publishes afterwards.

use std::collections::BTreeSet;

use crate::GRANULE;
use crate::vram_tiles::{PageKey, TileRegistry};

/// Host protection of title views; `none` is `PROT_NONE`, else `PROT_READ`.
pub trait AliasProtect {
    /// Protects and counts pages not yet trapped. On error none stays armed.
    fn arm(&self, ranges: &[(u64, u64)], none: bool) -> Result<(), String>;
    /// Changes the protection of armed pages; counts stay.
    fn switch(&self, ranges: &[(u64, u64)], none: bool) -> Result<(), String>;
    /// Unprotects and uncounts armed pages.
    fn disarm(&self, ranges: &[(u64, u64)]);
}

fn ranges(mut vas: Vec<u64>) -> Vec<(u64, u64)> {
    vas.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for va in vas {
        match out.last_mut() {
            Some((start, len)) if *start + *len == va => *len += GRANULE,
            _ => out.push((va, GRANULE)),
        }
    }
    out
}

fn drop_alias<T>(reg: &mut TileRegistry<T>, va: u64) {
    reg.drop_views_in(va, va + GRANULE);
}

/// Arms `added` = `(key, va, is_pool_view)`, each already entered with
/// [`TileRegistry::add_alias`]. Answers the aliases kept; the others are
/// removed from the registry and left unprotected.
pub fn arm_aliases<T>(
    reg: &mut TileRegistry<T>,
    added: &[(PageKey, u64, bool)],
    host: &impl AliasProtect,
) -> Vec<(PageKey, u64)> {
    let rearm: BTreeSet<PageKey> = added
        .iter()
        .filter(|&&(key, _, pool)| pool && reg.get(key).is_some_and(|e| !e.prot_none))
        .map(|&(key, ..)| key)
        .collect();
    let mut kept = Vec::with_capacity(added.len());
    // Tiles whose state does not change: one protection call per state.
    for none in [true, false] {
        let pages: Vec<(PageKey, u64)> = added
            .iter()
            .filter(|(key, ..)| !rearm.contains(key) && reg.get(*key).is_some_and(|e| e.prot_none == none))
            .map(|&(key, va, _)| (key, va))
            .collect();
        if pages.is_empty() {
            continue;
        }
        let all = host.arm(&ranges(pages.iter().map(|p| p.1).collect()), none).is_ok();
        for (key, va) in pages {
            if all || host.arm(&[(va, GRANULE)], none).is_ok() {
                kept.push((key, va));
            } else {
                drop_alias(reg, va);
            }
        }
    }
    for key in rearm {
        let new: Vec<u64> = added.iter().filter(|a| a.0 == key).map(|a| a.1).collect();
        let Some(entry) = reg.get(key) else { continue };
        let old = ranges(entry.aliases.iter().copied().filter(|va| !new.contains(va)).collect());
        let new_ranges = ranges(new.clone());
        let mut ok = host.arm(&new_ranges, true).is_ok();
        // Whether the books must say `PROT_NONE`.
        let mut none = ok;
        if ok && !old.is_empty() && host.switch(&old, true).is_err() {
            // Some old aliases may be `PROT_NONE` already: restore, and if that
            // fails too keep the tile trapped so their faults are served.
            none = host.switch(&old, false).is_err();
            host.disarm(&new_ranges);
            ok = false;
        }
        if none {
            reg.set_prot_none(key, true);
            if let Some(e) = reg.get_mut(key) {
                e.rearms = e.rearms.wrapping_add(1);
            }
        }
        for va in new {
            if ok {
                kept.push((key, va));
            } else {
                drop_alias(reg, va);
            }
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    use super::*;

    const KEY: PageKey = (1, 2);
    const A: u64 = 16 * GRANULE;
    const B: u64 = 32 * GRANULE;
    const C: u64 = 48 * GRANULE;

    /// Armed pages and whether each is `PROT_NONE`.
    #[derive(Default)]
    struct Fake {
        pages: RefCell<BTreeMap<u64, bool>>,
        fail_arm: bool,
        fail_switch_to_none: bool,
        fail_switch_to_read: bool,
    }

    fn each(r: &[(u64, u64)]) -> impl Iterator<Item = u64> + '_ {
        r.iter().flat_map(|&(a, l)| (0..l / GRANULE).map(move |i| a + i * GRANULE))
    }

    impl AliasProtect for Fake {
        fn arm(&self, r: &[(u64, u64)], none: bool) -> Result<(), String> {
            if self.fail_arm {
                return Err("arm".into());
            }
            for va in each(r) {
                assert!(self.pages.borrow_mut().insert(va, none).is_none(), "armed twice");
            }
            Ok(())
        }
        fn switch(&self, r: &[(u64, u64)], none: bool) -> Result<(), String> {
            if (none && self.fail_switch_to_none) || (!none && self.fail_switch_to_read) {
                return Err("switch".into());
            }
            for va in each(r) {
                *self.pages.borrow_mut().get_mut(&va).expect("not armed") = none;
            }
            Ok(())
        }
        fn disarm(&self, r: &[(u64, u64)]) {
            for va in each(r) {
                self.pages.borrow_mut().remove(&va).expect("not armed");
            }
        }
    }

    fn readable() -> (TileRegistry<()>, Fake) {
        let mut reg = TileRegistry::default();
        reg.insert_tile(KEY, (), &[A], false);
        let host = Fake::default();
        host.pages.borrow_mut().insert(A, false);
        (reg, host)
    }

    #[test]
    fn pool_alias_rearms_every_alias_of_a_readable_tile() {
        let (mut reg, host) = readable();
        assert!(reg.add_alias(KEY, B));
        assert!(reg.add_alias(KEY, C));
        // The non-pool alias of the same batch goes to `PROT_NONE` too.
        let kept = arm_aliases(&mut reg, &[(KEY, B, false), (KEY, C, true)], &host);
        assert_eq!(kept, [(KEY, B), (KEY, C)]);
        assert_eq!(*host.pages.borrow(), BTreeMap::from([(A, true), (B, true), (C, true)]));
        let e = reg.get(KEY).unwrap();
        assert!(e.prot_none);
        assert_eq!(e.rearms, 1);
        assert_eq!(reg.prot_none_keys_in(A, GRANULE), [KEY]);
    }

    #[test]
    fn plain_alias_leaves_a_readable_tile_readable() {
        let (mut reg, host) = readable();
        reg.add_alias(KEY, B);
        assert_eq!(arm_aliases(&mut reg, &[(KEY, B, false)], &host), [(KEY, B)]);
        assert_eq!(*host.pages.borrow(), BTreeMap::from([(A, false), (B, false)]));
        assert_eq!(reg.get(KEY).unwrap().rearms, 0);
    }

    #[test]
    fn failed_rearm_rolls_back_to_readable() {
        for fail_arm in [true, false] {
            let (mut reg, mut host) = readable();
            host.fail_arm = fail_arm;
            host.fail_switch_to_none = !fail_arm;
            reg.add_alias(KEY, B);
            assert!(arm_aliases(&mut reg, &[(KEY, B, true)], &host).is_empty());
            assert_eq!(*host.pages.borrow(), BTreeMap::from([(A, false)]));
            assert!(!reg.get(KEY).unwrap().prot_none);
            assert_eq!(reg.owner(B), None);
        }
    }

    #[test]
    fn failed_restore_keeps_the_tile_trapped() {
        let (mut reg, mut host) = readable();
        host.fail_switch_to_none = true;
        host.fail_switch_to_read = true;
        reg.add_alias(KEY, B);
        assert!(arm_aliases(&mut reg, &[(KEY, B, true)], &host).is_empty());
        assert!(reg.get(KEY).unwrap().prot_none);
        assert_eq!(reg.owner(B), None);
    }
}
