//! Aliased pages: one VRAM copy, every view published to it.
//!
//! The title maps the same physical pages under several addresses (the alias pool of render targets
//! and pass-lifetime buffers is built that way: `XMemVirtualAlloc` protection `0x2404`, attributes
//! `0x23`). Today's host import is keyed by the backing (`phys` chunk imports), so every view of a
//! page reaches the same device bytes. A promotion that published only the planned address left the
//! other views on the host import: a shader writing through one view and reading through another saw
//! two different memories. So a promoted granule publishes its slot under **every** view, the alias
//! granules are remembered (`alias_of`), never promoted on their own, and a fault on any of them
//! brings the primary home (which retracts every view).

use std::collections::BTreeMap;

use crate::GRANULE;
use crate::arena::Slot;

use super::{Executor, Host};

/// The granule-aligned starts of the views a single-granule [`Host::views`] answer names.
pub(crate) fn starts_of(views: &[(u64, u64)]) -> Vec<u64> {
    let mut out: Vec<u64> = views
        .iter()
        .flat_map(|&(a, l)| (a / GRANULE * GRANULE..a + l).step_by(GRANULE as usize))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Granule starts merged into ranges (for one `protect_none` call).
pub(crate) fn merge(starts: impl IntoIterator<Item = u64>) -> Vec<(u64, u64)> {
    let mut all: Vec<u64> = starts.into_iter().collect();
    all.sort_unstable();
    if crate::dirty::blood_dirty_fold_on() && !all.is_empty() {
        let mut out = vec![[0u64; 2]; all.len()];
        if let Some(n) = victory_blood::dirty_fold::merge(&all, &mut out) {
            out.truncate(n);
            return out.into_iter().map(|[a, l]| (a, l)).collect();
        }
    }
    all.dedup();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for a in all {
        match out.last_mut() {
            Some((s, l)) if *s + *l == a => *l += GRANULE,
            _ => out.push((a, GRANULE)),
        }
    }
    out
}

/// The import windows the aliases of a run need: `(alias address, length, offset into the run's slot)`.
/// `starts[i]` are the view starts of granule `va + i * GRANULE` (the granule itself included);
/// consecutive aliases of consecutive granules are one window.
pub(crate) fn alias_windows(va: u64, starts: &[Vec<u64>]) -> Vec<(u64, u64, u64)> {
    let mut pairs: Vec<(u64, u64)> = Vec::new();
    for (i, list) in starts.iter().enumerate() {
        let g = va + i as u64 * GRANULE;
        pairs.extend(list.iter().filter(|&&a| a != g).map(|&a| (a, i as u64 * GRANULE)));
    }
    pairs.sort_unstable();
    let mut out: Vec<(u64, u64, u64)> = Vec::new();
    for (a, off) in pairs {
        match out.last_mut() {
            Some((s, l, o)) if *s + *l == a && *o + *l == off => *l += GRANULE,
            _ => out.push((a, GRANULE, off)),
        }
    }
    out
}

/// Why a run with aliases cannot be promoted as one piece: an alias lies inside the run itself (two
/// granules of the run show one page: two copies), or is already served from VRAM or being moved.
pub(crate) fn conflict(va: u64, end: u64, starts: &[Vec<u64>], busy: &dyn Fn(u64) -> bool) -> bool {
    starts.iter().enumerate().any(|(i, list)| {
        let g = va + i as u64 * GRANULE;
        list.iter().any(|&a| a != g && ((va..end).contains(&a) || busy(a / GRANULE)))
    })
}

impl<H: Host> Executor<H> {
    /// The granule `g` stands for: its primary when `g` is an alias of a promoted granule.
    pub(crate) fn primary(&self, g: u64) -> u64 {
        self.alias_of.get(&g).copied().unwrap_or(g)
    }

    /// Per granule of `va..end`: the start of every view that shows it.
    pub(crate) fn run_views(&self, va: u64, end: u64) -> Vec<Vec<u64>> {
        (va..end).step_by(GRANULE as usize).map(|g| {
            let mut s = starts_of(&self.host.views(g, GRANULE));
            if !s.contains(&g) {
                s.push(g);
                s.sort_unstable();
            }
            s
        }).collect()
    }

    /// Publishes `slot` under every alias of the run and remembers them.
    pub(crate) fn publish_aliases(&mut self, va: u64, starts: &[Vec<u64>], slot: Slot) {
        for (a, l, off) in alias_windows(va, starts) {
            self.host.publish(a, l, Slot { heap: slot.heap, offset: slot.offset + off });
            for k in 0..l / GRANULE {
                self.alias_of.insert(a / GRANULE + k, (va + off) / GRANULE + k);
            }
            self.stats.alias_windows += 1;
            self.stats.alias_granules += l / GRANULE;
        }
    }

    /// The granule `g` (a primary) goes home: forget its aliases.
    pub(crate) fn forget_aliases(&mut self, g: u64, views: &[(u64, u64)]) {
        for &(a, l) in views {
            for n in a / GRANULE..(a + l) / GRANULE {
                if n != g && self.alias_of.get(&n) == Some(&g) {
                    self.alias_of.remove(&n);
                }
            }
        }
    }

    /// Alias granule -> primary granule, for tests and counters.
    pub fn aliases(&self) -> &BTreeMap<u64, u64> {
        &self.alias_of
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = GRANULE;

    #[test]
    fn starts_split_merged_views_into_granules() {
        assert_eq!(starts_of(&[(10 * G, 2 * G), (3 * G, G)]), vec![3 * G, 10 * G, 11 * G]);
        assert_eq!(merge([5 * G, 3 * G, 4 * G, 9 * G]), vec![(3 * G, 3 * G), (9 * G, G)]);
        assert_eq!(
            merge([0, G, 2 * G, 3 * G, 4 * G, 5 * G, 5 * G, 9 * G, 10 * G, 20 * G]),
            vec![(0, 6 * G), (9 * G, 2 * G), (20 * G, G)]
        );
    }

    #[test]
    fn consecutive_aliases_become_one_window_and_scattered_ones_do_not() {
        // Run of 3 granules at 100G. Granules 0 and 1 alias 500G and 501G (in order: one window);
        // granule 2 aliases 900G (its own window); granule 1 also aliases 700G.
        let va = 100 * G;
        let starts = vec![vec![va, 500 * G], vec![va + G, 501 * G, 700 * G], vec![va + 2 * G, 900 * G]];
        assert_eq!(alias_windows(va, &starts), vec![(500 * G, 2 * G, 0), (700 * G, G, G), (900 * G, G, 2 * G)]);
    }

    #[test]
    fn reversed_aliases_are_not_merged_into_a_wrong_window() {
        // Granule 0 shows at 501G, granule 1 at 500G: adjacent aliases, but the slot offsets run backwards.
        let va = 100 * G;
        let starts = vec![vec![va, 501 * G], vec![va + G, 500 * G]];
        assert_eq!(alias_windows(va, &starts), vec![(500 * G, G, G), (501 * G, G, 0)]);
    }

    #[test]
    fn an_alias_inside_the_run_or_already_placed_is_a_conflict() {
        let va = 100 * G;
        let inside = vec![vec![va, va + G], vec![va + G]];
        assert!(conflict(va, va + 2 * G, &inside, &|_| false));
        let elsewhere = vec![vec![va, 300 * G]];
        assert!(!conflict(va, va + G, &elsewhere, &|_| false));
        assert!(conflict(va, va + G, &elsewhere, &|n| n == 300));
    }
}
