//! `VICTORY_PLACEMENT_KERNELS=<hash prefix,...>`: which view of a named kernel is host memory, and why.
//!
//! The `placement.*` counters sum every dispatch of a census frame; they cannot say that `fa264909`'s UAV
//! is the one view over PCIe. For the named compute programs each census-frame dispatch logs, once per
//! distinct view and class, `placement-kernel|` lines: the view's address, length, offset inside its 64 KiB
//! page, access, class (`tile`, `pool`, `host.<why>`), the first page that keeps it off the tiles and what
//! the *other views of the same dispatch* share that page (a 3 KB UAV beside a CPU-written constants
//! buffer is a page the CPU keeps cooling). Cost: nothing while the variable is unset.

use std::collections::HashMap;
use std::sync::{LazyLock, OnceLock};

use parking_lot::Mutex;
use victory_devmem::GRANULE;

use crate::placement::{Access, Class};

fn kernels() -> &'static [String] {
    static V: OnceLock<Vec<String>> = OnceLock::new();
    V.get_or_init(|| parse(std::env::var("VICTORY_PLACEMENT_KERNELS").ok().as_deref()))
}

fn parse(v: Option<&str>) -> Vec<String> {
    v.map(|s| s.split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect()).unwrap_or_default()
}

/// A view of the dispatch: `(access, start, len)`.
pub(crate) type View = (Access, u64, u64);

/// The other views that have a byte in a 64 KiB page `[start, start + len)` touches.
pub(crate) fn page_mates(views: &[View], at: usize) -> Vec<View> {
    let (_, start, len) = views[at];
    let (lo, hi) = (start / GRANULE, start.saturating_add(len.max(1) - 1) / GRANULE);
    views
        .iter()
        .enumerate()
        .filter(|&(i, &(_, s, l))| i != at && s / GRANULE <= hi && s.saturating_add(l.max(1) - 1) / GRANULE >= lo)
        .map(|(_, &v)| v)
        .collect()
}

static SAID: LazyLock<Mutex<HashMap<(String, u64, u64, bool), (String, u64)>>> = LazyLock::new(Default::default);

/// A compute dispatch of `list` on a census frame resolved these views.
pub(crate) fn on_dispatch(list: usize, writes: &[(u64, u64)], reads: &[(u64, u64)], mut classify: impl FnMut(u64, u64) -> Class) {
    let filter = kernels();
    if filter.is_empty() {
        return;
    }
    let Some((hash, label, _)) = crate::indirect_audit::current_compute_shader(list) else { return };
    if !filter.iter().any(|p| hash.starts_with(p.as_str())) {
        return;
    }
    let mut views: Vec<View> = writes.iter().map(|&(a, n)| (Access::Write, a, n)).collect();
    views.extend(reads.iter().map(|&(a, n)| (Access::Read, a, n)));
    views.retain(|&(_, a, n)| a >= 0x10000 && n != 0);
    for i in 0..views.len() {
        let (access, a, n) = views[i];
        let class = classify(a, n);
        let cell = match class {
            Class::Tile => "tile".to_owned(),
            Class::Pool => "pool".to_owned(),
            Class::Host(w) => format!("host.{}", w.slug()),
        };
        let key = (hash.clone(), a, n, access == Access::Write);
        {
            let mut said = SAID.lock();
            if said.len() > 4096 {
                said.clear();
            }
            let e = said.entry(key).or_insert_with(|| (String::new(), 0));
            e.1 += 1;
            if e.0 == cell {
                continue;
            }
            e.0 = cell.clone();
        }
        let host = matches!(class, Class::Host(_));
        let (reason, page) = if host { crate::phys::vram_tiles::uncovered_reason_at(a, n) } else { ("-", 0) };
        let mates: Vec<String> = page_mates(&views, i)
            .iter()
            .map(|&(x, s, l)| format!("{}:{s:#x}+{l}", if x == Access::Write { "W" } else { "R" }))
            .collect();
        tracing::info!(
            "placement-kernel|{hash}|{label}|{}|{a:#x}+{n}|page_off={:#x}|{cell}|first_blocking_page={page:#x} reason={reason}|page_mates=[{}]",
            if access == Access::Write { "W" } else { "R" },
            a % GRANULE,
            mates.join(" ")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_filter_is_a_comma_list_of_lowercase_prefixes() {
        assert_eq!(parse(Some("FA264909, eed314ce,,")), vec!["fa264909", "eed314ce"]);
        assert!(parse(None).is_empty());
        assert!(parse(Some("")).is_empty());
    }

    #[test]
    fn page_mates_are_the_other_views_sharing_a_64k_page() {
        let g = GRANULE;
        // A 3 KB UAV and a 6 KB SRV and a 544 B constants view in one page; a 6 MB SRV elsewhere.
        let views: Vec<View> = vec![
            (Access::Write, 7 * g + 0xf150, 3072),
            (Access::Read, 7 * g + 0xc150, 6144),
            (Access::Read, 7 * g + 0xfd70, 544),
            (Access::Read, 40 * g, 6 << 20),
        ];
        assert_eq!(page_mates(&views, 0), vec![views[1], views[2]]);
        assert_eq!(page_mates(&views, 3), vec![]);
        // A view that ends exactly at the page's end does not reach the next page.
        let views = vec![(Access::Write, 3 * g, g), (Access::Read, 4 * g, 4)];
        assert!(page_mates(&views, 0).is_empty());
        let views = vec![(Access::Write, 3 * g + 1, g), (Access::Read, 4 * g, 4)];
        assert_eq!(page_mates(&views, 0).len(), 1);
    }
}
