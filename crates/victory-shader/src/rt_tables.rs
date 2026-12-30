//! Walk sites of the ray-tracing programs outside the shadow family of [`crate::rt_sites`]:
//! walks with candidate bodies, field loads through the committed node pointers and pairs.
//!
//! The data and most checks are ported from vodka (<https://github.com/skuza-oss/vodka>,
//! GPL-3.0 like this project; `crates/larp-shader/src/emit/sites*` at e71f45a). Our
//! containers are byte-identical to theirs, so the console offsets apply to our decode.
//!
//! Nothing lowers these sites yet; [`walks`] is what a lowering would take. [`proven`] is the only way to get an entry for a
//! program, and it answers only when every check holds on the code, so a program with one
//! unproven site keeps all its walks.

mod body;
pub(crate) mod body_pre;
mod data;
mod derive;
mod entry_values;
mod exits;
mod first_lane;
mod flow;
mod goes_on;
mod inverse;
mod lanes;
mod limits;
mod lowering;
mod meanings;
mod ray_value;
mod sentinel;
mod stop;
mod types;
mod view;
mod walk;

pub use limits::Limit;
pub use lowering::{Walk, approximate_walks, walks};
pub use types::{Body, Commit, Ends, Field, HitRead, Meaning, Site, Tmin};

use crate::ir::Program;

/// D3D12 ray flags a site names.
pub mod flags {
    pub const FORCE_OPAQUE: u32 = 0x1;
    pub const FORCE_NON_OPAQUE: u32 = 0x2;
    pub const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x4;
    pub const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
    pub const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
}

/// One program's sites.
#[derive(Debug)]
pub struct Entry {
    /// `victory_shaders::names::hash16`.
    pub ours: u64,
    /// vodka's hash of the same container.
    pub theirs: u64,
    pub name: &'static str,
    pub sites: &'static [Site],
}

/// Every tabled program whose sites all end as proven ([`Ends::Proven`]), checked or not.
pub fn table() -> &'static [&'static Entry] {
    data::TABLE
}

/// Every tabled program with an [`Ends::Approximate`] site.
pub fn approximate_table() -> &'static [&'static Entry] {
    data::APPROXIMATE
}

/// The checks of one site, without those of the program as a whole: for transcribing a
/// table walk by walk. Never a reason to take a program.
#[doc(hidden)]
pub fn check_one(entry: &Entry, k: usize, p: &Program) -> Result<(), String> {
    check_site(entry, k, p).map(|_| ())
}

fn check_site<'a>(entry: &'a Entry, k: usize, p: &Program) -> Result<flow::Cut<'a>, String> {
    let site = &entry.sites[k];
    let at = |why: String| format!("site {k} (E {:#x}): {why}", site.entry);
    let walk = walk::check_site(site, p).map_err(at)?;
    body::meanings_check(site).map_err(at)?;
    view::check(p, site.view, site.roots).map_err(at)?;
    let e = walk::block_at(p, site.entry).ok_or_else(|| at("no block at E".into()))?;
    ray_value::check(site, p, &walk, e).map_err(at)?;
    inverse::check(site, p, &walk, e, &ray_value::before(p, &walk, e)).map_err(at)?;
    if let Some(m) = site.pair
        && (m == k || entry.sites.get(m).is_none_or(|o| o.pair != Some(k)))
    {
        return Err(at("pair: the other site does not name this one".into()));
    }
    let body = match &site.body {
        Some(b) => Some(body::check_body(site, b, p, &walk).map_err(at)?),
        None => None,
    };
    let (e, x) = (walk::block_at(p, site.entry), walk::block_at(p, site.exit));
    let (Some(e), Some(x)) = (e, x) else { return Err(at("no block at E or X".into())) };
    meanings::check(site, p, &walk, x, body.as_ref().map(|b| b.c)).map_err(at)?;
    if !walk::exec_kept(p, &walk, e, x) {
        return Err(at("EXEC at X is not EXEC at E".into()));
    }
    let insts: Vec<_> = p
        .blocks
        .iter()
        .enumerate()
        .filter(|(b, _)| walk[*b])
        .flat_map(|(b, block)| block.insts.iter().enumerate().map(move |(i, x)| (b, i, x)))
        .filter(|(b, i, _)| !body.as_ref().is_some_and(|r: &body::Range| r.contains(*b, *i)))
        .map(|x| x.2)
        .collect();
    derive::check(site, p, &walk, &insts, body.as_ref()).map_err(at)?;
    let found = limits::found(p, &walk);
    if found != site.limits {
        return Err(at(format!("limits: the walk has {found:x?}")));
    }
    Ok(flow::Cut { site, walk, body })
}

/// Checks `entry` against the program as decoded.
pub fn check(entry: &Entry, p: &Program) -> Result<(), String> {
    let mut cuts = Vec::with_capacity(entry.sites.len());
    for k in 0..entry.sites.len() {
        cuts.push(check_site(entry, k, p)?);
    }
    for (a, first) in cuts.iter().enumerate() {
        for (b, second) in cuts.iter().enumerate().skip(a + 1) {
            if first.walk.iter().zip(&second.walk).any(|(x, y)| *x && *y) {
                return Err(format!("sites {a} and {b}: the walks overlap"));
            }
        }
    }
    // A walk left out would still run the console's, over a structure the host does not have.
    let tests = p.blocks.iter().enumerate().filter(|(b, _)| !cuts.iter().any(|c| c.walk[*b]));
    if let Some(i) = tests.flat_map(|(_, b)| &b.insts).find(|i| i.name().contains("intersect_ray")) {
        return Err(format!("the node test at {:#x} is in no listed walk", i.machine.offset));
    }
    flow::check(p, &cuts)
}

/// The entry for the program with our hash `ours`, only where [`check`] holds on `p` and
/// every site's end is proven.
pub fn proven(ours: u64, p: &Program) -> Option<&'static Entry> {
    let entry = data::TABLE.iter().copied().find(|e| e.ours == ours)?;
    let ends = entry.sites.iter().all(|s| s.ends == Ends::Proven);
    (ends && check(entry, p).is_ok()).then_some(entry)
}

/// The entry of the [`Ends::Approximate`] class for `ours`, where [`check`] holds on `p`.
/// Only for that class's own opt-in.
pub fn approximate(ours: u64, p: &Program) -> Option<&'static Entry> {
    let entry = data::APPROXIMATE.iter().copied().find(|e| e.ours == ours)?;
    check(entry, p).ok().map(|()| entry)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_program_is_tabled_once_and_not_by_the_shadow_table_too() {
        let mut seen = std::collections::BTreeSet::new();
        for e in table() {
            assert!(e.sites.iter().all(|s| s.ends == Ends::Proven), "{}", e.name);
        }
        for e in approximate_table() {
            assert!(e.sites.iter().any(|s| s.ends != Ends::Proven), "{}", e.name);
        }
        for e in table().iter().chain(approximate_table()) {
            assert!(seen.insert(e.ours), "{} twice", e.name);
            assert!(crate::rt_sites::of(e.ours).is_none(), "{} is a shadow program", e.name);
            for site in e.sites {
                assert!(site.entry < site.test && site.test < site.exit, "{}: {:#x}", e.name, site.entry);
            }
        }
    }
}

#[cfg(test)]
#[path = "rt_tables/goes_on_tests.rs"]
mod goes_on_tests;
#[cfg(test)]
#[path = "rt_tables/lane_tests.rs"]
mod lane_tests;
#[cfg(test)]
#[path = "rt_tables/exits_tests.rs"]
mod exits_tests;
#[cfg(test)]
#[path = "rt_tables/inverse_tests.rs"]
mod inverse_tests;
#[cfg(test)]
#[path = "rt_tables/meanings_tests.rs"]
mod meanings_tests;
#[cfg(test)]
#[path = "rt_tables/ray_value_tests.rs"]
mod ray_value_tests;
#[cfg(test)]
#[path = "rt_tables/stop_tests.rs"]
mod stop_tests;
