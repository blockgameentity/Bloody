//! Shader parts of programs no load has bound yet (`victory translate --warm-parts <book>`, `scripts/warmd --parts S`).
//!
//! A scene nobody reached brings programs no book names. Which pipelines they will be in cannot be guessed (145,000
//! candidates gave one hit), but a pipeline-library part depends on its program alone, and so does a compute pipeline.
//! With the translation and the part in the caches, the first bind reads them and links; without them it translates (6 s).
//! The order is by family: a player meets siblings of what was bound before. What is left when the time is up waits for
//! the next pass ([`index`]). Nothing here is in a book, so the boot prefetch and a load's memory do not grow.

use std::collections::{HashMap, HashSet};

use super::hot_pipelines::{Entry, split_quad};

mod build;
mod disk;
mod index;

pub use build::{Report, budget_s, run};
pub use index::{FILE, SUMMARY};

/// The groups in the order they are prepared, as the report names them.
pub const GROUPS: [&str; 3] = ["ptfx", "siblings of bound programs", "families never bound"];

/// How the programs of one family were bound so far: which parts their siblings will be asked for.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Bound {
    /// Beside a pixel program, so its pre-rasterization part is linked.
    pub paired: bool,
    /// As the only stage: made whole, no part of it is ever asked for.
    pub single: bool,
    pub plain: bool,
    pub dual: bool,
    /// `(elements, topology)` of the vertex programs, at most [`LAYOUTS`].
    pub layouts: Vec<(Vec<(u32, u32, u32)>, u32)>,
}

const LAYOUTS: usize = 3;

/// One program to prepare.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Job {
    pub hash: String,
    /// In [`GROUPS`].
    pub group: usize,
    pub bound: Bound,
}

/// The families of the book's programs, by short name.
fn families(book: &[Entry], names: &HashMap<String, String>) -> HashMap<String, Bound> {
    let mut out: HashMap<String, Bound> = HashMap::new();
    let family = |hash: &str| names.get(split_quad(hash).0).map(|n| victory_shaders::names::short(n).to_owned());
    for entry in book {
        match entry {
            Entry::Compute { hash } => {
                if let Some(f) = family(hash) {
                    out.entry(f).or_default();
                }
            }
            Entry::Graphics { topology, elements, shaders, dual, .. } => {
                for (stage, hash) in shaders {
                    let Some(f) = family(hash) else { continue };
                    let b = out.entry(f).or_default();
                    if stage == "pixel" {
                        *(if *dual { &mut b.dual } else { &mut b.plain }) = true;
                        continue;
                    }
                    *(if shaders.len() == 1 { &mut b.single } else { &mut b.paired }) = true;
                    let layout = (elements.clone(), *topology);
                    if stage == "vertex" && b.layouts.len() < LAYOUTS && !b.layouts.contains(&layout) {
                        b.layouts.push(layout);
                    }
                }
            }
        }
    }
    out
}

/// How many loads gave each family a program no earlier load had bound. `runs`: the hashes each load bound, oldest first;
/// everything is new to the first one, so it counts for nothing.
pub fn gains(runs: &[HashSet<String>], names: &HashMap<String, String>) -> HashMap<String, u32> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut out = HashMap::new();
    for (i, run) in runs.iter().enumerate() {
        let new = run.iter().filter(|h| seen.insert(h)).filter_map(|h| names.get(h));
        let grew: HashSet<&str> = new.map(|n| victory_shaders::names::short(n)).collect();
        if i > 0 {
            for f in grew {
                *out.entry(f.to_owned()).or_default() += 1;
            }
        }
    }
    out
}

/// Every named program no load bound: `ptfx_PS*`, the rest of ptfx, then the siblings of bound programs, then the families no
/// load touched. `skip` answers for names a run never binds (ray tracing off).
///
/// Siblings go by the gains of their family for each program it has left: that is the chance that one of them is the next
/// new one. On the 209 recorded loads (seven cuts, the 20 loads after each) the first 2,000 programs held 111 of 460 new
/// ones this way, 79 by gains alone; the first 500 were even (33 and 35).
pub fn plan(names: &HashMap<String, String>, book: &[Entry], gains: &HashMap<String, u32>, skip: impl Fn(&str) -> bool) -> Vec<Job> {
    let families = families(book, names);
    let effects = |f: &str| f.starts_with("ptfx_PS");
    // The particle programs differ by a suffix for each option, so nearly each is a family of its own: asked for as any was.
    let ptfx = families.iter().filter(|(f, _)| effects(f)).fold(Bound::default(), |mut all, (_, b)| {
        all.plain |= b.plain;
        all.dual |= b.dual;
        all
    });
    let bound: HashSet<&str> = book.iter().flat_map(Entry::hashes).map(|h| split_quad(h).0).collect();
    let mut left: HashMap<&str, Vec<&String>> = HashMap::new();
    for (hash, name) in names {
        let family = victory_shaders::names::short(name);
        if !bound.contains(hash.as_str()) && !family.contains("ImGui") && !family.contains("BANK_ONLY") && !skip(family) {
            left.entry(family).or_default().push(hash);
        }
    }
    let mut order: Vec<_> = left
        .into_iter()
        .map(|(family, mut hashes)| {
            hashes.sort();
            let group = match family {
                f if f.starts_with("ptfx") => 0,
                f if families.contains_key(f) => 1,
                _ => 2,
            };
            // Per million, so that the order needs no floating point. Half a gain for a family that had none.
            let chance = (2 * u64::from(gains.get(family).copied().unwrap_or(0)) + 1) * 1_000_000 / (hashes.len() as u64 + 1);
            ((group, !effects(family), std::cmp::Reverse(chance), family), hashes)
        })
        .collect();
    order.sort();
    let mut jobs = Vec::new();
    for ((group, _, _, family), hashes) in order {
        let bound = if effects(family) { ptfx.clone() } else { families.get(family).cloned().unwrap_or_default() };
        jobs.extend(hashes.into_iter().map(|h| Job { hash: h.clone(), group, bound: bound.clone() }));
    }
    jobs
}

/// What to make of a translated program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Make {
    /// Vertex layouts and topologies, one part each.
    Vertex(Vec<(Vec<(u32, u32, u32)>, u32)>),
    Mesh,
    /// Plain, dual-source.
    Pixel(bool, bool),
    Compute,
    /// The translation is all a bind can use.
    Nothing,
}

/// `model` is the execution model of the module's entry point.
pub(crate) fn make_of(model: Option<u32>, bound: &Bound) -> Make {
    let whole = bound.single && !bound.paired;
    match model {
        Some(0 | 5365) if whole => Make::Nothing,
        Some(0) if bound.layouts.is_empty() => Make::Vertex(vec![(Vec::new(), super::topology::DEFAULT)]),
        Some(0) => Make::Vertex(bound.layouts.clone()),
        Some(5365) => Make::Mesh,
        Some(4) => Make::Pixel(bound.plain || !bound.dual, bound.dual),
        Some(5) => Make::Compute,
        _ => Make::Nothing,
    }
}

#[cfg(test)]
mod tests;
