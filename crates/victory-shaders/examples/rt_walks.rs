//! Walk census (`docs/rt-plan.md` step 8): every program of the archive that
//! holds a BVH node test, with its count of node tests and of walk caps
//! (`v_cmp_gt_u32 vcc, 0xffff, vC`, the console walk's stop: one per inlined
//! walk in the families vodka tabled), and whether `victory_shader::rt_sites`
//! has its site table. Decode only, no translation: seconds for the archive.
//!
//! `cargo run -p victory-shaders --example rt_walks -- <shaders.rpf> [--all]`
//! (`--all` lists every program; default: the summary by effect and the
//! programs without a table, by walk count).
use std::collections::BTreeMap;

use rayon::prelude::*;
use victory_shader::{Container, FourCC, native_programs};
use victory_shaders::{names, sources::sources};

struct Row {
    hash: String,
    name: String,
    stage: String,
    tests: usize,
    caps: usize,
    tabled: Option<usize>,
}

fn census(code: &[u8]) -> (usize, usize) {
    let Ok(list) = victory_shader::gfx10::decode(code) else { return (0, 0) };
    let tests = list.iter().filter(|i| matches!(i.name(), Some("image_bvh_intersect_ray" | "image_bvh64_intersect_ray"))).count();
    let caps = list.iter().filter(|i| i.name() == Some("v_cmp_gt_u32") && i.words.get(1) == Some(&0xffff)).count();
    (tests, caps)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let path = std::path::PathBuf::from(a.first().expect("usage: rt_walks <shaders.rpf> [--all]"));
    let all = a.iter().any(|x| x == "--all");
    let cache = std::env::var("HOME").unwrap_or_default() + "/.cache/victory/cache/shader-names/shaders.names";
    let table = names::load(std::path::Path::new(&cache), &path).unwrap_or_default();
    let data = std::fs::read(&path).expect("archive");
    let mut rows: Vec<Row> = sources(&data)
        .par_iter()
        .flat_map_iter(|s| {
            let Some(bytes) = s.bytes() else { return Vec::new() };
            let hash = names::hash16(&bytes);
            let name = table.get(&hash).cloned().unwrap_or_default();
            let ours = u64::from_str_radix(&hash, 16).unwrap_or(0);
            let tabled = victory_shader::rt_sites::of(ours).map(|p| p.sites.len());
            let Some(progs) = Container::parse(&bytes).ok().and_then(|c| native_programs(c.part(FourCC::DXIL)?.data).ok())
            else {
                return Vec::new();
            };
            progs
                .iter()
                .filter_map(|p| {
                    let (tests, caps) = census(&p.code);
                    (tests > 0).then(|| Row {
                        hash: hash.clone(),
                        name: name.clone(),
                        stage: format!("{:?}", p.stage),
                        tests,
                        caps,
                        tabled,
                    })
                })
                .collect()
        })
        .collect();
    rows.sort_by(|x, y| y.caps.cmp(&x.caps).then(x.name.cmp(&y.name)));
    let mut by_effect: BTreeMap<String, (usize, usize, usize, usize)> = BTreeMap::new();
    for r in &rows {
        let e = by_effect.entry(names::prefix(&r.name).unwrap_or("(unnamed)").to_owned()).or_default();
        e.0 += 1;
        e.1 += r.caps;
        if let Some(n) = r.tabled {
            e.2 += 1;
            e.3 += n;
        }
    }
    println!("{:<40} {:>8} {:>6} {:>7} {:>6}", "effect", "programs", "caps", "tabled", "sites");
    for (effect, (n, caps, tabled, sites)) in &by_effect {
        println!("{effect:<40} {n:>8} {caps:>6} {tabled:>7} {sites:>6}");
    }
    let tabled: usize = rows.iter().filter(|r| r.tabled.is_some()).count();
    println!(
        "programs with a node test {}, node tests {}, caps {}, with a site table {tabled}",
        rows.len(),
        rows.iter().map(|r| r.tests).sum::<usize>(),
        rows.iter().map(|r| r.caps).sum::<usize>()
    );
    for r in rows.iter().filter(|r| all || r.tabled.is_none()) {
        let t = r.tabled.map_or("-".to_owned(), |n| format!("{n} sites"));
        println!("{} {:<4} tests {:>3} caps {:>3} table {:<9} {}", r.hash, r.stage, r.tests, r.caps, t, r.name);
    }
}
