//! `victory_shader::rt_tables` against the title's own code: each tabled program's sites must
//! be proven on our decode, and moving one offset must refuse the program.
//!
//! `VICTORY_RPF=<shaders.rpf> cargo nextest run -p victory-shaders --test rt_tables --run-ignored only --no-capture`

use victory_shader::native::native_programs;
use victory_shader::rt_tables::{self, Ends, Entry, HitRead, Meaning, Site, Tmin, flags};
use victory_shader::{Container, FourCC};
use victory_shaders::sources::sources;

#[test]
#[ignore = "reads the title's shaders.rpf (VICTORY_RPF)"]
fn every_tabled_program_is_proven_and_a_wrong_table_is_not() {
    let archive = std::env::var("VICTORY_RPF").expect("VICTORY_RPF");
    let data = std::fs::read(&archive).expect("archive");
    let mut seen = std::collections::BTreeSet::new();
    let mut proven = 0;
    let mut swaps = 0;
    let mut report = Vec::new();
    for src in sources(&data) {
        let Some(bytes) = src.bytes() else { continue };
        let ours = u64::from_str_radix(&victory_shaders::names::hash16(&bytes), 16).expect("hex");
        let Some(&entry) = all().find(|e| e.ours == ours) else { continue };
        if !seen.insert(ours) {
            continue;
        }
        let container = Container::parse(&bytes).expect("container");
        let dxil = container.part(FourCC::DXIL).expect("DXIL part");
        let programs = native_programs(dxil.data).expect("native programs");
        let p = programs.first().expect("one program");
        let ir = victory_shader::ir::build(&p.code, p.wave64, p.vgprs).expect("IR");
        // RT_DUMP=<hash>:<from>:<to> prints that program's instructions in the range.
        if let Ok(want) = std::env::var("RT_DUMP") {
            for part in want.split(',') {
                let f: Vec<&str> = part.split(':').collect();
                let hex = |s: &str| usize::from_str_radix(s.trim_start_matches("0x"), 16).expect("hex");
                if f.len() == 3 && u64::from_str_radix(f[0], 16) == Ok(ours) {
                    let raw = victory_shader::gfx10::decode(&p.code).expect("decode");
                    for i in raw.iter().filter(|i| (hex(f[1])..hex(f[2])).contains(&i.offset)) {
                        println!("dump {ours:016x} {:#x} {} {:?}", i.offset, i.name().unwrap_or("?"), i.fields(p.wave64));
                    }
                }
            }
        }
        match rt_tables::check(entry, &ir) {
            Ok(()) => {
                proven += 1;
                let class = if entry.sites.iter().all(|s| s.ends == Ends::Proven) { "proven " } else { "approx " };
                report.push(format!("{class} {:016x} {} sites  {}", ours, entry.sites.len(), entry.name));
                wrong_tables_are_refused(entry, &ir);
                swaps += swapped_meanings_are_refused(entry, &ir);
                // The approximate class is never among the walks of a proven program.
                let approximate = rt_tables::approximate_table().iter().any(|e| e.ours == ours);
                assert_eq!(rt_tables::walks(ours, &ir).is_none(), approximate, "{}", entry.name);
                assert_eq!(rt_tables::approximate_walks(ours, &ir).is_some(), approximate, "{}", entry.name);
                let walks = if approximate { rt_tables::approximate_walks(ours, &ir) } else { rt_tables::walks(ours, &ir) };
                let walks = walks.expect("walks of a checked program");
                assert_eq!(walks.len(), entry.sites.len(), "{}", entry.name);
                for w in walks {
                    println!(
                        "walk {ours:016x} E {:#x} view s{}+{:#x} mask {:#x} flags {:#x} {:?}",
                        w.entry, w.view_base, w.view_offset, w.mask, w.flags, w.tmin
                    );
                }
            }
            Err(why) => report.push(format!("refused {ours:016x} {}: {why}", entry.name)),
        }
    }
    report.sort();
    println!("{}\n{proven} of {} checked, {swaps} swapped meanings refused", report.join("\n"), all().count());
    assert_eq!(seen.len(), all().count(), "programs of the table not in the archive");
}

fn all() -> impl Iterator<Item = &'static &'static Entry> {
    rt_tables::table().iter().chain(rt_tables::approximate_table())
}

fn copy(s: &Site) -> Site {
    Site {
        entry: s.entry,
        exit: s.exit,
        test: s.test,
        bottom: s.bottom,
        ray: s.ray,
        view: s.view,
        roots: s.roots,
        flags: s.flags,
        mask: s.mask,
        mask_reg: s.mask_reg,
        tmin: s.tmin,
        outputs: s.outputs,
        loads: s.loads,
        body: s.body.clone(),
        pair: s.pair,
        ends: s.ends,
        limits: s.limits,
    }
}

/// Each mutation of the first site refuses the program.
fn wrong_tables_are_refused(entry: &Entry, ir: &victory_shader::ir::Program) {
    let site = &entry.sites[0];
    let mut wrong = Vec::new();
    let mut s = copy(site);
    s.entry += 4;
    wrong.push(("E moved", s));
    let mut s = copy(site);
    s.ray[0] ^= 1;
    wrong.push(("another ray register", s));
    let mut s = copy(site);
    s.outputs = &[];
    wrong.push(("no outputs", s));
    let mut s = copy(site);
    s.mask ^= 1;
    wrong.push(("another instance mask", s));
    let mut s = copy(site);
    s.flags ^= flags::CULL_BACK_FACING_TRIANGLES;
    wrong.push(("other culling", s));
    let mut s = copy(site);
    s.tmin = Tmin::Const(1.0);
    wrong.push(("another t min", s));
    for (what, s) in wrong {
        let sites: &'static [Site] = Box::leak(Box::new([s]));
        let bad = Entry { ours: entry.ours, theirs: entry.theirs, name: entry.name, sites };
        assert!(rt_tables::check(&bad, ir).is_err(), "{}: accepted with {what}", entry.name);
    }
    // The ray flags the code has to show, of every site.
    for k in 0..entry.sites.len() {
        let site = &entry.sites[k];
        let mut wrong = Vec::new();
        let mut s = copy(site);
        s.flags ^= flags::ACCEPT_FIRST_HIT_AND_END_SEARCH;
        wrong.push(("accept-first-hit flipped", s));
        let mut s = copy(site);
        s.flags ^= flags::FORCE_OPAQUE;
        wrong.push(("force-opaque flipped", s));
        let mut s = copy(site);
        s.limits = &[];
        if !site.limits.is_empty() {
            wrong.push(("its limits left out", s));
        }
        // An end of one class is not taken for the other.
        let mut s = copy(site);
        s.ends = match site.ends {
            Ends::Proven => Ends::Approximate(HitRead::HitOrMiss),
            Ends::Approximate(_) => Ends::Proven,
        };
        wrong.push(("the other end class", s));
        if let Ends::Approximate(reads) = site.ends {
            let mut s = copy(site);
            s.ends = Ends::Approximate(match reads {
                HitRead::HitOrMiss => HitRead::InstanceRecord,
                HitRead::InstanceRecord => HitRead::HitOrMiss,
            });
            wrong.push(("another reading of the hit", s));
        }
        if site.body.is_some() {
            let mut s = copy(site);
            s.body = None;
            s.flags = s.flags & !flags::FORCE_NON_OPAQUE | flags::FORCE_OPAQUE;
            wrong.push(("its candidate body left out", s));
        }
        // What a commit of the console's accept-first-hit reaches, the check of a
        // closest-hit walk has to see.
        if site.flags & flags::ACCEPT_FIRST_HIT_AND_END_SEARCH != 0 {
            let mut s = copy(site);
            s.flags &= !flags::ACCEPT_FIRST_HIT_AND_END_SEARCH;
            let sites: Vec<Site> = entry.sites.iter().enumerate().map(|(i, o)| copy(if i == k { &s } else { o })).collect();
            let bad = Entry { ours: entry.ours, theirs: entry.theirs, name: entry.name, sites: Box::leak(sites.into_boxed_slice()) };
            let why = rt_tables::check(&bad, ir).expect_err("accept-first-hit left out");
            println!("closest    {} site {k}: {why}", entry.name);
            assert!(why.contains("accept first hit: unknown"), "{}: {why}", entry.name);
        }
        for (what, s) in wrong {
            let sites: Vec<Site> = entry.sites.iter().map(copy).enumerate().map(|(i, o)| if i == k { copy(&s) } else { o }).collect();
            let bad = Entry { ours: entry.ours, theirs: entry.theirs, name: entry.name, sites: Box::leak(sites.into_boxed_slice()) };
            assert!(rt_tables::check(&bad, ir).is_err(), "{} site {k}: accepted with {what}", entry.name);
        }
    }
}

/// `list` with the meanings of its entries `a` and `b` exchanged.
fn swapped(list: &[(u8, Meaning)], a: usize, b: usize) -> &'static [(u8, Meaning)] {
    let mut list = list.to_vec();
    (list[a].1, list[b].1) = (list[b].1, list[a].1);
    Box::leak(list.into_boxed_slice())
}

/// Any two outputs, or candidate registers, of any site with their meanings exchanged refuse
/// the program. How many were tried.
fn swapped_meanings_are_refused(entry: &Entry, ir: &victory_shader::ir::Program) -> usize {
    let mut tried = 0;
    for (k, site) in entry.sites.iter().enumerate() {
        let candidates = site.body.as_ref().map_or(&[][..], |b| b.candidates);
        for (list, of_body) in [(site.outputs, false), (candidates, true)] {
            for (a, b) in (0..list.len()).flat_map(|a| (a + 1..list.len()).map(move |b| (a, b))) {
                if list[a].1 == list[b].1 {
                    continue;
                }
                let mut s = copy(site);
                match (of_body, &mut s.body) {
                    (true, Some(body)) => body.candidates = swapped(list, a, b),
                    _ => s.outputs = swapped(list, a, b),
                }
                let sites: Vec<Site> = entry.sites.iter().enumerate().map(|(i, o)| copy(if i == k { &s } else { o })).collect();
                let bad = Entry { ours: entry.ours, theirs: entry.theirs, name: entry.name, sites: Box::leak(sites.into_boxed_slice()) };
                let Err(why) = rt_tables::check(&bad, ir) else {
                    panic!("{} site {k}: accepted with v{} and v{} exchanged", entry.name, list[a].0, list[b].0)
                };
                // (an earlier check may see it first; what the meaning check never saw is
                // printed)
                if !why.contains("meanings:") {
                    println!("other      {} site {k} v{}/v{}: {why}", entry.name, list[a].0, list[b].0);
                }
                tried += 1;
            }
        }
    }
    tried
}
