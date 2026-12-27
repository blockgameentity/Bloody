//! The pixel programs of a list against the console: `CONSOLE_LIST=<file of 16-digit hashes> cargo nextest run -p
//! victory-spirv-emit --lib pixel_census --no-capture`. Each runs as a whole wave of quads (`pixel_wave.rs`) for `CONSOLE_SEEDS`
//! seeds (default 3, from `ARCHDIFF_SEED`, 4). A line a program that differs, is not compared or proves nothing.
//! `PIXEL_SETTLED=<file>`: programs named there are left out, and every verdict is added, so a run can be cut and
//! resumed. `PIXEL_FOR=<s>` starts no program after that time. `CONSOLE_FIRST=1`: the first differing instruction.
//! `CENSUS_CODE`, `CONSOLE_PAUSE`: as `console_census`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::sync::Arc;

use parking_lot::Mutex;
use rayon::prelude::*;
use victory_game::sgd5;
use victory_shader::{Container, FourCC};
use victory_shader::native::{HwStage, NativeProgram, native_programs};
use victory_shader::psv::Psv;

use super::archive;
use super::fake::{FLOATS, SMALL};
use super::pixel_wave::{self, Outcome};

pub(super) struct Pixel {
    pub(super) name: String,
    pub(super) hash: String,
    pub(super) program: NativeProgram,
    pub(super) psv: Option<Arc<Psv>>,
}

/// The pixel programs of the archive whose hash is `wanted`.
pub(super) fn pixels(data: &[u8], wanted: &HashSet<String>) -> Vec<Pixel> {
    let records: Vec<_> = sgd5::records(data).collect();
    let load = |record: sgd5::Record<'_>| {
        let bytes = record.unpack()?;
        let hash = archive::hash16(&bytes);
        if !wanted.contains(&hash) {
            return None;
        }
        let c = Container::parse(&bytes).ok()?;
        let program = native_programs(c.part(FourCC::DXIL)?.data).ok()?.into_iter().find(|p| p.stage == HwStage::Ps)?;
        let psv = c.part(FourCC::PSV0).and_then(|p| Psv::parse(p.data).ok()).map(Arc::new);
        Some(Pixel { name: record.name.unwrap_or("?").to_owned(), hash, program, psv })
    };
    let mut out: Vec<Pixel> = records.into_par_iter().filter_map(load).collect();
    let mut seen = HashSet::new();
    out.retain(|p| seen.insert(p.hash.clone()));
    out
}

/// One seed: constants are floats, but for each second seed the mix of small integers and floats; small integers alone where
/// a loop counts to a float's bits.
pub(super) fn one(p: &Pixel, seed: u64) -> Result<Outcome, String> {
    super::wg_images::ON.set(true);
    super::strides::DECLARED.set(true);
    let run = |floats: bool, small: bool| {
        FLOATS.set(floats);
        SMALL.set(small);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pixel_wave::compare(&p.program, p.psv.as_ref(), seed, None)));
        r.unwrap_or_else(|p| Err(format!("panic: {}", super::run::panic_text(p))))
    };
    let first = run(seed % 2 == 0, false);
    match first {
        Err(why) if why.contains("does not stop") => run(false, true),
        r => r,
    }
}

/// The first prefix whose live registers differ, under the data `one` left set.
fn first(p: &Pixel, seed: u64) -> Option<String> {
    let mut program = p.program.clone();
    program.code = p.program.patched_code();
    if let victory_shader::native::StageIo::Ps { patches, .. } = &mut program.io {
        patches.clear();
    }
    let list = victory_shader::gfx10::decode(&program.code).ok()?;
    let cut = |k: usize| {
        let c = archive::end_after(&program, &list, k);
        let live = archive::read_after(&program, list[k].offset);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pixel_wave::compare(&c, p.psv.as_ref(), seed, Some(&live))));
        r.ok()?.ok().map(|o| o.differs).filter(|d| !d.is_empty())
    };
    let stride = number("ARCHDIFF_STRIDE", 16) as usize;
    let k = (0..list.len()).step_by(stride).chain([list.len() - 1]).find(|&k| cut(k).is_some())?;
    let k = (k.saturating_sub(stride - 1)..k).find(|&j| cut(j).is_some()).unwrap_or(k);
    let d = cut(k)?;
    Some(format!("{:#x} {} | {:?}", list[k].offset, list[k].text(program.wave64), &d[..d.len().min(3)]))
}

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[test]
fn pixel_census() {
    let (Some(data), Ok(list)) = (archive::open(), std::env::var("CONSOLE_LIST")) else { return };
    let started = std::time::Instant::now();
    // SAFETY: nextest runs each test in its own process, and no thread was started yet.
    unsafe {
        std::env::set_var("ARCHDIFF_NEAR", "1");
        std::env::set_var("ARCHDIFF_PS_OPEN", "1");
        // The coordinates and the instruction kind the program itself asks for; what the two switches change is the sampler's part.
        std::env::set_var("VICTORY_POINT_SNAP", "0");
        std::env::set_var("VICTORY_GATHER_LEVEL", "0");
    }
    let list = std::fs::read_to_string(list).expect("reads the list");
    let settled_at = std::env::var("PIXEL_SETTLED").ok();
    let settled = settled_at.as_ref().and_then(|f| std::fs::read_to_string(f).ok()).unwrap_or_default();
    let settled: HashSet<&str> = settled.lines().filter_map(|l| l.split_whitespace().next()).collect();
    let order: HashMap<&str, usize> = list.split_whitespace().enumerate().map(|(k, h)| (h, k)).collect();
    let wanted: HashSet<String> = order.keys().filter(|h| !settled.contains(*h)).map(|h| (*h).to_owned()).collect();
    let mut programs = pixels(&data, &wanted);
    drop(data);
    let sizes = std::env::var("CENSUS_CODE").unwrap_or_default();
    let (from, to) = sizes.split_once("..").unwrap_or(("", ""));
    let sizes = from.parse().unwrap_or(0)..to.parse().unwrap_or(usize::MAX);
    programs.retain(|p| sizes.contains(&p.program.code.len()));
    programs.sort_by_key(|p| order[p.hash.as_str()]);
    let seeds = number("ARCHDIFF_SEED", 4);
    let seeds = seeds..seeds + number("CONSOLE_SEEDS", 3);
    let limit = std::time::Duration::from_secs(number("PIXEL_FOR", u64::MAX));
    let pause = std::env::var("CONSOLE_PAUSE").ok();
    println!("{} pixel programs, {} settled before, seeds {seeds:?}, loaded in {:?}", programs.len(), settled.len(), started.elapsed());
    let log = settled_at.map(|f| Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(f).expect("the settled file")));
    let tally = Mutex::new(BTreeMap::<String, usize>::new());
    let next = std::sync::atomic::AtomicUsize::new(0);
    // In the list's order, one at a time a thread.
    rayon::broadcast(|_| {
        while let Some(p) = programs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            if started.elapsed() > limit || pause.as_ref().is_some_and(|p| std::path::Path::new(p).exists()) {
                *tally.lock().entry("not started".into()).or_default() += 1;
                continue;
            }
            let (mut said, mut sum, mut differs, mut skipped) = (String::new(), Outcome::default(), None, 0);
            for seed in seeds.clone() {
                match one(p, seed) {
                    Ok(o) => {
                        (sum.pixels, sum.discarded, sum.channels) = (sum.pixels + o.pixels, sum.discarded + o.discarded, sum.channels + o.channels);
                        (sum.unknown, sum.soft, sum.distinct) = (sum.unknown + o.unknown, sum.soft + o.soft, sum.distinct.max(o.distinct));
                        (sum.stores, sum.vertex_reads) = (sum.stores + o.stores, sum.vertex_reads + o.vertex_reads);
                        if !o.differs.is_empty() {
                            if differs.is_none() && std::env::var_os("CONSOLE_FIRST").is_some() {
                                said += &format!("\n    first: {}", first(p, seed).unwrap_or("no prefix differs".into()));
                            }
                            differs.get_or_insert(seed);
                            said += &format!("\n    seed {seed}: {} classes", o.differs.len());
                            for (class, detail) in o.differs.iter().take(8) {
                                said += &format!("\n      {class} {}", detail.chars().take(160).collect::<String>());
                            }
                        }
                    }
                    Err(why) => {
                        skipped += 1;
                        said += &format!("\n    seed {seed} SKIP {why}");
                    }
                }
            }
            let kind = if differs.is_some() {
                "differs"
            } else if skipped == seeds.end - seeds.start {
                "not-compared"
            } else if sum.pixels == 0 && sum.stores == 0 {
                "reaches-no-export"
            } else if sum.channels == 0 && sum.stores == 0 {
                "exports-nothing"
            } else if sum.channels > 0 && sum.distinct < 2 {
                "flat"
            } else {
                "match"
            };
            *tally.lock().entry(kind.into()).or_default() += 1;
            let line = format!(
                "{} {kind} {} {}B px={} kill={} ch={} unk={} soft={} distinct={} stores={} corner={} skipped={skipped}",
                p.hash, p.name, p.program.code.len(), sum.pixels, sum.discarded, sum.channels, sum.unknown, sum.soft, sum.distinct, sum.stores, sum.vertex_reads
            );
            if kind != "match" {
                println!("{line}{said}");
            }
            if let Some(log) = &log {
                writeln!(log.lock(), "{line}").expect("the settled file");
            }
        }
    });
    println!("pixel census: {:?} in {:?}", tally.lock(), started.elapsed());
}
