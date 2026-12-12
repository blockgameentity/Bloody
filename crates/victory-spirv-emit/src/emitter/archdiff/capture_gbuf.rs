//! Every draw of the passes that render into one image, by pipeline, with the indirect arguments
//! as kept at submission and as the captured memory holds them (the GPU culling chain's output):
//! which programs of a G-buffer pass drew anything at all.
//!
//! `ARCHDIFF_CAPTURE=<frame.vcap> ARCHDIFF_TARGET=<image handle> [ARCHDIFF_LIST=<mesh hash prefix>]
//! cargo nextest run -p victory-spirv-emit capture_gbuf --run-ignored all --no-capture`.
//! Names come from the shader-names table (`ARCHDIFF_NAMES`, default `~/.cache/victory/cache/shader-names/shaders.names`).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;

use victory_vulkan::capture::model::memory_section;
use victory_vulkan::capture::{CmdRec, Meta, Opened};

/// `hash -> name` from a `shaders.names` file (`<hash16> <name>` lines after a header).
pub(super) fn names() -> HashMap<String, String> {
    let path = std::env::var("ARCHDIFF_NAMES")
        .unwrap_or_else(|_| format!("{}/.cache/victory/cache/shader-names/shaders.names", std::env::var("HOME").unwrap_or_default()));
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_once(' ').map(|(h, n)| (h.to_owned(), n.trim_end_matches("_Wrapped").to_owned())))
        .collect()
}

/// The device address of `(buffer, offset)` when a captured range covers it.
fn device_at(meta: &Meta, buffer: u64, offset: u64) -> Option<(u64, String, u64)> {
    meta.memory
        .iter()
        .find(|m| m.buffer == buffer && (m.buffer_offset..m.buffer_offset + m.len).contains(&offset))
        .map(|m| (m.device_address.unwrap_or(0) + offset - m.buffer_offset, memory_section(m.base), offset - m.buffer_offset))
}

#[derive(Default)]
struct Tally {
    direct: usize,
    indirect: usize,
    kept_nonzero: usize,
    after_nonzero: usize,
    unread: usize,
    groups: u64,
}

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE and ARCHDIFF_TARGET"]
fn capture_gbuf() {
    let (Ok(path), Ok(img)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_TARGET")) else { return };
    let want = format!("{:x}", u64::from_str_radix(img.trim_start_matches("0x"), 16).expect("hex"));
    let list = std::env::var("ARCHDIFF_LIST").ok();
    let names = names();
    let name = |h: &str| names.get(h).cloned().unwrap_or_default();
    let mut open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let meta = open.meta.clone();
    let mut blobs: HashMap<String, Vec<u8>> = HashMap::new();
    let mut tally: BTreeMap<String, Tally> = BTreeMap::new();
    for (si, sub) in open.submissions.clone().iter().enumerate() {
        let (mut inside, mut bound) = (false, None::<u64>);
        for (ci, c) in sub.iter().enumerate() {
            match c {
                CmdRec::BeginTarget { color, depth, .. } => inside = format!("{color:x?} {depth:x?}").contains(&want),
                CmdRec::EndRendering => inside = false,
                CmdRec::BindPipeline { compute: false, pipeline, .. } => bound = Some(*pipeline),
                _ => {}
            }
            if !inside {
                continue;
            }
            let p = meta.pipelines.iter().find(|p| Some(p.handle) == bound);
            let key = p.map_or("?".into(), |p| p.stages.iter().map(|s| format!("{}:{}({})", s.stage, s.hash, name(&s.hash))).collect::<Vec<_>>().join(" + "));
            let shown = list.as_ref().is_some_and(|l| p.is_some_and(|p| p.stages.iter().any(|s| s.hash.starts_with(l.as_str()))));
            match c {
                CmdRec::DrawMeshTasks { x, y, z } | CmdRec::Dispatch { x, y, z } => {
                    let t = tally.entry(key).or_default();
                    t.direct += 1;
                    t.groups += u64::from(*x) * u64::from(*y) * u64::from(*z);
                    if shown {
                        println!("  sub {si} #{ci} direct [{x}, {y}, {z}]");
                    }
                }
                CmdRec::DrawMeshTasksIndirect { buffer, offset, count } => {
                    let kept = meta.host_args.iter().find(|a| a.submission as usize == si && a.command as usize == ci).map(|a| {
                        a.bytes.chunks_exact(4).take(3).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<_>>()
                    });
                    let after = device_at(&meta, *buffer, *offset).and_then(|(_, section, at)| {
                        if !blobs.contains_key(&section) {
                            blobs.insert(section.clone(), open.blob(&section).ok()?);
                        }
                        let b = blobs[&section].get(at as usize..at as usize + 12)?;
                        Some(b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<_>>())
                    });
                    let t = tally.entry(key).or_default();
                    t.indirect += 1;
                    t.kept_nonzero += usize::from(kept.as_ref().is_some_and(|k| k.first().is_some_and(|&x| x != 0)));
                    t.after_nonzero += usize::from(after.as_ref().is_some_and(|k| k[0] != 0));
                    t.unread += usize::from(after.is_none());
                    t.groups += after.as_ref().map_or(0, |a| u64::from(a[0]).saturating_mul(u64::from(a[1])).saturating_mul(u64::from(a[2])).min(1 << 24));
                    if shown {
                        let dev = device_at(&meta, *buffer, *offset).map(|d| d.0);
                        println!("  sub {si} #{ci} indirect x{count} at {dev:x?}: kept {kept:?} after {after:?}");
                    }
                }
                _ => {}
            }
        }
    }
    println!("draws into {want} by pipeline: direct / indirect (kept x!=0, after x!=0, unread), groups after");
    let mut rows: Vec<_> = tally.into_iter().collect();
    rows.sort_by_key(|(_, t)| std::cmp::Reverse(t.direct + t.indirect));
    for (k, t) in rows {
        println!("{:4} / {:4} ({:4}, {:4}, {:3}) {:7}  {k}", t.direct, t.indirect, t.kept_nonzero, t.after_nonzero, t.unread, t.groups);
    }
}

/// `ARCHDIFF_HEAP=<title address of the descriptor heap>[:<count>]` (default `0xf4700000:1245184`):
/// every stamped buffer descriptor (`VIEW` tag in word 0, device address in words 4-5) whose address
/// no captured range holds (memory of a retired import: a shader reading through it gets zeros).
/// `ARCHDIFF_SLOTS=<i>,<j>,...` prints those slots' words.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE"]
fn capture_heap_stale() {
    let Ok(path) = std::env::var("ARCHDIFF_CAPTURE") else { return };
    let spec = std::env::var("ARCHDIFF_HEAP").unwrap_or_else(|_| "0xf4700000:1245184".into());
    let (base, count) = spec.split_once(':').map_or((spec.as_str(), "1245184"), |(a, b)| (a, b));
    let base = u64::from_str_radix(base.trim_start_matches("0x"), 16).expect("hex heap address");
    let count: u64 = count.parse().expect("count");
    let mut open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let meta = open.meta.clone();
    let m = meta.memory.iter().find(|m| (m.base..m.base + m.len).contains(&base)).expect("heap in a captured range");
    let bytes = open.blob(&memory_section(m.base)).expect("heap blob");
    let mut ranges: Vec<(u64, u64)> = meta.memory.iter().filter_map(|m| Some((m.device_address?, m.len))).collect();
    ranges.extend(meta.guard_imports.iter().copied());
    ranges.sort();
    let held = |a: u64| ranges.iter().any(|&(b, l)| (b..b + l).contains(&a));
    let words = |slot: u64| -> Option<Vec<u32>> {
        let at = (base - m.base + slot * 32) as usize;
        bytes.get(at..at + 32).map(|b| b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect())
    };
    let (mut tagged, mut stale) = (0usize, Vec::new());
    for slot in 0..count {
        let Some(w) = words(slot) else { break };
        if w[0] != 0x4549_5676 {
            continue;
        }
        tagged += 1;
        let address = u64::from(w[4]) | u64::from(w[5]) << 32;
        if address != 0 && !held(address) {
            stale.push((slot, address));
        }
    }
    println!("heap {base:#x}: {tagged} stamped descriptors, {} name an address no captured range holds", stale.len());
    for (slot, a) in stale.iter().take(24) {
        println!("  slot {slot}: {a:#x} {:08x?}", words(*slot).unwrap_or_default());
    }
    for slot in std::env::var("ARCHDIFF_SLOTS").unwrap_or_default().split(',').filter_map(|s| s.trim().parse::<u64>().ok()) {
        println!("  slot {slot}: {:08x?}", words(slot).unwrap_or_default());
    }
}

/// `ARCHDIFF_SUBS=<first>..<last>`: every compute dispatch of those submissions, named, with its
/// group counts (direct) or the indirect record's address.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE and ARCHDIFF_SUBS"]
fn capture_dispatches() {
    let (Ok(path), Ok(subs)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_SUBS")) else { return };
    let (a, b) = subs.split_once("..").map_or((0, usize::MAX), |(a, b)| (a.parse().unwrap_or(0), b.parse().unwrap_or(usize::MAX)));
    let names = names();
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let meta = &open.meta;
    for (si, sub) in open.submissions.iter().enumerate().filter(|(i, _)| (a..=b).contains(i)) {
        let mut bound = None::<u64>;
        for (ci, c) in sub.iter().enumerate() {
            let hash = || {
                meta.pipelines.iter().find(|p| Some(p.handle) == bound).and_then(|p| p.stages.first()).map_or("?".to_owned(), |s| {
                    format!("{}({})", s.hash, names.get(&s.hash).map_or("", String::as_str))
                })
            };
            match c {
                CmdRec::BindPipeline { compute: true, pipeline, .. } => bound = Some(*pipeline),
                CmdRec::Dispatch { x, y, z } => println!("sub {si} #{ci} dispatch [{x}, {y}, {z}] {}", hash()),
                CmdRec::DispatchIndirect { buffer, offset } => {
                    println!("sub {si} #{ci} dispatch_indirect at {:x?} {}", device_at(meta, *buffer, *offset).map(|d| d.0), hash())
                }
                CmdRec::BeginTarget { color, .. } => println!("sub {si} #{ci} begin_target {} colour", color.len()),
                _ => {}
            }
        }
    }
}
