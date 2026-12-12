//! A captured compute chain run on the console's reference *and* on this build's translation,
//! whole workgroups, on the frame's own memory: the culling chain's per-kernel verdict with
//! realistic inputs (`wg.rs` compares with seeded fake memory, where a culling kernel takes its
//! early exit and compares nothing).
//!
//! `ARCHDIFF_CAPTURE=<frame.vcap> ARCHDIFF_CS=<first>[,<last>] [ARCHDIFF_DISPATCH=n]
//! [ARCHDIFF_HOST=32] [ARCHDIFF_REF_CMP=16] [ARCHDIFF_REF_GROUPS=4096] [ARCHDIFF_REF_FEED=ref|trans]
//! [ARCHDIFF_KEPT=after] [ARCHDIFF_REF_ONLY=<hash,...>] [ARCHDIFF_REF_EXPLAIN=<hash>:<group>] cargo nextest run -p victory-spirv-emit capture_ref --run-ignored all --no-capture`.
//!
//! The chain is `capture_cs`'s (`plan`). Each job's native program comes from `shaders.rpf` by
//! hash and is translated by this build. Per job, `ARCHDIFF_REF_CMP` workgroups spread over the
//! dispatch are compared (reference vs translation: registers and stores, `wg::compare_translated`);
//! the reference runs every workgroup up to `ARCHDIFF_REF_GROUPS`, in order, and its stores feed
//! later workgroups and jobs (`ARCHDIFF_REF_FEED=trans`: the translation runs every workgroup too
//! and *its* stores feed the chain, so the final indirect arguments are this build's, not the
//! console's). The indirect mesh draws after the chain are then read as the fed side left them.
//!
//! Memory: the captured ranges by device address, under the spans kept at submission
//! (`Meta::host_data`; `ARCHDIFF_KEPT=after` leaves them out, so offset tables and the headers
//! they point to are both the after-frame state: self-consistent where the kept table would point
//! into headers the next frame rewrote). The reference reads a host-stamped descriptor record
//! (`vVIE` at +0, byte count +12, address +16, stride +24) as the V# the console would hold:
//! base = the stamped address, stride = the stamped stride, `NUM_RECORDS` = the byte count with
//! `OOB_SELECT` 3 (index * stride + offset checked against the bytes). Root tables must sit
//! below 4 GiB (console tables are 32-bit pointers), else the job is skipped.
//!
//! Also: `ARCHDIFF_SKIP_CS=<hash,...>` leaves jobs out; `ARCHDIFF_REF_RECORD=<slot>:<hex offset>,...`
//! prints the 8 words at that offset of a job's root table; the explain (`capture_ref_explain.rs`)
//! takes `ARCHDIFF_REF_MEM=1` (bisect on stores only), `ARCHDIFF_REF_CUT=<k>` (one cut) and
//! `ARCHDIFF_REF_SCAN=<stride>`; `ARCHDIFF_SHOW=1` prints each live register on both sides.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::rc::Rc;

use victory_shader::RootType;
use victory_shader::io;
use victory_shader::ir::{self, Reg};
use victory_shader::native::{HwStage, NativeProgram, StageIo};
use victory_vulkan::capture::Opened;
use victory_vulkan::capture::model::memory_section;

use super::capture::Captured;
use super::capture_cs::{Groups, plan};
use super::capture_wg::env;
use super::fake::{Backing, Mem, Side};
use super::native::Key;
use super::run::Setup;
use super::wg::{self, WgVerdict};

const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// The captured frame as both sides' memory.
pub(super) struct CapMem {
    pub(super) cap: Captured,
    /// Spans kept at submission `(device address, bytes)`, later ones win, and per 4 KiB page the spans touching it.
    kept: Vec<(u64, Vec<u8>)>,
    kept_pages: HashMap<u64, Vec<u32>>,
    /// Bytes the chain stored so far (the fed side's).
    pub(super) stored: HashMap<u64, u8>,
    /// Descriptors the reference read as V#s: `[structured, raw, address 0]`.
    pub(super) synth: [u64; 3],
}

impl CapMem {
    pub(super) fn new(cap: Captured) -> CapMem {
        CapMem { cap, kept: Vec::new(), kept_pages: HashMap::new(), stored: HashMap::new(), synth: [0; 3] }
    }

    pub(super) fn keep(&mut self, at: u64, bytes: Vec<u8>) {
        let i = self.kept.len() as u32;
        for page in (at >> 12)..=((at + bytes.len().max(1) as u64 - 1) >> 12) {
            self.kept_pages.entry(page).or_default().push(i);
        }
        self.kept.push((at, bytes));
    }

    fn byte(&mut self, at: u64) -> u8 {
        if let Some(b) = self.stored.get(&at) {
            return *b;
        }
        if let Some(list) = self.kept_pages.get(&(at >> 12)) {
            for &i in list.iter().rev() {
                let (start, bytes) = &self.kept[i as usize];
                if let Some(b) = at.checked_sub(*start).and_then(|o| bytes.get(o as usize)) {
                    return *b;
                }
            }
        }
        match self.cap.bytes_at(at, 1) {
            Some(b) => b[0],
            None => {
                self.cap.misses += 1;
                *self.cap.miss_pages.entry(at & !0xfff).or_default() += 1;
                0
            }
        }
    }

    /// The word at `at` as the translation reads it (the capture's bytes).
    pub(super) fn raw(&mut self, at: u64) -> u32 {
        (0..4).fold(0, |v, k| v | u32::from(self.byte(at + k)) << (8 * k))
    }

    /// Word `pos` of the V# the console would hold where the host stamped the record at `slot`.
    fn vsharp(&mut self, slot: u64, pos: u64) -> u32 {
        let count = self.raw(slot + 12);
        let addr = u64::from(self.raw(slot + 16)) | u64::from(self.raw(slot + 20)) << 32;
        let stride = self.raw(slot + 24);
        // A texture record's `+24` is its Set 1 slot with flag bits: no element stride.
        let stride = if stride <= 0x3fff { stride } else { 0 };
        if pos == 0 {
            self.synth[usize::from(stride == 0)] += 1;
            self.synth[2] += u64::from(addr == 0);
        }
        match pos {
            0 => addr as u32,
            1 => (addr >> 32) as u32 & 0xffff | stride << 16,
            // Bytes, checked as bytes (`OOB_SELECT` 3: index * stride + offset): s_buffer_load counts
            // `NUM_RECORDS` in bytes too, so a record count would cut a structured table short.
            2 => count,
            3 => victory_isa_ref::buffer::Vsharp::with_oob(0x0002_4fac, 3),
            _ => 0,
        }
    }
}

/// [`CapMem`] shared between the thread-local backing and the test.
#[derive(Clone)]
pub(super) struct Shared(pub(super) Rc<RefCell<CapMem>>);

impl Backing for Shared {
    fn word(&mut self, side: Side, word_addr: u64) -> Option<u32> {
        let mut m = self.0.borrow_mut();
        let slot = word_addr & !31;
        if side == Side::Native && m.raw(slot) == VIEW_TAG {
            return Some(m.vsharp(slot, (word_addr - slot) / 4));
        }
        Some(m.raw(word_addr))
    }
    fn in_window(&mut self, address: u64) -> bool {
        self.0.borrow_mut().raw(address & !31) == VIEW_TAG
    }
}

/// The compute programs of the containers `wanted` (content hashes) in `shaders.rpf`.
pub(super) fn natives(wanted: &HashSet<String>) -> HashMap<String, NativeProgram> {
    let Some(data) = super::archive::open() else { panic!("no shaders.rpf (ARCHDIFF_ARCHIVE)") };
    let mut out = HashMap::new();
    for record in victory_game::sgd5::records(&data) {
        let Some(bytes) = record.unpack() else { continue };
        let hash = super::archive::hash16(&bytes);
        if !wanted.contains(&hash) || out.contains_key(&hash) {
            continue;
        }
        let Ok(container) = victory_shader::Container::parse(&bytes) else { continue };
        let Some(dxil) = container.part(victory_shader::FourCC::DXIL) else { continue };
        let Ok(programs) = victory_shader::native::native_programs(dxil.data) else { continue };
        if let Some(p) = programs.into_iter().find(|p| p.stage == HwStage::Cs) {
            out.insert(hash, p);
        }
    }
    out
}

/// The console wave's registers for root parameter `block` (a captured ring slice), as
/// `run::setup` lays out its fake block: constants from the slice, table and heap pointers as
/// the 32-bit addresses the console passes, root descriptors as 64-bit addresses.
pub(super) fn setup_from(program: &NativeProgram, block: &[u64], group: [u32; 3]) -> Result<Setup, String> {
    let mut wave = victory_isa_ref::Wave::new();
    let mut pointers = std::collections::BTreeSet::new();
    let mut seen = HashSet::new();
    let word = |i: usize| block.get(i).copied().unwrap_or(0);
    for param in &program.layout {
        if !seen.insert((param.slot, param.user_data, param.root == RootType::Constants)) {
            continue;
        }
        let first = program.stage.user_sgpr(param.user_data) as usize;
        let low = |v: u64, what: &str| if v >> 32 == 0 { Ok(v as u32) } else { Err(format!("input: {what} at {v:#x}, above 4 GiB")) };
        match param.root {
            RootType::Constants => {
                let (base, pairs) = (word(param.slot as usize) as usize, param.sgprs.div_ceil(2) as usize);
                let ok = base >= 64 && base + pairs <= 128;
                for k in 0..param.sgprs.min(64) as usize {
                    wave.sgpr[first + k] = if ok { (word(base + k / 2) >> (32 * (k % 2))) as u32 } else { 0 };
                }
            }
            RootType::Descriptor => {
                pointers.extend([Key::S(first as u8), Key::S(first as u8 + 1)]);
                let v = word(param.slot as usize);
                wave.sgpr[first] = v as u32;
                wave.sgpr[first + 1] = (v >> 32) as u32;
            }
            RootType::Table => {
                pointers.extend([Key::S(first as u8), Key::S(first as u8 + 1)]);
                wave.sgpr[first] = low(word(param.slot as usize), "a descriptor table")?;
            }
            RootType::ResourceHeap => {
                pointers.extend([Key::S(first as u8), Key::S(first as u8 + 1)]);
                wave.sgpr[first] = low(word(victory_shader::emit::RESOURCE_HEAP_SLOT as usize), "the resource heap")?;
            }
            RootType::SamplerHeap => wave.sgpr[first] = word(param.slot as usize) as u32,
            RootType::ImmediateSampler => {}
            other => return Err(format!("input: root parameter {other:?}")),
        }
    }
    let mut b = block.to_vec();
    b.resize(b.len().max(128), 0);
    Ok(Setup { wave, block: b, windows: Vec::new(), lane: 0, group, local: [0; 3], pointers })
}

/// One job's tally.
#[derive(Default)]
pub(super) struct JobTally {
    pub(super) compared: usize,
    pub(super) matched: usize,
    pub(super) skipped: Vec<String>,
    pub(super) classes: BTreeMap<String, (usize, String)>,
    pub(super) ref_groups: usize,
    pub(super) ref_stores: usize,
    pub(super) failed: Option<String>,
}

/// Runs workgroup `g` of `program` on the reference (and, when `compare`, on the translation), its
/// stores fed into `mem` from the side `feed_trans` names.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_group(
    program: &NativeProgram,
    list: &[victory_shader::gfx10::Instruction],
    p: &ir::Program,
    io: &io::Io,
    block: &[u64],
    group: [u32; 3],
    host: u32,
    compare: bool,
    feed_trans: bool,
    mem: &Shared,
    tally: &mut JobTally,
) -> Result<(), String> {
    let StageIo::Cs(cs) = &program.io else { return Err("input: not compute".into()) };
    let t = cs.threads.map(|x| x.max(1));
    let total = (t[0] * t[1] * t[2]) as usize;
    let width = if program.wave64 { 64 } else { 32 };
    let s = setup_from(program, block, group)?;
    let waves = wg::console_waves(program, p, io, &s, t, total, width)?;
    let mut native_mem = Mem::new(0, Side::Native, Vec::new());
    for (k, &byte) in program.code.iter().enumerate() {
        native_mem.poke(super::native::CODE_BASE + k as u64, 1, u64::from(byte));
    }
    let runs = wg::native_group(list, program.wave64, waves, &mut native_mem, &s.pointers, &mut BTreeMap::new())?;
    tally.ref_groups += 1;
    let mut fed = native_mem.stored();
    tally.ref_stores += native_mem.log.len();
    if compare || feed_trans {
        wg::LAST_STORES.with(|l| l.borrow_mut().clear());
        // Stores only, as `wg_explain`'s whole-program verdict: a register's final value after the end is
        // dead (the translator drops stores nobody reads). `ARCHDIFF_REF_REGS=1`: every register too.
        let none = std::collections::BTreeSet::new();
        let live = if std::env::var_os("ARCHDIFF_REF_REGS").is_some() { None } else { Some(&none) };
        let v = wg::compare_translated(program, &s, 0, host, live, t, total, width, &runs, &native_mem, &Default::default());
        if feed_trans {
            fed = wg::LAST_STORES.with(|l| l.borrow().clone());
        }
        if compare {
            tally.compared += 1;
            match v {
                Ok(WgVerdict::Match { .. }) => tally.matched += 1,
                // A translation reading a variable before any store (`ub:`) is noted, not a mismatch by itself.
                Ok(WgVerdict::Mismatch(m)) => {
                    tally.matched += usize::from(m.iter().all(|c| c.0.starts_with("ub:")));
                    for (class, detail) in m {
                        let e = tally.classes.entry(class).or_insert((0, format!("group {group:?}: {detail}")));
                        e.0 += 1;
                    }
                }
                Ok(WgVerdict::Skip(why)) | Err(why) => tally.skipped.push(format!("group {group:?}: {why}")),
            }
        }
    }
    mem.0.borrow_mut().stored.extend(fed);
    Ok(())
}

/// The program's decode, IR and I/O, once per job.
pub(super) fn prepare(program: &NativeProgram) -> Result<(Vec<victory_shader::gfx10::Instruction>, ir::Program, io::Io), String> {
    let list = victory_shader::gfx10::decode(&program.code).map_err(|e| format!("ref: decode {e}"))?;
    let p = ir::build(&program.patched_code(), program.wave64, program.vgprs).map_err(|e| format!("translate: ir {e}"))?;
    let io = io::raise(&p, program).map_err(|e| format!("translate: io {e}"))?;
    Ok((list, p, io))
}

/// Which of `n` workgroups to compare: `k` spread evenly, the first and last included.
pub(super) fn spread(n: usize, k: usize) -> HashSet<usize> {
    if n <= k {
        return (0..n).collect();
    }
    (0..k).map(|i| i * (n - 1) / (k - 1).max(1)).collect()
}

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE=<frame.vcap> and ARCHDIFF_CS=<hash>[,<hash>]"]
fn capture_ref() {
    let (Ok(path), Ok(list)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_CS")) else { return };
    let (first, last) = list.split_once(',').unwrap_or((&list, &list));
    let mut open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let (si, jobs, draws) = plan(&mut open, first, last, env("ARCHDIFF_DISPATCH", 0) as usize);
    let meta = open.meta.clone();
    let mut ranges: Vec<(u64, u64, String)> = meta.memory.iter().filter_map(|m| Some((m.device_address?, m.len, memory_section(m.base)))).collect();
    ranges.sort();
    let high = ranges.iter().filter(|r| r.0 >> 32 != 0).count();
    println!("submission {si}: {} jobs, {} indirect mesh draws after; {} ranges, {high} above 4 GiB", jobs.len(), draws.len(), ranges.len());
    let mut mem = CapMem::new(Captured::new(open, ranges, Vec::new()));
    if std::env::var("ARCHDIFF_KEPT").as_deref() != Ok("after") {
        let kept = mem.cap.open.blob(&meta.host_data_section).unwrap_or_default();
        let (mut n, mut bytes) = (0usize, 0usize);
        for h in meta.host_data.iter().filter(|h| h.submission as usize <= si) {
            let Some(m) = meta.memory.iter().find(|m| (m.base..m.base + m.len).contains(&h.title)) else { continue };
            let (Some(dev), Some(src)) = (m.device_address.map(|d| d + h.title - m.base), kept.get(h.at as usize..(h.at + h.len) as usize)) else { continue };
            mem.keep(dev, src.to_vec());
            n += 1;
            bytes += src.len();
        }
        println!("kept at submission: {n} spans, {bytes} bytes");
    } else {
        println!("ARCHDIFF_KEPT=after: every byte as read after the frame");
    }
    let shared = Shared(Rc::new(RefCell::new(mem)));
    super::fake::BACKING.with(|b| *b.borrow_mut() = Some(Box::new(shared.clone())));
    wg::MEMO_ON.with(|m| m.set(true));
    super::run::silence_panics();
    let wanted: HashSet<String> = jobs.iter().map(|j| j.hash.clone()).collect();
    let programs = natives(&wanted);
    let host = env("ARCHDIFF_HOST", 32);
    let feed_trans = std::env::var("ARCHDIFF_REF_FEED").as_deref() == Ok("trans");
    let (cmp, cap) = (env("ARCHDIFF_REF_CMP", 16) as usize, env("ARCHDIFF_REF_GROUPS", 4096) as usize);
    println!("host wave {host}, {} feeds the chain, {cmp} workgroups compared per job, at most {cap} run", if feed_trans { "the translation" } else { "the reference" });
    for job in &jobs {
        let name: String = job.label.chars().take(56).collect();
        let groups = match job.groups {
            Groups::Direct(g) => g,
            Groups::Indirect(Some(a)) => {
                let mut m = shared.0.borrow_mut();
                [0, 4, 8].map(|o| m.raw(a + o))
            }
            Groups::Indirect(None) => [0, 0, 0],
        };
        let n = (groups[0] as usize).saturating_mul(groups[1] as usize).saturating_mul(groups[2] as usize);
        let Some(program) = programs.get(&job.hash) else {
            println!("  cmd {:4} {} {name}: groups {groups:?}: no native program in shaders.rpf", job.command, &job.hash[..8]);
            continue;
        };
        // `ARCHDIFF_REF_RECORD=<slot>:<byte offset>,...`: the descriptor records at those offsets of the job's root tables.
        for (slot, off) in std::env::var("ARCHDIFF_REF_RECORD").unwrap_or_default().split(',').filter_map(|o| {
            let (s, o) = o.split_once(':')?;
            Some((s.parse::<usize>().ok()?, u64::from_str_radix(o.trim_start_matches("0x"), 16).ok()?))
        }) {
            let at = job.block.get(slot).copied().unwrap_or(0) + off;
            let mut m = shared.0.borrow_mut();
            let w: Vec<u32> = (0..8).map(|k| m.raw(at + 4 * k)).collect();
            println!("    {} table {:#x} +{off:#x}: {w:x?}", &job.hash[..8], at - off);
        }
        // `ARCHDIFF_SKIP_CS=<hash,...>`: jobs left out entirely (their stores never happen).
        if std::env::var("ARCHDIFF_SKIP_CS").is_ok_and(|v| v.split(',').any(|h| !h.is_empty() && job.hash.starts_with(h))) {
            println!("  cmd {:4} {} {name}: groups {groups:?}: skipped", job.command, &job.hash[..8]);
            continue;
        }
        let t0 = std::time::Instant::now();
        let mut tally = JobTally::default();
        let (s0, m0) = (shared.0.borrow().stored.len(), shared.0.borrow().cap.misses);
        match prepare(program) {
            Err(e) => tally.failed = Some(e),
            Ok((list, p, io)) => {
                // `ARCHDIFF_REF_ONLY=<hash,...>`: compare only those jobs (the rest run on the reference, to feed the chain).
                let only = std::env::var("ARCHDIFF_REF_ONLY").ok();
                let here = only.is_none_or(|o| o.split(',').any(|h| !h.is_empty() && job.hash.starts_with(h)));
                let pick = spread(n.min(cap), if here { cmp } else { 0 });
                let explain = std::env::var("ARCHDIFF_REF_EXPLAIN").ok().and_then(|v| {
                    let (h, g) = v.split_once(':')?;
                    job.hash.starts_with(h).then(|| g.parse::<usize>().ok()).flatten()
                });
                for g in 0..n.min(cap) {
                    let id = [g as u32 % groups[0], g as u32 / groups[0] % groups[1], g as u32 / (groups[0] * groups[1])];
                    if explain == Some(g) {
                        super::capture_ref_explain::explain(program, &list, &job.block, id, host);
                    }
                    if let Err(e) = run_group(program, &list, &p, &io, &job.block, id, host, pick.contains(&g), feed_trans, &shared, &mut tally) {
                        // A loop that does not end on the reference (inputs read across time skew can
                        // hold any count) skips that workgroup; anything else ends the job.
                        if e.starts_with("bound:") && tally.skipped.len() < 16 {
                            tally.skipped.push(format!("group {id:?} (reference only): {e}"));
                            continue;
                        }
                        tally.failed = Some(format!("group {id:?}: {e}"));
                        break;
                    }
                }
            }
        }
        let m = shared.0.borrow();
        let verdict = match &tally.failed {
            Some(e) => format!("FAILED {}", e.chars().take(200).collect::<String>()),
            None if tally.compared == 0 => "NOTHING COMPARED".to_owned(),
            None if tally.matched < tally.compared => "MISMATCH".to_owned(),
            None if tally.classes.is_empty() => "MATCH".to_owned(),
            None => "MATCH (with ub notes)".to_owned(),
        };
        println!(
            "  cmd {:4} {} {name} groups {groups:?}: {verdict}: {}/{} compared groups match, {} skipped; reference ran {} groups, {} stores ({} new bytes), {} misses, {:.1} s",
            job.command,
            &job.hash[..8],
            tally.matched,
            tally.compared,
            tally.skipped.len(),
            tally.ref_groups,
            tally.ref_stores,
            m.stored.len() - s0,
            m.cap.misses - m0,
            t0.elapsed().as_secs_f32()
        );
        for (class, (count, example)) in tally.classes.iter().take(env("ARCHDIFF_REF_CLASSES", 8) as usize) {
            println!("      {count:4}x {class}: {}", example.chars().take(220).collect::<String>());
        }
        for s in tally.skipped.iter().take(2) {
            println!("      skip {}", s.chars().take(220).collect::<String>());
        }
    }
    let mut m = shared.0.borrow_mut();
    println!("descriptors read as V#s: {} structured, {} raw, {} with address 0", m.synth[0], m.synth[1], m.synth[2]);
    let (mut nonzero, mut written) = (0usize, 0usize);
    for (k, (ci, a)) in draws.iter().enumerate() {
        let Some(a) = a else { continue };
        let args = [0, 4, 8].map(|o| m.raw(a + o));
        nonzero += usize::from(args[0] != 0);
        written += usize::from(m.stored.contains_key(a));
        if k < env("ARCHDIFF_DRAWS", 12) as usize {
            println!("  draw cmd {ci} args at {a:#x}: {args:?}");
        }
    }
    println!("indirect mesh draws after the chain: {nonzero} of {} with x != 0 ({written} written by the chain)", draws.len());
    super::capture_miss::explain(&mut m.cap, env("ARCHDIFF_MISSES", 6) as usize);
    drop(m);
    super::fake::BACKING.with(|b| *b.borrow_mut() = None);
}
