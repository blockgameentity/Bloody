//! A captured compute dispatch's *live* module run as whole workgroups on the frame's captured
//! memory (its state at the start of the frame), recording every store. What a culling kernel
//! would write if it ran on the CPU: the question "does it find anything visible" answered without
//! the GPU. Image samples answer zero (`Hooks::texel`).
//!
//! `ARCHDIFF_CAPTURE=<frame.vcap> ARCHDIFF_CS=<first>[,<last>] [ARCHDIFF_DISPATCH=n]
//! [ARCHDIFF_GROUPS=<cap per dispatch>] [ARCHDIFF_STORES=40] cargo nextest run -p victory-spirv-emit
//! capture_cs --run-ignored all --no-capture`: the `n`-th dispatch of `first`, then every compute
//! dispatch after it in its submission up to the first `last` (a chain: each sees what the
//! previous ones stored, an indirect dispatch reads its group counts from that memory), then the
//! indirect mesh-draw arguments of the rest of the submission as the chain left them.
//!
//! After each dispatch the most-missed pages are explained (`ARCHDIFF_MISSES=<n>`, default 6;
//! `capture_miss::explain`): inside the guard table or not, which GPU import, and the nearest
//! captured window. `ARCHDIFF_MISS_TRACE=<n>` prints the loads before the first miss of `n` pages.
//! A miss outside every import is what the GPU's guard refuses too (zero on both); a miss inside a
//! physical chunk (`phys.rs`, imported whole) but outside every title window is bytes the GPU
//! reads and the capture does not hold, because no title address shows them.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::time::Instant;

use victory_vulkan::capture::model::memory_section;
use victory_vulkan::capture::{CmdRec, Meta, Opened};

mod saved;
use super::capture::Captured;
use super::capture_wg::env;
use crate::emitter::sim::{Val, group, mem::Hooks};

/// `Captured` plus the bytes this run stored, served back to later loads.
struct Recording {
    cap: Captured,
    /// `ARCHDIFF_TRACE=<hash prefix>`: loads left to print for the job running now.
    trace_left: usize,
    /// `ARCHDIFF_MISS_TRACE=<n>`: the loads before a miss, printed for the first `n` missed pages.
    recent: std::collections::VecDeque<(usize, u64, u32, u64)>,
    miss_said: std::collections::HashSet<u64>,
    /// Device ranges of the captured windows that hold a span kept at submission, sorted, and the
    /// loads of bytes in them that were *not* kept: read after the frame, when the title may have
    /// refilled the buffer for the next one (a time-skewed input).
    kept: super::kept_pages::KeptPages,
    kept_wins: Vec<(u64, u64)>,
    skewed: u64,
    written: HashMap<u64, u8>,
    stores: Vec<(usize, u64, u32, u64)>,
    #[allow(clippy::type_complexity)] images: Option<Vec<(usize, [u32; 2], [u32; 4])>>,
}

impl Hooks for Recording {
    fn storage(&mut self, set: u32, binding: u32) -> Option<Vec<u64>> {
        self.cap.storage(set, binding)
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        let base = self.cap.load(address, bytes);
        let mut over = false;
        let mut v = base;
        for k in 0..u64::from(bytes) {
            let at = address + k;
            if let Some(b) = self.written.get(&at).copied().or_else(|| self.kept.byte(at)) {
                over = true;
                v = (v & !(0xff_u64 << (8 * k))) | (u64::from(b) << (8 * k));
            }
        }
        if self.trace_left > 0 && self.cap.current == env("ARCHDIFF_TRACE_INV", 0) as usize && !(0x7000_0000..0x7002_0000).contains(&address) {
            self.trace_left -= 1;
            let after = if over && v != base { format!(" (after the frame {base:#x})") } else { String::new() };
            println!("    load inv {} {address:#x} x{bytes} = {v:#x}{after}", self.cap.current);
        }
        if !over {
            let i = self.kept_wins.partition_point(|w| w.0 <= address);
            self.skewed += u64::from(i > 0 && address < self.kept_wins[i - 1].1);
        }
        let missed = self.cap.miss_pages.contains_key(&(address & !0xfff)) && !over;
        if missed && self.miss_said.len() < env("ARCHDIFF_MISS_TRACE", 0) as usize && self.miss_said.insert(address & !0xfff) {
            println!("    miss {address:#x} x{bytes} by inv {}; its loads before:", self.cap.current);
            let own: Vec<_> = self.recent.iter().filter(|r| r.0 == self.cap.current).collect();
            for (_, a, n, x) in &own[own.len().saturating_sub(40)..] {
                println!("      {a:#x} x{n} = {x:#x}");
            }
        }
        if !(0x7000_0000..0x7002_0000).contains(&address) {
            if self.recent.len() >= 4096 {
                self.recent.pop_front();
            }
            self.recent.push_back((self.cap.current, address, bytes, v));
        }
        v
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        self.cap.store(address, bytes, value);
        for k in 0..u64::from(bytes) {
            self.written.insert(address + k, (value >> (8 * k)) as u8);
        }
        self.stores.push((self.cap.current, address, bytes, value));
    }
    fn lane(&self) -> u32 {
        self.cap.lane()
    }
    fn invocation(&mut self, index: usize) {
        self.cap.invocation(index);
    }
    /// `ARCHDIFF_TEXEL=<f32>`: every sampled or fetched texel channel (a depth pyramid answered as one value).
    fn texel(&mut self, _op: u32, _channel: u32) -> Option<f32> {
        std::env::var("ARCHDIFF_TEXEL").ok().and_then(|v| v.parse().ok())
    }
    fn image_write(&mut self, coord: [u32; 2], value: [u32; 4]) {
        if let Some(images) = &mut self.images {
            images.push((self.cap.current, coord, value));
        }
    }
    fn image_read(&mut self, _coord: [u32; 2]) -> Option<[u32; 4]> {
        self.texel(98, 0).map(|x| [x.to_bits(); 4])
    }
    fn step_limit(&self) -> u64 {
        u64::from(env("ARCHDIFF_STEPS", 2_000_000))
    }
}

/// Where an indirect command's arguments are: the device address of `offset` in the imported `buffer`.
pub(super) fn indirect_address(meta: &Meta, buffer: u64, offset: u64) -> Option<u64> {
    meta.memory
        .iter()
        .find(|m| m.buffer == buffer && (m.buffer_offset..m.buffer_offset + m.len).contains(&offset))
        .and_then(|m| Some(m.device_address? + offset - m.buffer_offset))
}

/// `OpExecutionMode %main LocalSize x y z` of a module.
pub(super) fn local_size(module: &[u8]) -> [u32; 3] {
    let w: Vec<u32> = module.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let mut at = 5;
    while at < w.len() {
        let (n, op) = ((w[at] >> 16) as usize, w[at] & 0xffff);
        if op == 16 && n >= 6 && w.get(at + 2) == Some(&17) {
            return [w[at + 3], w[at + 4], w[at + 5]];
        }
        at += n.max(1);
    }
    [64, 1, 1]
}

pub(super) enum Groups {
    Direct([u32; 3]),
    Indirect(Option<u64>),
}

pub(super) struct Job {
    pub(super) command: usize,
    pub(super) hash: String,
    pub(super) label: String,
    pub(super) module: Vec<u8>,
    pub(super) block: Vec<u64>,
    pub(super) groups: Groups,
}

/// `ARCHDIFF_CS=list`: every compute dispatch of the capture, `submission command hash`.
fn list_dispatches(open: &Opened<File>) {
    for (si, sub) in open.submissions.iter().enumerate() {
        let mut bound = None::<u64>;
        for (ci, c) in sub.iter().enumerate() {
            if let CmdRec::BindPipeline { compute: true, pipeline, .. } = c {
                bound = Some(*pipeline);
            }
            if matches!(c, CmdRec::Dispatch { .. } | CmdRec::DispatchIndirect { .. }) {
                let p = open.meta.pipelines.iter().find(|p| Some(p.handle) == bound);
                let hash = p.and_then(|p| p.stages.first()).map_or("-", |s| s.hash.as_str());
                println!("dispatch {si} {ci} {hash}");
            }
        }
    }
}

/// The submission holding the `want`-th dispatch of `first`.
fn submission_of(open: &Opened<File>, first: &str, want: usize) -> usize {
    let meta = &open.meta;
    let mut seen = 0usize;
    for (si, sub) in open.submissions.iter().enumerate() {
        let mut bound = None::<u64>;
        for c in sub {
            if let CmdRec::BindPipeline { compute: true, pipeline, .. } = c {
                bound = Some(*pipeline);
            }
            if matches!(c, CmdRec::Dispatch { .. } | CmdRec::DispatchIndirect { .. }) {
                let p = meta.pipelines.iter().find(|p| Some(p.handle) == bound);
                if p.is_some_and(|p| p.stages.iter().any(|s| s.hash == *first)) {
                    if seen == want {
                        return si;
                    }
                    seen += 1;
                }
            }
        }
    }
    panic!("no dispatch {want} of {first} (found {seen})")
}

/// The chain's dispatches, and the indirect mesh draws after it: `(command, argument address)`.
#[allow(clippy::type_complexity)] pub(super) fn plan(open: &mut Opened<File>, first: &str, last: &str, want: usize) -> (usize, Vec<Job>, Vec<(usize, Option<u64>)>) {
    let meta = open.meta.clone();
    let whole = meta.ring.first().map(|r| open.blob(&r.section).expect("ring blob")).expect("a parameter ring");
    let si = submission_of(open, first, want);
    // Dispatches of `first` in earlier submissions count towards `want`.
    let before: usize = open.submissions[..si]
        .iter()
        .map(|sub| {
            let mut bound = None::<u64>;
            sub.iter()
                .filter(|c| {
                    if let CmdRec::BindPipeline { compute: true, pipeline, .. } = c {
                        bound = Some(*pipeline);
                    }
                    matches!(c, CmdRec::Dispatch { .. } | CmdRec::DispatchIndirect { .. })
                        && meta.pipelines.iter().find(|p| Some(p.handle) == bound).is_some_and(|p| p.stages.iter().any(|s| s.hash == *first))
                })
                .count()
        })
        .sum();
    let sub = open.submissions[si].clone();
    let (mut bound, mut off, mut jobs, mut draws) = (None, None::<u64>, Vec::new(), Vec::new());
    let (mut started, mut done, mut nth) = (false, false, before);
    for (ci, c) in sub.iter().enumerate() {
        match c {
            CmdRec::BindPipeline { compute: true, pipeline, .. } => bound = Some(*pipeline),
            CmdRec::SetDescriptorOffsets { offsets, .. } => off = offsets.first().copied(),
            CmdRec::BindDescriptorSets { compute: true, dynamic_offsets, .. } if !dynamic_offsets.is_empty() => {
                off = dynamic_offsets.first().map(|&o| u64::from(o))
            }
            CmdRec::DrawMeshTasksIndirect { buffer, offset, .. } | CmdRec::DrawMeshTasksIndirectCount { buffer, offset, .. }
                if done =>
            {
                draws.push((ci, indirect_address(&meta, *buffer, *offset)))
            }
            CmdRec::Dispatch { .. } | CmdRec::DispatchIndirect { .. } if !done => {
                let Some(p) = meta.pipelines.iter().find(|p| Some(p.handle) == bound) else { continue };
                let Some(stage) = p.stages.first() else { continue };
                if stage.hash == *first {
                    started |= nth == want;
                    nth += 1;
                }
                if !started {
                    continue;
                }
                let at = off.expect("a parameter offset before the dispatch") as usize;
                let block = whole[at..(at + 4096).min(whole.len())]
                    .as_chunks::<8>().0.iter()
                    .map(|c| u64::from_le_bytes(*c))
                    .collect();
                let groups = match c {
                    CmdRec::Dispatch { x, y, z } => Groups::Direct([*x, *y, *z]),
                    CmdRec::DispatchIndirect { buffer, offset } => Groups::Indirect(indirect_address(&meta, *buffer, *offset)),
                    _ => unreachable!(),
                };
                let module = open.blob(&stage.spirv).expect("module");
                jobs.push(Job { command: ci, hash: stage.hash.clone(), label: p.label.clone(), module, block, groups });
                // `ARCHDIFF_LAST_CMD=<n>`: `last` ends the chain only at or after command n (a chain through a second dispatch of `first`).
                done = stage.hash == *last && ci >= env("ARCHDIFF_LAST_CMD", 0) as usize;
            }
            _ => {}
        }
    }
    // The indirect mesh draws of the later submissions too (command numbers there are 100000 x submission + command).
    for (sj, later) in open.submissions.iter().enumerate().skip(si + 1) {
        for (ci, c) in later.iter().enumerate() {
            if let CmdRec::DrawMeshTasksIndirect { buffer, offset, .. } | CmdRec::DrawMeshTasksIndirectCount { buffer, offset, .. } = c {
                draws.push((100_000 * sj + ci, indirect_address(&meta, *buffer, *offset)));
            }
        }
    }
    (si, jobs, draws)
}

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE=<frame.vcap> and ARCHDIFF_CS=<hash>[,<hash>]"]
fn capture_cs() {
    let (Ok(path), Ok(list)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_CS")) else { return };
    let (first, last) = list.split_once(',').unwrap_or((&list, &list));
    let mut open = Opened::open(File::open(&path).expect("capture")).expect("open");
    if list == "list" {
        return list_dispatches(&open);
    }
    let (si, mut jobs, draws) = plan(&mut open, first, last, env("ARCHDIFF_DISPATCH", 0) as usize);
    if env("ARCHDIFF_RETRANSLATE", 0) != 0 {
        retranslate(&mut jobs);
    }
    let mut ranges: Vec<(u64, u64, String)> =
        open.meta.memory.iter().filter_map(|m| Some((m.device_address?, m.len, memory_section(m.base)))).collect();
    ranges.sort();
    println!("submission {si}: {} dispatches in the chain, {} indirect mesh draws after it", jobs.len(), draws.len());
    let mut rec = Recording { cap: Captured::new(open, ranges, Vec::new()), trace_left: 0, recent: Default::default(), miss_said: Default::default(), kept: Default::default(), kept_wins: Vec::new(), skewed: 0, written: HashMap::new(), stores: Vec::new(), images: None };
    // Root targets as they were at submission (`Meta::host_data`, what a replay writes back): the
    // memory sections were read after the frame, when the title may have rewritten them.
    let meta = rec.cap.open.meta.clone();
    let kept = rec.cap.open.blob(&meta.host_data_section).unwrap_or_default();
    let (mut spans, mut bytes) = (0usize, 0usize);
    for h in meta.host_data.iter().filter(|h| h.submission as usize <= si) {
        let Some(m) = meta.memory.iter().find(|m| (m.base..m.base + m.len).contains(&h.title)) else { continue };
        let Some(dev) = m.device_address.map(|d| d + h.title - m.base) else { continue };
        rec.kept_wins.push((m.device_address.unwrap(), m.device_address.unwrap() + m.len));
        let Some(src) = kept.get(h.at as usize..(h.at + h.len) as usize) else { continue };
        rec.kept.keep(dev, src.to_vec());
        spans += 1;
        bytes += src.len();
    }
    rec.kept_wins.sort_unstable();
    rec.kept_wins.dedup();
    println!("kept at submission: {spans} spans, {bytes} bytes indexed");
    // `ARCHDIFF_POKE=<device address>:<u32>,...`: words to serve in place of the captured ones (a
    // descriptor's stamp corrected, to see what the chain does with it).
    for poke in std::env::var("ARCHDIFF_POKE").unwrap_or_default().split(',').filter(|p| !p.is_empty()) {
        let (at, v) = poke.split_once(':').expect("ARCHDIFF_POKE=<address>:<value>");
        let hex = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).expect("hex");
        let (at, v) = (hex(at), hex(v) as u32);
        println!("poke {at:#x}: {:#x} -> {v:#x}", rec.cap.load(at, 4) as u32);
        (0..4u64).for_each(|k| { let _ = rec.written.insert(at + k, (v >> (8 * k)) as u8); });
    }
    let header = 0x7000_0000;
    // `ARCHDIFF_GUARD=real`: the capture's own guard table (+ the page directory with the switch on).
    if std::env::var("ARCHDIFF_GUARD").is_ok_and(|v| v == "real") {
        rec.cap.install_real(header);
    } else {
        rec.cap.install_guard(header);
    }
    let cap_groups = env("ARCHDIFF_GROUPS", 1 << 20);
    for job in &jobs {
        let mut block = job.block.clone();
        if block.len() > 62 {
            block[62] = header;
        }
        rec.cap.block = block;
        rec.cap.pd.job = job.hash[..8].to_owned();
        let groups = match job.groups {
            Groups::Direct(g) => g,
            Groups::Indirect(Some(a)) => [0, 4, 8].map(|o| rec.load(a + o, 4) as u32),
            Groups::Indirect(None) => [0, 0, 0],
        };
        let listed = |var: &str| std::env::var(var).is_ok_and(|v| v.split(',').any(|h| !h.is_empty() && job.hash.starts_with(h)));
        // `ARCHDIFF_RUN_ONLY=<hash,...>`: every other job of the chain is skipped (its groups still printed).
        if listed("ARCHDIFF_SKIP_CS") || (std::env::var_os("ARCHDIFF_RUN_ONLY").is_some() && !listed("ARCHDIFF_RUN_ONLY")) {
            println!("  cmd {:4} {} skipped groups {groups:?}", job.command, &job.hash[..8]);
            continue;
        }
        let local = local_size(&job.module);
        let threads = local[0] * local[1] * local[2];
        let total = (groups[0] * groups[1] * groups[2]).min(cap_groups);
        if env("ARCHDIFF_PLAN_ONLY", 0) != 0 {
            println!("  cmd {:4} {} {} groups {groups:?} x {local:?}", job.command, &job.hash[..8], job.label);
            continue;
        }
        let (s0, m0, t0, k0, d0) = (rec.stores.len(), rec.cap.misses, Instant::now(), rec.skewed, rec.cap.pd.brief());
        let prepared = crate::emitter::sim::prep::prepare(&job.module, &mut rec);
        rec.trace_left = if std::env::var("ARCHDIFF_TRACE").is_ok_and(|h| !h.is_empty() && job.hash.starts_with(&h)) { env("ARCHDIFF_TRACE_N", 64) as usize } else { 0 };
        if rec.trace_left > 0 {
            println!("    block[0..16] {:x?}", &rec.cap.block[..rec.cap.block.len().min(16)]);
        }
        let mut panics = 0;
        // `ARCHDIFF_HOST=32`: host subgroups of 32 (NVIDIA), scheduled per `ARCHDIFF_UNIT` (default the host width).
        let host = host_wave();
        let unit = super::wg_ab::sched_unit(host as usize);
        let mut why: Option<(u32, String)> = None;
        for n in 0..total {
            let g = [n % groups[0].max(1), n / groups[0].max(1) % groups[1].max(1), n / (groups[0] * groups[1]).max(1)];
            let invs: Vec<Vec<(u32, Val)>> = (0..threads).map(|i| group::builtins(i, local, g, host)).collect();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| group::run_prepared(&prepared, &invs, host, unit, &mut rec)));
            if let Err(e) = &r
                && why.is_none()
            {
                let text = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_owned()));
                why = Some((n, text.unwrap_or_default()));
            }
            panics += usize::from(r.is_err());
        }
        if let Some((n, text)) = why {
            println!("    first panic: group {n}: {}", text.chars().take(160).collect::<String>());
        }
        println!(
            "  cmd {:4} {} {:<56} groups {groups:?} x {local:?}: {} stores, {} misses (first {:x?}), {} skewed loads, {panics} panics, {:.1} s; guard dir/partial/alone {:?}",
            job.command,
            &job.hash[..8],
            job.label.chars().take(56).collect::<String>(),
            rec.stores.len() - s0,
            rec.cap.misses - m0,
            rec.cap.first_miss.take(),
            rec.skewed - k0,
            t0.elapsed().as_secs_f32(),
            rec.cap.pd.brief().iter().zip(d0).map(|(a, b)| a - b).collect::<Vec<_>>()
        );
        super::capture_miss::explain(&mut rec.cap, env("ARCHDIFF_MISSES", 6) as usize);
    }
    rec.cap.pd.report("chain");
    rec.cap.pd.report_views("chain");
    let mut nonzero = 0;
    for (k, (ci, a)) in draws.iter().enumerate() {
        let args = a.map(|a| [0, 4, 8].map(|o| rec.load(a + o, 4) as u32));
        nonzero += usize::from(args.is_some_and(|g| g[0] != 0));
        if k < env("ARCHDIFF_DRAWS", 24) as usize {
            println!("  draw cmd {ci} args at {a:x?}: {args:?}");
        }
    }
    println!("indirect mesh draws after the chain: {nonzero} of {} with x != 0", draws.len());
    draws_by_submission(&mut rec, si, &draws);
    let mut pages: BTreeMap<u64, (usize, Vec<(u64, u64)>)> = BTreeMap::new();
    for &(_, a, _, v) in &rec.stores {
        let e = pages.entry(a & !0xfff).or_default();
        e.0 += 1;
        if e.1.len() < 4 {
            e.1.push((a, v));
        }
    }
    println!("{} stores in {} pages", rec.stores.len(), pages.len());
    // `ARCHDIFF_STORE_LIST=<n>`: the first n stores of the chain, `address value (as f32)`.
    for &(_, a, _, v) in rec.stores.iter().take(env("ARCHDIFF_STORE_LIST", 0) as usize) {
        println!("  store {a:#x} {v:#x} {:?}", f32::from_bits(v as u32));
    }
    for (p, (n, some)) in pages.iter().take(env("ARCHDIFF_STORES", 40) as usize) {
        println!("  page {p:#x}: {n} stores, e.g. {some:x?}");
    }
}

/// `ARCHDIFF_CAPTURE` + `ARCHDIFF_ADDR=<hex device address>`: every command of the capture that
/// writes or names that address before `ARCHDIFF_UNTIL=<submission>` (copies, fills, dispatch
/// arguments), and which spans kept at submission cover it, with their first words.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE and ARCHDIFF_ADDR"]
fn capture_who_writes() {
    let (Ok(path), Ok(addr)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_ADDR")) else { return };
    let addr = u64::from_str_radix(addr.trim_start_matches("0x"), 16).expect("hex address");
    let until = env("ARCHDIFF_UNTIL", 2) as usize;
    let mut open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let meta = open.meta.clone();
    let m = meta.memory.iter().find(|m| m.device_address.is_some_and(|d| (d..d + m.len).contains(&addr)));
    println!("{addr:#x}: memory range {:x?}", m.map(|m| (m.base, m.len, m.device_address, m.buffer, m.buffer_offset)));
    let span = |buffer: u64, offset: u64, size: u64| indirect_address(&meta, buffer, offset).is_some_and(|d| (d..d + size.max(1)).contains(&addr));
    for (si, sub) in open.submissions.iter().enumerate().take(until) {
        for (ci, c) in sub.iter().enumerate() {
            let hit = match c {
                CmdRec::CopyBuffer { dst, dst_offset, size, .. } => span(*dst, *dst_offset, *size),
                _ => false,
            };
            if hit {
                println!("  submission {si} command {ci}: {c:?}");
            }
        }
    }
    let kept = open.blob(&meta.host_data_section).unwrap_or_default();
    for h in &meta.host_data {
        let Some(m) = meta.memory.iter().find(|m| (m.base..m.base + m.len).contains(&h.title)) else { continue };
        let Some(dev) = m.device_address.map(|d| d + h.title - m.base) else { continue };
        if (dev..dev + h.len).contains(&addr) {
            let at = (h.at + addr - dev) as usize;
            let words: Vec<u32> = kept.get(at..at + 32).unwrap_or(&[]).as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            println!("  kept before submission {}: title {:#x} len {:#x}, words at the address {words:x?}", h.submission, h.title, h.len);
        }
    }
}

/// `ARCHDIFF_HOST=<lanes>` (default 64): the host subgroup width the retranslation and the run assume.
fn host_wave() -> u32 {
    env("ARCHDIFF_HOST", 64)
}

/// `ARCHDIFF_RETRANSLATE=1`: every job's program from `shaders.rpf`, translated by this build's
/// emitter (with the run's switches) in place of the module the capture kept: whether a
/// translator change alters what the chain computes.
fn retranslate(jobs: &mut [Job]) {
    let wanted: std::collections::HashSet<String> = jobs.iter().map(|j| j.hash.clone()).collect();
    let made = retranslate_hashes(&wanted, victory_shader::native::HwStage::Cs);
    for job in jobs.iter_mut() {
        match made.get(&job.hash) {
            Some(m) => job.module = m.clone(),
            None => println!("  {} kept the captured module (not retranslated)", job.hash),
        }
    }
    println!("retranslated {} of {} programs", made.len(), wanted.len());
}

/// The `stage` programs of the containers `wanted` (content hashes) in `shaders.rpf`, translated
/// by this build's emitter with this process's switches.
pub(super) fn retranslate_hashes(
    wanted: &std::collections::HashSet<String>,
    stage: victory_shader::native::HwStage,
) -> HashMap<String, Vec<u8>> {
    let Some(data) = super::archive::open() else { panic!("no shaders.rpf (ARCHDIFF_ARCHIVE)") };
    let mut made: HashMap<String, Vec<u8>> = HashMap::new();
    for record in victory_game::sgd5::records(&data) {
        let Some(bytes) = record.unpack() else { continue };
        let hash = super::archive::hash16(&bytes);
        if !wanted.contains(&hash) || made.contains_key(&hash) {
            continue;
        }
        let Ok(container) = victory_shader::Container::parse(&bytes) else { continue };
        let Some(dxil) = container.part(victory_shader::FourCC::DXIL) else { continue };
        let Ok(programs) = victory_shader::native::native_programs(dxil.data) else { continue };
        let Some(program) = programs.into_iter().find(|p| p.stage == stage) else { continue };
        match victory_shader::emit::with_host_max_wave(host_wave(), || {
            victory_shader::emit::with_program(&hash, || crate::driver::translate_with_registers(&program))
        }) {
            Ok((module, _)) => drop(made.insert(hash, module)),
            Err(e) => println!("  retranslate {hash}: {e}"),
        }
    }
    made
}

/// The indirect mesh draws per submission: how many have `x != 0`, how many of their argument
/// addresses a *later* submission's draws use too (several views share one argument array, each
/// view's cull chain rewriting it: the capture, read after the frame, holds the last view's
/// counts there, not this one's), and how many this run stored. A view's own result is only in
/// the addresses no later view reuses, or in what this run computed.
fn draws_by_submission(rec: &mut Recording, si: usize, draws: &[(usize, Option<u64>)]) {
    let sub = |ci: usize| if ci >= 100_000 { ci / 100_000 } else { si };
    let mut last: HashMap<u64, usize> = HashMap::new();
    for &(ci, a) in draws {
        if let Some(a) = a {
            let s = last.entry(a).or_insert(0);
            *s = (*s).max(sub(ci));
        }
    }
    let stored: std::collections::HashSet<u64> = rec.stores.iter().map(|s| s.1).collect();
    // [draws, x != 0, args reused later, x != 0 among the ones not reused, stored by this run]
    let mut per: BTreeMap<usize, [usize; 5]> = BTreeMap::new();
    for &(ci, a) in draws {
        let e = per.entry(sub(ci)).or_default();
        e[0] += 1;
        let Some(a) = a else { continue };
        let x = rec.load(a, 4) as u32;
        let reused = last.get(&a).is_some_and(|&s| s > sub(ci));
        e[1] += usize::from(x != 0);
        e[2] += usize::from(reused);
        e[3] += usize::from(!reused && x != 0);
        e[4] += usize::from(stored.contains(&a));
    }
    println!("per submission: draws, x != 0, args reused by a later submission, x != 0 of the rest, stored by this run");
    for (s, [n, nz, reused, own_nz, st]) in per {
        println!("  sub {s:3}: {n:4} draws, {nz:4} x != 0, {reused:4} reused later, {own_nz:4} of {} own x != 0, {st:4} stored", n - reused);
    }
}
