//! A captured frame's real inputs for one mesh draw, run through the translated
//! module the capture holds (the module the title's run emitted):
//! `ARCHDIFF_CAPTURE=<frame.vcap> ARCHDIFF_MESH=<mesh hash> [ARCHDIFF_DRAW=<n>] cargo nextest
//! run -p victory-spirv-emit capture_mesh --run-ignored all --no-capture`.
//! Memory is read from the capture's ranges by device address (the stamped
//! descriptors name those); an address in none reads zero and is counted.

use std::collections::HashMap;
use std::fs::File;

use victory_vulkan::capture::model::memory_section;
use victory_vulkan::capture::{CmdRec, Opened};

use crate::emitter::sim::{self, Val, mem::Hooks};

pub(super) struct Captured {
    pub(super) open: Opened<File>,
    /// `(device address, len, section)` sorted by address.
    pub(super) ranges: Vec<(u64, u64, String)>,
    pub(super) cache: HashMap<String, Vec<u8>>,
    pub(super) block: Vec<u64>,
    pub(super) lane: u32,
    pub(super) misses: u64,
    pub(super) reads: u64,
    pub(super) first_miss: Option<u64>,
    /// Missed 4 KiB pages and how often each was missed (`capture_miss::explain`).
    pub(super) miss_pages: std::collections::BTreeMap<u64, u64>,
    /// The workgroup's output counts (lane 0 makes the allocation; see `run.rs`).
    pub(super) sync: Option<Vec<u32>>,
    /// Bytes served before the capture's memory: the pointer guard's table ([`Captured::install_guard`]).
    pub(super) pokes: HashMap<u64, u8>,
    /// Whole-workgroup runs: the invocation now running, every data load `(invocation, address, bytes)`
    /// when tracing, and the guard's refusals per invocation (its counter at `header + 8`).
    pub(super) current: usize,
    pub(super) trace: Option<Vec<(usize, u64, u32)>>,
    pub(super) refused: HashMap<usize, u64>,
    pub(super) header: u64,
    /// `VICTORY_PTR_PAGEDIR` proof: the real directory, decision counters and digests (`pagedir_proof`).
    pub(super) pd: super::pagedir_proof::Probe,
}

impl Captured {
    /// Captured memory `ranges` of `open`, with the root parameter `block`.
    pub(super) fn new(open: Opened<File>, ranges: Vec<(u64, u64, String)>, block: Vec<u64>) -> Self {
        Captured { open, ranges, cache: HashMap::new(), block, lane: 0, misses: 0, reads: 0, first_miss: None, miss_pages: Default::default(), sync: None, pokes: HashMap::new(), current: 0, trace: None, refused: HashMap::new(), header: 0, pd: Default::default() }
    }

    /// A guard table at `header` that admits every address from 0x1_0000 up (as `fake::Mem::install_guard`):
    /// the capture holds the title's memory, not the guard table our process kept.
    pub(super) fn install_guard(&mut self, header: u64) {
        let table = header + 0x1_0000;
        let mut poke = |at: u64, n: u64, v: u64| (0..n).for_each(|k| drop(self.pokes.insert(at + k, (v >> (8 * k)) as u8)));
        poke(header, 8, table);
        for at in (table..table + 8192).step_by(8) {
            poke(at, 8, 0);
        }
        poke(table + 4096, 4, 0);
        poke(table + 4104, 8, 0x1_0000);
        poke(table + 4112, 8, u64::MAX);
        // `VICTORY_PTR_PAGEDIR`: the admit-all directory (`fake::FAKE_DIR`, not complete).
        let flags = victory_shader::emit::PAGEDIR_PRESENT;
        poke(header + u64::from(victory_shader::emit::PAGEDIR_HEADER_AT), 8, super::fake::FAKE_DIR | flags);
    }

    /// A guard table at `header` admitting exactly `ranges` `(base, span)` (no hot entries).
    pub(super) fn install_table(&mut self, header: u64, ranges: &[(u64, u64)]) {
        let table = header + 0x1_0000;
        self.header = header;
        let mut poke = |at: u64, n: u64, v: u64| (0..n).for_each(|k| drop(self.pokes.insert(at + k, (v >> (8 * k)) as u8)));
        poke(header, 8, table);
        poke(header + 8, 8, 0);
        // No page directory: an exact table is checked by the scan alone.
        poke(header + u64::from(victory_shader::emit::PAGEDIR_HEADER_AT), 8, 0);
        for (k, (base, span)) in ranges.iter().enumerate().take(256) {
            poke(table + 16 * k as u64, 8, *base);
            poke(table + 16 * k as u64 + 8, 8, *span);
        }
        poke(table + 4096, 4, ranges.len().min(256) as u64);
        // The two widest ranges also go in the hot slots as `(base, end)`: with two or
        // fewer entries the guard checks only those.
        let mut wide: Vec<(u64, u64)> = ranges.to_vec();
        wide.sort_by_key(|r| std::cmp::Reverse(r.1));
        for k in 0..2u64 {
            let (b, e) = wide.get(k as usize).map_or((0, 0), |r| (r.0, r.0.saturating_add(r.1)));
            poke(table + 4104 + 16 * k, 8, b);
            poke(table + 4112 + 16 * k, 8, e);
        }
    }

    pub(super) fn bytes_at(&mut self, address: u64, n: usize) -> Option<Vec<u8>> {
        let i = self.ranges.partition_point(|r| r.0 <= address).checked_sub(1)?;
        let (base, len, section) = self.ranges[i].clone();
        if address + n as u64 > base + len {
            return None;
        }
        if !self.cache.contains_key(&section) {
            let b = self.open.blob(&section).ok()?;
            self.cache.insert(section.clone(), b);
        }
        let blob = &self.cache[&section];
        let at = (address - base) as usize;
        blob.get(at..at + n).map(<[u8]>::to_vec)
    }
}

impl Hooks for Captured {
    fn storage(&mut self, _set: u32, _binding: u32) -> Option<Vec<u64>> {
        Some(self.block.clone())
    }
    fn load(&mut self, address: u64, bytes: u32) -> u64 {
        self.reads += 1;
        let data = !self.pokes.contains_key(&address) && !super::fake::in_fake_dir(address);
        if let Some(v) = self.pd.load(self.current, self.header, address, bytes, data) {
            return v;
        }
        if self.pokes.contains_key(&address) {
            return (0..u64::from(bytes)).fold(0, |v, k| v | u64::from(self.pokes.get(&(address + k)).copied().unwrap_or(0)) << (8 * k));
        }
        if super::fake::in_fake_dir(address) {
            return 0x5555_5555_5555_5555 >> (64 - 8 * bytes.min(8));
        }
        if let Some(t) = self.trace.as_mut() {
            t.push((self.current, address, bytes));
        }
        let v = match self.bytes_at(address, bytes as usize) {
            Some(b) => b.iter().enumerate().fold(0, |v, (k, x)| v | u64::from(*x) << (8 * k)),
            None => {
                self.misses += 1;
                self.first_miss.get_or_insert(address);
                *self.miss_pages.entry(address & !0xfff).or_default() += 1;
                0
            }
        };
        self.pd.loaded(self.current, address, bytes, v);
        v
    }
    fn store(&mut self, address: u64, bytes: u32, value: u64) {
        if self.header != 0 && address == self.header + 8 {
            *self.refused.entry(self.current).or_default() += 1;
        } else if !self.pokes.contains_key(&address) {
            self.pd.store(self.current, address, bytes, value);
        }
    }
    fn invocation(&mut self, index: usize) {
        self.current = index;
    }
    fn step_limit(&self) -> u64 {
        2_000_000
    }
    fn lane(&self) -> u32 {
        self.lane
    }
    fn mesh_sync(&mut self) -> Option<Vec<u32>> {
        self.sync.clone()
    }
}

pub(super) fn vec3(a: [u32; 3]) -> Val {
    Val::Comp(a.iter().map(|x| Val::Int(*x)).collect())
}

/// The `want`-th mesh draw of `mesh` in the capture at `path`: the captured memory as hooks,
/// the translated mesh module the run emitted, and the draw's group counts.
pub(super) fn open_draw(path: &str, mesh: &str, want: usize) -> (Captured, Vec<u8>, [u32; 3]) {
    let mut open = Opened::open(File::open(path).expect("capture")).expect("open");
    let meta = open.meta.clone();
    let mut ranges: Vec<(u64, u64, String)> = meta
        .memory
        .iter()
        .filter_map(|m| Some((m.device_address?, m.len, memory_section(m.base))))
        .collect();
    ranges.sort();
    println!("{} memory ranges with a device address of {}", ranges.len(), meta.memory.len());
    // Find the want-th draw_mesh_tasks bound to the pipeline whose mesh stage is `mesh`.
    let (mut bound, mut ring, mut seen) = (None::<u64>, None::<u64>, 0usize);
    let (mut last_dyn, mut last_off) = (None::<(Vec<u64>, Vec<u32>)>, None::<(Vec<u32>, Vec<u64>)>);
    let mut chosen = None;
    'subs: for (si, sub) in open.submissions.iter().enumerate() {
        for (ci, c) in sub.iter().enumerate() {
            // An indirect mesh draw: its first record, as kept at submission (`meta.host_args`).
            let kept = |n: u32| {
                meta.host_args.iter().find(|a| a.submission as usize == si && a.command as usize == ci).and_then(|a| {
                    let s = a.stride.max(12) as usize * n as usize;
                    a.bytes.get(s..s + 12).map(|w| [0, 4, 8].map(|o| u32::from_le_bytes(w[o..o + 4].try_into().unwrap())))
                })
            };
            let groups = match c {
                CmdRec::DrawMeshTasks { x, y, z } => Some([*x, *y, *z]),
                CmdRec::DrawMeshTasksIndirect { .. } | CmdRec::DrawMeshTasksIndirectCount { .. } => kept(0).or(Some([0, 1, 1])),
                _ => None,
            };
            match c {
                CmdRec::BindPipeline { compute: false, pipeline, .. } => bound = Some(*pipeline),
                CmdRec::PushDescriptorBuffer { buffer, offset, .. }
                    if meta.buffers.iter().any(|b| b.handle == *buffer && b.kind == "ring") =>
                {
                    ring = Some(*offset)
                }
                CmdRec::BindDescriptorSets { dynamic_offsets, sets, .. } if !dynamic_offsets.is_empty() => {
                    last_dyn = Some((sets.clone(), dynamic_offsets.clone()));
                }
                CmdRec::SetDescriptorOffsets { slots, offsets, .. } => last_off = Some((slots.clone(), offsets.clone())),
                _ if groups.is_some() => {
                    let [x, y, z] = groups.expect("checked");
                    let p = meta.pipelines.iter().find(|p| Some(p.handle) == bound);
                    if p.is_some_and(|p| p.stages.iter().any(|s| s.hash == *mesh)) {
                        if seen == want {
                            println!("submission {si} command {ci} {}: bind dyn {last_dyn:x?} offsets {last_off:x?} ring push {ring:x?}", c.name());
                            ring = ring.or(last_off.as_ref().and_then(|o| o.1.first().copied())).or(last_dyn.as_ref().and_then(|d| d.1.first().map(|v| u64::from(*v))));
                            chosen = Some((p.unwrap().clone(), ring, [x, y, z]));
                            break 'subs;
                        }
                        seen += 1;
                    }
                }
                _ => {}
            }
        }
    }
    let Some((pipeline, ring, groups)) = chosen else {
        let some: std::collections::BTreeSet<&str> = meta.pipelines.iter().flat_map(|p| p.stages.iter().map(|s| s.hash.as_str())).collect();
        panic!("no such draw (found {seen}); {} pipelines, stage hashes e.g. {:?}", meta.pipelines.len(), some.iter().take(400).collect::<Vec<_>>())
    };
    let ring = ring.expect("a ring push before the draw");
    println!("draw {want}: pipeline {:#x} {} groups {groups:?} ring offset {ring:#x}", pipeline.handle, pipeline.label);
    // One whole-ring blob (`meta.ring[0]`, `ring.bin`); the draw reads the slice at `ring`.
    let Some(whole) = meta.ring.first().map(|r| open.blob(&r.section).expect("ring blob")) else {
        panic!("this capture holds no parameter ring (meta.ring empty): taken before the descriptor-offsets fix in framecap/collect.rs, capture again")
    };
    let bytes = whole[ring as usize..(ring as usize + 4096).min(whole.len())].to_vec();
    let block: Vec<u64> = bytes.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    println!("ring slice {} bytes; slots 0..16: {:x?}", bytes.len(), &block[..block.len().min(16)]);
    let stage = pipeline.stages.iter().find(|s| s.hash == *mesh).expect("mesh stage");
    let module = open.blob(&stage.spirv).expect("module");
    let cap = Captured::new(open, ranges, block);
    (cap, module, groups)
}

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE=<frame.vcap> and ARCHDIFF_MESH=<hash>"]
fn capture_mesh() {
    let (Ok(path), Ok(mesh)) = (std::env::var("ARCHDIFF_CAPTURE"), std::env::var("ARCHDIFF_MESH")) else { return };
    let want: usize = std::env::var("ARCHDIFF_DRAW").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let (mut cap, module, groups) = open_draw(&path, &mesh, want);
    for group in 0..groups[0].min(4) {
        let g = [group, 0, 0];
        for lane in [0u32, 1, 2, 31, 32, 63, 64, 127] {
            cap.lane = lane % 32;
            let builtins = [(41, Val::Int(lane % 32)), (29, Val::Int(lane)), (26, vec3(g)), (27, vec3([lane, 0, 0]))];
            let (m0, r0) = (cap.misses, cap.reads);
            let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sim::run_hooked(&module, &builtins, &mut cap)));
            match out {
                Ok(o) => {
                    let mut vecs = Vec::new();
                    for v in o.vars.values() {
                        collect(v, &mut vecs);
                    }
                    vecs.truncate(8);
                    println!("group {group} lane {lane}: reads {} misses {} first miss {:#x?}; vec4s {vecs:?}", cap.reads - r0, cap.misses - m0, cap.first_miss);
                }
                Err(_) => println!("group {group} lane {lane}: sim panicked"),
            }
        }
    }
}

fn collect(v: &Val, out: &mut Vec<[f32; 4]>) {
    let Val::Comp(items) = v else { return };
    let f: Vec<Option<f32>> = items.iter().map(|x| if let Val::Float(f) = x { Some(*f) } else { None }).collect();
    if let [Some(a), Some(b), Some(c), Some(d)] = f[..] {
        if a != 0.0 || b != 0.0 || c != 0.0 {
            out.push([a, b, c, d]);
        }
        return;
    }
    items.iter().for_each(|x| collect(x, out));
}

/// Which draws use which mesh pipelines in a capture: `ARCHDIFF_CAPTURE=<vcap>`.
#[test]
#[ignore = "needs ARCHDIFF_CAPTURE=<frame.vcap>"]
fn capture_mesh_draws() {
    let Ok(path) = std::env::var("ARCHDIFF_CAPTURE") else { return };
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let mut bound = None::<u64>;
    let mut count: std::collections::BTreeMap<(String, &'static str), u32> = Default::default();
    for sub in &open.submissions {
        for c in sub {
            match c {
                CmdRec::BindPipeline { compute: false, pipeline, .. } => bound = Some(*pipeline),
                CmdRec::DrawMeshTasks { .. } | CmdRec::DrawMeshTasksIndirect { .. } | CmdRec::DrawMeshTasksIndirectCount { .. } => {
                    let p = open.meta.pipelines.iter().find(|p| Some(p.handle) == bound);
                    let name = p.map_or("?".into(), |p| p.stages.iter().map(|s| format!("{}:{}", s.stage, s.hash)).collect::<Vec<_>>().join("+"));
                    *count.entry((name, c.name())).or_default() += 1;
                }
                _ => {}
            }
        }
    }
    for ((n, k), v) in count.iter().take(60) {
        println!("{v:5} {k} {n}");
    }
}

#[test]
#[ignore = "needs ARCHDIFF_CAPTURE=<frame.vcap>"]
fn capture_buffers() {
    let Ok(path) = std::env::var("ARCHDIFF_CAPTURE") else { return };
    let open = Opened::open(File::open(&path).expect("capture")).expect("open");
    let mut kinds: std::collections::BTreeMap<&str, u32> = Default::default();
    for b in &open.meta.buffers {
        *kinds.entry(&b.kind).or_default() += 1;
    }
    println!("kinds {kinds:?}");
    for b in open.meta.buffers.iter().filter(|b| b.kind != "import") {
        println!("buffer {:#x} {} size {:#x} content {:?}", b.handle, b.kind, b.size, b.content);
    }
    println!("ring recs {} sets {:?}", open.meta.ring.len(), open.meta.sets.iter().take(6).collect::<Vec<_>>());
}
