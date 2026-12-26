//! A byte-level reference model of the shadow protocol: one title range, a host copy, a shadow copy,
//! a queue of GPU stores recorded with the placement the recorder saw, and CPU accesses. It runs the
//! same decision functions as the lifecycle (`plan.rs`, `table.rs`, `coherence.rs`) and checks the
//! only property that matters: every read, by either side, returns the last value stored, in program
//! order. The tests are the proof on the CPU; `tests_hazard` shows what the rule "create only with the
//! GPU idle" is for.

use super::coherence::{Cause, State, demotion, edges_changed, may_create, poison_bytes, readback_bytes};
use super::edge::{Change, MAX_RUNS, patches_max};
use super::plan::{Cover, Plan};

pub(super) const BASE: u64 = 0x7000_0000;
pub(super) const N: usize = 0x40000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Where {
    Host,
    /// The shadow of this generation (a store that executes after the shadow went home is lost).
    Shadow(u32),
}

struct Cmd {
    placed: Where,
    at: usize,
    bytes: Vec<u8>,
}

struct Sh {
    plan: Plan,
    generation: u32,
    state: State,
    dev: Vec<u8>,
    /// `(offset in range, host bytes at creation)` per edge.
    edges: Vec<(usize, Vec<u8>)>,
}

pub(super) struct World {
    pub host: Vec<u8>,
    sh: Option<Sh>,
    queue: Vec<Cmd>,
    /// The value every read must return.
    pub truth: Vec<u8>,
    banned: Vec<(u64, u64)>,
    generation: u32,
    pub faults: u32,
    pub demotions: Vec<Cause>,
    /// `VICTORY_VRAM_SHADOW_EDGE=adopt`: a changed edge is taken into the shadow, which stays live.
    pub edge_adopt: bool,
    pub adopted: u32,
    /// Adoptions allowed and runs one change may have (`scratch.rs` raises both for a GPU scratch range; the real defaults are 8 and 64).
    pub edge_limits: (u32, usize),
}

fn off(a: u64) -> usize {
    (a - BASE) as usize
}

impl World {
    pub(super) fn new() -> World {
        let host: Vec<u8> = (0..N).map(|i| (i * 7 + 3) as u8).collect();
        World { truth: host.clone(), host, sh: None, queue: Vec::new(), banned: Vec::new(), generation: 0, faults: 0, demotions: Vec::new(), edge_adopt: false, adopted: 0, edge_limits: (u32::MAX, MAX_RUNS) }
    }

    /// The cool-down of every ban is over (`bans.rs`): the ranges may be shadowed again.
    pub(super) fn lift_bans(&mut self) {
        self.banned.clear();
    }

    pub(super) fn live(&self) -> bool {
        self.sh.as_ref().is_some_and(|s| s.state == State::Live)
    }

    /// `wait_gpu`: every recorded store runs, in order.
    pub(super) fn execute_all(&mut self) {
        for c in std::mem::take(&mut self.queue) {
            match c.placed {
                Where::Host => self.host[c.at..c.at + c.bytes.len()].copy_from_slice(&c.bytes),
                Where::Shadow(g) => {
                    if let Some(s) = self.sh.as_mut().filter(|s| s.generation == g) {
                        let o = c.at + BASE as usize - s.plan.start as usize;
                        s.dev[o..o + c.bytes.len()].copy_from_slice(&c.bytes);
                    }
                }
            }
        }
    }

    /// Creates a shadow over `[start, start+len)`. `force`: skip the idle check (the hazard test).
    pub(super) fn create(&mut self, start: u64, len: u64, force: bool) -> bool {
        let Ok(plan) = Plan::of(start, len, 4096, N as u64, 1) else { return false };
        self.create_plan(plan, force)
    }

    /// A small shadow (`VICTORY_VRAM_SHADOW_SMALL`): nothing trapped, the host bytes are the baseline.
    pub(super) fn create_small(&mut self, start: u64, len: u64) -> bool {
        let Ok(plan) = Plan::small(start, len, 1024, N as u64) else { return false };
        self.create_plan(plan, false)
    }

    /// A trapped shadow whose edges keep the host's bytes (`named.rs`).
    pub(super) fn create_kept(&mut self, plan: Plan) -> bool {
        let edges = plan.edges().iter().map(|&(s, l)| ((s - plan.start) as usize, self.host[off(s)..off(s) + l as usize].to_vec())).collect();
        self.create_with(plan, false, Some(edges))
    }

    fn create_plan(&mut self, plan: Plan, force: bool) -> bool {
        self.create_with(plan, force, None)
    }

    fn create_with(&mut self, plan: Plan, force: bool, kept: Option<Vec<(usize, Vec<u8>)>>) -> bool {
        let banned = self.banned.iter().any(|&(s, e)| s < plan.end && plan.start < e);
        if !(force || may_create(self.queue.is_empty(), banned, self.sh.is_some())) {
            return false;
        }
        self.generation += 1;
        let dev = self.host[off(plan.start)..off(plan.end)].to_vec();
        // The edge bytes are the shadow's now: the host copy is poisoned, so a CPU store of any value
        // (a memset of zeros over zeros included) differs from it at the next check.
        let edges = if let Some(kept) = kept {
            kept
        } else if plan.is_small() {
            vec![(0, self.host[off(plan.start)..off(plan.end)].to_vec())]
        } else {
            plan.edges()
                .iter()
                .map(|&(s, l)| {
                    let poison = poison_bytes(l as usize);
                    self.host[off(s)..off(s) + l as usize].copy_from_slice(&poison);
                    ((s - plan.start) as usize, poison)
                })
                .collect()
        };
        self.sh = Some(Sh { plan, generation: self.generation, state: State::Live, dev, edges });
        true
    }

    /// Where the recorder's address resolution sends `[address, address+len)`.
    pub(super) fn resolve(&mut self, address: u64, len: u64) -> Where {
        let Some(s) = &self.sh else { return Where::Host };
        match s.plan.cover(address, len) {
            Cover::Outside => Where::Host,
            Cover::Inside if s.state == State::Live => Where::Shadow(s.generation),
            Cover::Inside => Where::Host,
            Cover::Straddles => {
                self.demote(Cause::Straddle);
                Where::Host
            }
        }
    }

    pub(super) fn gpu_write(&mut self, address: u64, bytes: &[u8]) {
        let placed = self.resolve(address, bytes.len() as u64);
        let at = off(address);
        self.truth[at..at + bytes.len()].copy_from_slice(bytes);
        self.queue.push(Cmd { placed, at, bytes: bytes.to_vec() });
    }

    /// A GPU load after everything recorded so far has run.
    pub(super) fn gpu_read(&mut self, address: u64, len: usize) -> Vec<u8> {
        let placed = self.resolve(address, len as u64);
        self.execute_all();
        let at = off(address);
        match placed {
            Where::Host => self.host[at..at + len].to_vec(),
            Where::Shadow(_) => {
                let s = self.sh.as_ref().expect("a live shadow");
                let o = at + BASE as usize - s.plan.start as usize;
                s.dev[o..o + len].to_vec()
            }
        }
    }

    fn touches_trap(&self, address: u64, len: usize) -> bool {
        self.sh.as_ref().is_some_and(|s| s.state == State::Live && s.plan.lo < s.plan.hi && s.plan.lo < address + len as u64 && address < s.plan.hi)
    }

    /// A CPU store (the title's, after its own fence: the GPU work recorded so far has run).
    pub(super) fn cpu_write(&mut self, address: u64, bytes: &[u8]) {
        self.execute_all();
        if self.touches_trap(address, bytes.len()) {
            self.faults += 1;
            self.demote(Cause::Cpu { write: true, ours: false });
        }
        let at = off(address);
        self.host[at..at + bytes.len()].copy_from_slice(bytes);
        self.truth[at..at + bytes.len()].copy_from_slice(bytes);
    }

    /// True while a live shadow keeps part of `[address, address+len)` on an untrapped edge: a CPU read
    /// there returns the poison, the documented hole (nothing can trap a read of less than a page).
    pub(super) fn reads_edge(&self, address: u64, len: usize) -> bool {
        self.sh.as_ref().is_some_and(|s| {
            s.state == State::Live && s.plan.edges().iter().any(|&(a, l)| a < address + len as u64 && address < a + l)
        })
    }

    pub(super) fn cpu_read(&mut self, address: u64, len: usize) -> Vec<u8> {
        self.execute_all();
        if self.touches_trap(address, len) {
            self.faults += 1;
            self.demote(Cause::Cpu { write: false, ours: false });
        }
        let at = off(address);
        self.host[at..at + len].to_vec()
    }

    /// Our writer of title bytes through the backing (DirectStorage): host and shadow both get them.
    pub(super) fn backing_write(&mut self, address: u64, bytes: &[u8]) {
        self.execute_all();
        self.tick(); // a CPU store on an edge is noticed before the loader's bytes land
        let at = off(address);
        self.host[at..at + bytes.len()].copy_from_slice(bytes);
        self.truth[at..at + bytes.len()].copy_from_slice(bytes);
        if let Some(s) = self.sh.as_mut().filter(|s| s.state == State::Live) {
            for (i, &b) in bytes.iter().enumerate() {
                let a = address + i as u64;
                if s.plan.start <= a && a < s.plan.end {
                    s.dev[(a - s.plan.start) as usize] = b;
                }
            }
            // Bytes the loader put on an edge are the truth in both copies: the baseline follows.
            let base = off(s.plan.start);
            for (o, baseline) in s.edges.iter_mut() {
                let n = baseline.len();
                baseline.copy_from_slice(&self.host[base + *o..base + *o + n]);
            }
        }
    }

    /// The tick's refresh of a small shadow: the shadow's bytes into the host copy, which is the new baseline.
    pub(super) fn refresh(&mut self) {
        let Some(s) = self.sh.as_mut().filter(|s| s.state == State::Live && s.plan.is_small()) else { return };
        let at = off(s.plan.start);
        self.host[at..at + s.dev.len()].copy_from_slice(&s.dev);
        s.edges = vec![(0, s.dev.clone())];
    }

    /// The once-a-second edge check.
    pub(super) fn tick(&mut self) {
        let Some(s) = self.sh.as_ref().filter(|s| s.state == State::Live) else { return };
        let changes: Vec<Change> = s
            .edges
            .iter()
            .filter_map(|(o, base)| {
                let at = off(s.plan.start) + o;
                let now = self.host[at..at + base.len()].to_vec();
                edges_changed(base, &now).then(|| Change { off: *o as u64, base: base.clone(), now })
            })
            .collect();
        if changes.is_empty() {
            return;
        }
        if self.edge_adopt
            && self.adopted < self.edge_limits.0
            && let Some(patch) = patches_max(&changes, self.edge_limits.1)
        {
            let s = self.sh.as_mut().expect("live");
            for (o, bytes) in patch {
                s.dev[o as usize..o as usize + bytes.len()].copy_from_slice(&bytes);
            }
            for c in changes {
                if let Some((_, b)) = s.edges.iter_mut().find(|(o, _)| *o as u64 == c.off) {
                    *b = c.now;
                }
            }
            self.adopted += 1;
            return;
        }
        self.demote(Cause::EdgeWrite);
    }

    /// The title mapped other pages over the range: the shadow is dropped without a copy.
    pub(super) fn remap(&mut self) {
        let range = self.sh.as_ref().map(|s| (off(s.plan.start), off(s.plan.end)));
        self.demote(Cause::Remap);
        // The pages now there hold whatever they hold (never our poison, never the old bytes).
        if let Some((a, b)) = range {
            for i in a..b {
                self.host[i] ^= 0x55;
                self.truth[i] = self.host[i];
            }
        }
    }

    pub(super) fn demote(&mut self, cause: Cause) {
        let Some(mut s) = self.sh.take() else { return };
        self.demotions.push(cause);
        let d = demotion(cause);
        s.state = State::Demoting;
        // The window is retracted (new records go host), then the GPU is waited for.
        self.sh = Some(s);
        self.execute_all();
        let s = self.sh.take().expect("just put back");
        if d.readback {
            let edges: Vec<(usize, &[u8], &[u8])> = s
                .edges
                .iter()
                .map(|(o, base)| {
                    let at = off(s.plan.start) + o;
                    (*o, base.as_slice(), &self.host[at..at + base.len()])
                })
                .collect();
            let bytes = readback_bytes(&s.dev, d.keep_cpu_edges, &edges);
            let at = off(s.plan.start);
            // Interior only: the edges' host bytes are the CPU's, and the shadow's changed edge
            // bytes were already kept by `readback_bytes`.
            self.host[at..at + bytes.len()].copy_from_slice(&bytes);
        }
        if d.ban {
            self.banned.push((s.plan.start, s.plan.end));
        }
    }

    /// Every byte of host (after a demotion) and shadow (while live) agrees with the truth.
    pub(super) fn assert_coherent(&mut self, ctx: &str) {
        self.execute_all();
        let diff = |what: &str, got: &[u8], want: &[u8], base: usize| {
            if let Some(i) = got.iter().zip(want).position(|(g, w)| g != w) {
                panic!("{ctx}: {what} differs at {:#x}: {:#x}, the truth is {:#x}", BASE as usize + base + i, got[i], want[i]);
            }
        };
        match &self.sh {
            None => diff("host (no shadow)", &self.host, &self.truth, 0),
            Some(s) => {
                let (a, b) = (off(s.plan.start), off(s.plan.end));
                diff("shadow", &s.dev, &self.truth[a..b], a);
                diff("host before the range", &self.host[..a], &self.truth[..a], 0);
                diff("host after the range", &self.host[b..], &self.truth[b..], b);
            }
        }
    }
}
