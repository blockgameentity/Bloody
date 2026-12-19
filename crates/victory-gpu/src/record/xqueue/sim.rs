//! A deterministic two-lane queue simulator around [`Model`]: the title's
//! queue events come in a random interleaving, a release worker lags behind at
//! random, two simulated GPU lanes run their submissions in order once their
//! timeline waits are met, and a shared root-parameter ring is allocated at
//! *call* time with the real reuse rule (`victory_vulkan::slice_carry::claim`).
//!
//! Every run checks: no deadlock (everything issued and completed, no hold
//! left), each title queue's submissions in program order on the GPU, every
//! queue `Wait` after the work before the `Signal` it matched (or issued only
//! after the CPU set it matched), a fence told late only once the GPU passed
//! its signal's work, every GPU wait naming an issued value, and no ring slice
//! reused while a submission naming it is unissued or unfinished on its lane.

use victory_vulkan::slice_carry::{Claim, carry, claim, pending};

use super::model::{Admit, Callback, Model, Next, Point, Ticket, Told};
use crate::record::submit2::QueueLane;

/// splitmix64: a seeded, dependency-free generator.
pub(super) struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next() % n }
    }
    pub fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

/// One title event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ev {
    /// A submission (`sub`: its id) for `lane`, naming `slices` ring slices.
    Submit { sub: usize, lane: QueueLane, slices: usize },
    Signal { fence: usize, value: u64 },
    Wait { fence: usize, value: u64 },
    /// The CPU sets a fence (only the CPU actor).
    CpuSet { fence: usize, value: u64 },
}

/// The title: per actor (title queue, or the CPU when `queue` is `None`) its events in program order.
#[derive(Clone, Debug, Default)]
pub(super) struct Program {
    pub actors: Vec<(Option<usize>, Vec<Ev>)>,
    pub subs: usize,
}

/// How the simulated system is set up.
#[derive(Clone, Copy, Debug)]
pub(super) struct Config {
    /// Holds on (the model's Wait-before-Signal answer).
    pub holds: bool,
    /// Fences told when the GPU passes the signal's work (else at the call).
    pub late: bool,
    pub ring: u64,
    /// Percent chance the worker runs after an event.
    pub worker_eager: u64,
    /// `VICTORY_SUBMIT_ASYNC`: every submission is queued and issued by the worker, and the title
    /// blocks (the worker runs) while more than `(subs, slices)` are unissued. `None` = issue at the call.
    pub defer: Option<(u64, u64)>,
}

struct Node {
    sub: usize,
    waits: Point,
    vc: Point,
}

/// What a run saw.
#[derive(Debug, Default)]
pub(super) struct Outcome {
    pub violations: Vec<String>,
    pub deadlocked: bool,
    pub holds: u64,
    pub cross_waits: u64,
    pub skips: u64,
    pub abandoned: u64,
    pub forced: u64,
    pub wait_before_signal: u64,
    /// Per submission: submissions of the other lane it is unordered with on
    /// the GPU (may overlap); filled by [`run_checked`] only.
    pub concurrent: Vec<usize>,
    /// Most deferred submissions unissued at once (`Config::defer`).
    pub max_unissued: u64,
    /// Admissions that went over the cap because a queue was held.
    pub bypassed: u64,
    /// Ordered callbacks made and run.
    pub callbacks: (usize, usize),
}

/// What each submission id became: its lane, value and the event ordinal it was issued at.
#[derive(Clone, Copy, Default)]
struct Issued {
    at: Option<(usize, u64)>,
    ordinal: usize,
}

struct Sim<'a> {
    cfg: Config,
    model: Model<usize>,
    lanes: [Vec<Node>; 2],
    done: [u64; 2],
    issued: Vec<Issued>,
    cpu: std::collections::HashMap<usize, u64>,
    late: Vec<(usize, u64, Point)>,
    stamps: Vec<[u64; 2]>,
    lap_of: Vec<u64>,
    namers: Vec<Vec<usize>>,
    sub_slices: Vec<Vec<(usize, u64)>>,
    turn: u64,
    ordinal: usize,
    out: &'a mut Outcome,
    prog: &'a Program,
    /// Ordered callbacks that ran: `(queue, last submission before it, where the queue stood)`.
    ran: std::sync::Arc<parking_lot::Mutex<Vec<(usize, usize, Point)>>>,
    made: usize,
}

impl Sim<'_> {
    fn gpu_step(&mut self, rng: &mut Rng) -> bool {
        let first = rng.below(2) as usize;
        for l in [first, 1 - first] {
            let n = self.done[l] as usize;
            if let Some(node) = self.lanes[l].get(n)
                && node.waits[1 - l] <= self.done[1 - l]
            {
                self.done[l] += 1;
                self.tell_due();
                return true;
            }
        }
        false
    }

    fn tell_due(&mut self) {
        let done = self.done;
        let due: Vec<_> = self.late.iter().copied().filter(|(_, _, p)| p[0] <= done[0] && p[1] <= done[1]).collect();
        self.late.retain(|(_, _, p)| !(p[0] <= done[0] && p[1] <= done[1]));
        for (fence, value, _) in due {
            self.check_told(fence, value);
            self.set_cpu(fence, value);
        }
    }

    /// A fence told late: every submission before its signal (program order)
    /// must be complete on the GPU.
    fn check_told(&mut self, fence: usize, value: u64) {
        let prog = self.prog;
        for (_, evs) in &prog.actors {
            let Some(p) = evs.iter().position(|e| *e == Ev::Signal { fence, value }) else { continue };
            for e in &evs[..p] {
                if let Ev::Submit { sub, .. } = *e
                    && !self.complete(sub)
                {
                    self.out.violations.push(format!("fence {fence}={value} told before sub {sub} completed"));
                }
            }
        }
    }

    fn set_cpu(&mut self, fence: usize, value: u64) {
        let v = self.cpu.entry(fence).or_insert(0);
        *v = (*v).max(value);
        self.model.cpu_reached(fence, value);
    }

    fn tell(&mut self, fence: usize, value: u64, point: Point) {
        if self.cfg.late {
            self.late.push((fence, value, point));
            self.tell_due();
        } else {
            self.set_cpu(fence, value);
        }
    }

    fn issue(&mut self, t: Ticket<usize>) {
        let (l, o) = (t.lane.index(), t.lane.other().index());
        if t.waits[o] > self.lanes[o].len() as u64 {
            self.out.violations.push(format!("sub {} waits on unissued {:?}", t.payload, t.waits));
        }
        let value = self.lanes[l].len() as u64 + 1;
        let mut vc = self.lanes[l].last().map_or([0, 0], |n| n.vc);
        vc[l] = value;
        if t.waits[o] > 0 {
            let w = &self.lanes[o][t.waits[o] as usize - 1].vc;
            vc = super::model::join(vc, *w);
        }
        self.lanes[l].push(Node { sub: t.payload, waits: t.waits, vc });
        self.issued[t.payload] = Issued { at: Some((l, value)), ordinal: self.ordinal };
        for &(idx, lap) in &self.sub_slices[t.payload] {
            if self.lap_of[idx] == lap {
                self.stamps[idx] = carry(self.stamps[idx], l, value);
            }
        }
        self.model.issued(t.queue, t.lane, t.epoch, t.waits, Some(value));
    }

    fn drain_worker(&mut self) {
        while let Some(next) = self.model.next() {
            match next {
                Next::Issue(t) => self.issue(t),
                Next::Tell { fence, value, point } => self.tell(fence, value, point),
                Next::Run(callback, point) => callback.call(point),
            }
        }
    }

    /// The title thread blocked in admission: the worker runs until the submission fits (or a held
    /// queue is in the way, which the real path bypasses after a short wait).
    fn admit(&mut self, weight: u64) {
        let Some((subs, slices)) = self.cfg.defer else { return };
        if self.model.over_cap(weight, subs, slices) {
            self.drain_worker();
            if self.model.over_cap(weight, subs, slices) {
                self.out.bypassed += 1;
            }
        }
        self.out.max_unissued = self.out.max_unissued.max(self.model.unissued().0 + 1);
    }

    fn complete(&self, sub: usize) -> bool {
        self.issued[sub].at.is_some_and(|(l, v)| self.done[l] >= v)
    }

    /// Allocates `n` slices for `sub` with the real reuse rule.
    fn allocate(&mut self, sub: usize, n: usize, rng: &mut Rng) {
        let r = self.cfg.ring;
        for _ in 0..n {
            let mut tries = 0;
            let (idx, lap) = loop {
                let turn = self.turn;
                self.turn += 1;
                tries += 1;
                let (idx, lap) = ((turn % r) as usize, turn / r);
                if lap == 0 {
                    break (idx, lap);
                }
                match claim(self.stamps[idx], lap, self.done) {
                    Claim::Free => break (idx, lap),
                    Claim::Abandoned => {
                        self.out.abandoned += 1;
                        break (idx, lap);
                    }
                    Claim::Skip if tries < 64 => self.out.skips += 1,
                    Claim::Skip => {
                        self.out.forced += 1;
                        break (idx, lap);
                    }
                    Claim::Wait(need) => {
                        // The writer blocks on the GPU: it must get there on its own.
                        while self.done[0] < need[0] || self.done[1] < need[1] {
                            if !self.gpu_step(rng) {
                                self.out.violations.push(format!("ring wait for {need:?} never met"));
                                self.out.deadlocked = true;
                                return;
                            }
                        }
                        break (idx, lap);
                    }
                }
            };
            let stale = self.namers[idx].iter().copied().filter(|&s| !self.complete(s)).collect::<Vec<_>>();
            if !stale.is_empty() && lap > 0 {
                self.out.violations.push(format!("slice {idx} reused in lap {lap} while subs {stale:?} still need it"));
            }
            self.namers[idx] = vec![sub];
            self.stamps[idx] = [pending(lap), 0];
            self.lap_of[idx] = lap;
            self.sub_slices[sub].push((idx, lap));
        }
    }

    fn feed(&mut self, actor: usize, ev: Ev, rng: &mut Rng) {
        let queue = self.prog.actors[actor].0;
        self.ordinal += 1;
        match ev {
            Ev::Submit { sub, lane, slices } => {
                self.allocate(sub, slices, rng);
                let queue = queue.expect("queue actor");
                if self.cfg.defer.is_some() {
                    let weight = slices as u64 + 1;
                    self.admit(weight);
                    self.model.submit_deferred(queue, lane, false, sub, weight);
                    // Often a held write follows the submission (`fence_async::submitted`).
                    if rng.chance(35) {
                        self.made += 1;
                        let ran = std::sync::Arc::clone(&self.ran);
                        let cb = Callback::new(move |p| ran.lock().push((queue, sub, p)));
                        if let Some(cb) = self.model.run_after(queue, cb) {
                            cb.call(self.model.pos(queue));
                        }
                    }
                } else if let Admit::Now(t) = self.model.submit(queue, lane, false, sub) {
                    self.issue(t);
                }
            }
            Ev::Signal { fence, value } => {
                if let Told::Now { point } = self.model.signal(queue.expect("queue actor"), fence, value) {
                    self.tell(fence, value, point);
                }
            }
            Ev::Wait { fence, value } => {
                let cpu = self.cpu.get(&fence).copied().unwrap_or(0);
                self.model.wait(queue.expect("queue actor"), fence, value, cpu, self.cfg.holds);
            }
            Ev::CpuSet { fence, value } => self.set_cpu(fence, value),
        }
    }
}

/// Runs `prog` with the CPU interleaving drawn from `rng`.
pub(super) fn run(prog: &Program, cfg: Config, rng: &mut Rng) -> Outcome {
    run_checked(prog, cfg, rng, None)
}

/// [`run`], also checking that every pair `(a, b)` of `deps` runs `a` before
/// `b` on the GPU, and measuring [`Outcome::concurrent`].
pub(super) fn run_checked(prog: &Program, cfg: Config, rng: &mut Rng, deps: Option<&[(usize, usize)]>) -> Outcome {
    let mut out = Outcome::default();
    let ring = cfg.ring as usize;
    let mut sim = Sim {
        cfg,
        model: Model::new(),
        lanes: [Vec::new(), Vec::new()],
        done: [0, 0],
        issued: vec![Issued::default(); prog.subs],
        cpu: Default::default(),
        late: Vec::new(),
        stamps: vec![[0, 0]; ring],
        lap_of: vec![0; ring],
        namers: vec![Vec::new(); ring],
        sub_slices: vec![Vec::new(); prog.subs],
        turn: 0,
        ordinal: 0,
        out: &mut out,
        prog,
        ran: Default::default(),
        made: 0,
    };
    let mut cursor = vec![0usize; prog.actors.len()];
    // The ordinal each CPU set was fed at, by (fence, value).
    let mut cpu_fed: std::collections::HashMap<(usize, u64), usize> = Default::default();
    loop {
        let live: Vec<usize> = (0..prog.actors.len()).filter(|&a| cursor[a] < prog.actors[a].1.len()).collect();
        if live.is_empty() {
            break;
        }
        let a = live[rng.below(live.len() as u64) as usize];
        let ev = prog.actors[a].1[cursor[a]];
        cursor[a] += 1;
        sim.feed(a, ev, rng);
        if let Ev::CpuSet { fence, value } = ev {
            cpu_fed.insert((fence, value), sim.ordinal);
        }
        if rng.chance(cfg.worker_eager) {
            sim.drain_worker();
        }
        for _ in 0..rng.below(3) {
            sim.gpu_step(rng);
        }
    }
    // Drain: worker, GPU, late fences, until nothing moves.
    loop {
        sim.drain_worker();
        if !sim.gpu_step(rng) {
            sim.drain_worker();
            if !sim.gpu_step(rng) {
                break;
            }
        }
    }
    let stats = sim.model.stats;
    let unissued = sim.model.unissued();
    let (ran, made) = (sim.ran.lock().clone(), sim.made);
    let pending_holds = sim.model.holds();
    let lanes = std::mem::take(&mut sim.lanes);
    let issued = sim.issued.clone();
    let done = sim.done;
    drop(sim);
    out.holds = stats.holds;
    out.cross_waits = stats.cross_waits;
    out.wait_before_signal = stats.wait_before_signal;
    if !pending_holds.is_empty() || issued.iter().any(|i| i.at.is_none()) || done[0] < lanes[0].len() as u64 || done[1] < lanes[1].len() as u64 {
        out.deadlocked = true;
        out.violations.push(format!("not drained: holds {pending_holds:?}, done {done:?}"));
        return out;
    }
    out.callbacks = (made, ran.len());
    if unissued != (0, 0) {
        out.violations.push(format!("weights left behind: {unissued:?}"));
    }
    if ran.len() != made {
        out.violations.push(format!("{made} ordered callbacks made, {} ran", ran.len()));
    }
    let mut last_per_queue: std::collections::HashMap<usize, usize> = Default::default();
    for &(queue, sub, point) in &ran {
        // After the submission it follows was issued (the queue's point covers it) and in queue order.
        match issued[sub].at {
            Some((l, v)) if point[l] >= v => {}
            at => out.violations.push(format!("callback after sub {sub} ran at {point:?}, submission at {at:?}")),
        }
        let last = last_per_queue.entry(queue).or_insert(sub);
        if sub < *last {
            out.violations.push(format!("callbacks of queue {queue:#x} out of order: {sub} after {last}"));
        }
        *last = sub;
    }
    check(prog, &lanes, &issued, &cpu_fed, &mut out);
    if let Some(deps) = deps {
        for &(a, b) in deps {
            if !before(&lanes, &issued, a, b) {
                out.violations.push(format!("dependency: sub {a} not before sub {b}"));
            }
        }
        let lane = |s: usize| issued[s].at.map(|x| x.0);
        out.concurrent = (0..prog.subs)
            .map(|a| {
                (0..prog.subs)
                    .filter(|&b| lane(b).is_some() && lane(b) != lane(a))
                    .filter(|&b| !before(&lanes, &issued, a, b) && !before(&lanes, &issued, b, a))
                    .count()
            })
            .collect();
    }
    out
}

/// Whether submission `a` happens before `b` on the GPU.
fn before(lanes: &[Vec<Node>; 2], issued: &[Issued], a: usize, b: usize) -> bool {
    let (Some((la, va)), Some((lb, vb))) = (issued[a].at, issued[b].at) else { return false };
    let vc = lanes[lb][vb as usize - 1].vc;
    vc[la] >= va && (la, va) != (lb, vb)
}

fn check(
    prog: &Program,
    lanes: &[Vec<Node>; 2],
    issued: &[Issued],
    cpu_fed: &std::collections::HashMap<(usize, u64), usize>,
    out: &mut Outcome,
) {
    debug_assert!(lanes.iter().flatten().all(|n| n.sub < issued.len()));
    for (queue, evs) in &prog.actors {
        if queue.is_none() {
            continue;
        }
        let subs: Vec<usize> = evs.iter().filter_map(|e| if let Ev::Submit { sub, .. } = e { Some(*sub) } else { None }).collect();
        for w in subs.windows(2) {
            if !before(lanes, issued, w[0], w[1]) {
                out.violations.push(format!("queue {queue:?}: sub {} not before sub {}", w[0], w[1]));
            }
        }
        for (i, ev) in evs.iter().enumerate() {
            let Ev::Wait { fence, value } = *ev else { continue };
            let after: Vec<usize> = evs[i..].iter().filter_map(|e| if let Ev::Submit { sub, .. } = e { Some(*sub) } else { None }).collect();
            // The signal it matched: the first signal of `fence` to `value` or more.
            let signal = prog.actors.iter().find_map(|(q, es)| {
                es.iter().position(|e| matches!(e, Ev::Signal { fence: f, value: v } if *f == fence && *v >= value)).map(|p| (q, es, p))
            });
            match signal {
                Some((_, es, p)) => {
                    let before_sig = es[..p].iter().filter_map(|e| if let Ev::Submit { sub, .. } = e { Some(*sub) } else { None });
                    for s in before_sig {
                        for &b in &after {
                            if !before(lanes, issued, s, b) {
                                out.violations.push(format!("wait {fence}>={value}: sub {s} (before the signal) not before sub {b}"));
                            }
                        }
                    }
                }
                None => {
                    let set = cpu_fed.iter().filter(|((f, v), _)| *f == fence && *v >= value).map(|(_, o)| *o).min();
                    for &b in &after {
                        if set.is_none_or(|o| issued[b].ordinal < o) {
                            out.violations.push(format!("wait {fence}>={value} on a CPU set: sub {b} issued before the set"));
                        }
                    }
                }
            }
        }
    }
}
