//! What every earlier piece of work of a stream is already ordered against, exactly.
//!
//! `DomainState` (`narrow.rs`) keeps one bit per work domain and clears it only when one barrier
//! reaches *every* modelled stage and access. No title barrier does (`ALL_SHADING` names no
//! transfer and no attachment stage), so on a live stream every domain stayed dirty from the first
//! command to the last and nothing was narrowed (`barrier_title_narrowed_src` 1 of 1.48M).
//!
//! The ledger keeps the relation itself, as the happens-before checker (`hb.rs`) defines it. Per
//! producer stage it holds *epochs* (work between two flushes), each with the stages the work is
//! ordered before (`exec`), the stages its writes are available to (`avail`: where a later barrier
//! can pick them up) and the (stage, access) pairs they are visible to (`vis`). A barrier is
//! redundant when it adds nothing to any epoch, and what is left of it is the hull of the parts
//! that do add something. The state after the narrowed barrier *is* the state after the title's
//! own, so no later decision can see a difference: nothing is lost by construction.
//!
//! What came before the stream is not known. A barrier acts on the union of two states as on each
//! (its conditions are "meets"), so unknown work is the union of one *virtual* epoch per stage that
//! has reached just that stage. The same epochs stand in for anything the ledger cannot follow.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use ash::vk::{AccessFlags2 as A, ImageLayout, PipelineStageFlags2 as S};
use smallvec::SmallVec;

use super::columns::*;
use super::entry::Step;
use super::later::Lowering;
use super::narrow::{barrier_eq, compatible_access, init_flag};
use crate::command::Barrier;

/// Whether title barriers are judged by the ledger (default ON; `VICTORY_BARRIER_LEDGER=0|off|false`
/// is the per-domain narrowing of before).
#[inline]
pub fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_flag(&ON, "VICTORY_BARRIER_LEDGER"),
    }
}

#[derive(Clone, Copy, Debug)]
struct Epoch {
    producer: u8,
    state: u64,
}

impl Epoch {
    const fn col(self) -> u16 {
        match self.producer {
            VIRTUAL.. => 0,
            AS_WRITER => OTHER,
            p => 1 << p,
        }
    }

    /// Whether `d` orders the work / hands its writes on, by itself or along a chain.
    const fn hits(self, d: &Dep) -> (bool, bool) {
        let exec = d.src_exec as u64 & (self.col() as u64 | self.state) != 0;
        let direct = self.producer < VIRTUAL && d.writes & (1 << self.producer) != 0;
        (exec, direct || d.src_exec as u64 & (self.state >> AVAIL) != 0)
    }

    /// What a global dependency adds to the state (bits it may already have included).
    const fn global(self, d: &Dep) -> u64 {
        let (exec, avail) = self.hits(d);
        let mut out = 0;
        if exec {
            out |= d.dst_exec as u64;
        }
        if avail {
            out |= (d.dst_exec as u64) << AVAIL | d.vis;
        }
        out
    }
}

/// A dependency handed to the pending batch, not flushed yet.
#[derive(Clone, Copy, Debug)]
enum Pending {
    Global(Dep),
    /// An image's: execution is global, memory is the image's own.
    Image {
        image: ash::vk::Image,
        aspect: ash::vk::ImageAspectFlags,
        to: ImageLayout,
        src: S,
        src_access: A,
        dep: Dep,
        /// It left an attachment layout: every pass is closed behind its last draw, so the
        /// attachment writes of all epochs are its image's or were handed on by their own close.
        closes: bool,
    },
}

/// What becomes of a title barrier.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Verdict {
    /// As the title gave it.
    Keep,
    /// It adds nothing.
    Drop,
    /// Only this much of it adds anything.
    Narrow(Barrier),
}

/// Work that has reached the column `i` and is available there.
const fn reached(i: u32) -> u64 {
    1 << i | 1 << (i + AVAIL)
}

/// What a list starts with: work of every producer that nothing orders, and unknown work at every stage.
const START: [Epoch; VIRTUAL as usize + COLS] = {
    let mut out = [Epoch { producer: 0, state: 0 }; VIRTUAL as usize + COLS];
    let mut i = 0;
    while i < out.len() {
        out[i].producer = i as u8;
        if i >= VIRTUAL as usize {
            out[i].state = reached(i as u32 - VIRTUAL as u32);
        }
        i += 1;
    }
    out
};

/// Epochs kept per producer before the two oldest are merged.
const MAX_EPOCHS: usize = 4;

/// See the module comment. Fed in recording order: [`Self::issued`] / [`Self::image`] per barrier
/// handed to the pending set, [`Self::work`] per command that runs (the set is flushed before it).
#[derive(Clone, Debug)]
pub(crate) struct Ledger {
    on: bool,
    /// `VICTORY_RECORD_LEAN`: the same answers with less work.
    lean: bool,
    epochs: SmallVec<[Epoch; 64]>,
    batch: SmallVec<[Pending; 8]>,
    /// The batch holds, or the driver was given, something not followed.
    unknown: u16,
    /// Columns whose last work nothing was flushed after: more work there changes nothing.
    fresh: u16,
    pub(crate) lowering: Lowering,
}

impl Ledger {
    pub fn new(on: bool) -> Self {
        let lean = crate::record_lean::enabled();
        let mut l = Ledger { on, lean, epochs: SmallVec::new(), batch: SmallVec::new(), unknown: 0, fresh: 0, lowering: Lowering::default() };
        if on && lean {
            l.epochs = SmallVec::from_slice(&START);
        } else if on {
            l.epochs.extend((0..VIRTUAL).map(|producer| Epoch { producer, state: 0 }));
            l.forget(ALL_COLS);
        }
        l
    }

    #[inline]
    pub fn is_on(&self) -> bool {
        self.on
    }

    /// What the lists before this one left ([`super::entry`]).
    pub fn enter(&mut self, steps: &[Step]) {
        for step in steps {
            match step {
                Step::Barrier(b) => self.issued(b),
                Step::Work(cols) => self.work_in(*cols),
            }
        }
        self.flush();
    }

    /// From here on every barrier is the title's own.
    pub fn disable(&mut self) {
        self.on = false;
    }

    /// Any work may have reached the stages `cols` (and only them, so far as anyone knows).
    fn forget(&mut self, mut cols: u16) {
        if self.lean {
            // The epochs are there, one a column, anywhere in the list: one walk finds them all.
            for e in self.epochs.iter_mut().filter(|e| e.producer >= VIRTUAL) {
                let i = u32::from(e.producer - VIRTUAL);
                if cols & 1 << i != 0 {
                    e.state = reached(i);
                    cols &= !(1 << i);
                }
            }
        }
        for i in 0..COLS {
            if cols & (1 << i) == 0 {
                continue;
            }
            let (producer, state) = (VIRTUAL + i as u8, reached(i as u32));
            match self.epochs.iter_mut().find(|e| e.producer == producer) {
                Some(e) => e.state = state,
                None => self.epochs.push(Epoch { producer, state }),
            }
        }
    }

    /// The pending set reaches the driver: its dependencies take effect at once, so they do not
    /// chain among themselves.
    pub fn flush(&mut self) {
        if !self.on || (self.batch.is_empty() && self.unknown == 0) {
            return;
        }
        self.fresh = 0;
        let batch = std::mem::take(&mut self.batch);
        // Fast path: the common single global barrier with no fuzzy bits.
        if self.unknown == 0
            && batch.len() == 1
            && let Pending::Global(d) = &batch[0]
            && d.fuzzy == 0
        {
            let mut changed = false;
            for e in &mut self.epochs {
                let add = e.global(d);
                changed |= add & !e.state != 0;
                e.state |= add;
            }
            if changed {
                self.dedup();
            }
            return;
        }
        // What the attachment writes of every epoch are sure to get from the pass closes: the
        // epochs do not know their image, so only what all closes of the batch give.
        let mut closed: [Option<(u64, u64)>; 2] = [None; 2];
        let mut forget = std::mem::take(&mut self.unknown);
        for p in &batch {
            match p {
                Pending::Global(d) => forget |= d.fuzzy,
                Pending::Image { dep, closes, to, .. } => {
                    forget |= dep.fuzzy;
                    if *closes {
                        let got = u64::from(dep.dst_exec) << AVAIL | dep.vis;
                        for (k, cols) in [COLOR, EARLY | LATE].into_iter().enumerate() {
                            if dep.writes & cols != 0 {
                                let (all, any) = closed[k].unwrap_or((u64::MAX, 0));
                                closed[k] = Some((all & got, any | got));
                            }
                        }
                    } else if dep.writes & !ATTACHMENTS != 0 || dep.writes != 0 && !is_attachment(*to) {
                        // A shader's or a copy's write to this image was handed on, others' not.
                        forget |= dep.dst_exec;
                    }
                }
            }
        }
        for (all, any) in closed.iter().flatten() {
            forget |= ((any & !all & AVAIL_MASK) >> AVAIL) as u16;
        }
        let mut changed = false;
        for e in &mut self.epochs {
            let mut add = 0;
            for p in &batch {
                match p {
                    Pending::Global(d) => add |= e.global(d),
                    Pending::Image { dep, .. } => {
                        // Execution, and the chain behind an availability, are not the image's.
                        let chain = Dep { writes: 0, vis: 0, ..*dep };
                        add |= e.global(&chain);
                    }
                }
            }
            if e.producer < AS_WRITER {
                for (k, cols) in [COLOR, EARLY | LATE].into_iter().enumerate() {
                    if e.col() & cols != 0
                        && let Some((all, _)) = closed[k]
                    {
                        add |= all;
                    }
                }
            }
            changed |= add & !e.state != 0;
            e.state |= add;
        }
        self.forget(forget);
        if changed {
            self.dedup();
        }
    }

    /// Drops epochs that are the same as another of their producer.
    fn dedup(&mut self) {
        let mut seen = [[0u64; MAX_EPOCHS]; AS_WRITER as usize + 1];
        let mut len = [0u8; AS_WRITER as usize + 1];
        self.epochs.retain(|e| {
            // One virtual epoch per column, always.
            let p = e.producer as usize;
            if p >= len.len() {
                return true;
            }
            let n = len[p] as usize;
            let states = &mut seen[p];
            if states[..n].contains(&e.state) {
                return false;
            }
            if n < MAX_EPOCHS {
                states[n] = e.state;
                len[p] += 1;
            }
            true
        });
    }

    /// Work ran in the columns of `stages`: the pending set was flushed before it, and nothing
    /// orders it yet.
    pub fn work(&mut self, stages: S) {
        if !self.on {
            return;
        }
        match columns(stages) {
            Some((_, cols)) => self.work_in(cols),
            None => {
                self.flush();
                self.disable();
            }
        }
    }

    /// [`Self::work`] in the columns `cols`.
    pub(super) fn work_in(&mut self, cols: u16) {
        if !self.on {
            return;
        }
        self.flush();
        if cols & !self.fresh == 0 {
            return;
        }
        self.fresh |= cols;
        // Gather existing epoch counts and zero-state flags in one pass instead of 2 scans per producer.
        let mut has_zero = 0u16;
        let mut counts = [0u8; AS_WRITER as usize + 1];
        for e in &self.epochs {
            if e.producer <= AS_WRITER {
                counts[e.producer as usize] += 1;
                if e.state == 0 {
                    has_zero |= 1u16 << e.producer;
                }
            }
        }
        for producer in 0..=AS_WRITER {
            let e = Epoch { producer, state: 0 };
            if e.col() & cols == 0 || has_zero & (1u16 << producer) != 0 {
                continue;
            }
            self.epochs.push(e);
            if counts[producer as usize] as usize >= MAX_EPOCHS {
                self.merge(producer);
            }
        }
    }

    /// Merges the two epochs of `producer` that are the most alike: what both have, and unknown
    /// work at the stages only one had reached.
    fn merge(&mut self, producer: u8) {
        let of: SmallVec<[usize; 8]> = (0..self.epochs.len()).filter(|&i| self.epochs[i].producer == producer).collect();
        let mut best = (u32::MAX, 0, 0);
        for (n, &i) in of.iter().enumerate() {
            for &j in &of[n + 1..] {
                let (a, b) = (self.epochs[i].state, self.epochs[j].state);
                if a != 0 && b != 0 {
                    best = best.min(((a ^ b).count_ones(), i, j));
                }
            }
        }
        let (_, i, j) = best;
        if i == j {
            return;
        }
        let (a, b) = (self.epochs[i].state, self.epochs[j].state);
        self.epochs[i].state = a & b;
        self.epochs.swap_remove(j);
        let differ = a ^ b;
        self.forget((differ & EXEC_MASK | (differ & AVAIL_MASK) >> AVAIL) as u16);
    }

    /// Work in `stages` that brought barriers this does not know (or left some pending).
    pub fn opaque(&mut self, stages: S) {
        if !self.on {
            return;
        }
        self.work(stages);
        self.forget(ALL_COLS);
        self.unknown = ALL_COLS;
    }

    /// A global barrier was handed to the pending set.
    pub fn issued(&mut self, b: &Barrier) {
        if !self.on {
            return;
        }
        match self.lowering.global(b) {
            Some(d) => self.batch.push(Pending::Global(d)),
            None if matches!(b, Barrier::Image { .. }) => self.image(b),
            None => self.unknown = ALL_COLS,
        }
    }

    /// An image transition was handed to the pending set, which folds the close and the reopen of
    /// one image into a single barrier (`PendingBarriers::push`): the close's wide destination is
    /// gone then.
    pub fn image(&mut self, b: &Barrier) {
        if !self.on {
            return;
        }
        let Barrier::Image { image, aspect, from, to, src, dst, src_access, dst_access } = *b else {
            return self.issued(b);
        };
        let mut next = (src, src_access, is_attachment(from));
        let mut at = None;
        for (i, p) in self.batch.iter().enumerate() {
            if let Pending::Image { image: pi, aspect: pa, to: pt, src, src_access, closes, .. } = p
                && *pi == image
            {
                at = Some((i, *pt == from && *pa == aspect));
                if *pt == from && *pa == aspect {
                    next = (*src, *src_access, *closes);
                }
                break;
            }
        }
        if let Some((_, false)) = at {
            self.flush();
            at = None;
        }
        let (src, src_access, closes) = next;
        let Some(dep) = lower(src, dst, src_access, dst_access) else {
            self.unknown = ALL_COLS;
            return;
        };
        let entry = Pending::Image { image, aspect, to, src, src_access, dep, closes };
        match at {
            Some((i, _)) => self.batch[i] = entry,
            None => self.batch.push(entry),
        }
    }

    /// What `b` would add to an epoch, without what it has or gets from the title's other barriers of
    /// the batch. Pass closes of the batch do not count: a
    /// reopen may still fold them away.
    fn missing(&self, e: Epoch, d: &Dep) -> u64 {
        let add = e.global(d);
        let mut have = e.state;
        if add & !have != 0 {
            for p in &self.batch {
                if let Pending::Global(d) = p {
                    have |= e.global(d);
                }
            }
        }
        add & !have
    }

    /// What is left of title barrier `b` without the consumers in the columns `covered`, which a later
    /// barrier orders ([`super::later`]). The caller hands on the result and reports it with
    /// [`Self::issued`].
    pub fn judge(&mut self, b: &Barrier, covered: u16) -> Verdict {
        if !self.on {
            return Verdict::Keep;
        }
        let Some(d) = self.lowering.global(b).filter(|d| d.exact) else { return Verdict::Keep };
        let wanted = if covered == 0 { u64::MAX } else { !bits_of(covered) };
        let mut open: SmallVec<[(Epoch, u64); 64]> = SmallVec::new();
        let (mut src, mut need) = (0u16, 0u64);
        for &e in &self.epochs {
            let miss = self.missing(e, &d) & wanted;
            if miss == 0 {
                continue;
            }
            need |= miss;
            let direct = if miss & !EXEC_MASK != 0 {
                e.producer <= AS_WRITER && d.writes & (1 << e.producer) != 0
            } else {
                d.src & e.col() != 0
            };
            if direct {
                src |= e.col() & d.src;
            }
            open.push((e, miss));
        }
        if open.is_empty() {
            return Verdict::Drop;
        }
        // Work only a chain reaches: a stage of the source it can be picked up at, one of a queue
        // family already waited for if there is one.
        for &(e, miss) in &open {
            let ok = |n: u16| {
                let part = Dep { src_exec: earlier(n), writes: d.writes & (n | u16::from(n & OTHER != 0) << AS_WRITER), ..d };
                miss & !e.global(&part) == 0
            };
            if ok(src) {
                continue;
            }
            let class = [CS, XFER, PIPE | PRE, OTHER].into_iter().filter(|c| src & c != 0).fold(0, |a, c| a | c);
            let fits = |c: &u16| d.src & c != 0 && ok(src | c);
            let all = (0..COLS as u32).map(|i| 1u16 << i);
            let pick = if self.lean {
                all.clone().filter(|c| c & class != 0).find(fits).or_else(|| all.filter(|c| c & class == 0).find(fits))
            } else {
                all.filter(fits).min_by_key(|c| c & class == 0)
            };
            match pick {
                Some(c) => src |= c,
                None => return Verdict::Keep,
            }
        }
        // The destination stages that carry a missing access, then those a missing execution needs.
        let (need_exec, mut dst) = (((need & EXEC_MASK) | (need & AVAIL_MASK) >> AVAIL) as u16, 0u16);
        for (i, &(c, _)) in PAIRS.iter().enumerate() {
            if need & 1 << (i as u32 + VIS) != 0 {
                dst |= c & d.dst;
            }
        }
        dst |= need_exec & d.dst;
        for i in 0..COLS {
            let c = 1u16 << i;
            if need_exec & c != 0 && later(dst) & c == 0 {
                dst |= (0..COLS).map(|k| 1u16 << k).find(|k| d.dst & k != 0 && later(*k) & c != 0).unwrap_or(0);
            }
        }
        if src == d.src && dst == d.dst {
            return Verdict::Keep;
        }
        let narrow = rebuild(b, &d, src, dst);
        if barrier_eq(&narrow, b) {
            return Verdict::Keep;
        }
        // The masks of the new barrier, judged as the driver will read them.
        let Some(n) = self.lowering.global(&narrow) else { return Verdict::Keep };
        if open.iter().all(|&(e, miss)| miss & !e.global(&n) == 0) {
            Verdict::Narrow(narrow)
        } else {
            Verdict::Keep
        }
    }

    /// Epochs held (tests: the bound of the work per barrier).
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.epochs.len()
    }

    /// Every epoch in order (tests: two ledgers in the same state).
    #[cfg(test)]
    pub fn state(&self) -> Vec<(u8, u64)> {
        self.epochs.iter().map(|e| (e.producer, e.state)).collect()
    }
}

fn is_attachment(layout: ImageLayout) -> bool {
    matches!(layout, ImageLayout::COLOR_ATTACHMENT_OPTIMAL | ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
}

/// `from`, which names the whole columns `had`, cut to `keep`.
fn cut(from: S, had: u16, keep: u16) -> S {
    if keep == had || keep & OTHER != 0 {
        return from;
    }
    let meta = from.intersects(S::ALL_COMMANDS | S::ALL_GRAPHICS);
    let mut out = S::empty();
    for (i, &c) in COL_STAGES.iter().enumerate() {
        out |= match 1u16 << i {
            col if keep & col == 0 => S::empty(),
            VS | PRE if meta || from.contains(S::PRE_RASTERIZATION_SHADERS) => S::PRE_RASTERIZATION_SHADERS,
            XFER if from.intersects(S::ALL_COMMANDS | S::ALL_TRANSFER) => S::ALL_TRANSFER,
            _ => c,
        };
    }
    out
}

fn rebuild(b: &Barrier, d: &Dep, src: u16, dst: u16) -> Barrier {
    let (src_stage, dst_stage, src_access, dst_access) = match *b {
        Barrier::Memory { src_access, dst_access } => (S::ALL_COMMANDS, S::ALL_COMMANDS, src_access, dst_access),
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => (src_stage, dst_stage, src_access, dst_access),
        Barrier::Image { .. } => return *b,
    };
    let (src_stage, dst_stage) = (cut(src_stage, d.src, src), cut(dst_stage, d.dst, dst));
    Barrier::MemoryScoped {
        src_stage,
        dst_stage,
        src_access: compatible_access(src_stage, src_access),
        dst_access: compatible_access(dst_stage, dst_access),
    }
}
