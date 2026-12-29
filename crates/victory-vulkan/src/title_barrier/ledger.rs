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

use super::cmd_replay_blood::{self, LedgerSoa, epoch_from_soa};
use super::columns::*;
use super::entry::Step;
use super::later::Lowering;
use super::ledger_judge::{is_attachment, judge_rust, rebuild, START};
pub(super) use super::ledger_judge::{Epoch, reached};
pub(crate) use super::ledger_judge::Verdict;
use super::narrow::{barrier_eq, init_flag};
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

/// Epochs kept per producer before the two oldest are merged.
const MAX_EPOCHS: usize = 4;

#[derive(Clone, Debug)]
enum Epochs {
    Blood(LedgerSoa),
    Rust(SmallVec<[Epoch; 64]>),
}

impl Epochs {
    fn spill_to_rust(&mut self) -> &mut SmallVec<[Epoch; 64]> {
        if let Epochs::Blood(s) = self {
            *self = Epochs::Rust(s.to_vec());
        }
        match self {
            Epochs::Rust(v) => v,
            Epochs::Blood(_) => unreachable!(),
        }
    }
}

/// See the module comment. Fed in recording order: [`Self::issued`] / [`Self::image`] per barrier
/// handed to the pending set, [`Self::work`] per command that runs (the set is flushed before it).
#[derive(Clone, Debug)]
pub(crate) struct Ledger {
    on: bool,
    /// `VICTORY_RECORD_LEAN`: the same answers with less work.
    lean: bool,
    epochs: Epochs,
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
        let blood_on = on && cmd_replay_blood::enabled();
        let epochs = if blood_on {
            if lean {
                Epochs::Blood(LedgerSoa::new_start())
            } else {
                let mut s = LedgerSoa::new_empty();
                for p in 0..VIRTUAL {
                    let _ = s.push(p, 0);
                }
                s.forget(ALL_COLS, false);
                Epochs::Blood(s)
            }
        } else {
            let mut v = SmallVec::new();
            if on && lean {
                v = SmallVec::from_slice(&START);
            }
            Epochs::Rust(v)
        };
        let mut l = Ledger { on, lean, epochs, batch: SmallVec::new(), unknown: 0, fresh: 0, lowering: Lowering::default() };
        if on && !lean && !blood_on {
            if let Epochs::Rust(v) = &mut l.epochs {
                v.extend((0..VIRTUAL).map(|producer| Epoch { producer, state: 0 }));
            }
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
        if let Epochs::Blood(s) = &mut self.epochs
            && s.forget_fits(cols)
        {
            s.forget(cols, self.lean);
            return;
        }
        let epochs = self.epochs.spill_to_rust();
        if self.lean {
            for e in epochs.iter_mut().filter(|e| e.producer >= VIRTUAL) {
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
            match epochs.iter_mut().find(|e| e.producer == producer) {
                Some(e) => e.state = state,
                None => epochs.push(Epoch { producer, state }),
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
            match &mut self.epochs {
                Epochs::Blood(s) => s.flush_single_dedup(d),
                Epochs::Rust(epochs) => {
                    let mut changed = false;
                    for e in epochs.iter_mut() {
                        let add = e.global(d);
                        changed |= add & !e.state != 0;
                        e.state |= add;
                    }
                    if changed {
                        self.dedup();
                    }
                }
            }
            return;
        }
        // Fast path: multi-barrier global flush with no fuzzy bits in one AVX2 pass + dedup.
        if self.unknown == 0
            && (2..=16).contains(&batch.len())
            && matches!(&self.epochs, Epochs::Blood(_))
            && batch.iter().all(|p| matches!(p, Pending::Global(d) if d.fuzzy == 0))
            && let Epochs::Blood(s) = &mut self.epochs
        {
            let mut b_soa = [0u64; 32];
            for (i, p) in batch.iter().enumerate() {
                if let Pending::Global(d) = p {
                    b_soa[2 * i] = victory_blood::cmd_replay::pack_dep(d.src_exec, d.dst_exec, d.writes, d.src);
                    b_soa[2 * i + 1] = d.vis;
                }
            }
            if s.flush_batch_dedup(&b_soa, batch.len()) {
                return;
            }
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
        let step = |e: Epoch| -> u64 {
            let mut add = 0;
            for p in &batch {
                match p {
                    Pending::Global(d) => add |= e.global(d),
                    Pending::Image { dep, .. } => {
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
            add
        };
        match &mut self.epochs {
            Epochs::Blood(s) => {
                for i in 0..s.len {
                    let e = epoch_from_soa(s.soa[i], s.soa[victory_blood::cmd_replay::SOA_META_OFF + i]);
                    let add = step(e);
                    changed |= add & !e.state != 0;
                    s.soa[i] = e.state | add;
                }
            }
            Epochs::Rust(epochs) => {
                for e in epochs.iter_mut() {
                    let add = step(*e);
                    changed |= add & !e.state != 0;
                    e.state |= add;
                }
            }
        }
        self.forget(forget);
        if changed {
            self.dedup();
        }
    }

    /// Drops epochs that are the same as another of their producer.
    fn dedup(&mut self) {
        match &mut self.epochs {
            Epochs::Blood(s) => s.dedup(),
            Epochs::Rust(epochs) => {
                let mut seen = [[0u64; MAX_EPOCHS]; AS_WRITER as usize + 1];
                let mut len = [0u8; AS_WRITER as usize + 1];
                epochs.retain(|e| {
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
        }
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
        if let Epochs::Blood(s) = &mut self.epochs {
            match s.work_in_apply(cols, self.lean) {
                Ok(()) => return,
                Err(Some((mut pm, merge_mask))) => {
                    let _ = self.epochs.spill_to_rust();
                    while pm != 0 {
                        let p = pm.trailing_zeros() as u8;
                        pm &= pm - 1;
                        self.epochs.spill_to_rust().push(Epoch { producer: p, state: 0 });
                        if merge_mask & (1u16 << p) != 0 {
                            self.merge(p);
                        }
                    }
                    return;
                }
                Err(None) => {}
            }
        }
        let epochs = self.epochs.spill_to_rust();
        let mut has_zero = 0u16;
        let mut counts = [0u8; AS_WRITER as usize + 1];
        for e in epochs.iter() {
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
            self.epochs.spill_to_rust().push(e);
            if counts[producer as usize] as usize >= MAX_EPOCHS {
                self.merge(producer);
            }
        }
    }

    /// Merges the two epochs of `producer` that are the most alike: what both have, and unknown
    /// work at the stages only one had reached.
    fn merge(&mut self, producer: u8) {
        let diff = match &mut self.epochs {
            Epochs::Blood(s) => s.merge(producer),
            Epochs::Rust(epochs) => {
                let of: SmallVec<[usize; 8]> = (0..epochs.len()).filter(|&i| epochs[i].producer == producer).collect();
                let mut best = (u32::MAX, 0, 0);
                for (n, &i) in of.iter().enumerate() {
                    for &j in &of[n + 1..] {
                        let (a, b) = (epochs[i].state, epochs[j].state);
                        if a != 0 && b != 0 {
                            best = best.min(((a ^ b).count_ones(), i, j));
                        }
                    }
                }
                let (_, i, j) = best;
                if i == j {
                    return;
                }
                let (a, b) = (epochs[i].state, epochs[j].state);
                epochs[i].state = a & b;
                epochs.swap_remove(j);
                let differ = a ^ b;
                (differ & EXEC_MASK | (differ & AVAIL_MASK) >> AVAIL) as u16
            }
        };
        if diff != 0 {
            self.forget(diff);
        }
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

    /// What is left of title barrier `b` without the consumers in the columns `covered`, which a later
    /// barrier orders ([`super::later`]). The caller hands on the result and reports it with
    /// [`Self::issued`].
    pub fn judge(&mut self, b: &Barrier, covered: u16) -> Verdict {
        if !self.on {
            return Verdict::Keep;
        }
        let Some(d) = self.lowering.global(b).filter(|d| d.exact) else { return Verdict::Keep };
        let wanted = if covered == 0 { u64::MAX } else { !bits_of(covered) };
        if let Epochs::Blood(s) = &self.epochs {
            let batch_deps = self.batch.iter().filter_map(|p| match *p {
                Pending::Global(bd) => Some(bd),
                Pending::Image { .. } => None,
            });
            if let Some(v) = s.try_judge(
                self.lean,
                batch_deps,
                &d,
                wanted,
                |src, dst, batch_soa, bn| {
                    let narrow = rebuild(b, &d, src, dst);
                    if barrier_eq(&narrow, b) {
                        return Verdict::Keep;
                    }
                    let Some(n) = self.lowering.global(&narrow) else { return Verdict::Keep };
                    if s.verify_narrow(batch_soa, bn, &d, &n, wanted) {
                        Verdict::Narrow(narrow)
                    } else {
                        Verdict::Keep
                    }
                },
                Verdict::Drop,
                Verdict::Keep,
            ) {
                return v;
            }
        }
        let epochs = match &self.epochs {
            Epochs::Rust(v) => v.as_slice(),
            Epochs::Blood(_) => return self.judge_blood_overflow(b, covered),
        };
        let batch = &self.batch;
        judge_rust(epochs, b, &d, wanted, self.lean, &mut self.lowering, |e, dep| {
            let add = e.global(dep);
            let mut have = e.state;
            if add & !have != 0 {
                for p in batch {
                    if let Pending::Global(bd) = p {
                        have |= e.global(bd);
                    }
                }
            }
            add & !have
        })
    }

    #[cold]
    fn judge_blood_overflow(&mut self, b: &Barrier, covered: u16) -> Verdict {
        self.epochs.spill_to_rust();
        self.judge(b, covered)
    }

    /// Epochs held (tests: the bound of the work per barrier).
    #[cfg(test)]
    pub fn len(&self) -> usize {
        match &self.epochs {
            Epochs::Blood(s) => s.len,
            Epochs::Rust(v) => v.len(),
        }
    }

    /// Every epoch in order (tests: two ledgers in the same state).
    #[cfg(test)]
    pub fn state(&self) -> Vec<(u8, u64)> {
        match &self.epochs {
            Epochs::Blood(s) => s.state(),
            Epochs::Rust(v) => v.iter().map(|e| (e.producer, e.state)).collect(),
        }
    }
}
