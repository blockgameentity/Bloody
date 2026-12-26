//! The pure state of [`super`]: what each list has bound, and what this frame tainted.

use super::binds::Binds;
use super::book_hash::Map as HashMap;
use std::sync::Arc;

use super::index::{self, Index};
use super::quick::Quick;

/// Ranges kept per frame (a frame names a few hundred buffers at most).
const MAX_RANGES: usize = 4096;

/// A compute bind: ready, a compile still pending (or refused), or skipped by policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bound {
    Ready,
    Pending,
    /// Never compiled by choice (`binary shaders off`, `ray tracing off`, ...).
    Policy(&'static str),
}

/// What the old rules would have tainted on top (counted, never skipped).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Extra {
    /// Root SRVs and CBVs of a dropped dispatch.
    RootInputs,
    /// The writes of a dispatch skipped by policy, (the default; `VICTORY_TAINT_POLICY=taint` taints them).
    Policy,
}

#[derive(Clone)]
struct Tainted {
    start: u64,
    end: u64,
    producer: String,
}

/// The tainted range an indirect call hit.
#[derive(Debug, PartialEq)]
pub(crate) struct Hit {
    pub producer: String,
    pub start: u64,
    pub end: u64,
}

pub(crate) struct Book {
    frame: u64,
    ranges: Vec<Tainted>,
    /// The old linear list (`VICTORY_TAINT_FAST=0`); the indexed form below holds the same entries.
    extra: Vec<(Tainted, Extra)>,
    /// Indexed `extra` (see [`index`]): entries counted against the same cap, one index per kind.
    fast: bool,
    extra_len: usize,
    extra_inputs: Index,
    extra_policy: Index,
    /// Per bound hash: its label and the questions asked of it per dropped dispatch.
    infos: HashMap<String, Info>,
    /// Per list: the compute program it bound, whether it is ready and whether it updates memory with atomics. The global
    /// book's are filed without the book's lock ([`super::binds`]).
    binds: Arc<Binds>,
    /// This frame: an args-producing kernel was dropped and its writes could not
    /// be resolved, so every indirect mesh/dispatch is suspect.
    wild: Option<String>,
    /// Dropped dispatches per producer label (`base` under lock + optional lock-free sharded counter in `quick`).
    drops: HashMap<String, DropCount>,
    /// Next free counter index in `quick.policy_counters`.
    next_policy_counter: usize,
    /// The lock-free summary of this frame's ranges, for the global book (`VICTORY_TAINT_QUICK`).
    quick: Option<&'static Quick>,
}

#[derive(Default)]
struct DropCount {
    base: u64,
    sharded: Option<(usize, u64)>,
}

/// What a dropped dispatch asks of its producer's name, made once per hash.
struct Info {
    /// Whether the shader-name table had loaded when the label was made (a bare hash before it).
    loaded: bool,
    label: Arc<str>,
    args_producer: bool,
    /// The `drops` key of this label skipped by a policy: `(why, key)`.
    policy_key: Option<(&'static str, Arc<str>)>,
}

/// A dropped dispatch's producer: its label, whether it feeds indirect arguments, and the policy that skips it.
pub(crate) struct Dropped {
    pub label: Arc<str>,
    pub args_producer: bool,
    pub policy: Option<&'static str>,
    /// The `drops` key of this dispatch: `label`, or `label [skipped by policy: why]`.
    pub key: Arc<str>,
}

impl Default for Book {
    fn default() -> Self {
        Self::with_fast(index::enabled())
    }
}

fn push(list: &mut Vec<Tainted>, producer: &str, ranges: &[(u64, u64)]) {
    for &(start, len) in ranges {
        let end = start.saturating_add(len.max(1));
        if list.len() >= MAX_RANGES || list.iter().any(|t| t.start == start && t.end == end) {
            continue;
        }
        list.push(Tainted { start, end, producer: producer.to_owned() });
    }
}

fn overlap(t: &Tainted, spans: &[(u64, u64)]) -> bool {
    spans.iter().any(|&(start, len)| start < t.end && t.start < start.saturating_add(len.max(1)))
}

impl Book {
    /// A book with the indexed `extra` lists on or off (the default is `VICTORY_TAINT_FAST`).
    pub(crate) fn with_fast(fast: bool) -> Self {
        Self {
            frame: 0,
            ranges: Vec::new(),
            extra: Vec::new(),
            fast,
            extra_len: 0,
            extra_inputs: Index::default(),
            extra_policy: Index::default(),
            infos: HashMap::default(),
            binds: Arc::default(),
            wild: None,
            drops: HashMap::default(),
            next_policy_counter: 0,
            quick: None,
        }
    }

    /// Reads and files its lists' binds in `binds`.
    pub(super) fn with_binds(mut self, binds: Arc<Binds>) -> Self {
        self.binds = binds;
        self
    }

    /// Keeps `quick` in step with this book from now on (it describes this book's current frame).
    pub(crate) fn with_quick(mut self, quick: &'static Quick) -> Self {
        quick.reset(self.frame);
        quick.clear_ready();
        self.binds.seed(quick);
        self.quick = Some(quick);
        self
    }

    fn roll(&mut self, frame: u64) {
        if frame != self.frame {
            self.frame = frame;
            self.ranges.clear();
            self.extra.clear();
            self.extra_len = 0;
            self.extra_inputs.clear();
            self.extra_policy.clear();
            self.wild = None;
            if let Some(q) = self.quick {
                q.reset(frame);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn set_pipeline(&mut self, list: usize, hash: impl Into<Arc<str>>, bound: Bound) {
        let hash: Arc<str> = hash.into();
        self.binds.set(list, &hash, bound, false, self.quick);
    }

    /// The program `list` bound updates memory with atomics (see [`super::accumulates`]).
    #[cfg(test)]
    pub(crate) fn set_accumulating(&mut self, list: usize) {
        if let Some(b) = self.binds.lock(list).get_mut(&list) {
            b.accumulating = true;
        }
    }

    /// Whether a ready dispatch of `list` would clear what it writes: not when its program
    /// adds to what is there, since an add onto foreign words is still foreign words.
    pub(crate) fn clears(&self, list: usize) -> bool {
        self.binds.lock(list).get(&list).is_none_or(|b| !b.accumulating)
    }

    /// The label of the producer `list` would dispatch and the policy that
    /// skips it, if its dispatches are dropped.
    pub(crate) fn dropped(&self, list: usize) -> Option<(String, Option<&'static str>)> {
        let lists = self.binds.lock(list);
        let bind = lists.get(&list)?;
        let policy = match bind.bound {
            Bound::Ready => return None,
            Bound::Pending => None,
            Bound::Policy(why) => Some(why),
        };
        Some((victory_shaders::names::label(&bind.hash), policy))
    }

    /// See [`super::policy_skipped`].
    pub(crate) fn policy_skipped(&self, list: usize) -> bool {
        self.binds.lock(list).get(&list).is_some_and(|b| matches!(b.bound, Bound::Policy(_)))
    }

    /// The label of the compute shader `list` bound, whatever its state.
    pub(crate) fn bound_name(&self, list: usize) -> Option<String> {
        self.binds.lock(list).get(&list).map(|b| victory_shaders::names::label(&b.hash))
    }

    /// Whether `frame` has tainted anything a write could clear.
    pub(crate) fn any(&mut self, frame: u64) -> bool {
        self.roll(frame);
        !self.ranges.is_empty()
    }

    /// Taints `ranges` (`start`, `len`) in `frame`.
    pub(crate) fn add(&mut self, frame: u64, producer: &str, ranges: &[(u64, u64)]) {
        self.roll(frame);
        if let Some(q) = self.quick {
            q.note(ranges, true);
            if !ranges.is_empty() {
                q.note_tainted();
            }
        }
        push(&mut self.ranges, producer, ranges);
    }

    /// Notes what the old rules would have tainted (see [`Extra`]).
    pub(crate) fn add_extra(&mut self, frame: u64, producer: &str, why: Extra, ranges: &[(u64, u64)]) {
        self.roll(frame);
        if self.fast && self.extra_len >= MAX_RANGES {
            if let Some(q) = self.quick {
                q.note_extra_full();
            }
            return;
        }
        if let Some(q) = self.quick {
            q.note(ranges, why == Extra::Policy);
        }
        if self.fast {
            self.add_extra_indexed(producer, why, ranges);
            return;
        }
        let mut list = Vec::new();
        push(&mut list, producer, ranges);
        for t in list {
            if self.extra.len() < MAX_RANGES {
                self.extra.push((t, why));
            }
        }
    }

    /// Marks every indirect mesh/dispatch of `frame` suspect.
    pub(crate) fn add_wild(&mut self, frame: u64, producer: &str) {
        self.roll(frame);
        if let Some(q) = self.quick {
            q.note_wild();
        }
        self.wild.get_or_insert_with(|| producer.to_owned());
    }

    /// The producer behind a frame-wide taint, for an indirect call of `kind`
    /// (mesh 10, dispatch 2/105).
    pub(crate) fn wild_hit(&mut self, frame: u64, kind: u32) -> Option<String> {
        self.roll(frame);
        if matches!(kind, 2 | 10 | 105) { self.wild.clone() } else { None }
    }

    /// A ready dispatch wrote `ranges` (exact buffers): the tainted bytes in
    /// them are clean again. Returns how many tainted ranges changed.
    pub(crate) fn clear(&mut self, frame: u64, ranges: &[(u64, u64)]) -> u64 {
        self.roll(frame);
        let mut changed = 0;
        for &(start, len) in ranges {
            let end = start.saturating_add(len.max(1));
            let mut out = Vec::with_capacity(self.ranges.len());
            for t in self.ranges.drain(..) {
                if end <= t.start || t.end <= start {
                    out.push(t);
                    continue;
                }
                changed += 1;
                if t.start < start {
                    out.push(Tainted { start: t.start, end: start, producer: t.producer.clone() });
                }
                if end < t.end {
                    out.push(Tainted { start: end, end: t.end, producer: t.producer });
                }
            }
            self.ranges = out;
        }
        if self.ranges.is_empty()
            && let Some(q) = self.quick
        {
            q.clear_tainted();
        }
        changed
    }

    /// Counts a dropped dispatch of `label` (marked when skipped by policy).
    pub(crate) fn count_drop(&mut self, label: &str, policy: Option<&str>) {
        let key = match policy {
            Some(why) => format!("{label} [skipped by policy: {why}]"),
            None => label.to_owned(),
        };
        self.drops.entry(key).or_default().base += 1;
    }

    /// The `n` most dropped producers.
    pub(crate) fn top_drops(&self, n: usize) -> Vec<(String, u64)> {
        let mut all: Vec<(String, u64)> = self
            .drops
            .iter()
            .map(|(k, v)| {
                let extra = match (v.sharded, self.quick) {
                    (Some((idx, origin)), Some(q)) => q.policy_count(idx).wrapping_sub(origin),
                    _ => 0,
                };
                (k.clone(), v.base + extra)
            })
            .collect();
        all.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        all.truncate(n);
        all
    }

    /// The tainted range any of `spans` (`start`, `len`) overlaps in `frame`.
    pub(crate) fn hit(&mut self, frame: u64, spans: &[(u64, u64)]) -> Option<Hit> {
        self.roll(frame);
        self.ranges
            .iter()
            .find(|t| overlap(t, spans))
            .map(|t| Hit { producer: t.producer.clone(), start: t.start, end: t.end })
    }

    /// What the old rules would have hit with `spans`.
    pub(crate) fn extra_hit(&mut self, frame: u64, spans: &[(u64, u64)]) -> Option<Extra> {
        self.roll(frame);
        if self.fast {
            return self.first_extra(spans).map(|(_, why, _)| why);
        }
        self.extra.iter().find(|(t, _)| overlap(t, spans)).map(|(_, why)| *why)
    }

    /// Whether `frame` holds anything a draw could read: taint, or the writes of a policy skip.
    pub(crate) fn any_for_draws(&mut self, frame: u64) -> bool {
        self.roll(frame);
        if self.fast {
            return !self.ranges.is_empty() || !self.extra_policy.is_empty();
        }
        !self.ranges.is_empty() || self.extra.iter().any(|(_, why)| *why == Extra::Policy)
    }

    /// The range a dispatch skipped by policy would have written that `spans` overlaps.
    pub(crate) fn policy_hit(&mut self, frame: u64, spans: &[(u64, u64)]) -> Option<Hit> {
        self.roll(frame);
        if self.fast {
            return self
                .extra_policy
                .first_overlap(spans)
                .map(|e| Hit { producer: e.producer.clone(), start: e.start, end: e.end });
        }
        self.extra
            .iter()
            .find(|(t, why)| *why == Extra::Policy && overlap(t, spans))
            .map(|(t, _)| Hit { producer: t.producer.clone(), start: t.start, end: t.end })
    }
}

impl Book {
    /// [`Self::add_extra`] on the indexed lists: the same entries, in the same order, under the same cap.
    fn add_extra_indexed(&mut self, producer: &str, why: Extra, ranges: &[(u64, u64)]) {
        if self.extra_len >= MAX_RANGES {
            return;
        }
        // The old list deduped inside one call (not against earlier calls) and capped it at the same size.
        let wide: Option<rustc_hash::FxHashSet<(u64, u64)>> = (ranges.len() > 32).then(Default::default);
        let mut wide = wide;
        let mut pushed = 0usize;
        for (i, &(start, len)) in ranges.iter().enumerate() {
            let end = start.saturating_add(len.max(1));
            if pushed >= MAX_RANGES {
                break;
            }
            let dup = match wide.as_mut() {
                Some(set) => !set.insert((start, end)),
                None => ranges[..i]
                    .iter()
                    .any(|&(s, l)| s == start && s.saturating_add(l.max(1)) == end),
            };
            if dup {
                continue;
            }
            pushed += 1;
            if self.extra_len < MAX_RANGES {
                let seq = self.extra_len as u32;
                self.extra_len += 1;
                match why {
                    Extra::RootInputs => self.extra_inputs.insert(start, end, seq, producer),
                    Extra::Policy => self.extra_policy.insert(start, end, seq, producer),
                }
            }
        }
        if self.extra_len >= MAX_RANGES
            && let Some(q) = self.quick
        {
            q.note_extra_full();
        }
    }

    /// The first `extra` entry (insertion order across both kinds) any of `spans` overlaps.
    ///
    /// Entries of the two kinds were inserted in one order, but each index keeps only its own
    /// first copies, so the winner is told apart by the position at which it was inserted.
    fn first_extra(&self, spans: &[(u64, u64)]) -> Option<(u64, Extra, u64)> {
        let a = self.extra_inputs.first_overlap(spans);
        let b = self.extra_policy.first_overlap(spans);
        match (a, b) {
            (Some(a), Some(b)) => {
                Some(if a.seq <= b.seq { (a.start, Extra::RootInputs, a.end) } else { (b.start, Extra::Policy, b.end) })
            }
            (Some(a), None) => Some((a.start, Extra::RootInputs, a.end)),
            (None, Some(b)) => Some((b.start, Extra::Policy, b.end)),
            (None, None) => None,
        }
    }
}

impl Book {
    /// [`Self::dropped`] with the label made once per hash (a `format!` per dropped dispatch otherwise).
    pub(crate) fn dropped_info(&mut self, list: usize) -> Option<Dropped> {
        if !self.fast {
            let (label, policy) = self.dropped(list)?;
            let args_producer = crate::pipeline::compute::args_producer(Some(&label));
            let key: Arc<str> = match policy {
                Some(why) => format!("{label} [skipped by policy: {why}]").into(),
                None => label.as_str().into(),
            };
            return Some(Dropped { label: label.into(), args_producer, policy, key });
        }
        let lists = self.binds.lock(list);
        let bind = lists.get(&list)?;
        let hash = &bind.hash;
        let policy = match bind.bound {
            Bound::Ready => return None,
            Bound::Pending => None,
            Bound::Policy(why) => Some(why),
        };
        let loaded = victory_shaders::names::loaded();
        let stale = self.infos.get(&**hash).is_none_or(|i| i.loaded != loaded);
        if stale {
            let label = victory_shaders::names::label(hash);
            let args_producer = crate::pipeline::compute::args_producer(Some(&label));
            let info = Info { loaded, label: label.into(), args_producer, policy_key: None };
            self.infos.insert(hash.to_string(), info);
        }
        let i = self.infos.get_mut(&**hash)?;
        let key = match policy {
            None => i.label.clone(),
            Some(why) => match &i.policy_key {
                Some((w, k)) if *w == why => k.clone(),
                _ => {
                    let k: Arc<str> = format!("{} [skipped by policy: {why}]", i.label).into();
                    i.policy_key = Some((why, k.clone()));
                    k
                }
            },
        };
        Some(Dropped { label: i.label.clone(), args_producer: i.args_producer, policy, key })
    }

    /// [`Self::count_drop`] of a dropped dispatch from [`Self::dropped_info`], without building the key.
    pub(crate) fn count_dropped(&mut self, d: &Dropped) {
        if !self.fast {
            return self.count_drop(&d.label, d.policy);
        }
        match self.drops.get_mut(&*d.key) {
            Some(n) => n.base += 1,
            None => {
                self.drops.insert(d.key.to_string(), DropCount { base: 1, sharded: None });
            }
        }
    }
}

/// What a dropped dispatch asks of the book, without an `Arc` clone (see [`super::drop_fast`]).
#[derive(Clone, Copy)]
pub(crate) struct DropFacts {
    pub args_producer: bool,
    pub policy: Option<&'static str>,
}

impl Book {
    /// [`Self::dropped_info`] followed by [`Self::count_dropped`], for a book with indexed lists (`None` when the book is the
    /// old linear one: the caller asks the two as before). The label and key `Arc`s stay in the book: every job thread that
    /// dispatches the same pipeline touched their counts twice a call (four contended read-modify-writes).
    /// For `Bound::Policy` lists, also publishes the drop facts and a sharded counter slot into [`Quick`] so later
    /// dispatches on any thread need no book lock.
    pub(crate) fn drop_facts(&mut self, list: usize) -> Option<Option<DropFacts>> {
        if !self.fast {
            return None;
        }
        // Held to the end: `set_policy` below writes this list's cell of the summary.
        let lists = self.binds.lock(list);
        let Some(bind) = lists.get(&list) else { return Some(None) };
        let hash = &bind.hash;
        let policy = match bind.bound {
            Bound::Ready => return Some(None),
            Bound::Pending => None,
            Bound::Policy(why) => Some(why),
        };
        let loaded = victory_shaders::names::loaded();
        let i = match self.infos.get_mut(&**hash) {
            Some(existing) if existing.loaded == loaded => existing,
            _ => {
                let label = victory_shaders::names::label(hash);
                let args_producer = crate::pipeline::compute::args_producer(Some(&label));
                self.infos.insert(hash.to_string(), Info { loaded, label: label.into(), args_producer, policy_key: None });
                self.infos.get_mut(&**hash)?
            }
        };
        let key = match policy {
            None => &i.label,
            Some(why) => {
                if !matches!(&i.policy_key, Some((w, _)) if *w == why) {
                    i.policy_key = Some((why, format!("{} [skipped by policy: {why}]", i.label).into()));
                }
                &i.policy_key.as_ref()?.1
            }
        };
        let args_producer = i.args_producer;
        let sharded = match self.drops.get_mut(&**key) {
            Some(entry) => {
                entry.base += 1;
                if policy.is_some()
                    && entry.sharded.is_none()
                    && let Some(q) = self.quick
                    && self.next_policy_counter < super::quick::POLICY_COUNTERS
                {
                    let idx = self.next_policy_counter;
                    self.next_policy_counter += 1;
                    entry.sharded = Some((idx, q.policy_count(idx)));
                }
                entry.sharded
            }
            None => {
                let sharded = if policy.is_some()
                    && let Some(q) = self.quick
                    && self.next_policy_counter < super::quick::POLICY_COUNTERS
                {
                    let idx = self.next_policy_counter;
                    self.next_policy_counter += 1;
                    Some((idx, q.policy_count(idx)))
                } else {
                    None
                };
                self.drops.insert(key.to_string(), DropCount { base: 1, sharded });
                sharded
            }
        };
        if let (Some(why), Some((idx, _)), Some(q)) = (policy, sharded, self.quick)
            && let Some(policy_id) = q.policy_str_id(why)
        {
            q.set_policy(list, args_producer, loaded, idx, policy_id);
        }
        Some(Some(DropFacts { args_producer, policy }))
    }

    /// The label of the producer `list` bound, if it is still known.
    pub(crate) fn label_of(&self, list: usize) -> Option<Arc<str>> {
        let lists = self.binds.lock(list);
        let bind = lists.get(&list)?;
        self.infos.get(&*bind.hash).map(|i| i.label.clone())
    }

    /// The shader hash and label of the producer `list` bound, if it is still known.
    pub(crate) fn hash_and_label_of(&self, list: usize) -> Option<(Arc<str>, Arc<str>)> {
        let lists = self.binds.lock(list);
        let bind = lists.get(&list)?;
        let hash = bind.hash.clone();
        let label = self.infos.get(&*hash).map_or_else(|| hash.clone(), |i| i.label.clone());
        Some((hash, label))
    }
}
