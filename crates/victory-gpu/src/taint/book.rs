//! The pure state of [`super`]: what each list has bound, and what this frame tainted.

use std::collections::HashMap;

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

#[derive(Default)]
pub(crate) struct Book {
    frame: u64,
    ranges: Vec<Tainted>,
    extra: Vec<(Tainted, Extra)>,
    /// Per list: the compute shader hash it bound and whether it is ready.
    pipelines: HashMap<usize, (String, Bound)>,
    /// Lists whose bound compute program updates buffers or images with atomics.
    accumulating: std::collections::HashSet<usize>,
    /// This frame: an args-producing kernel was dropped and its writes could not
    /// be resolved, so every indirect mesh/dispatch is suspect.
    wild: Option<String>,
    /// Dropped dispatches per producer label.
    drops: HashMap<String, u64>,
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
    fn roll(&mut self, frame: u64) {
        if frame != self.frame {
            self.frame = frame;
            self.ranges.clear();
            self.extra.clear();
            self.wild = None;
        }
    }

    pub(crate) fn set_pipeline(&mut self, list: usize, hash: &str, bound: Bound) {
        self.pipelines.insert(list, (hash.to_owned(), bound));
        self.accumulating.remove(&list);
    }

    /// The program `list` bound updates memory with atomics (see [`super::accumulates`]).
    pub(crate) fn set_accumulating(&mut self, list: usize) {
        self.accumulating.insert(list);
    }

    /// Whether a ready dispatch of `list` would clear what it writes: not when its program
    /// adds to what is there, since an add onto foreign words is still foreign words.
    pub(crate) fn clears(&self, list: usize) -> bool {
        !self.accumulating.contains(&list)
    }

    /// The label of the producer `list` would dispatch and the policy that
    /// skips it, if its dispatches are dropped.
    pub(crate) fn dropped(&self, list: usize) -> Option<(String, Option<&'static str>)> {
        match self.pipelines.get(&list)? {
            (_, Bound::Ready) => None,
            (h, Bound::Pending) => Some((victory_shaders::names::label(h), None)),
            (h, Bound::Policy(why)) => Some((victory_shaders::names::label(h), Some(*why))),
        }
    }

    /// The label of the compute shader `list` bound, whatever its state.
    pub(crate) fn bound_name(&self, list: usize) -> Option<String> {
        self.pipelines.get(&list).map(|(h, _)| victory_shaders::names::label(h))
    }

    /// Whether `frame` has tainted anything a write could clear.
    pub(crate) fn any(&mut self, frame: u64) -> bool {
        self.roll(frame);
        !self.ranges.is_empty()
    }

    /// Taints `ranges` (`start`, `len`) in `frame`.
    pub(crate) fn add(&mut self, frame: u64, producer: &str, ranges: &[(u64, u64)]) {
        self.roll(frame);
        push(&mut self.ranges, producer, ranges);
    }

    /// Notes what the old rules would have tainted (see [`Extra`]).
    pub(crate) fn add_extra(&mut self, frame: u64, producer: &str, why: Extra, ranges: &[(u64, u64)]) {
        self.roll(frame);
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
        changed
    }

    /// Counts a dropped dispatch of `label` (marked when skipped by policy).
    pub(crate) fn count_drop(&mut self, label: &str, policy: Option<&str>) {
        let key = match policy {
            Some(why) => format!("{label} [skipped by policy: {why}]"),
            None => label.to_owned(),
        };
        *self.drops.entry(key).or_default() += 1;
    }

    /// The `n` most dropped producers.
    pub(crate) fn top_drops(&self, n: usize) -> Vec<(String, u64)> {
        let mut all: Vec<(String, u64)> = self.drops.iter().map(|(k, v)| (k.clone(), *v)).collect();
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
        self.extra.iter().find(|(t, _)| overlap(t, spans)).map(|(_, why)| *why)
    }

    /// Whether `frame` holds anything a draw could read: taint, or the writes of a policy skip.
    pub(crate) fn any_for_draws(&mut self, frame: u64) -> bool {
        self.roll(frame);
        !self.ranges.is_empty() || self.extra.iter().any(|(_, why)| *why == Extra::Policy)
    }

    /// The range a dispatch skipped by policy would have written that `spans` overlaps.
    pub(crate) fn policy_hit(&mut self, frame: u64, spans: &[(u64, u64)]) -> Option<Hit> {
        self.roll(frame);
        self.extra
            .iter()
            .find(|(t, why)| *why == Extra::Policy && overlap(t, spans))
            .map(|(t, _)| Hit { producer: t.producer.clone(), start: t.start, end: t.end })
    }
}
