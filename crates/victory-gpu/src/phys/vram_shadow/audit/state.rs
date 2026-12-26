//! What `VICTORY_SHADOW_AUDIT_ALL=1` remembers: the views of each named kernel, the views of this frame whose readers are
//! looked for, and how many log lines of each kind the run has left.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

use super::Class;

/// Maximum distinct `(root, slot, host, len)` views logged per named kernel.
pub(super) const AUDIT_ALL_LOG_LIMIT: usize = 64;
/// Class changes logged per view in a run; later ones are counted.
pub(super) const CLASS_CHANGES_PER_VIEW: u32 = 8;
/// Maximum distinct `(kind, consumer label)` pairs: counted per watched view in a frame, logged per `(kernel, root, slot)` in a run.
pub(super) const CONSUMERS_PER_VIEW_LIMIT: usize = 32;
/// Maximum distinct addresses retained per `(kernel, root, slot)` per frame.
const MAX_ADDRS_TRACKED: usize = 4096;
/// Maximum distinct suppressed view keys retained per kernel; past it only hits are counted.
pub(super) const MAX_SUPPRESSED_KEYS: usize = 4096;
/// Views watched at once in a frame; a further one takes the place of the oldest.
pub(super) const MAX_WATCHED_PER_FRAME: usize = 512;
/// Number of initial active frames to always emit `shadow-audit-frame|` summaries for (then 1 in 64).
const SUMMARY_INITIAL_FRAMES: u64 = 16;
const SUMMARY_EVERY_FRAMES: u64 = 64;
/// `shadow-audit-frame-view|` lines in one summary.
pub(super) const SUMMARY_VIEWS: usize = 16;

/// Log lines of one kind a whole run may write.
pub(super) struct LineBudget {
    what: &'static str,
    cap: u64,
    asked: AtomicU64,
}

impl LineBudget {
    pub(super) const fn new(what: &'static str, cap: u64) -> Self {
        Self { what, cap, asked: AtomicU64::new(0) }
    }

    /// Whether one more line may be written; the first refusal says so in the log.
    pub(super) fn take(&self) -> bool {
        let n = self.asked.fetch_add(1, Relaxed);
        if n == self.cap {
            tracing::info!("shadow-audit-capped|{}|cap={}|further lines are only counted", self.what, self.cap);
        }
        n < self.cap
    }

    /// Lines refused so far.
    pub(super) fn dropped(&self) -> u64 {
        self.asked.load(Relaxed).saturating_sub(self.cap)
    }
}

pub(super) static VIEW_LINES: LineBudget = LineBudget::new("views", 2048);
pub(super) static CONSUMER_LINES: LineBudget = LineBudget::new("consumers", 2048);
pub(super) static SUMMARY_LINES: LineBudget = LineBudget::new("summaries", 1024);

/// One view of a dispatch, as the audit saw it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rec {
    pub(super) root: usize,
    pub(super) slot: u64,
    pub(super) host: u64,
    pub(super) len: u64,
    pub(super) class: Class,
    /// An unordered-access view: the kernel may write it.
    pub(super) written: bool,
    pub(super) cpu_read: bool,
}

type ViewKey = (usize, u64, u64, u64);
type WatchKey = (Arc<str>, ViewKey);

#[derive(Default)]
pub(super) struct FrameAddrs {
    pub(super) addrs: FxHashSet<u64>,
    overflowed: bool,
}

impl FrameAddrs {
    fn note(&mut self, host: u64) -> usize {
        if self.addrs.len() < MAX_ADDRS_TRACKED {
            self.addrs.insert(host);
        } else if !self.addrs.contains(&host) {
            self.overflowed = true;
        }
        self.addrs.len()
    }
}

pub(super) struct KernelAll {
    hash: Arc<str>,
    label: Arc<str>,
    /// The logged views: last class, class changes logged.
    logged: FxHashMap<ViewKey, (Class, u32)>,
    suppressed_keys: FxHashSet<ViewKey>,
    /// A view past [`MAX_SUPPRESSED_KEYS`] was seen: the number of distinct ones is a lower bound.
    suppressed_overflowed: bool,
    suppressed_hits: u64,
    bound_said: bool,
    pub(super) frame_addrs: FxHashMap<(usize, u64), FrameAddrs>,
}

pub(super) struct WatchedView {
    key: WatchKey,
    producer: Arc<str>,
    cpu_read: bool,
    pub(super) consumers: FxHashSet<(u8, Arc<str>)>,
    pub(super) suppressed_consumers: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum LogDecision {
    Log { addrs_this_frame: usize, changed: bool },
    Repeat,
    /// The view's class changed again after [`CLASS_CHANGES_PER_VIEW`] logged changes.
    ChangeCapped,
    Suppress { first_bound: bool, suppressed_views: u64, suppressed_hits: u64 },
    /// The caller read the frame number before another thread rolled it: nothing noted.
    Late,
}

/// Who asks: a dispatch, a draw or an indirect call.
#[derive(Clone, Copy)]
pub(super) struct Consumer<'a> {
    pub(super) kind: u8,
    pub(super) by: &'static str,
    /// The compute program's hash (empty for graphics).
    pub(super) hash: &'a str,
    pub(super) label: &'a str,
}

pub(super) struct ConsumerHit {
    pub(super) producer: Arc<str>,
    pub(super) root: usize,
    pub(super) slot: u64,
    pub(super) host: u64,
    pub(super) len: u64,
    pub(super) range: (u64, u64),
    pub(super) access: &'static str,
    pub(super) cpu_read: bool,
    /// Another dispatch of the producing kernel reads it.
    pub(super) same_kernel: bool,
}

pub(super) struct AllState {
    pub(super) frame: u64,
    summary_frames_logged: u64,
    pub(super) kernels: FxHashMap<String, KernelAll>,
    pub(super) watched: Vec<WatchedView>,
    watched_index: FxHashMap<WatchKey, usize>,
    /// The next entry of `watched` to be replaced once it is full.
    oldest: usize,
    /// Consumers logged in this run, by the watched `(kernel, root, slot)`: neither a new frame nor a new address starts over.
    said: FxHashMap<(Arc<str>, usize, u64), FxHashSet<(u8, Arc<str>)>>,
}

impl AllState {
    pub(super) fn new() -> Self {
        Self {
            frame: u64::MAX,
            summary_frames_logged: 0,
            kernels: FxHashMap::default(),
            watched: Vec::new(),
            watched_index: FxHashMap::default(),
            oldest: 0,
            said: FxHashMap::default(),
        }
    }

    /// Goes on to `frame` and answers the summary lines of the one before; `None` for a frame already left (a late thread),
    /// which changes nothing.
    pub(super) fn roll_frame(&mut self, frame: u64) -> Option<Vec<String>> {
        if self.frame == frame {
            return Some(Vec::new());
        }
        if self.frame != u64::MAX && frame < self.frame {
            super::C_ALL_LATE.fetch_add(1, Relaxed);
            return None;
        }
        let lines = self.summary();
        self.frame = frame;
        self.watched.clear();
        self.watched_index.clear();
        self.oldest = 0;
        for k in self.kernels.values_mut() {
            k.frame_addrs.clear();
        }
        super::HAS_WATCHED.store(false, Relaxed);
        Some(lines)
    }

    /// The summary lines of the current frame, on the frames that get one.
    fn summary(&mut self) -> Vec<String> {
        let mut lines = Vec::new();
        if self.watched.is_empty() && self.kernels.values().all(|k| k.frame_addrs.is_empty()) {
            return lines;
        }
        let n = self.summary_frames_logged;
        self.summary_frames_logged = n.saturating_add(1);
        if n >= SUMMARY_INITIAL_FRAMES && n % SUMMARY_EVERY_FRAMES != 0 {
            return lines;
        }
        let frame = self.frame;
        for k in self.kernels.values().filter(|k| !k.frame_addrs.is_empty()) {
            let mut slots: Vec<String> = k
                .frame_addrs
                .iter()
                .map(|((r, s), fa)| format!("{r}:{s}{}={}", if fa.overflowed { ">" } else { "" }, fa.addrs.len()))
                .collect();
            slots.sort();
            lines.push(format!(
                "shadow-audit-frame|{}|frame={frame}|hash={}|logged={}|suppressed_views{}={}|suppressed_hits={}|addrs=[{}]",
                k.label,
                k.hash,
                k.logged.len(),
                if k.suppressed_overflowed { ">" } else { "" },
                k.suppressed_keys.len(),
                k.suppressed_hits,
                slots.join(",")
            ));
        }
        let told = self.watched.iter().filter(|w| !w.consumers.is_empty() || w.cpu_read);
        lines.extend(told.take(SUMMARY_VIEWS).map(|w| {
            let (root, slot, host, len) = w.key.1;
            format!(
                "shadow-audit-frame-view|{}|frame={frame}|root={root}|slot={slot}|view={host:#x}+{len}|consumers={}|suppressed_consumers={}|cpu_read={}",
                w.producer,
                w.consumers.len(),
                w.suppressed_consumers,
                w.cpu_read
            )
        }));
        lines
    }

    pub(super) fn record_view(&mut self, frame: u64, hash: &str, label: &str, rec: Rec) -> (LogDecision, Vec<String>) {
        let Some(summaries) = self.roll_frame(frame) else {
            return (LogDecision::Late, Vec::new());
        };
        if !self.kernels.contains_key(hash) {
            let k = KernelAll {
                hash: Arc::from(hash),
                label: Arc::from(label),
                logged: FxHashMap::default(),
                suppressed_keys: FxHashSet::default(),
                suppressed_overflowed: false,
                suppressed_hits: 0,
                bound_said: false,
                frame_addrs: FxHashMap::default(),
            };
            self.kernels.insert(hash.to_owned(), k);
        }
        let k = self.kernels.get_mut(hash).expect("inserted above");
        let addrs_this_frame = k.frame_addrs.entry((rec.root, rec.slot)).or_default().note(rec.host);
        let key = (rec.root, rec.slot, rec.host, rec.len);
        let decision = if let Some((class, changes)) = k.logged.get_mut(&key) {
            if std::mem::replace(class, rec.class) == rec.class {
                LogDecision::Repeat
            } else if *changes < CLASS_CHANGES_PER_VIEW {
                *changes += 1;
                LogDecision::Log { addrs_this_frame, changed: true }
            } else {
                LogDecision::ChangeCapped
            }
        } else if k.logged.len() < AUDIT_ALL_LOG_LIMIT {
            k.logged.insert(key, (rec.class, 0));
            LogDecision::Log { addrs_this_frame, changed: false }
        } else {
            k.suppressed_hits = k.suppressed_hits.saturating_add(1);
            if k.suppressed_keys.len() < MAX_SUPPRESSED_KEYS {
                k.suppressed_keys.insert(key);
            } else if !k.suppressed_keys.contains(&key) {
                k.suppressed_overflowed = true;
            }
            LogDecision::Suppress {
                first_bound: !std::mem::replace(&mut k.bound_said, true),
                suppressed_views: k.suppressed_keys.len() as u64,
                suppressed_hits: k.suppressed_hits,
            }
        };
        // An input view has no producer here: a later dispatch of the kernel that binds it again does not consume anything.
        if rec.written {
            let (hash, label) = (Arc::clone(&k.hash), Arc::clone(&k.label));
            self.watch((hash, key), label, rec.cpu_read);
        }
        (decision, summaries)
    }

    /// Looks for readers of a written view until the frame ends, whether or not the view itself was logged.
    fn watch(&mut self, key: WatchKey, producer: Arc<str>, cpu_read: bool) {
        if let Some(&i) = self.watched_index.get(&key) {
            if cpu_read && !std::mem::replace(&mut self.watched[i].cpu_read, true) {
                super::C_ALL_CPU_READ.fetch_add(1, Relaxed);
            }
            return;
        }
        if cpu_read {
            super::C_ALL_CPU_READ.fetch_add(1, Relaxed);
        }
        let w = WatchedView { key: key.clone(), producer, cpu_read, consumers: FxHashSet::default(), suppressed_consumers: 0 };
        let i = if self.watched.len() < MAX_WATCHED_PER_FRAME {
            self.watched.push(w);
            self.watched.len() - 1
        } else {
            let i = self.oldest;
            self.oldest = (i + 1) % MAX_WATCHED_PER_FRAME;
            let old = std::mem::replace(&mut self.watched[i], w);
            self.watched_index.remove(&old.key);
            super::C_ALL_EVICTED.fetch_add(1, Relaxed);
            i
        };
        self.watched_index.insert(key, i);
        super::HAS_WATCHED.store(true, Relaxed);
    }

    /// The watched views `who` reads that are to be logged: each consumer once per run and `(kernel, root, slot)`. Writes count
    /// only for a CPU readback kernel, and never for the kernel that made the view (it writes its own output again).
    pub(super) fn match_consumer(
        &mut self,
        frame: u64,
        who: Consumer,
        reads: &[(u64, u64)],
        writes: &[(u64, u64)],
    ) -> (Vec<ConsumerHit>, Vec<String>) {
        let Some(summaries) = self.roll_frame(frame) else {
            return (Vec::new(), Vec::new());
        };
        let mut hits = Vec::new();
        if self.watched.is_empty() {
            return (hits, summaries);
        }
        let who_cpu_read = super::is_cpu_read_kernel(who.hash, who.label);
        let name: (u8, Arc<str>) = (who.kind, Arc::from(who.label));
        for w in &mut self.watched {
            let (root, slot, host, len) = w.key.1;
            let same_kernel = *w.key.0 == *who.hash;
            let over = |ranges: &[(u64, u64)]| ranges.iter().copied().find(|&(s, l)| super::ranges_overlap(host, len, s, l));
            let (range, access) = match (over(reads), over(writes)) {
                (Some(r), Some(_)) => (r, "rw"),
                (Some(r), None) => (r, "read"),
                (None, Some(wr)) if who_cpu_read && !same_kernel => (wr, "write_cpu_read"),
                _ => continue,
            };
            if who_cpu_read && !std::mem::replace(&mut w.cpu_read, true) {
                super::C_ALL_CPU_READ.fetch_add(1, Relaxed);
            }
            if w.consumers.contains(&name) {
                continue;
            }
            super::C_ALL_CONSUMERS.fetch_add(1, Relaxed);
            if w.consumers.len() < CONSUMERS_PER_VIEW_LIMIT {
                w.consumers.insert(name.clone());
            } else {
                w.suppressed_consumers = w.suppressed_consumers.saturating_add(1);
            }
            let said = self.said.entry((Arc::clone(&w.key.0), root, slot)).or_default();
            if said.len() >= CONSUMERS_PER_VIEW_LIMIT || !said.insert(name.clone()) {
                continue;
            }
            hits.push(ConsumerHit { producer: Arc::clone(&w.producer), root, slot, host, len, range, access, cpu_read: w.cpu_read, same_kernel });
        }
        (hits, summaries)
    }
}

pub(super) static ALL_STATE: LazyLock<Mutex<AllState>> = LazyLock::new(|| Mutex::new(AllState::new()));

pub(super) fn emit_summaries(lines: Vec<String>) {
    for line in lines {
        if SUMMARY_LINES.take() {
            tracing::info!("{line}");
        }
    }
}
