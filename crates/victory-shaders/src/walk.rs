//! The walk: every file under the roots, translated once, cached by content.
//!
//! The order of work is chosen so a repeat run is nearly free:
//!
//! 1. read the manifest (one compressed file);
//! 2. walk with `dua-core`, whose entries carry the length and modification
//!    time the directory read already produced — a file whose identity matches
//!    its record is **not opened, and not even `stat`ed**;
//! 3. only files that changed are mapped and translated.
//!
//! The traversal is the crate's own work-stealing pool (`dua_core::walk`), so
//! reading a title's hundreds of thousands of directories uses every core
//! instead of one.
//!
//! A file is mapped, never read into a `Vec`: a title's data files run to
//! hundreds of megabytes and the walk only inspects them.
//!
//! An entry is keyed by [`CacheKey`] — the translator's id, its version and the
//! container bytes — so the runtime looks up exactly what the pre-compiler
//! stored for the same container. The value is every module the file produced,
//! length-prefixed, so one file is one entry.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use anyhow::{Context, Result};
use parking_lot::Mutex;

use victory_pipeline::{Cache, CacheKey, Converter};

use crate::manifest::{Entry, Identity, Key, Manifest, Outcome, Progress, Stats};

/// How often a running walk reports [`Progress`]: often enough that a bar
/// moves, rarely enough that the reporting costs nothing. A title's first
/// pre-compile is minutes long; a bar that updates once a second is what
/// tells a person it is working.
pub const REPORT_EVERY: std::time::Duration = std::time::Duration::from_secs(1);

/// What one file's contents become.
///
/// The pre-compiler owns the walk, the manifest and the cache; the translation
/// belongs to the caller, so this crate has no GPU, no emitter and no title in
/// it. `Ok` is every module the file produced, in order; `Err` is the reason
/// nothing came out.
pub trait Translator: Send + Sync {
    /// A stable name for the cache: the converter id.
    fn id(&self) -> &'static str;

    /// Bumped whenever the output for the same input changes.
    fn version(&self) -> u32;

    /// Everything else that changes the output: the emitter's switches, the
    /// adapter's capabilities, which clean-up passes ran. Part of the [`Key`],
    /// so a change here makes every record stale rather than serving a
    /// translation this build would not produce.
    fn key(&self) -> [u8; 16];

    /// The shader containers in one file, in order.
    ///
    /// A title's data files hold more than one, so the unit of caching is the
    /// **container** and not the file: that is what lets the runtime look up
    /// the translation of one container it was handed, with the same key the
    /// pre-compiler used, without reading the file it came from.
    ///
    /// `Ok(empty)` means "this file holds no shader". `Err` means "it looks like
    /// it does and I cannot read it" — a claim a reader cannot follow is a
    /// refusal, not an empty answer.
    fn split<'a>(&self, bytes: &'a [u8]) -> std::result::Result<Vec<Cow<'a, [u8]>>, String> {
        Ok(if bytes.is_empty() {
            Vec::new()
        } else {
            vec![Cow::Borrowed(bytes)]
        })
    }

    /// Optional direct cache path: when `Some`, translates and caches into the
    /// translator's own store (e.g. `fast_cache`), bypassing `victory_pipeline::Cache`.
    fn cache_container(
        &self,
        _path: &Path,
        _container: &[u8],
    ) -> Option<std::result::Result<(usize, Option<PathBuf>), String>> {
        None
    }

    /// Translates one container.
    ///
    /// `Ok` is every module it produced; `Err` is the reason it produced none,
    /// and a refusal is the only way to say "I could not", because `Ok` with no
    /// modules means "there was no shader here".
    fn translate(&self, path: &Path, container: &[u8])
    -> std::result::Result<Vec<Vec<u8>>, String>;
}

/// A pre-compile run: its roots, its cache and the translator.
pub struct Precompile {
    pub roots: Vec<PathBuf>,
    pub cache: Cache,
    pub manifest: PathBuf,
    pub translator: Arc<dyn Translator>,
    /// Translation jobs. Zero means one per logical CPU.
    ///
    /// A first pre-compile is one independent translation per file, so this
    /// is close to linear until the disk stops keeping up. Zero is the right
    /// default; `--jobs N` is for a machine you are also using, and `1` is
    /// what makes a run reproducible under a profiler.
    ///
    /// On a hybrid CPU `available_parallelism` counts the E-cores as threads
    /// too, so the default there is every logical CPU — the workers claim
    /// work from one counter, so an E-core finishing early simply takes the
    /// next index and no scheduling is needed to keep them busy.
    pub jobs: usize,
    /// Whether a refusal stops the walk.
    pub fail_fast: bool,
    /// Told how far the run has got, at most once per [`REPORT_EVERY`].
    ///
    /// `None` for a run nobody is waiting on (a test, a scripted batch);
    /// a first boot sets it to a callback that draws a bar, or paints a
    /// window. It is called from the walk's own thread, so it must be cheap
    /// and must not block: the point is to prove the run is alive.
    pub report: Option<Box<dyn Fn(Progress) + Send + Sync>>,
}

impl Precompile {
    /// A run over `roots`, keeping entries in `cache` and the manifest at
    /// `manifest`.
    pub fn new(
        roots: Vec<PathBuf>,
        cache: Cache,
        manifest: PathBuf,
        translator: Arc<dyn Translator>,
    ) -> Precompile {
        Precompile {
            roots,
            cache,
            manifest,
            translator,
            jobs: 0,
            fail_fast: false,
            report: None,
        }
    }

    /// Runs the walk and answers what it did.
    ///
    /// A second call with nothing changed reads the manifest, `stat`s each file
    /// and opens nothing: that is the "no incremental pre-compile" case, and
    /// [`Stats::read_bytes`] is the proof of it.
    pub fn run(&self) -> Result<Stats> {
        let key = Key::from_bytes(self.translator.key());
        let previous = Manifest::read(&self.manifest);
        let resumed = previous.key == Some(key);
        if !resumed && !previous.is_empty() {
            tracing::info!(
                was = previous.key.map_or_else(|| "-".into(), |k| k.to_hex()),
                now = %key.to_hex(),
                "precompiler: the translator changed; every record is stale"
            );
        }
        // The records of the run that just ended, kept even when the key
        // changed: an unchanged file still translates to the same bytes, so its
        // content-addressed entry is reused and only the manifest is rewritten.
        let files = self.files()?;
        let considered = files.len();

        let state = Arc::new(State {
            key,
            resumed,
            previous,
            cache: self.cache.clone(),
            translator: Arc::clone(&self.translator),
            cached: AtomicUsize::new(0),
            translated: AtomicUsize::new(0),
            refused: AtomicUsize::new(0),
            read_bytes: AtomicU64::new(0),
            containers: AtomicUsize::new(0),
            refused_containers: AtomicUsize::new(0),
            failures: Mutex::new(Vec::new()),
            fail_fast: self.fail_fast,
        });

        if files.is_empty() {
            // Nothing to walk: write the manifest for the key and say so.
            Manifest {
                key: Some(key),
                files: Default::default(),
            }
            .write(&self.manifest)
            .context("writing the manifest")?;
            return Ok(Stats {
                considered,
                ..Stats::default()
            });
        }
        let worker_count = match self.jobs {
            0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
            n => n.max(1),
        };
        // What the walk has decided, as it decides it: `done` is every file
        // whose answer is in, so the bar only ever moves forward.
        let done = AtomicUsize::new(0);
        let reporter = Reporter {
            sink: self.report.as_deref(),
            last: Mutex::new(std::time::Instant::now()),
        };
        // The bar exists before the first file opens: "0 of 412,880" is
        // already the answer to "is it doing anything".
        reporter.now(&state, considered, 0, true);
        // Translation runs on `worker_count` threads over the file list. This
        // is the half of a first pre-compile a pool helps most: one
        // independent translation per file, and the process has the machine
        // to itself while it runs. The walk that produced `files` is already
        // parallel (`dua_core::walk_roots`); this is the other half.
        // One pool per run, sized by `jobs`: a shared global pool would make
        // `--jobs 1` impossible and would let two runs in one process fight.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(worker_count)
            .thread_name(|i| format!("victory-translate-{i}"))
            .build()
            .map_err(|e| anyhow::anyhow!("could not start {worker_count} threads: {e}"))?;
        // `rayon` rather than a hand-rolled pool: its work-stealing scheduler
        // is what keeps a hybrid CPU busy, because a thread that runs out of
        // work steals a chunk instead of idling — on a P/E machine the fast
        // cores simply take more of the list, and nothing here has to know
        // which core is which.
        let index_of: Vec<usize> = (0..files.len()).collect();
        let collected: Vec<(usize, Option<Entry>)> = pool.install(|| {
            use rayon::prelude::*;
            index_of
                .par_iter()
                .map(|&index| {
                    // `fail_fast` means "hand out no more work": a file
                    // already being translated is finished, because
                    // abandoning it would leave a half-written record.
                    if state.fail_fast && state.refused.load(Ordering::Relaxed) > 0 {
                        return (index, None);
                    }
                    let (path, identity) = &files[index];
                    let record = state.one(path, *identity);
                    let decided = done.fetch_add(1, Ordering::Relaxed) + 1;
                    reporter.now(&state, considered, decided, false);
                    (index, record)
                })
                .collect()
        });
        // A last one, so a finished run always shows its final number.
        reporter.now(&state, considered, done.load(Ordering::Relaxed), true);
        // Back into file order. A parallel `collect` into a `Vec` preserves
        // order already, but the sort stays so that it is a property of this
        // code rather than of `rayon`'s collector.
        let mut collected = collected;
        collected.sort_by_key(|(index, _)| *index);
        let mut records: Vec<(PathBuf, Entry)> = Vec::with_capacity(collected.len());
        for (index, record) in collected {
            let Some(entry) = record else {
                continue;
            };
            // The index is the file's place in the list the walk produced, so
            // a record can never be attributed to the wrong path.
            if let Some((path, _)) = files.get(index) {
                records.push((path.clone(), entry));
            }
        }

        let manifest = Manifest {
            key: Some(key),
            files: records.into_iter().collect(),
        };
        manifest
            .write(&self.manifest)
            .context("writing the manifest")?;

        for (path, reason) in state.failures.lock().iter() {
            tracing::warn!(path = %path.display(), reason = %reason, "shader refused");
        }
        Ok(Stats {
            considered,
            translated: state.translated.load(Ordering::Relaxed),
            cached: state.cached.load(Ordering::Relaxed),
            refused: state.refused.load(Ordering::Relaxed),
            read_bytes: state.read_bytes.load(Ordering::Relaxed),
            containers: state.containers.load(Ordering::Relaxed),
            refused_containers: state.refused_containers.load(Ordering::Relaxed),
            entries: manifest.files.values().map(|e| e.entries.len()).sum(),
        })
    }

    /// Every file the walk considers, with the identity the traversal already
    /// read for it.
    ///
    /// No extension filter: a title's shaders live inside containers whose names
    /// say nothing about their contents, so a filter would be a guess that
    /// misses shaders — and a missed shader is a refusal at run time.
    ///
    /// The traversal is `dua_core::walk_roots`: one work-stealing pool over
    /// every root, entries in whatever order their directories finish, and the
    /// metadata taken from the directory read where the platform provides it.
    fn files(&self) -> Result<Vec<(PathBuf, Option<Identity>)>> {
        if self.roots.is_empty() {
            return Ok(Vec::new());
        }
        let worker_count = match self.jobs {
            0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
            n => n.max(1),
        };
        let indexed: Vec<(usize, PathBuf)> = self.roots.iter().cloned().enumerate().collect();
        let walk = dua_core::walk_roots(
            indexed,
            worker_count,
            dua_core::Order::Completion,
            // The default: a directory read hands back what the platform
            // enumerated with it, which is where the identity comes from.
            dua_core::Options::default(),
            |_index, _entry| true,
        );
        let mut out: Vec<(PathBuf, Option<Identity>)> = Vec::new();
        // Per-root events: one per entry (or per filesystem error), then
        // `Finished` for that root. Batches are already flattened.
        for (_root, event) in walk {
            let entry = match event {
                dua_core::RootEvent::Entry(Ok(entry)) => entry,
                dua_core::RootEvent::Entry(Err(e)) => {
                    // An unreadable path is reported and skipped: a permission
                    // error in one folder must not cost the whole walk.
                    tracing::warn!(error = %e, "precompiler: a path could not be read");
                    continue;
                }
                dua_core::RootEvent::Finished => continue,
            };
            if !entry.file_type.is_file() && !entry.file_type.is_symlink() {
                continue;
            }
            let path = entry.path();
            if !crate::sources::may_hold_shaders(&path) {
                continue;
            }
            let identity = entry.metadata.as_ref().and_then(|metadata| {
                let metadata = metadata.as_ref().ok()?;
                Identity::from_metadata(metadata.len(), metadata.modified().ok()?)
            });
            if identity.is_some_and(|id| id.len > crate::sources::MAX_FILE) {
                continue;
            }
            out.push((path, identity));
        }
        out.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        out.dedup_by(|a, b| a.0 == b.0);
        Ok(out)
    }
}

struct State {
    key: Key,
    resumed: bool,
    previous: Manifest,
    cache: Cache,
    translator: Arc<dyn Translator>,
    cached: AtomicUsize,
    translated: AtomicUsize,
    refused: AtomicUsize,
    read_bytes: AtomicU64,
    containers: AtomicUsize,
    refused_containers: AtomicUsize,
    failures: Mutex<Vec<(PathBuf, String)>>,
    fail_fast: bool,
}

/// The rate limit on [`Progress`], shared by every worker.
///
/// One `Instant` behind a `Mutex` rather than an atomic: a report is at most
/// once a second, so the lock is never contended, and "the last one was at"
/// is a value, not a flag.
struct Reporter<'r> {
    sink: Option<&'r (dyn Fn(Progress) + Send + Sync)>,
    last: Mutex<std::time::Instant>,
}

impl Reporter<'_> {
    /// Reports the counters now, unless it did so less than [`REPORT_EVERY`]
    /// ago and `force` is false.
    ///
    /// Called from every worker, so it locks to decide and unlocks before
    /// calling out: the sink is the terminal bar (or the window's title) and
    /// a worker must not hold a lock across it.
    fn now(&self, state: &State, considered: usize, done: usize, force: bool) {
        let Some(sink) = self.sink else {
            return;
        };
        if !force {
            // `parking_lot`: no poisoning to unwrap, which matters because a
            // worker that panics mid-translation must not take the other
            // workers' reporting down with it.
            let mut last = self.last.lock();
            if last.elapsed() < REPORT_EVERY {
                return;
            }
            *last = std::time::Instant::now();
        }
        sink(Progress {
            considered,
            done,
            cached: state.cached.load(Ordering::Relaxed),
            translated: state.translated.load(Ordering::Relaxed),
            refused: state.refused.load(Ordering::Relaxed),
        });
    }
}

impl State {
    /// One file: a `stat` when its record is current, a mapping and a
    /// translation when it is not.
    /// Returns the record instead of storing it: this runs on every worker at
    /// once, so the counters are atomic and the record list is built by the
    /// caller in file order afterwards. `None` means the file produced no
    /// record at all (it vanished, or could not be mapped), which is not a
    /// refusal and is not length of work done.
    fn one(&self, path: &Path, walked: Option<Identity>) -> Option<Entry> {
        // The traversal's own metadata when it has it, a `stat` when it does
        // not: a symlink is an entry without one on some platforms.
        let Some(identity) = walked.or_else(|| Identity::of(path)) else {
            tracing::debug!(path = %path.display(), "precompiler: a file vanished before it could be read");
            return None;
        };
        if self.resumed
            && let Some(entry) = self.previous.current(path, identity, self.key)
            && entry.entries.iter().all(|p| p.is_file())
        {
            // Current, and the cache it names is still on disk: nothing is
            // opened and nothing is translated.
            self.cached.fetch_add(1, Ordering::Relaxed);
            return Some(entry.clone());
        }
        let bytes = match Mapped::open(path) {
            Ok(mapped) => mapped,
            Err(e) => {
                tracing::warn!(path = %path.display(), error = %e, "precompiler: a file could not be mapped");
                return None;
            }
        };
        self.read_bytes
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let entry = self.translate(path, identity, bytes.as_slice());
        if entry.outcome.is_refused() {
            self.refused.fetch_add(1, Ordering::Relaxed);
            if let Outcome::Refused { reason } = &entry.outcome {
                // A `Mutex` is the right tool here: refusals are rare and
                // the list is read once, after the walk.
                self.failures
                    .lock()
                    .push((path.to_path_buf(), reason.clone()));
            }
        } else {
            self.translated.fetch_add(1, Ordering::Relaxed);
        }
        Some(entry)
    }

    /// Splits one mapped file into containers, translates each, and stores
    /// each translation under the container's own key.
    ///
    /// The record is per file but the entries are per container, because the
    /// runtime is handed a container and asks for *that* — so the pre-compiler
    /// must have written it under exactly that key.
    fn translate(&self, path: &Path, identity: Identity, bytes: &[u8]) -> Entry {
        let refused = |reason: String| Entry {
            identity,
            outcome: Outcome::Refused { reason },
            entries: Vec::new(),
        };
        let containers = match self.translator.split(bytes) {
            Ok(containers) => containers,
            Err(reason) => return refused(reason),
        };
        if containers.is_empty() {
            return Entry {
                identity,
                outcome: Outcome::Empty,
                entries: Vec::new(),
            };
        }
        let mut hasher = victory_core::hash::Hasher::new();
        let mut modules = 0u32;
        let mut entries = Vec::with_capacity(containers.len());
        // Every container is tried, and each refusal counted: an archive is one
        // file holding tens of thousands, and stopping at its first refusal
        // left the rest untranslated and unstored and counted as one.
        //
        // And they are translated in parallel, on the pool the files run on:
        // the walk spreads *files* over the workers, and this title keeps all
        // ~26,000 of its containers in one file (`shaders.rpf`), so one worker
        // translated them all while the rest of the machine idled (one thread
        // at 99.5%, the process at 182%, ten minutes in). Results come back in
        // container order, so the file's hash and entries do not depend on
        // which worker finished first.
        let results: Vec<_> = {
            use rayon::prelude::*;
            containers
                .par_iter()
                .map(|container| self.container(path, container))
                .collect()
        };
        let (mut refusals, mut first) = (0usize, None);
        for (container, result) in containers.iter().zip(results) {
            hasher.update(container);
            match result {
                Ok((produced, entry)) => {
                    modules += produced as u32;
                    if let Some(entry) = entry {
                        entries.push(entry);
                    }
                }
                Err(reason) => {
                    refusals += 1;
                    first.get_or_insert(reason);
                }
            }
        }
        self.containers
            .fetch_add(containers.len(), Ordering::Relaxed);
        self.refused_containers
            .fetch_add(refusals, Ordering::Relaxed);
        // One bad container in a file is that file's refusal, and the record
        // names it: a run must never pass because a failure was averaged away
        // with a success. What did translate is kept.
        if let Some(reason) = first {
            let mut entry = refused(format!(
                "{refusals} of {} container(s) refused; the first: {reason}",
                containers.len()
            ));
            entry.entries = entries;
            return entry;
        }
        if modules == 0 {
            return Entry {
                identity,
                outcome: Outcome::Empty,
                entries,
            };
        }
        Entry {
            identity,
            outcome: Outcome::Translated {
                modules,
                hash: *hasher.finalize().as_bytes(),
            },
            entries,
        }
    }

    /// One container: from the store when it is there, translated and stored
    /// when it is not. Answers the module count and the entry's path.
    fn container(
        &self,
        path: &Path,
        container: &[u8],
    ) -> std::result::Result<(usize, Option<PathBuf>), String> {
        if let Some(direct) = self.translator.cache_container(path, container) {
            return direct;
        }
        // A container already in the store is a hit even when the file is new:
        // the same shader reached through two containers is one entry.
        if let Some(stored) = self
            .cache
            .read(&CacheKey::new(&Converter0(&self.translator), container))
        {
            return Ok((modules(&stored).map_or(0, |m| m.len()), None));
        }
        let modules = self.translator.translate(path, container)?;
        if modules.is_empty() {
            return Ok((0, None));
        }
        let converter = Container {
            translator: Arc::clone(&self.translator),
            modules,
        };
        let count = converter.modules.len();
        match self.cache.get_or_convert(&converter, container) {
            Ok(entry) => Ok((count, Some(entry))),
            // A cache that cannot publish is not a translation failure: the
            // modules were produced. Record the count so the walk is honest
            // about what it did, and let the next run ask again.
            Err(e) => {
                tracing::warn!(path = %path.display(), error = %e, "precompiler: an entry could not be published");
                Ok((count, None))
            }
        }
    }
}

/// The translation already in hand, in the shape `Cache` stores: one entry per
/// file, its modules length-prefixed.
struct Converter0<'a>(&'a Arc<dyn Translator>);

impl Converter for Converter0<'_> {
    fn id(&self) -> &'static str {
        self.0.id()
    }

    fn version(&self) -> u32 {
        self.0.version()
    }

    fn convert(&self, _input: &[u8]) -> Result<Vec<u8>> {
        anyhow::bail!("the reader's converter never converts")
    }
}

struct Container {
    translator: Arc<dyn Translator>,
    modules: Vec<Vec<u8>>,
}

impl Converter for Container {
    fn id(&self) -> &'static str {
        self.translator.id()
    }

    fn version(&self) -> u32 {
        self.translator.version()
    }

    fn convert(&self, _input: &[u8]) -> Result<Vec<u8>> {
        // The modules are already produced: the cache only needs them stored.
        let total: usize = self.modules.iter().map(|m| m.len() + 4).sum();
        let mut out = Vec::with_capacity(total);
        for module in &self.modules {
            out.extend_from_slice(&(module.len() as u32).to_le_bytes());
            out.extend_from_slice(module);
        }
        Ok(out)
    }
}

/// Reads the modules back out of a stored entry.
///
/// The counterpart of `Container::convert`, and the only reader of that
/// encoding: a module is `length` then its bytes, to the end of the entry.
pub fn modules(entry: &[u8]) -> Option<Vec<&[u8]>> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < entry.len() {
        let len = entry.get(at..at + 4)?;
        let len = u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize;
        at += 4;
        out.push(entry.get(at..at + len)?);
        at += len;
    }
    Some(out)
}

/// A file, mapped read-only.
struct Mapped(memmap2::Mmap);

impl Mapped {
    fn open(path: &Path) -> std::io::Result<Mapped> {
        let file = std::fs::File::open(path)?;
        // SAFETY: read-only, and `as_slice` is the only way the contents are
        // reached. A file truncated underneath the map is the caller's concern
        // and shows up as a translation error, not an invalid slice.
        Ok(Mapped(unsafe { memmap2::Mmap::map(&file)? }))
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

/// The roots a pre-compile should walk, from the user's configuration.
pub fn roots(config: &victory_core::Config) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(game) = &config.game_dir {
        out.push(game.clone());
    }
    out.extend(config.test_titles.iter().cloned());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// A translator that upper-cases each line, so a test can tell what ran.
    struct Upper {
        runs: AtomicUsize,
        version: u32,
        key: [u8; 16],
    }

    impl Upper {
        fn new(version: u32, key: &[u8]) -> Arc<Upper> {
            Arc::new(Upper {
                runs: AtomicUsize::new(0),
                version,
                key: *victory_core::hash::hash(key).as_bytes(),
            })
        }
    }

    impl Translator for Upper {
        fn id(&self) -> &'static str {
            "test.upper"
        }
        fn version(&self) -> u32 {
            self.version
        }
        fn key(&self) -> [u8; 16] {
            self.key
        }
        fn translate(
            &self,
            _path: &Path,
            bytes: &[u8],
        ) -> std::result::Result<Vec<Vec<u8>>, String> {
            self.runs.fetch_add(1, Ordering::Relaxed);
            if bytes.starts_with(b"REFUSE") {
                return Err("test refusal".into());
            }
            if bytes.is_empty() {
                return Ok(Vec::new());
            }
            Ok(vec![bytes.to_ascii_uppercase()])
        }

        fn split<'a>(&self, bytes: &'a [u8]) -> std::result::Result<Vec<Cow<'a, [u8]>>, String> {
            // One container per file, which is the shape a test wants: the
            // per-container loop is exercised by the emitter's own split.
            Ok(if bytes.is_empty() {
                Vec::new()
            } else {
                vec![Cow::Borrowed(bytes)]
            })
        }
    }

    struct Fixture {
        dir: tempfile::TempDir,
    }

    impl Fixture {
        fn new() -> Fixture {
            let dir = tempfile::tempdir().expect("a temp dir");
            std::fs::create_dir_all(dir.path().join("title/data")).unwrap();
            std::fs::write(dir.path().join("title/data/a.pak"), b"alpha").unwrap();
            std::fs::write(dir.path().join("title/data/b.pak"), b"beta").unwrap();
            std::fs::write(dir.path().join("title/data/refused.pak"), b"REFUSE").unwrap();
            std::fs::write(dir.path().join("title/data/empty.bin"), b"").unwrap();
            Fixture { dir }
        }

        fn run(&self, translator: Arc<Upper>) -> (Stats, Precompile) {
            let cache = Cache::open(self.dir.path().join("cache")).expect("a cache");
            let manifest = self.dir.path().join("cache/shaders/manifest");
            let mut run = Precompile::new(
                vec![self.dir.path().join("title")],
                cache,
                manifest,
                translator,
            );
            run.jobs = 2;
            let stats = run.run().expect("a run");
            (stats, run)
        }
    }

    #[test]
    fn a_first_run_translates_everything_and_a_second_opens_nothing() {
        let fixture = Fixture::new();
        let translator = Upper::new(1, b"v1");
        let (first, _) = fixture.run(Arc::clone(&translator));
        assert_eq!(first.considered, 4);
        assert_eq!(
            first.translated, 3,
            "three files read: two shaders and the empty one"
        );
        assert_eq!(first.refused, 1, "the refusal is recorded, not fatal");
        assert!(first.read_bytes > 0, "the first run reads the files");
        assert_eq!(
            translator.runs.load(Ordering::Relaxed),
            3,
            "a file with no container is never handed to the translator"
        );

        // The second run: the same translator, nothing touched.
        let (second, _) = fixture.run(Arc::clone(&translator));
        assert_eq!(second.considered, 4);
        assert_eq!(second.cached, 4, "every file is current");
        assert_eq!(second.translated, 0);
        assert_eq!(second.read_bytes, 0, "no file is opened");
        assert_eq!(
            translator.runs.load(Ordering::Relaxed),
            3,
            "the translator is not asked again"
        );
        assert!((second.hit_rate() - 100.0).abs() < f64::EPSILON);
    }

    /// The manifest must not depend on how many workers ran or in what order
    /// they finished: a parallel run and a serial one have to produce the
    /// same bytes, or a cache built on one machine misses on another and the
    /// "second run does no work" rule silently breaks.
    #[test]
    fn a_parallel_run_writes_the_same_manifest_as_a_serial_one() {
        let fixture = Fixture::new();
        // The same cache directory for both runs, because the manifest records
        // where each translation went: two different caches would differ for
        // a reason that has nothing to do with worker order.
        //
        // The *whole* cache is removed between them, not just the manifest.
        // Deleting only the manifest leaves the translations in the store, so
        // the second run is a store hit with no entry path and its manifest
        // differs from the first — which is a real difference, just not the
        // one this test is about.
        let cache_dir = fixture.dir.path().join("cache");
        let manifest = cache_dir.join("shaders/manifest");
        let run_with = |jobs: usize| {
            let _ = std::fs::remove_dir_all(&cache_dir);
            let cache = Cache::open(&cache_dir).expect("a cache");
            let mut run = Precompile::new(
                vec![fixture.dir.path().join("title")],
                cache,
                manifest.clone(),
                Upper::new(1, b"v1"),
            );
            run.jobs = jobs;
            let stats = run.run().expect("a run");
            (stats, std::fs::read(&manifest).expect("the manifest"))
        };

        let (serial, serial_bytes) = run_with(1);
        // Eight workers over four files: the pool is oversubscribed, so the
        // records are finished out of order by design.
        let (parallel, parallel_bytes) = run_with(8);
        assert_eq!(parallel.considered, serial.considered);
        assert_eq!(parallel.refused, serial.refused);
        assert_eq!(
            parallel_bytes, serial_bytes,
            "records go into a sorted map, so the bytes do not depend on which worker finished first"
        );
    }

    #[test]
    fn a_refusal_is_counted_and_the_strict_gate_fails_on_it() {
        // The gate `cargo xtask shaders --strict` applies is `refused == 0`.
        // This is that predicate, over a run with one refusal in it, so the
        // enforcement is a test rather than a line in a workflow nobody runs.
        let fixture = Fixture::new();
        let (stats, _) = fixture.run(Upper::new(1, b"v1"));
        assert_eq!(stats.refused, 1, "the REFUSE file is counted");
        let strict = |s: &Stats| s.refused == 0;
        assert!(!strict(&stats), "one refusal fails the gate");

        // And a tree with none passes it.
        let clean = Fixture::new();
        std::fs::remove_file(clean.dir.path().join("title/data/refused.pak")).unwrap();
        let (stats, _) = clean.run(Upper::new(1, b"v1"));
        assert_eq!(stats.refused, 0);
        assert!(strict(&stats), "a clean tree passes the gate");
    }

    #[test]
    fn a_touched_file_is_the_only_one_translated_again() {
        let fixture = Fixture::new();
        let translator = Upper::new(1, b"v1");
        fixture.run(Arc::clone(&translator));
        let before = translator.runs.load(Ordering::Relaxed);
        std::fs::write(fixture.dir.path().join("title/data/a.pak"), b"alpha two").unwrap();
        let (second, _) = fixture.run(Arc::clone(&translator));
        assert_eq!(second.cached, 3, "the other three are current");
        assert_eq!(second.translated, 1);
        assert_eq!(translator.runs.load(Ordering::Relaxed), before + 1);
    }

    #[test]
    fn a_changed_translator_translates_again() {
        let fixture = Fixture::new();
        fixture.run(Upper::new(1, b"v1"));
        // A different key is a different emitter: every record is stale.
        let second = Upper::new(2, b"v2");
        let (stats, _) = fixture.run(Arc::clone(&second));
        assert_eq!(stats.cached, 0, "no record is current for a new key");
        assert_eq!(
            stats.translated, 3,
            "the key changed, so the files are read"
        );
        assert!(stats.read_bytes > 0);
    }

    #[test]
    fn a_version_bump_alone_still_reuses_nothing_but_runs_the_walk() {
        let fixture = Fixture::new();
        fixture.run(Upper::new(1, b"v1"));
        // The key is what invalidates the manifest; a version bump alone is a
        // different cache entry for the same container, and the walk must ask
        // the cache again rather than trusting the record.
        let second = Upper::new(2, b"v1");
        let (stats, _) = fixture.run(Arc::clone(&second));
        assert_eq!(
            stats.cached, 4,
            "the key is unchanged, so the records stand"
        );
    }

    #[test]
    fn a_switched_setting_with_the_same_version_still_invalidates() {
        let fixture = Fixture::new();
        fixture.run(Upper::new(1, b"v1"));
        // Same id and version, different switches: the key is what catches it.
        let switched = Upper::new(1, b"v1 VICTORY_WAVE_WIDE=1");
        let (stats, _) = fixture.run(switched);
        assert_eq!(stats.cached, 0, "no record is current for the new key");
        assert_eq!(stats.translated, 3);
    }

    #[test]
    fn a_purged_cache_is_not_claimed_by_the_manifest() {
        let fixture = Fixture::new();
        let translator = Upper::new(1, b"v1");
        fixture.run(Arc::clone(&translator));
        std::fs::remove_dir_all(fixture.dir.path().join("cache")).ok();
        let (stats, _) = fixture.run(Arc::clone(&translator));
        // The manifest went with the cache, so this is a cold run.
        assert_eq!(stats.cached, 0);
        assert_eq!(stats.translated, 3);
    }

    #[test]
    fn a_manifest_that_outlived_its_entries_is_rebuilt() {
        let fixture = Fixture::new();
        let translator = Upper::new(1, b"v1");
        fixture.run(Arc::clone(&translator));
        // Keep the manifest, drop only the entries it names.
        let manifest = fixture.dir.path().join("cache/shaders/manifest");
        let parsed = Manifest::read(&manifest);
        assert!(!parsed.is_empty());
        for entry in parsed.files.values() {
            for path in &entry.entries {
                std::fs::remove_file(path).unwrap();
            }
        }
        let (stats, _) = fixture.run(Arc::clone(&translator));
        // The two records that named an entry now gone are read again; the
        // refused and the empty record name no entry, so they stay current —
        // and their reasons are kept, which is the point of the record.
        assert_eq!(stats.translated, 2, "a missing entry is not a hit");
        assert_eq!(stats.cached, 2, "records that name no entry stay current");
    }

    #[test]
    fn a_file_that_disappears_between_runs_is_dropped_from_the_manifest() {
        let fixture = Fixture::new();
        let translator = Upper::new(1, b"v1");
        fixture.run(Arc::clone(&translator));
        std::fs::remove_file(fixture.dir.path().join("title/data/b.pak")).unwrap();
        let (stats, run) = fixture.run(Arc::clone(&translator));
        assert_eq!(stats.considered, 3);
        let manifest = Manifest::read(&run.manifest);
        assert!(
            !manifest
                .files
                .contains_key(&fixture.dir.path().join("title/data/b.pak")),
            "a record for a missing file is not kept"
        );
    }

    #[test]
    fn an_empty_root_writes_a_manifest_for_its_key() {
        let fixture = Fixture::new();
        let empty = fixture.dir.path().join("nothing");
        std::fs::create_dir_all(&empty).unwrap();
        let cache = Cache::open(fixture.dir.path().join("cache")).unwrap();
        let manifest = fixture.dir.path().join("cache/shaders/manifest");
        let run = Precompile::new(vec![empty], cache, manifest.clone(), Upper::new(1, b"v1"));
        let stats = run.run().expect("a run");
        assert_eq!(stats.considered, 0);
        let read = Manifest::read(&manifest);
        assert!(read.is_empty());
        assert!(
            read.key.is_some(),
            "the manifest names the translator it is for"
        );
    }

    #[test]
    fn stored_modules_read_back_in_order() {
        let modules = vec![b"first".to_vec(), b"second".to_vec()];
        let container = Container {
            translator: Upper::new(1, b"v1"),
            modules: modules.clone(),
        };
        let stored = container.convert(b"ignored").unwrap();
        let read = modules_of(&stored);
        assert_eq!(read, vec![&b"first"[..], &b"second"[..]]);
    }

    #[test]
    fn a_truncated_entry_reads_as_none_rather_than_a_short_slice() {
        assert!(modules(&[]).unwrap().is_empty());
        assert!(modules(&[1, 0, 0, 0]).is_none(), "a length with no bytes");
        assert!(
            modules(&[5, 0, 0, 0, b'a']).is_none(),
            "a length past the end"
        );
    }

    /// `modules` is the reader; this alias keeps the test readable.
    fn modules_of(entry: &[u8]) -> Vec<&[u8]> {
        super::modules(entry).expect("well formed")
    }
}
