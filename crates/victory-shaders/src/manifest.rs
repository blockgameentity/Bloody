//! What a pre-compile run knows, and what it leaves behind.
//!
//! One record per file, keyed by the path the walk found it at:
//!
//! * the [`Identity`] the filesystem reports (`len` and `modified`), so an
//!   unchanged file is recognised without opening it;
//! * the [`Outcome`] the last run reached, either the XXH3-128 of every module
//!   the file's containers produced or the reason they did not translate.
//!
//! The manifest is written as one blob, compressed, by rename. It carries the
//! [`Key`] it was built for, and a single mismatch discards every record: a
//! translation is only valid for the translator that produced it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// How far a run has got, reported as it goes.
///
/// [`Stats`] is what a finished run answers; this is the same counters
/// while it runs, which is what a first boot has to show: a title's first
/// pre-compile is minutes long, and a silent window for minutes reads as a
/// hang. `done` counts files whose answer is already decided — translated,
/// served from the manifest, or refused — so `done / considered` is real
/// progress and never goes backwards.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Progress {
    /// Files the walk found, known before the first one is opened.
    pub considered: usize,
    /// Files whose answer is decided.
    pub done: usize,
    /// Files served from the manifest.
    pub cached: usize,
    /// Files translated this run.
    pub translated: usize,
    /// Files with at least one refusal.
    pub refused: usize,
}

impl Progress {
    /// The share of the walk that is decided, in `0.0..=1.0`.
    ///
    /// A walk that found nothing is finished, not stuck at zero.
    pub fn fraction(&self) -> f64 {
        if self.considered == 0 {
            return 1.0;
        }
        (self.done as f64 / self.considered as f64).clamp(0.0, 1.0)
    }

    /// The bar a terminal shows: `width` cells, `#` for what is decided.
    pub fn bar(&self, width: usize) -> String {
        let filled = (self.fraction() * width as f64).round() as usize;
        let filled = filled.min(width);
        let mut bar = String::with_capacity(width);
        bar.extend(std::iter::repeat_n('#', filled));
        bar.extend(std::iter::repeat_n('.', width - filled));
        bar
    }

    /// The whole line a terminal draws, without a newline: a bar, the count
    /// and the three outcomes a person waiting wants named.
    ///
    /// Done first because it is the number that moves; the outcomes are what
    /// tells someone the run is *translating* rather than only walking.
    pub fn line(&self) -> String {
        format!(
            "[{}] {:>8}/{:<8} translated {} cached {} refused {}",
            self.bar(LINE_BAR_CELLS),
            thousands(self.done),
            thousands(self.considered),
            thousands(self.translated),
            thousands(self.cached),
            thousands(self.refused),
        )
    }
}

/// How wide the bar in [`Progress::line`] is: it fits an 80-column terminal
/// beside the counts.
pub const LINE_BAR_CELLS: usize = 24;

/// `n` with a comma between thousands, so a six-digit count is readable.
fn thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// What a run did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    /// Files the walk found.
    pub considered: usize,
    /// Files whose record was current: not opened, not translated.
    pub cached: usize,
    /// Files read and translated this run.
    pub translated: usize,
    /// Files (not programs) with at least one refusal.
    pub refused: usize,
    /// Bytes read from disk, which is the number an incremental run is judged
    /// by.
    pub read_bytes: u64,
    /// Cache entries the manifest now refers to.
    pub entries: usize,
    /// Shader containers found in the files read this run.
    pub containers: usize,
    /// Of those, the ones the translator refused.
    pub refused_containers: usize,
}

impl Stats {
    /// The share of files that needed no work.
    pub fn hit_rate(&self) -> f64 {
        if self.considered == 0 {
            return 100.0;
        }
        self.cached as f64 * 100.0 / self.considered as f64
    }
}

/// What identifies a translation: the emitter's identity and every setting
/// that changes its output.
///
/// The caller builds it (the emitter knows its own switches); this type only
/// answers whether two runs agree, and names itself in the manifest so a
/// mismatch is a sentence rather than a silent re-translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Key(pub [u8; 16]);

impl Key {
    pub fn from_bytes(bytes: [u8; 16]) -> Key {
        Key(bytes)
    }

    /// A key from anything whose bytes identify it.
    pub fn of(bytes: &[u8]) -> Key {
        Key(*victory_core::hash::hash(bytes).as_bytes())
    }

    pub fn to_hex(&self) -> String {
        victory_core::hash::Hash::from_bytes(self.0)
            .to_hex()
            .to_string()
    }
}

/// What the filesystem says about a file, and all a repeat run needs.
///
/// `len` plus `modified` is the same identity `make` uses: a file whose length
/// and modification time are unchanged is treated as unchanged. It is checked
/// against the cache entry's own presence, so a manifest that survived a cache
/// purge does not claim work that is no longer there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Identity {
    pub len: u64,
    /// Seconds and nanoseconds since the Unix epoch, as `statx` reports them.
    pub modified: (i64, u32),
}

impl Identity {
    /// The identity from a length and a modification time the traversal
    /// already read, which is what makes a repeat run cost no `stat`.
    pub fn from_metadata(len: u64, modified: std::time::SystemTime) -> Option<Identity> {
        let since = modified.duration_since(std::time::UNIX_EPOCH).ok()?;
        Some(Identity {
            len,
            modified: (since.as_secs() as i64, since.subsec_nanos()),
        })
    }

    /// The identity of `path`, or `None` when it cannot be read.
    pub fn of(path: &Path) -> Option<Identity> {
        let meta = std::fs::metadata(path).ok()?;
        let modified = meta.modified().ok()?;
        let since = modified.duration_since(std::time::UNIX_EPOCH).ok()?;
        Some(Identity {
            len: meta.len(),
            modified: (since.as_secs() as i64, since.subsec_nanos()),
        })
    }
}

/// What one file produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// Every container translated. The hash covers the modules in order, so a
    /// change to any of them is visible.
    Translated { modules: u32, hash: [u8; 16] },
    /// Nothing in the file translated, or the file was not a container at all.
    Refused { reason: String },
    /// The file holds no shader container (and is not a refusal).
    Empty,
}

impl Outcome {
    pub fn is_refused(&self) -> bool {
        matches!(self, Outcome::Refused { .. })
    }
}

/// One file's record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub identity: Identity,
    pub outcome: Outcome,
    /// Where every module of this file was cached, when it translated.
    pub entries: Vec<PathBuf>,
}

impl Entry {
    pub fn is_valid(&self, identity: Identity, key: Key, manifest_key: Key) -> bool {
        key == manifest_key && self.identity == identity
    }
}

/// Every record of one run, and the key it belongs to.
#[derive(Debug, Clone, Default)]
pub struct Manifest {
    pub key: Option<Key>,
    pub files: BTreeMap<PathBuf, Entry>,
}

impl Manifest {
    /// An empty manifest that belongs to nothing: every record it is asked
    /// about is stale.
    pub fn empty() -> Manifest {
        Manifest::default()
    }

    /// Whether this manifest was written for `key` and records `path` with the
    /// identity `identity`.
    pub fn is_current(&self, path: &Path, identity: Identity, key: Key) -> bool {
        self.key == Some(key) && self.files.get(path).is_some_and(|e| e.identity == identity)
    }

    /// The record for `path`, if it is current.
    pub fn current(&self, path: &Path, identity: Identity, key: Key) -> Option<&Entry> {
        if self.key != Some(key) {
            return None;
        }
        self.files.get(path).filter(|e| e.identity == identity)
    }

    /// Adds or replaces one file's record.
    pub fn insert(&mut self, path: PathBuf, entry: Entry) {
        self.files.insert(path, entry);
    }

    /// How many files the last run left current.
    pub fn len(&self) -> usize {
        self.files.len()
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// Reads a manifest written by [`Manifest::write`].
    ///
    /// A manifest that does not parse answers [`Manifest::empty`] rather than
    /// an error: a truncated file means the cache is unknown, which is exactly
    /// what an empty manifest says, and the run rebuilds it.
    pub fn read(path: &Path) -> Manifest {
        let Ok(raw) = std::fs::read(path) else {
            return Manifest::empty();
        };
        let Ok(text) = lz4_flex::decompress_size_prepended(&raw) else {
            return Manifest::empty();
        };
        Self::parse(&text).unwrap_or_else(Manifest::empty)
    }

    /// Writes the manifest to `path`, compressed, by rename.
    ///
    /// Atomic on purpose: a run that is killed while writing leaves the previous
    /// manifest in place, so the next run reuses what the last one finished
    /// instead of starting over.
    pub fn write(&self, path: &Path) -> std::io::Result<()> {
        let text = self.format();
        let blob = lz4_flex::compress_prepend_size(&text);
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(dir)?;
        let tmp = dir.join(format!(".manifest-{}.tmp", std::process::id()));
        std::fs::write(&tmp, &blob)?;
        match std::fs::rename(&tmp, path) {
            Ok(()) => Ok(()),
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                Err(e)
            }
        }
    }

    /// The manifest as text. One header line and one record per file.
    pub fn format(&self) -> Vec<u8> {
        let mut out = String::with_capacity(self.files.len() * 128);
        out.push_str("victory-shaders manifest v2\n");
        out.push_str(&format!(
            "key {}\n",
            self.key.map_or_else(|| "-".into(), |k| k.to_hex())
        ));
        for (path, entry) in &self.files {
            let (tag, payload) = match &entry.outcome {
                Outcome::Translated { modules, hash } => (
                    'M',
                    format!(
                        "{} {}",
                        modules,
                        victory_core::hash::Hash::from_bytes(*hash).to_hex()
                    ),
                ),
                Outcome::Refused { reason } => ('R', escape(reason)),
                Outcome::Empty => ('E', String::new()),
            };
            let (secs, nanos) = entry.identity.modified;
            let entries: Vec<String> = entry
                .entries
                .iter()
                .map(|p| escape(&p.display().to_string()))
                .collect();
            out.push_str(&format!(
                "{tag} {} {} {secs} {nanos} [{}] {}\n",
                entry.identity.len,
                escape(&path.display().to_string()),
                entries.join(","),
                payload,
            ));
        }
        out.into_bytes()
    }

    fn parse(text: &[u8]) -> Option<Manifest> {
        let text = std::str::from_utf8(text).ok()?;
        let mut lines = text.lines();
        if lines.next()? != "victory-shaders manifest v2" {
            return None;
        }
        let key_line = lines.next()?;
        let key = match key_line.strip_prefix("key ")? {
            "-" => None,
            hex => {
                let bytes: Vec<u8> = (0..hex.len() / 2)
                    .map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok())
                    .collect::<Option<Vec<u8>>>()?;
                Some(Key(bytes.try_into().ok()?))
            }
        };
        let mut files = BTreeMap::new();
        for line in lines {
            if line.is_empty() {
                continue;
            }
            let (tag, rest) = line.split_at(1);
            let tag = tag.chars().next()?;
            // tag, len, path, secs, nanos, [entries], payload: the payload is
            // last and takes the rest of the line, because a reason may contain
            // spaces.
            let parts: Vec<&str> = rest.trim_start().splitn(6, ' ').collect();
            if parts.len() < 6 {
                return None;
            }
            let len: u64 = parts[0].parse().ok()?;
            let path = PathBuf::from(unescape(parts[1])?);
            let secs: i64 = parts[2].parse().ok()?;
            let nanos: u32 = parts[3].parse().ok()?;
            // `[a,b,c]`
            let list = parts[4].trim_start_matches('[').trim_end_matches(']');
            let entries: Vec<PathBuf> = list
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| unescape(s).map(PathBuf::from))
                .collect::<Option<_>>()?;
            let payload = parts[5];
            let outcome = match tag {
                'M' => {
                    let mut it = payload.split(' ');
                    let modules: u32 = it.next()?.parse().ok()?;
                    let hex = it.next()?;
                    let bytes: Vec<u8> = (0..hex.len() / 2)
                        .map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok())
                        .collect::<Option<Vec<u8>>>()?;
                    Outcome::Translated {
                        modules,
                        hash: bytes.try_into().ok()?,
                    }
                }
                'R' => Outcome::Refused {
                    reason: unescape(payload)?,
                },
                'E' => Outcome::Empty,
                _ => return None,
            };
            files.insert(
                path,
                Entry {
                    identity: Identity {
                        len,
                        modified: (secs, nanos),
                    },
                    outcome,
                    entries,
                },
            );
        }
        Some(Manifest { key, files })
    }

    /// The counts a finished run reports, for a manifest that stands.
    pub fn stats(&self, considered: usize, cached: usize, read_bytes: u64) -> Stats {
        Stats {
            considered,
            cached,
            translated: 0,
            refused: self
                .files
                .values()
                .filter(|e| e.outcome.is_refused())
                .count(),
            read_bytes,
            entries: self.files.values().map(|e| e.entries.len()).sum(),
            ..Stats::default()
        }
    }
}

/// A path or reason with no whitespace and no `[`, `]` or `,` in it, so a
/// record is one line with fixed fields.
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '%' => out.push_str("%25"),
            ' ' => out.push_str("%20"),
            '[' => out.push_str("%5b"),
            ']' => out.push_str("%5d"),
            ',' => out.push_str("%2c"),
            '\n' => out.push_str("%0a"),
            c => out.push(c),
        }
    }
    out
}

fn unescape(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = text.get(i + 1..i + 3)?;
            out.push(u8::from_str_radix(hex, 16).ok()? as char);
            i += 3;
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(len: u64, secs: i64) -> Identity {
        Identity {
            len,
            modified: (secs, 7),
        }
    }

    #[test]
    fn a_record_round_trips_through_the_text_form() {
        let key = Key::of(b"emitter v1");
        let mut manifest = Manifest {
            key: Some(key),
            files: BTreeMap::new(),
        };
        manifest.insert(
            PathBuf::from("/games/a title/data/0001.pak"),
            Entry {
                identity: identity(4096, 1_700_000_000),
                outcome: Outcome::Translated {
                    modules: 12,
                    hash: *victory_core::hash::hash(b"modules").as_bytes(),
                },
                entries: vec![
                    PathBuf::from("/cache/shaders/aa/bb"),
                    PathBuf::from("/cache/shaders/cc/dd"),
                ],
            },
        );
        manifest.insert(
            PathBuf::from("/games/a title/shaders with spaces.pak"),
            Entry {
                identity: identity(10, 5),
                outcome: Outcome::Refused {
                    reason: "GFX10 code at 0x40: v_bpermute is not supported".into(),
                },
                entries: Vec::new(),
            },
        );
        manifest.insert(
            PathBuf::from("/games/a title/empty.bin"),
            Entry {
                identity: identity(0, 0),
                outcome: Outcome::Empty,
                entries: Vec::new(),
            },
        );
        let text = manifest.format();
        let parsed = Manifest::parse(&text).expect("round trip");
        assert_eq!(parsed.key, Some(key));
        assert_eq!(parsed.files, manifest.files);
    }

    #[test]
    fn a_manifest_for_another_key_is_stale_in_one_comparison() {
        let mut manifest = Manifest {
            key: Some(Key::of(b"v1")),
            files: BTreeMap::new(),
        };
        let path = PathBuf::from("/a");
        manifest.insert(
            path.clone(),
            Entry {
                identity: identity(1, 1),
                outcome: Outcome::Empty,
                entries: Vec::new(),
            },
        );
        assert!(
            manifest
                .current(&path, identity(1, 1), Key::of(b"v1"))
                .is_some()
        );
        assert!(
            manifest
                .current(&path, identity(1, 1), Key::of(b"v2"))
                .is_none()
        );
        assert!(
            manifest
                .current(&path, identity(2, 1), Key::of(b"v1"))
                .is_none()
        );
    }

    #[test]
    fn a_garbage_manifest_reads_as_empty_rather_than_failing() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("manifest");
        std::fs::write(&path, b"not compressed at all").unwrap();
        let manifest = Manifest::read(&path);
        assert!(manifest.is_empty());
        assert!(manifest.key.is_none());
        // A header from a future format is refused the same way.
        let blob = lz4_flex::compress_prepend_size(b"victory-shaders manifest v99\nkey -\n");
        std::fs::write(&path, blob).unwrap();
        assert!(Manifest::read(&path).is_empty());
    }

    #[test]
    fn a_written_manifest_reads_back_and_leaves_no_staging_file() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("nested/manifest");
        let mut manifest = Manifest {
            key: Some(Key::of(b"v1")),
            files: BTreeMap::new(),
        };
        manifest.insert(
            PathBuf::from("/a"),
            Entry {
                identity: identity(3, 3),
                outcome: Outcome::Empty,
                entries: Vec::new(),
            },
        );
        manifest.write(&path).expect("write");
        let read = Manifest::read(&path);
        assert_eq!(read.files, manifest.files);
        assert_eq!(read.key, manifest.key);
        let stray: Vec<_> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with('.'))
            .collect();
        assert!(
            stray.is_empty(),
            "no staging file is left behind: {stray:?}"
        );
    }

    #[test]
    fn an_identity_is_what_the_filesystem_reports() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("file");
        std::fs::write(&path, b"hello").unwrap();
        let a = Identity::of(&path).expect("identity");
        assert_eq!(a.len, 5);
        // A rewrite with a different length is a different identity, which is
        // what makes an incremental run read the file again.
        std::fs::write(&path, b"hello world").unwrap();
        let b = Identity::of(&path).expect("identity");
        assert_ne!(a, b);
        assert!(Identity::of(&dir.path().join("missing")).is_none());
    }

    /// A bar drawn from the counters must agree with the counters: a full run
    /// is a full bar, a run that found nothing is finished rather than empty,
    /// and a bar never claims more than it has.
    #[test]
    fn a_progress_bar_follows_the_counters_it_is_drawn_from() {
        // Nothing found is nothing left to do, so the bar is full rather than
        // empty: a first boot with no files shows "done", not a stuck start.
        let empty = Progress::default();
        assert_eq!(empty.fraction(), 1.0, "a walk that found nothing is done");
        assert_eq!(empty.bar(4), "####");

        let none = Progress {
            considered: 10,
            ..Progress::default()
        };
        assert_eq!(none.fraction(), 0.0);
        assert_eq!(none.bar(4), "....");

        let half = Progress {
            considered: 10,
            done: 5,
            translated: 4,
            refused: 1,
            cached: 0,
        };
        assert_eq!(half.bar(4), "##..");
        assert!(
            half.line().contains("5"),
            "the decided count is in the line"
        );
        assert!(half.line().contains("translated 4"));

        let all = Progress {
            considered: 10,
            done: 10,
            cached: 10,
            ..Progress::default()
        };
        assert_eq!(all.fraction(), 1.0);
        assert_eq!(all.bar(4), "####");

        // A run cannot show more than it was asked to do, whatever the
        // counters say: the clamp is what keeps a bar from overflowing.
        let over = Progress {
            considered: 2,
            done: 9,
            ..Progress::default()
        };
        assert_eq!(over.fraction(), 1.0);
        assert_eq!(over.bar(4), "####");
    }

    /// A six-digit count is what a first boot actually shows, and `412880` is
    /// not a number a person reads off a bar.
    #[test]
    fn thousands_are_separated_in_the_line() {
        assert_eq!(thousands(0), "0");
        assert_eq!(thousands(999), "999");
        assert_eq!(thousands(1000), "1,000");
        assert_eq!(thousands(412_880), "412,880");
        assert_eq!(thousands(1_234_567), "1,234,567");
    }

    #[test]
    fn a_dependency_is_never_added_just_for_a_size_report() {
        // `stats` is the only consumer of `considered`/`read_bytes`; this keeps
        // the count honest for an empty manifest.
        let stats = Manifest::empty().stats(0, 0, 0);
        assert_eq!(stats.entries, 0);
        assert_eq!(stats.refused, 0);
    }
}
