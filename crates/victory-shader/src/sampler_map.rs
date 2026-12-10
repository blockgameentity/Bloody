//! Dense indices for literal S# (`VICTORY_SAMPLER_STATE=1`).
//!
//! A shader that builds its S# from constants names its sampler by a constant
//! index, so two S# can never share a bucket the way two hashes can. The index
//! is the S#'s line in a file beside the shader cache: a cached translation
//! carries the number, so the file has to outlive it (the cache directory's
//! `sampler-map.txt`, or `VICTORY_SAMPLER_MAP`). Lines are appended under a
//! lock file (`create_new`, a stale lock is stolen after 3 s), and a missing
//! or unwritable file means [`dense`] answers `None`: the shader then uses the
//! hash bucket, which is the only option that needs no shared state.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Most dense entries (the host makes at most 1,500 samplers).
pub const MAX_DENSE: u32 = 1024;

/// The words of one canonical S# as the file spells them.
fn spell(w: [u32; 4]) -> String {
    format!("{:08x} {:08x} {:08x} {:08x}", w[0], w[1], w[2], w[3])
}

fn parse(line: &str) -> Option<[u32; 4]> {
    let mut it = line.split_whitespace().map(|t| u32::from_str_radix(t, 16).ok());
    let w = [it.next()??, it.next()??, it.next()??, it.next()??];
    it.next().is_none().then_some(w)
}

/// A map backed by `path`.
pub struct Map {
    path: Option<PathBuf>,
    by_words: HashMap<[u32; 4], u32>,
    /// The file's entries in order: entry `n` is line `n`.
    count: u32,
}

impl Map {
    pub fn new(path: Option<PathBuf>) -> Map {
        let mut m = Map { path, by_words: HashMap::new(), count: 0 };
        m.reload();
        m
    }

    fn reload(&mut self) {
        let Some(text) = self.path.as_deref().and_then(|p| std::fs::read_to_string(p).ok()) else {
            return;
        };
        self.by_words.clear();
        self.count = 0;
        for line in text.lines() {
            // A line that does not parse still takes its number: indices are
            // line numbers and must not shift.
            if let Some(w) = parse(line) {
                self.by_words.entry(w).or_insert(self.count);
            }
            self.count += 1;
        }
    }

    pub fn lookup(&self, w: [u32; 4]) -> Option<u32> {
        self.by_words.get(&w).copied()
    }

    /// The index of `w`, appending it to the file when it is new.
    pub fn dense(&mut self, w: [u32; 4]) -> Option<u32> {
        if let Some(n) = self.lookup(w) {
            return Some(n);
        }
        let path = self.path.clone()?;
        let _lock = Lock::take(&path)?;
        // Another process may have appended since: its entries come first.
        self.reload();
        if let Some(n) = self.lookup(w) {
            return Some(n);
        }
        if self.count >= MAX_DENSE {
            return None;
        }
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&path).ok()?;
        // A file that does not end in a newline would glue two entries.
        let needs_nl = std::fs::read(&path).ok().is_some_and(|b| b.last().is_some_and(|c| *c != b'\n'));
        let line = format!("{}{}\n", if needs_nl { "\n" } else { "" }, spell(w));
        f.write_all(line.as_bytes()).ok()?;
        self.reload();
        self.lookup(w)
    }

    pub fn len(&self) -> u32 {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// The lock file beside the map, removed on drop.
struct Lock(PathBuf);

impl Lock {
    fn take(map: &Path) -> Option<Lock> {
        let mut name = map.as_os_str().to_owned();
        name.push(".lock");
        let path = PathBuf::from(name);
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).ok()?;
        }
        let began = Instant::now();
        loop {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(_) => return Some(Lock(path)),
                Err(_) if began.elapsed() > Duration::from_secs(3) => {
                    // The holder died: take its place.
                    let _ = std::fs::remove_file(&path);
                    if began.elapsed() > Duration::from_secs(4) {
                        return None;
                    }
                }
                Err(_) => std::thread::sleep(Duration::from_millis(5)),
            }
        }
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Where the process's map lives: `VICTORY_SAMPLER_MAP`, else
/// `<cache dir>/sampler-map.txt` (`VICTORY_CACHE_DIR`, else the user cache
/// directory's `victory/cache`, as `victory_core::Config` picks it).
fn default_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("VICTORY_SAMPLER_MAP").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(p));
    }
    let cache = match std::env::var_os("VICTORY_CACHE_DIR").filter(|p| !p.is_empty()) {
        Some(p) => PathBuf::from(p),
        None => std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?
            .join("victory")
            .join("cache"),
    };
    Some(cache.join("sampler-map.txt"))
}

static GLOBAL: Mutex<Option<Map>> = Mutex::new(None);

/// The process's dense index of canonical S# `w` (assigning one).
pub fn dense(w: [u32; 4]) -> Option<u32> {
    GLOBAL.lock().get_or_insert_with(|| Map::new(default_path())).dense(w)
}

/// The index `w` already has.
pub fn lookup(w: [u32; 4]) -> Option<u32> {
    GLOBAL.lock().get_or_insert_with(|| Map::new(default_path())).lookup(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("victory-samplermap-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d.join("sampler-map.txt")
    }

    #[test]
    fn indices_are_dense_stable_and_shared_between_processes() {
        let p = temp("a");
        let mut a = Map::new(Some(p.clone()));
        assert_eq!(a.dense([1, 2, 3, 4]), Some(0));
        assert_eq!(a.dense([5, 6, 7, 8]), Some(1));
        assert_eq!(a.dense([1, 2, 3, 4]), Some(0));
        // A second process that opened the file earlier sees the new entry
        // and appends after it.
        let mut b = Map::new(Some(p.clone()));
        assert_eq!(b.lookup([5, 6, 7, 8]), Some(1));
        assert_eq!(a.dense([9, 9, 9, 9]), Some(2));
        assert_eq!(b.dense([9, 9, 9, 9]), Some(2));
        assert_eq!(b.dense([0xa, 0, 0, 0]), Some(3));
        assert_eq!(a.dense([0xa, 0, 0, 0]), Some(3));
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }

    #[test]
    fn a_map_with_no_file_hands_out_nothing() {
        let mut m = Map::new(None);
        assert_eq!(m.dense([1, 1, 1, 1]), None);
        assert!(m.is_empty());
    }

    #[test]
    fn a_damaged_line_keeps_its_number_and_the_cap_holds() {
        let p = temp("b");
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, "garbage\n00000001 00000002 00000003 00000004").unwrap();
        let mut m = Map::new(Some(p.clone()));
        assert_eq!(m.lookup([1, 2, 3, 4]), Some(1));
        // No trailing newline in the file: the append does not glue lines.
        assert_eq!(m.dense([5, 5, 5, 5]), Some(2));
        let text: String = std::fs::read_to_string(&p).unwrap();
        assert_eq!(text.lines().count(), 3);
        for k in 3..MAX_DENSE {
            assert_eq!(m.dense([k, 0, 0, 0]), Some(k));
        }
        assert_eq!(m.dense([0xffff, 1, 1, 1]), None);
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }
}
