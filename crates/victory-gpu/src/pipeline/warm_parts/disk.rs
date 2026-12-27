//! What this step has ever put on the disk, so that it can be bounded: the part files it published, in a ledger beside the
//! store, and the translations it wrote, in the index of each translator build (gone from the sum when the build is pruned).
//! Nothing is ever deleted here: a file this step made may be the one a load binds next.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::index;

const LEDGER: &str = "warm-parts.bytes";
/// Default of `VICTORY_WARM_PARTS_MAX_MIB`: translations and parts of every translator build together.
const MAX_MIB: u64 = 2048;
/// Nothing is written with less free on the cache's disk (`VICTORY_WARM_PARTS_MIN_FREE_GIB`).
const MIN_FREE_GIB: u64 = 40;

fn number(var: &str, default: u64) -> u64 {
    std::env::var(var).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// A file as the disk holds it, in blocks of 4 KiB.
pub(super) fn blocks(bytes: u64) -> u64 {
    bytes.next_multiple_of(4096)
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) part_bytes: u64,
    pub(super) spirv_bytes: u64,
    pub(super) part_count: u64,
    pub(super) run_part_bytes: u64,
    pub(super) run_spirv_bytes: u64,
    pub(super) run_part_count: u64,
}

impl Stats {
    pub(super) fn total_bytes(self) -> u64 {
        self.part_bytes + self.spirv_bytes
    }

    pub(super) fn bytes_per_part(self) -> u64 {
        self.part_bytes.checked_div(self.part_count).unwrap_or(0)
    }
}

pub(super) struct Disk {
    ledger: PathBuf,
    /// Names this ledger: a store that was removed and made again has another.
    pub(super) id: String,
    part_bytes: AtomicU64,
    spirv_bytes: AtomicU64,
    part_count: AtomicU64,
    run_part_bytes: AtomicU64,
    run_spirv_bytes: AtomicU64,
    run_part_count: AtomicU64,
    /// `pipeline_binary.(bytes_written + 4096 * published, published)` of this process already in the ledger.
    counted: parking_lot::Mutex<(u64, u64)>,
    max: u64,
    floor: u64,
    dir: PathBuf,
}

/// What the store of this process published: `(bytes rounded up per file, count)`.
fn published() -> (u64, u64) {
    let counts = victory_vulkan::pipeline_binary::counts();
    let of = |name: &str| counts.iter().find(|(n, _)| *n == name).map_or(0, |(_, v)| *v);
    let count = of("published");
    (of("bytes_written") + 4096 * count, count)
}

/// `(bytes, count)` summed from ledger lines (`<bytes>` or `<bytes> <count>`).
fn sum(text: &str) -> (u64, u64) {
    text.lines().fold((0, 0), |(bytes, count), line| {
        let mut fields = line.split_whitespace();
        let Some(b) = fields.next().and_then(|s| s.parse::<u64>().ok()) else {
            return (bytes, count);
        };
        let n = fields.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
        (bytes + b, count + n)
    })
}

/// The translations this step wrote, over all builds beside `spirv`.
fn translations(spirv: &Path) -> u64 {
    let Some(read) = spirv.parent().and_then(|root| std::fs::read_dir(root).ok()) else { return 0 };
    read.flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("spirv-"))
        .filter_map(|e| std::fs::read_to_string(e.path().join(index::FILE)).ok())
        .map(|text| index::bytes(&text))
        .sum()
}

impl Disk {
    pub(super) fn open(store: &Path, spirv: &Path) -> Result<Disk, String> {
        let ledger = store.join(LEDGER);
        if !ledger.exists() {
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            std::fs::write(&ledger, format!("id {now:x}\n")).map_err(|e| format!("{}: {e}", ledger.display()))?;
        }
        let text = std::fs::read_to_string(&ledger).map_err(|e| format!("{}: {e}", ledger.display()))?;
        let (part_bytes, part_count) = sum(&text);
        Ok(Disk {
            id: text.lines().next().unwrap_or_default().to_owned(),
            part_bytes: AtomicU64::new(part_bytes),
            spirv_bytes: AtomicU64::new(translations(spirv)),
            part_count: AtomicU64::new(part_count),
            run_part_bytes: AtomicU64::new(0),
            run_spirv_bytes: AtomicU64::new(0),
            run_part_count: AtomicU64::new(0),
            counted: parking_lot::Mutex::new(published()),
            max: number("VICTORY_WARM_PARTS_MAX_MIB", MAX_MIB) << 20,
            floor: number("VICTORY_WARM_PARTS_MIN_FREE_GIB", MIN_FREE_GIB) << 30,
            dir: spirv.to_owned(),
            ledger,
        })
    }

    /// A translation of this size was written (the index keeps its line).
    pub(super) fn translated(&self, bytes: u64) {
        self.spirv_bytes.fetch_add(bytes, Relaxed);
        self.run_spirv_bytes.fetch_add(bytes, Relaxed);
    }

    /// Writes down what was published since the last call.
    pub(super) fn settle(&self) {
        let mut prev = self.counted.lock();
        let (now_bytes, now_count) = published();
        let new_bytes = now_bytes.saturating_sub(prev.0);
        let new_count = now_count.saturating_sub(prev.1);
        *prev = (now_bytes, now_count);
        if new_bytes == 0 && new_count == 0 {
            return;
        }
        self.part_bytes.fetch_add(new_bytes, Relaxed);
        self.part_count.fetch_add(new_count, Relaxed);
        self.run_part_bytes.fetch_add(new_bytes, Relaxed);
        self.run_part_count.fetch_add(new_count, Relaxed);
        if let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(&self.ledger) {
            let _ = f.write_all(format!("{new_bytes} {new_count}\n").as_bytes());
        }
    }

    pub(super) fn stats(&self) -> Stats {
        Stats {
            part_bytes: self.part_bytes.load(Relaxed),
            spirv_bytes: self.spirv_bytes.load(Relaxed),
            part_count: self.part_count.load(Relaxed),
            run_part_bytes: self.run_part_bytes.load(Relaxed),
            run_spirv_bytes: self.run_spirv_bytes.load(Relaxed),
            run_part_count: self.run_part_count.load(Relaxed),
        }
    }

    pub(super) fn used(&self) -> u64 {
        self.stats().total_bytes()
    }

    /// Why nothing more may be written.
    pub(super) fn full(&self) -> Option<String> {
        if self.used() >= self.max {
            return Some(format!("the {} MiB it may fill are full (VICTORY_WARM_PARTS_MAX_MIB)", self.max >> 20));
        }
        free_bytes(&self.dir).is_some_and(|b| b < self.floor).then(|| format!("under {} GiB free on the cache's disk", self.floor >> 30))
    }
}

/// Free bytes on the disk of `dir`; `None` where nothing answers.
#[cfg(target_os = "linux")]
fn free_bytes(dir: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: a plain C struct of integers, for which all zeros is a value.
    let mut stats: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: a NUL-terminated path and room for the statistics.
    (unsafe { libc::statvfs(path.as_ptr(), &mut stats) } == 0).then(|| stats.f_bavail * stats.f_frsize)
}
#[cfg(not(target_os = "linux"))]
fn free_bytes(_: &Path) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bytes_of_every_build_and_every_pass_count_against_the_limit() {
        let root = std::env::temp_dir().join(format!("warm-parts-disk-{}", std::process::id()));
        let (store, old, new) = (root.join("store"), root.join("spirv-old"), root.join("spirv-new"));
        for d in [&store, &old, &new] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(old.join(index::FILE), "identity a\nb 1000\n= p\nb 24\n").unwrap();
        let mut first = Disk::open(&store, &new).unwrap();
        assert_eq!(first.used(), 1024);
        std::fs::OpenOptions::new().append(true).open(store.join(LEDGER)).unwrap().write_all(b"500 2\n500\n").unwrap();
        first.max = 1024;
        assert!(first.full().unwrap().contains("VICTORY_WARM_PARTS_MAX_MIB"));
        let again = Disk::open(&store, &new).unwrap();
        let st = again.stats();
        assert_eq!((again.used(), &again.id), (2024, &first.id));
        assert_eq!((st.part_bytes, st.part_count, st.spirv_bytes, st.bytes_per_part()), (1000, 2, 1024, 500));
        std::fs::remove_dir_all(&old).unwrap();
        assert_eq!(Disk::open(&store, &new).unwrap().used(), 1000, "a pruned build no longer counts");
        std::fs::remove_file(store.join(LEDGER)).unwrap();
        assert_ne!(Disk::open(&store, &new).unwrap().id, first.id, "a new store holds nothing of the old one");
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!((blocks(1), blocks(4096)), (4096, 4096));
    }
}
