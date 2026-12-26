//! Driver pipeline binaries (`VK_KHR_pipeline_binary`), one file per pipeline.
//!
//! A `VkPipelineCache` is one opaque blob: the driver keeps a copy of all of it
//! for the whole run (2.1 + 2.8 GB here, `docs/design/memfoot.md` section 6),
//! and it only grows, because nothing can drop an entry of an older translator
//! build from it. A binary is the driver's output for *one* pipeline, so a run
//! reads only the pipelines it makes, when it makes them, and holds none of
//! them afterwards.
//!
//! Layout: `<root>/<driver>/<xx>/<pipeline key hex>.bin`, where
//!
//! - `<driver>` is [`Driver::identify`]: the driver UUID, the
//!   `pipelineCacheUUID` and the extension's *global key*
//!   (`vkGetPipelineKeyKHR` with no create info), which changes whenever
//!   anything outside one pipeline's create info changes what it compiles to
//!   (driver build, enabled features). Another driver's binaries are not
//!   misses to compile over but data the driver would misread, so they live
//!   in another directory. [`BinaryStore::activate_variant`] keeps different
//!   feature sets of the same installed driver isolated and reusable;
//! - the pipeline key is the driver's own hash of the whole create info (the
//!   final SPIR-V of every stage, specialization, state, layout, flags):
//!   content addressing by the one party that knows what matters. Equal
//!   SPIR-V from another translator build is the same file.
//!
//! `<root>/store.id` names the active driver directory, so an index of what a
//! warm built (`warm-spirv*.idx`, `warm-built*.idx`) can tell a replaced store
//! from a grown one (`victory_vulkan::cache_identity`).
//!
//! Nothing here is an error on a run: a missing, short or corrupt file is a
//! miss (a corrupt one is also deleted), and the caller compiles.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result};

use parking_lot::Mutex;

use crate::binary_zstd::{self, Dict, Mode};
pub use crate::binary_entry::{Binary, Corrupt, Entry};

/// The file naming the active driver directory.
pub const ID_FILE: &str = "store.id";
/// A staging file older than this belongs to a writer that died.
const STALE_STAGING: Duration = Duration::from_secs(600);

/// Which driver's binaries a directory holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Driver([u8; 16]);

impl Driver {
    pub fn from_bytes(bytes: [u8; 16]) -> Self {
        Driver(bytes)
    }

    /// The identity of a device's binaries: its driver UUID,
    /// `pipelineCacheUUID` and the extension's global key, plus the entry
    /// format (a new format is a new directory, never a misread file).
    pub fn identify(driver_uuid: &[u8; 16], cache_uuid: &[u8; 16], global_key: &[u8]) -> Driver {
        let mut h = victory_core::hash::Hasher::new();
        h.update(crate::binary_entry::MAGIC);
        h.update(driver_uuid);
        h.update(cache_uuid);
        h.update(&(global_key.len() as u64).to_le_bytes());
        h.update(global_key);
        Driver(*h.finalize().as_bytes())
    }

    /// 32 lowercase hex digits: the directory this driver's binaries live in.
    pub fn to_hex(&self) -> String {
        victory_core::hash::Hash::from_bytes(self.0).to_hex()
    }
}

/// What a read found.
#[derive(Debug, PartialEq, Eq)]
pub enum Lookup {
    Hit(Entry),
    Miss,
    /// The file was there and was not a whole entry for this key; it is gone.
    Corrupt(Corrupt),
}

/// Driver binaries under a cache directory of their own.
#[derive(Debug, Clone)]
pub struct BinaryStore {
    root: PathBuf,
    /// How entries are written (`VICTORY_STORE_COMPRESS`, see [`crate::binary_zstd`]).
    mode: Mode,
    /// Dictionaries read so far, by id, and the one new entries are compressed with.
    dicts: Arc<Mutex<HashMap<u64, Dict>>>,
    writer: Arc<Mutex<Option<Dict>>>,
}

impl BinaryStore {
    /// Opens (creating) a store at `root`. Refuses locations inside the repo:
    /// a binary is derived from the user's game data (`docs/asset-policy.md`).
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        victory_core::ensure_outside_repo(&root)?;
        fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(BinaryStore { root, mode: Mode::from_env(), dicts: Arc::default(), writer: Arc::default() })
    }

    /// The same store writing entries as `mode` says (tests; a run uses `VICTORY_STORE_COMPRESS`).
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }

    fn driver_dir(&self, driver: &Driver) -> PathBuf {
        self.root.join(driver.to_hex())
    }

    /// The dictionary `id` of this driver's directory.
    fn dict(&self, driver: &Driver, id: u64) -> Option<Dict> {
        if let Some(dict) = self.dicts.lock().get(&id) {
            return Some(dict.clone());
        }
        let bytes = fs::read(self.driver_dir(driver).join(Dict::file_name(id))).ok()?;
        let dict = Dict::new(bytes);
        // A file that is not the dictionary its name says is no dictionary.
        (dict.id == id).then(|| {
            self.dicts.lock().insert(id, dict.clone());
            dict
        })
    }

    /// The dictionary new entries are compressed with: the first one on disk, else one made of
    /// `entry`'s largest binary and written for every run after this one.
    fn write_dict(&self, driver: &Driver, entry: &Entry) -> Option<Dict> {
        let mut held = self.writer.lock();
        if held.is_some() {
            return held.clone();
        }
        let dir = self.driver_dir(driver);
        let mut names: Vec<String> = fs::read_dir(&dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("dict-") && n.ends_with(".zdict"))
            .collect();
        names.sort();
        for name in &names {
            let Ok(id) = u64::from_str_radix(&name["dict-".len()..name.len() - ".zdict".len()], 16) else { continue };
            if let Some(dict) = self.dict(driver, id) {
                *held = Some(dict.clone());
                return Some(dict);
            }
        }
        let largest = entry.binaries.iter().max_by_key(|b| b.data.len())?;
        let dict = Dict::new(largest.data.clone());
        fs::create_dir_all(&dir).ok()?;
        atomic_write(&dir, &dir.join(Dict::file_name(dict.id)), &dict.bytes).ok()?;
        self.dicts.lock().insert(dict.id, dict.clone());
        *held = Some(dict.clone());
        Some(dict)
    }

    /// `entry` as the bytes a file holds, compressed when the mode and a dictionary allow.
    fn encoded(&self, driver: &Driver, entry: &Entry) -> Vec<u8> {
        let raw = entry.encode();
        if self.mode == Mode::Off {
            return raw;
        }
        self.write_dict(driver, entry)
            .and_then(|dict| binary_zstd::compress(&raw, &dict).ok())
            .filter(|packed| packed.len() < raw.len())
            .unwrap_or(raw)
    }

    /// The store's root, for a report.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Makes `driver` the store's driver: records it in [`ID_FILE`] (when it
    /// changed) and drops every other driver's directory and this driver's
    /// stale staging files. Answers how many other directories were dropped.
    pub fn activate(&self, driver: &Driver) -> io::Result<usize> {
        self.select(driver)?;
        self.discard_others(driver)
    }

    /// The feature set (e.g. sparse binding) changes the binary key even on
    /// the same adapter. Keep siblings until the actual driver changes.
    /// Only the exact variant is ever used for lookups or the warm index.
    pub fn activate_variant(&self, driver: &Driver, family: &Driver) -> io::Result<usize> {
        let dir = self.driver_dir(driver);
        fs::create_dir_all(&dir)?;
        let marker = dir.join("driver.id");
        let family = family.to_hex();
        if fs::read_to_string(&marker).as_deref().ok() != Some(family.as_str()) {
            atomic_write(&dir, &marker, family.as_bytes())?;
        }
        self.select(driver)?;
        self.discard_except(driver, Some(&family))
    }

    fn select(&self, driver: &Driver) -> io::Result<()> {
        let hex = driver.to_hex();
        let id = self.root.join(ID_FILE);
        if fs::read_to_string(&id).ok().as_deref().map(str::trim) != Some(hex.as_str()) {
            atomic_write(&self.root, &id, format!("{hex}\n").as_bytes())?;
        }
        self.sweep_staging(driver);
        Ok(())
    }

    /// Where the entry for `key` lives, or `None` for a key no driver gives
    /// (empty or longer than `VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR`).
    pub fn path_for(&self, driver: &Driver, key: &[u8]) -> Option<PathBuf> {
        if key.is_empty() || key.len() > crate::binary_entry::MAX_KEY {
            return None;
        }
        let mut drv_buf = [0u8; 32];
        let drv_hex = encode_hex(&driver.0, &mut drv_buf);
        let mut key_buf = [0u8; crate::binary_entry::MAX_KEY * 2 + 4];
        let key_hex_len = key.len() * 2;
        encode_hex(key, &mut key_buf[..key_hex_len]);
        key_buf[key_hex_len..key_hex_len + 4].copy_from_slice(b".bin");
        let shard = std::str::from_utf8(&key_buf[..2]).expect("hex is ASCII");
        let file = std::str::from_utf8(&key_buf[..key_hex_len + 4]).expect("hex is ASCII");
        let mut path = PathBuf::with_capacity(self.root.as_os_str().len() + 1 + 32 + 1 + 2 + 1 + key_hex_len + 4);
        path.push(&self.root);
        path.push(drv_hex);
        path.push(shard);
        path.push(file);
        Some(path)
    }

    /// A file that is not a whole entry: logged, deleted, answered as corrupt.
    fn dropped(&self, path: &Path, why: Corrupt) -> Lookup {
        tracing::warn!(?why, path = %path.display(), "a stored pipeline binary is corrupt; dropped");
        let _ = fs::remove_file(path);
        Lookup::Corrupt(why)
    }

    /// Rewrites the plain file at `path` as a compressed one (`Mode::Migrate`); a failure leaves it.
    fn migrate(&self, driver: &Driver, path: &Path, entry: &Entry) {
        let packed = self.encoded(driver, entry);
        if binary_zstd::is_compressed(&packed)
            && let Some(dir) = path.parent()
        {
            let _ = atomic_write(dir, path, &packed);
        }
    }

    /// Whether an entry is there (not whether it is whole: [`BinaryStore::read`]).
    pub fn contains(&self, driver: &Driver, key: &[u8]) -> bool {
        self.path_for(driver, key).is_some_and(|p| p.is_file())
    }

    /// The entry for `key`. A hit refreshes the file's modification time (when
    /// stale by over an hour), so [`BinaryStore::prune_unused`] keeps what runs
    /// still use without opening every hit twice for writing; a corrupt file
    /// is deleted.
    pub fn read(&self, driver: &Driver, key: &[u8]) -> Lookup {
        let Some(path) = self.path_for(driver, key) else { return Lookup::Miss };
        let Ok((bytes, modified)) = read_uncached(&path) else { return Lookup::Miss };
        // A compressed file holds the plain encoding inside; the checksum in it is checked the same.
        let (bytes, migrate) = if binary_zstd::is_compressed(&bytes) {
            let unpacked = binary_zstd::dict_id(&bytes)
                .and_then(|id| self.dict(driver, id).ok_or(Corrupt::Shape("dictionary missing")))
                .and_then(|dict| binary_zstd::decompress(&bytes, &dict));
            match unpacked {
                Ok(raw) => (raw, false),
                Err(why) => return self.dropped(&path, why),
            }
        } else {
            // Mode::Migrate: the plain file a run reads is written back compressed once it checks out.
            (bytes, self.mode == Mode::Migrate)
        };
        match Entry::decode_owned(bytes, key) {
            Ok(entry) => {
                if migrate {
                    self.migrate(driver, &path, &entry);
                }
                let now = SystemTime::now();
                let stale = modified.is_none_or(|m| {
                    now.duration_since(m).is_ok_and(|age| age >= MTIME_REFRESH_AGE)
                });
                if stale && let Ok(f) = fs::File::options().write(true).open(&path) {
                    let _ = f.set_modified(now);
                }
                Lookup::Hit(entry)
            }
            Err(why) => {
                tracing::warn!(?why, path = %path.display(), "a stored pipeline binary is corrupt; dropped");
                let _ = fs::remove_file(&path);
                Lookup::Corrupt(why)
            }
        }
    }

    /// Publishes `entry` under its pipeline key, atomically: a run killed
    /// mid-write leaves nothing or the whole entry, never half of one.
    /// `Ok(false)`: an entry was already there and is kept (the driver's
    /// answer for one key is the same answer).
    pub fn publish(&self, driver: &Driver, entry: &Entry) -> Result<bool> {
        entry.valid().map_err(|why| anyhow::anyhow!("not a storable entry: {why}"))?;
        let path = self.path_for(driver, &entry.pipeline_key).expect("a valid entry has a valid key");
        if path.is_file() {
            return Ok(false);
        }
        let dir = path.parent().expect("a hashed path has a parent");
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        atomic_write(dir, &path, &self.encoded(driver, entry)).with_context(|| format!("writing {}", path.display()))?;
        Ok(true)
    }

    /// Drops the entry for `key` (one the driver refused to import).
    pub fn remove(&self, driver: &Driver, key: &[u8]) {
        if let Some(path) = self.path_for(driver, key) {
            let _ = fs::remove_file(path);
        }
    }

    /// Files and bytes this driver's directory holds.
    pub fn size(&self, driver: &Driver) -> (usize, u64) {
        let mut out = (0, 0);
        self.each_entry(driver, |_, meta| {
            out.0 += 1;
            out.1 += meta.len();
        });
        out
    }

    /// Drops this driver's entries no run has read or written since `before`
    /// (an older translator build's pipelines), and answers files and bytes
    /// dropped. Entries are small and independent, so this is the whole of
    /// what pruning an opaque `VkPipelineCache` cannot do.
    pub fn prune_unused(&self, driver: &Driver, before: SystemTime) -> (usize, u64) {
        let mut out = (0, 0);
        self.each_entry(driver, |path, meta| {
            if meta.modified().is_ok_and(|m| m < before) && fs::remove_file(path).is_ok() {
                out.0 += 1;
                out.1 += meta.len();
            }
        });
        out
    }

    /// Drops every driver's entries but `keep`'s, and answers how many
    /// directories went: a driver update leaves a whole store's worth of
    /// binaries no driver will read.
    pub fn discard_others(&self, keep: &Driver) -> io::Result<usize> {
        self.discard_except(keep, None)
    }

    fn discard_except(&self, keep: &Driver, family: Option<&str>) -> io::Result<usize> {
        let kept = keep.to_hex();
        let mut dropped = 0;
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            // Only what this store made: 32 hex digits.
            let ours = name.len() == 32 && name.bytes().all(|b| b.is_ascii_hexdigit());
            if !entry.file_type()?.is_dir() || name == kept || !ours {
                continue;
            }
            if let Some(family) = family {
                // A legacy directory has no marker. Leave it intact until
                // its first activation identifies the installed driver.
                let Ok(id) = fs::read_to_string(entry.path().join("driver.id")) else { continue };
                if id == family {
                    continue;
                }
            }
            fs::remove_dir_all(entry.path())?;
            dropped += 1;
        }
        Ok(dropped)
    }

    fn each_entry(&self, driver: &Driver, mut f: impl FnMut(&Path, &fs::Metadata)) {
        let Ok(dirs) = fs::read_dir(self.root.join(driver.to_hex())) else { return };
        for dir in dirs.flatten() {
            let Ok(files) = fs::read_dir(dir.path()) else { continue };
            for file in files.flatten() {
                let path = file.path();
                if path.extension().is_some_and(|e| e == "bin")
                    && let Ok(meta) = file.metadata()
                {
                    f(&path, &meta);
                }
            }
        }
    }

    fn sweep_staging(&self, driver: &Driver) {
        let Ok(dirs) = fs::read_dir(self.root.join(driver.to_hex())) else { return };
        let old = SystemTime::now().checked_sub(STALE_STAGING).unwrap_or(SystemTime::UNIX_EPOCH);
        for dir in dirs.flatten() {
            let Ok(files) = fs::read_dir(dir.path()) else { continue };
            for file in files.flatten() {
                let staged = file.file_name().to_string_lossy().starts_with(".tmp-");
                let stale = file.metadata().and_then(|m| m.modified()).is_ok_and(|m| m < old);
                if staged && stale {
                    let _ = fs::remove_file(file.path());
                }
            }
        }
    }
}

/// Writes `bytes` to a staging file in `dir` and renames it onto `path`.
fn atomic_write(dir: &Path, path: &Path, bytes: &[u8]) -> io::Result<()> {
    static STAGED: AtomicU64 = AtomicU64::new(0);
    let staged = dir.join(format!(".tmp-{}-{}", std::process::id(), STAGED.fetch_add(1, Ordering::Relaxed)));
    let written = fs::write(&staged, bytes).and_then(|()| fs::rename(&staged, path));
    if written.is_err() {
        let _ = fs::remove_file(&staged);
    }
    written
}

#[cfg(test)]
#[path = "binary_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "binary_zstd_store_tests.rs"]
mod zstd_tests;

/// Only refresh a hit's mtime when older than this (avoids a second write-open per read).
const MTIME_REFRESH_AGE: Duration = Duration::from_secs(3600);

/// Encodes `bytes` as lowercase hex into `out` (which must be `bytes.len() * 2` long).
fn encode_hex<'a>(bytes: &[u8], out: &'a mut [u8]) -> &'a str {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let dst = &mut out[..bytes.len() * 2];
    for (i, &b) in bytes.iter().enumerate() {
        dst[i * 2] = HEX[(b >> 4) as usize];
        dst[i * 2 + 1] = HEX[(b & 0x0f) as usize];
    }
    std::str::from_utf8(dst).expect("hex is ASCII")
}

/// Reads a store entry and drops its pages from the page cache: an entry is read once per run and
/// its bytes go to the driver (b15: 4.15 GB read, charged to the 24 GiB cgroup as file cache).
/// `VICTORY_DROP_READ_CACHE=0` keeps them; `VICTORY_DROP_BATCH=1` drops them on the `cache-drop` thread.
fn read_uncached(path: &Path) -> io::Result<(Vec<u8>, Option<SystemTime>)> {
    use std::io::Read as _;
    let mut file = fs::File::open(path)?;
    let meta = file.metadata().ok();
    let modified = meta.as_ref().and_then(|m| m.modified().ok());
    let mut bytes = Vec::with_capacity(meta.map_or(0, |m| m.len() as usize));
    file.read_to_end(&mut bytes)?;
    victory_core::pagecache::drop_file_later(file, bytes.len() as u64);
    Ok((bytes, modified))
}
