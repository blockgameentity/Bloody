//! Driver pipeline binaries (`VK_KHR_pipeline_binary`), kept for a precompile
//! (PLAN section 17.1).
//!
//! A `VkPipelineCache` is one file the driver rewrites whole — 845 MB here, and
//! written again every time it grows — so a run that made a thousand pipelines
//! rewrote it a thousand times. A binary is that driver's own output for *one*
//! pipeline, so it can be stored per key and read back before the pipeline is
//! made: no compile, no async stand-in draw, no cache rewrite.
//!
//! Three things decide whether a stored binary is still this pipeline:
//!
//! - the **driver's** UUID (`VkPhysicalDeviceIDProperties::driverUUID`). A
//!   binary from another driver is not a miss to be compiled over, it is data
//!   the driver would misinterpret, so it lives in that driver's directory and
//!   is never read for another one;
//! - the **translation**, under the shader cache's own 16-hex name: a changed
//!   translator, or a different container, is a different binary;
//! - the pipeline **description** — the stages and the state they are made
//!   with — hashed, because one translation becomes several pipelines.
//!
//! Nothing here is an error on a run: a missing file, a short one, or a name
//! that is not a hash is a miss, and the caller compiles as today. The store is
//! filled by `victory precompile`, which is the only place a binary can be
//! produced (PLAN section 17.1); until that step lands nothing calls `publish`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};

/// The driver's own identity, `VkPhysicalDeviceIDProperties::driverUUID`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Driver([u8; 16]);

impl Driver {
    pub fn from_bytes(bytes: [u8; 16]) -> Self {
        Driver(bytes)
    }

    /// 32 lowercase hex digits: the directory this driver's binaries live in,
    /// so another driver's are not merely stale, they are somewhere else.
    pub fn to_hex(&self) -> String {
        victory_core::hash::Hash::from_bytes(self.0).to_hex()
    }
}

/// Driver binaries under a cache directory of their own.
#[derive(Debug, Clone)]
pub struct BinaryStore {
    root: PathBuf,
}

impl BinaryStore {
    /// Opens (creating) a store at `root`. Refuses locations inside the repo:
    /// a binary is derived from the user's game data (`docs/asset-policy.md`).
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        victory_core::ensure_outside_repo(&root)?;
        fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(BinaryStore { root })
    }

    /// The store's root, for a report.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Where one binary lives, or `None` when `translation` is not the hex name
    /// of a shader: a path built from arbitrary text could leave the root, and
    /// nothing that is not a hash was ever stored.
    pub fn path_for(
        &self,
        driver: &Driver,
        translation: &str,
        description: &[u8],
    ) -> Option<PathBuf> {
        let name = translation.to_ascii_lowercase();
        // 16 digits is the shader cache's name, 32 a whole digest.
        if !matches!(name.len(), 16..=32) || !name.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let (prefix, _) = name.split_at(2);
        let described = victory_core::hash::hash(description).to_hex();
        Some(
            self.root
                .join(driver.to_hex())
                .join(prefix)
                .join(format!("{name}-{}.bin", &described[..16])),
        )
    }

    /// The binary for this driver, translation and description, if it is there.
    pub fn read(&self, driver: &Driver, translation: &str, description: &[u8]) -> Option<Vec<u8>> {
        fs::read(self.path_for(driver, translation, description)?).ok()
    }

    /// Whether one is there; cheaper than [`BinaryStore::read`] when only the
    /// answer matters.
    pub fn contains(&self, driver: &Driver, translation: &str, description: &[u8]) -> bool {
        self.path_for(driver, translation, description)
            .is_some_and(|path| path.is_file())
    }

    /// Publishes the driver's bytes for this key, atomically: a run killed
    /// mid-write leaves the previous entry, never half of a new one.
    ///
    /// An entry already there is kept rather than replaced — the driver's
    /// answer for a given key is the same answer, so the second write is
    /// nothing but disk.
    pub fn publish(
        &self,
        driver: &Driver,
        translation: &str,
        description: &[u8],
        binary: &[u8],
    ) -> Result<PathBuf> {
        let path = self
            .path_for(driver, translation, description)
            .with_context(|| format!("{translation:?} is not a shader's hex name"))?;
        if path.is_file() {
            return Ok(path);
        }
        let dir = path.parent().expect("a hashed path has a parent");
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        static STAGED: AtomicU64 = AtomicU64::new(0);
        let staged = dir.join(format!(
            ".tmp-{}-{}",
            std::process::id(),
            STAGED.fetch_add(1, Ordering::Relaxed)
        ));
        let written = fs::write(&staged, binary)
            .with_context(|| format!("writing {}", staged.display()))
            .and_then(|()| {
                fs::rename(&staged, &path)
                    .with_context(|| format!("renaming into {}", path.display()))
            });
        if let Err(e) = written {
            let _ = fs::remove_file(&staged);
            return Err(e);
        }
        Ok(path)
    }

    /// Drops every driver's entries but `keep`'s, and answers how many were
    /// dropped: a driver update leaves a whole store's worth of binaries no
    /// driver will read, and the store has no other owner to sweep them.
    pub fn discard_others(&self, keep: &Driver) -> std::io::Result<usize> {
        let kept = keep.to_hex();
        let mut dropped = 0;
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            if !entry.file_type()?.is_dir() || entry.file_name().to_string_lossy() == kept {
                continue;
            }
            fs::remove_dir_all(entry.path())?;
            dropped += 1;
        }
        Ok(dropped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AMD: Driver = Driver([0x11; 16]);
    const NVIDIA: Driver = Driver([0x22; 16]);
    const NAME: &str = "5983e7a1cb6cacb2";
    const STATE: &[u8] = b"vs+ps, blend off";

    fn store() -> (tempfile::TempDir, BinaryStore) {
        let tmp = tempfile::tempdir().expect("a temp dir");
        let store = BinaryStore::open(tmp.path().join("binaries")).expect("a store");
        (tmp, store)
    }

    #[test]
    fn a_binary_round_trips_and_the_description_is_part_of_the_key() {
        let (_tmp, store) = store();
        assert!(!store.contains(&AMD, NAME, STATE));
        let path = store
            .publish(&AMD, NAME, STATE, b"driver bytes")
            .expect("published");
        assert_eq!(
            store.read(&AMD, NAME, STATE).as_deref(),
            Some(&b"driver bytes"[..])
        );
        assert!(store.contains(&AMD, NAME, STATE));
        // One translation, two pipelines: the state is what tells them apart.
        assert!(!store.contains(&AMD, NAME, b"vs+ps, blend on"));
        assert!(store.read(&AMD, NAME, b"vs+ps, blend on").is_none());
        assert!(!store.contains(&AMD, "0123456789abcdef", STATE));
        assert_eq!(path, store.path_for(&AMD, NAME, STATE).unwrap());
    }

    #[test]
    fn another_drivers_binary_is_never_read() {
        let (_tmp, store) = store();
        store
            .publish(&AMD, NAME, STATE, b"amd bytes")
            .expect("published");
        assert!(
            store.read(&NVIDIA, NAME, STATE).is_none(),
            "not read for another driver"
        );
        assert_eq!(
            store.discard_others(&NVIDIA).unwrap(),
            1,
            "AMD's whole directory"
        );
        assert!(store.read(&AMD, NAME, STATE).is_none());
        assert_eq!(
            store.discard_others(&NVIDIA).unwrap(),
            0,
            "nothing left to drop"
        );
    }

    #[test]
    fn a_name_that_is_not_a_hash_is_a_miss_rather_than_a_path() {
        let (_tmp, store) = store();
        let long = "a".repeat(33);
        for bad in [
            "",
            "..",
            "../../etc/passwd",
            "not hex at all",
            "0123456789abcde",
            long.as_str(),
        ] {
            assert!(store.path_for(&AMD, bad, STATE).is_none(), "{bad:?}");
            assert!(store.read(&AMD, bad, STATE).is_none(), "{bad:?}");
            assert!(!store.contains(&AMD, bad, STATE), "{bad:?}");
            assert!(store.publish(&AMD, bad, STATE, b"x").is_err(), "{bad:?}");
        }
        // Upper case is the same shader, so it is the same entry.
        store
            .publish(&AMD, &NAME.to_uppercase(), STATE, b"x")
            .expect("published");
        assert!(store.contains(&AMD, NAME, STATE));
    }

    #[test]
    fn publishing_twice_is_one_entry_and_leaves_no_staging_file() {
        let (_tmp, store) = store();
        let first = store
            .publish(&AMD, NAME, STATE, b"first")
            .expect("published");
        let second = store
            .publish(&AMD, NAME, STATE, b"second")
            .expect("published");
        assert_eq!(first, second);
        assert_eq!(
            fs::read(&second).unwrap(),
            b"first",
            "the entry already there is kept"
        );
        let entries = fs::read_dir(second.parent().unwrap()).unwrap().count();
        assert_eq!(entries, 1, "one entry, no temporary left beside it");
    }

    #[test]
    fn a_store_inside_the_repo_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("binaries");
        assert!(BinaryStore::open(inside).is_err());
    }
}
