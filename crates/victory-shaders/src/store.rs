//! The runtime's side of the shader cache: one lookup, no conversion.
//!
//! The pre-compiler writes an entry per **container**, under the key
//! `CacheKey::keyed(id, version, container)` — the same three things the
//! runtime has in hand when a title hands it a shader. So a run asks the store
//! the same question the pre-compiler answered, and a hit is one `read`:
//!
//! ```text
//! pre-compile:  container -> translate -> store[key(id, v, container)]
//! run:          container -> store[key(id, v, container)] -> vkCreateShaderModule
//! ```
//!
//! A miss is not an error: the run translates and fills the store itself, which
//! is what makes a first run without a pre-compile still work. What the store
//! buys is that it happens once per container on the machine rather than once
//! per boot.

use std::path::PathBuf;

use victory_pipeline::{Cache, CacheKey};

use crate::emitter::Emitter;
use crate::walk::Translator;

/// The shader cache, as the runtime uses it.
#[derive(Debug, Clone)]
pub struct Store {
    cache: Cache,
    /// The converter id and version the entries were written under, so a
    /// lookup computes exactly the writer's key.
    id: &'static str,
    version: u32,
}

impl Store {
    /// Opens the store the pre-compiler writes into.
    ///
    /// The same directory, deliberately: `victory xtask shaders` writes
    /// `<cache>/shaders`, and a run that opened anywhere else would pre-compile
    /// into a place nothing reads.
    pub fn open(dir: impl Into<PathBuf>) -> anyhow::Result<Store> {
        let emitter = Emitter::new();
        Ok(Store {
            cache: Cache::open(dir)?,
            id: emitter.id(),
            version: emitter.version(),
        })
    }

    /// The store at the directory both sides use, from the user's config.
    pub fn configured() -> anyhow::Result<Store> {
        let cfg = victory_core::Config::load()?;
        Store::open(crate::cache_dir(&cfg)?)
    }

    /// The translation of `container`, when it is stored.
    ///
    /// Answers the modules in the order the pre-compiler wrote them, or `None`
    /// for a container this machine has not translated. Owned rather than
    /// borrowed: the entry lives in a `Vec` that this call reads and drops, and
    /// a caller that wants `&[u8]` slices it.
    pub fn modules(&self, container: &[u8]) -> Option<Vec<Vec<u8>>> {
        let key = CacheKey::keyed(self.id, self.version, container);
        let stored = self.cache.read(&key)?;
        Some(
            crate::walk::modules(&stored)?
                .into_iter()
                .map(<[u8]>::to_vec)
                .collect(),
        )
    }

    /// Whether `container` is stored. Cheaper than [`Store::modules`] when only
    /// the answer matters.
    pub fn contains(&self, container: &[u8]) -> bool {
        self.cache
            .contains(&CacheKey::keyed(self.id, self.version, container))
    }

    /// Puts `modules` in the store for `container`, which is what a run does on
    /// a miss so the next boot is a hit.
    ///
    /// Unlike the pre-compiler this takes the bytes rather than translating:
    /// the caller has them, and the store's job is not to decide anything.
    pub fn publish(&self, container: &[u8], modules: &[Vec<u8>]) -> Option<PathBuf> {
        let key = CacheKey::keyed(self.id, self.version, container);
        let stored = self.cache.path_for(&key);
        if stored.is_file() {
            return Some(stored);
        }
        let converter = Stored {
            modules: modules.to_vec(),
        };
        self.cache.get_or_convert(&converter, container).ok()
    }

    /// The directory the entries live in, for a log line.
    pub fn root(&self) -> &std::path::Path {
        self.cache.root()
    }
}

/// A translation already in hand, in the shape the store writes: one container,
/// its modules length-prefixed.
struct Stored {
    modules: Vec<Vec<u8>>,
}

impl victory_pipeline::Converter for Stored {
    fn id(&self) -> &'static str {
        // Must be the emitter's, or the key would not match.
        Emitter::new().id()
    }

    fn version(&self) -> u32 {
        Emitter::new().version()
    }

    fn convert(&self, _input: &[u8]) -> anyhow::Result<Vec<u8>> {
        let total: usize = self.modules.iter().map(|m| m.len() + 4).sum();
        let mut out = Vec::with_capacity(total);
        for module in &self.modules {
            out.extend_from_slice(&(module.len() as u32).to_le_bytes());
            out.extend_from_slice(module);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_the_pre_compiler_wrote_is_what_the_run_reads() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let store = Store::open(dir.path().join("shaders")).expect("a store");
        let container = b"a console shader container";
        assert!(store.modules(container).is_none(), "a miss before anything");

        let modules = vec![b"module one".to_vec(), b"module two".to_vec()];
        store.publish(container, &modules).expect("published");

        let read = store.modules(container).expect("a hit after publishing");
        assert_eq!(read, vec![b"module one".to_vec(), b"module two".to_vec()]);
        assert!(store.contains(container));
    }

    #[test]
    fn another_container_is_a_miss() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let store = Store::open(dir.path().join("shaders")).expect("a store");
        store.publish(b"one", &[b"m".to_vec()]).expect("published");
        assert!(store.modules(b"one").is_some());
        assert!(
            store.modules(b"two").is_none(),
            "content-addressed, not by name"
        );
        assert!(!store.contains(b"two"));
    }

    #[test]
    fn publishing_twice_is_one_entry() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let store = Store::open(dir.path().join("shaders")).expect("a store");
        let first = store.publish(b"c", &[b"m".to_vec()]).expect("published");
        let second = store.publish(b"c", &[b"m".to_vec()]).expect("published");
        assert_eq!(first, second, "the same entry, not a second copy");
    }

    #[test]
    fn an_empty_module_list_is_stored_and_read_back_empty() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let store = Store::open(dir.path().join("shaders")).expect("a store");
        store.publish(b"c", &[]).expect("published");
        assert_eq!(store.modules(b"c"), Some(Vec::new()));
    }

    #[test]
    fn a_corrupt_entry_is_a_miss_rather_than_a_bad_module() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let store = Store::open(dir.path().join("shaders")).expect("a store");
        store.publish(b"c", &[b"m".to_vec()]).expect("published");
        let key = CacheKey::keyed(store.id, store.version, b"c");
        std::fs::write(store.cache.path_for(&key), b"\xff\xff\xff\xff").unwrap();
        assert!(store.modules(b"c").is_none(), "a truncated entry is a miss");
    }
}
