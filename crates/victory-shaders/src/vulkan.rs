//! What the Vulkan backend asks the shader store.
//!
//! The pre-compiler writes a SPIR-V module per container; the Vulkan backend
//! needs exactly that when a title hands it a container to create a module
//! from. This is the one join, kept out of `victory-vulkan` so that crate stays
//! free of a cache and a translator it does not own:
//!
//! ```text
//! pre-compile:  container -> translate -> store
//! run:          container -> store -> vkCreateShaderModule   (a hit)
//!                          -> translate -> store             (a miss)
//! ```
//!
//! The counters exist because "is the store actually being hit" is a question a
//! run has to be able to answer without a profiler: a rate of zero on a second
//! boot means the pre-compiler and the run disagree about the key.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::emitter::Emitter;
use crate::store::Store;
use crate::walk::Translator;

/// The store and the translator, ready for a run.
pub struct Shaders {
    store: Store,
    emitter: Emitter,
    hits: AtomicU64,
    misses: AtomicU64,
    /// Hits that the pre-compiler had already written.
    precompiled: AtomicU64,
}

impl Shaders {
    /// Opens the store both sides use, for the local adapter.
    pub fn open() -> anyhow::Result<Shaders> {
        let store = Store::configured()?;
        tracing::info!(cache = %store.root().display(), "shader store");
        Ok(Shaders::with(store))
    }

    /// Opens the store at `dir`, for a run that names its own cache.
    pub fn at(dir: impl Into<std::path::PathBuf>) -> anyhow::Result<Shaders> {
        Ok(Shaders::with(Store::open(dir)?))
    }

    fn with(store: Store) -> Shaders {
        Shaders {
            store,
            emitter: Emitter::new(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            precompiled: AtomicU64::new(0),
        }
    }

    /// The SPIR-V modules for `container`, from the store when it is there and
    /// from the emitter when it is not.
    ///
    /// A refusal is the translator's `Err`, unchanged: the caller decides what
    /// a shader that will not translate means for the draw it belongs to, and
    /// this does not turn one into an empty answer.
    pub fn modules(&self, container: &[u8]) -> Result<Vec<Vec<u8>>, String> {
        if let Some(modules) = self.store.modules(container) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            self.precompiled.fetch_add(1, Ordering::Relaxed);
            return Ok(modules);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let modules = self
            .emitter
            .translate(std::path::Path::new("<title>"), container)?;
        if !modules.is_empty() {
            // Best effort: a read-only cache directory must not fail a draw.
            self.store.publish(container, &modules);
        }
        Ok(modules)
    }

    /// Hits, misses, and how many hits the pre-compiler had already written.
    pub fn counts(&self) -> (u64, u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.precompiled.load(Ordering::Relaxed),
        )
    }

    /// The directory the entries live in.
    pub fn root(&self) -> &std::path::Path {
        self.store.root()
    }
}

impl Shaders {
    /// The container's modules, created as Vulkan shader modules on `device`.
    ///
    /// This is the whole runtime path in one call: ask the store the
    /// pre-compiler filled, translate and publish on a miss, and hand the
    /// result to `vkCreateShaderModule`. The stage is not part of a module, so
    /// the caller pairs these with the stages at pipeline creation — the same
    /// split the emitter uses.
    ///
    /// On both Windows and Linux: a title's shaders are SPIR-V here, and
    /// `victory-vulkan` is the only graphics API in the tree.
    pub fn modules_for(
        &self,
        device: &victory_vulkan::device::Device,
        container: &[u8],
    ) -> Result<Vec<victory_vulkan::device::ShaderModule>, String> {
        let mut out = Vec::new();
        for module in self.modules(container)? {
            out.push(device.shader_module(&module)?);
        }
        if out.is_empty() {
            // A container with no shader in it is not a draw: say so rather
            // than handing back nothing and letting the caller build a
            // pipeline with no stages.
            return Err("a container with no SPIR-V module".to_owned());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A container that really is not a shader: the store answers nothing and
    /// the emitter answers no modules, so the call is a miss that produces
    /// nothing rather than an error.
    const NOT_A_SHADER: &[u8] = b"this is not a DXBC container";

    #[test]
    fn a_miss_translates_and_an_empty_answer_is_not_cached() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let shaders = Shaders::at(dir.path().join("shaders")).expect("a store");
        let modules = shaders.modules(NOT_A_SHADER).expect("not a refusal");
        assert!(modules.is_empty(), "no shader in that file");
        // Nothing worth an entry was produced, so the second call is a miss
        // again: an empty answer is not a cache entry.
        assert_eq!(shaders.counts(), (0, 1, 0));
        assert!(shaders.modules(NOT_A_SHADER).expect("again").is_empty());
        assert_eq!(shaders.counts(), (0, 2, 0));
    }

    #[test]
    fn a_containers_modules_come_from_the_store_when_the_pre_compiler_wrote_them() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let shaders = Shaders::at(dir.path().join("shaders")).expect("a store");
        // What a pre-compile would have written.
        let container = b"a container";
        let modules = vec![b"a spir-v module".to_vec()];
        shaders
            .store
            .publish(container, &modules)
            .expect("published");
        assert_eq!(shaders.modules(container).expect("a hit"), modules);
        assert_eq!(shaders.counts(), (1, 0, 1), "a hit, no translation");
        // And again, so the hit counter is a rate and not a flag.
        assert_eq!(shaders.modules(container).expect("a hit"), modules);
        assert_eq!(shaders.counts(), (2, 0, 2));
    }
}
