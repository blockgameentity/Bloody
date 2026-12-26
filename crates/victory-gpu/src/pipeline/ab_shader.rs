//! The shader of an in-run A/B's arm (`crate::ab`, `vulkan::ab_arm`): the title's shader with another module.
//!
//! As a quad-masked twin (`quad_mask`) it is a [`Shader`] with a hash of its own, so every key made from
//! hashes (`graphics_key`, the GPL parts) names another pipeline and no key of the base moves. It may be the
//! arm of such a twin: it keeps the mask, which is spliced into the arm's module as into the plain one.

use std::sync::{Arc, OnceLock};

use victory_shaders::fast_cache::{self, CachedSpirv};

use super::Shader;

impl Shader {
    /// The module this shader is built from, and whether it was there already: the translation of its
    /// container, or an A/B arm's own.
    pub(crate) fn translated(&self) -> Result<(CachedSpirv, bool), String> {
        match &self.module {
            Some(module) => Ok((CachedSpirv::clone(module), true)),
            None => fast_cache::translate_or_cached(self.source_hash(), self.container()).map_err(|e| e.to_string()),
        }
    }

    /// This shader made of arm `arm`'s `module` (1 = the first arm after the base).
    pub(crate) fn of_arm(&self, arm: usize, module: CachedSpirv) -> Arc<Shader> {
        let hash = OnceLock::new();
        let _ = hash.set(arm_hash(self.hash(), arm));
        Arc::new(Shader {
            unordered: Default::default(),
            stage: self.stage,
            hash,
            container: self.container.clone(),
            inputs: OnceLock::new(),
            twin: self.twin.clone(),
            module: Some(Arc::new(module)),
        })
    }
}

/// 16 hex digits, as every shader hash.
fn arm_hash(hash: &str, arm: usize) -> String {
    let digest = xxhash_rust::xxh3::xxh3_64(format!("ab-arm|{hash}|{arm}").as_bytes());
    format!("{digest:016x}")
}
