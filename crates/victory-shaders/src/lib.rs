//! The shader pre-compiler and the cache it fills.
//!
//! A title ships hundreds of thousands of shader containers across hundreds of
//! gigabytes, and every one of them costs a translation. The rules this crate
//! is built on:
//!
//! 1. **A second run does no work.** The manifest records, per file, the
//!    identity the filesystem reports (length and modification time) and the
//!    translation it produced. A file whose identity has not changed is not
//!    opened, so a repeat pre-compile costs one `stat` per file and one read of
//!    the manifest — not a re-read of the title and not a re-translation.
//! 2. **A changed translator invalidates everything.** The manifest carries the
//!    [`Key`] it was written for; a different key means every record is stale,
//!    because a translation from an older emitter is not the translation this
//!    one would produce.
//! 3. **A refusal is an outcome, not a crash.** A container the translator
//!    cannot handle is recorded with its reason, and the run carries on: the
//!    report is the list, and a refusal only costs again when the translator
//!    changes.
//! 4. **Nothing is half-written.** Entries and the manifest are published by
//!    rename, so a run killed mid-write leaves the previous state intact and a
//!    reader never sees a partial entry.
//!
//! The translation itself is a [`Translator`] the caller supplies, so the walk,
//! the cache and the manifest are testable without a GPU, a title or the
//! emitter.

pub mod cache_prune;
pub mod emitter;
pub mod fast_cache;
pub mod variant_cache;
#[cfg(test)]
mod key_audit_tests;
pub mod gaps;
mod manifest;
/// The title's names for its shader containers, by hash (`PLAN` §24 R2).
pub mod names;
pub mod packfile;
pub mod sources;
/// Static cost of one translated module (`victory-soak --tax`, `victory shader-stats`).
pub mod spirv_cost;
pub mod store;
pub mod vulkan;
mod walk;

pub use emitter::Emitter;
pub use manifest::{Entry, Identity, Key, Manifest, Outcome, Progress, Stats};
pub use store::Store;
pub use vulkan::Shaders;
pub use walk::{Precompile, Translator, modules, roots};

/// The directory both sides use: the pre-compiler writes it, a run reads it.
///
/// One function rather than two literals, because a run that opened
/// `<cache>/shader` while the pre-compiler wrote `<cache>/shaders` would
/// pre-compile into a place nothing reads — silently, and with every test
/// passing.
pub fn cache_dir(config: &victory_core::Config) -> anyhow::Result<std::path::PathBuf> {
    config.cache_subdir("shaders")
}

/// The manifest, beside the entries it describes.
pub fn manifest_path(config: &victory_core::Config) -> anyhow::Result<std::path::PathBuf> {
    Ok(cache_dir(config)?.join("manifest"))
}
