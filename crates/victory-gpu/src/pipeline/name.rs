//! A shader's name, and what tells two shaders apart.
//!
//! The name is the first 8 bytes of the container's BLAKE3, in hex: what run
//! logs print, what `VICTORY_SKIP_PIPELINES` / `VICTORY_LEAVE_OUT` and the
//! shader-specific workarounds in `draw.rs` / `make.rs` / `streamline.rs`
//! match, what dumped `.spv` files are called, and what the translation cache
//! (`fast_cache`) is keyed by. It does not change.
//!
//! What changed is when it is computed. A boot makes a shader for every
//! container its pipeline descriptions name -- 18,663 of them, 186 MiB -- and
//! hashing each with BLAKE3 up front was ~0.45 CPU-s on the title's threads,
//! for names almost none of them is ever asked for (a boot binds dozens). So
//! shaders are told apart by [`identity`] (XXH3-128: not cryptographic, and it
//! need not be -- nothing here is adversarial, and 128 bits leaves collisions
//! out of reach), and the name is made the first time something reads it.

use std::fmt;
use std::sync::{Arc, OnceLock};

/// What two containers are compared by: XXH3-128 of their bytes.
pub(crate) fn identity(bytes: &[u8]) -> u128 {
    xxhash_rust::xxh3::xxh3_128(bytes)
}

/// A shader's name: its container's BLAKE3, made when first read.
pub(crate) struct ShaderName {
    bytes: Arc<[u8]>,
    text: OnceLock<String>,
}

impl ShaderName {
    /// The name of `bytes`, made on first use.
    pub(crate) fn of(bytes: Arc<[u8]>) -> Self {
        Self { bytes, text: OnceLock::new() }
    }

    /// A name given outright (a variant's, or a test's).
    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn fixed(text: String) -> Self {
        Self { bytes: Arc::from(&[][..]), text: OnceLock::from(text) }
    }

    pub(crate) fn as_str(&self) -> &str {
        self.text.get_or_init(|| blake3::hash(&self.bytes).to_hex()[..16].to_owned())
    }
}

impl std::ops::Deref for ShaderName {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for ShaderName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Debug for ShaderName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

impl PartialEq<str> for ShaderName {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for ShaderName {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_name_is_still_the_blake3_prefix() {
        let bytes: Arc<[u8]> = Arc::from(&b"a container"[..]);
        let name = ShaderName::of(bytes);
        assert_eq!(name.as_str(), &blake3::hash(b"a container").to_hex()[..16]);
    }

    #[test]
    fn identity_is_xxh3_128() {
        // The reference XXH3-128 of empty input (seed 0).
        assert_eq!(identity(b""), 0x99aa06d3014798d86001c324468d497f);
        assert_ne!(identity(b"a"), identity(b"b"));
    }
}
