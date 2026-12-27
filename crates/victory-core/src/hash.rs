//! The one content hash VIctory uses: XXH3-128.
//!
//! Everything that names bytes -- a shader (its 16-hex name), a build of the
//! title, a patch site, a translation in the cache, a manifest entry -- is
//! named by this. Nothing it names is chosen by an adversary, so it does not
//! need a cryptographic hash, only one whose collisions are out of reach:
//! 128 bits is that, and XXH3 is an order of magnitude faster than the BLAKE3
//! it replaces (which was ~0.45 CPU-s of a boot, hashing the shader archive's
//! containers on the title's own threads).
//!
//! The API is the shape the code already used: [`hash`], a streaming
//! [`Hasher`], and a [`Hash`] with `as_bytes` / `to_hex`. A digest is 16 bytes
//! (big-endian, so the hex reads as the 128-bit number) and its hex 32
//! characters; a shader's name is the first 16 of them.

use std::fmt;

/// A 128-bit XXH3 digest.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Hash([u8; 16]);

impl Hash {
    pub fn from_bytes(bytes: [u8; 16]) -> Self {
        Hash(bytes)
    }

    pub fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    /// The digest as a number.
    pub fn as_u128(&self) -> u128 {
        u128::from_be_bytes(self.0)
    }

    /// 32 lowercase hex digits.
    pub fn to_hex(&self) -> String {
        format!("{:032x}", self.as_u128())
    }
}

impl fmt::Display for Hash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.as_u128())
    }
}

impl fmt::Debug for Hash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Hash({self})")
    }
}

fn blood_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BLOOD_CORE_HASH").is_none_or(|v| v != "0"))
}

/// The hash of `bytes`.
pub fn hash(bytes: &[u8]) -> Hash {
    if bytes.len() > victory_blood::core_fast::SHORT_MAX
        && blood_enabled()
        && let Some(digest) = victory_blood::core_fast::xxh3_128_long(bytes)
    {
        return Hash(digest.to_be_bytes());
    }
    Hash(xxhash_rust::xxh3::xxh3_128(bytes).to_be_bytes())
}

/// A hash of several parts, fed in order; the same bytes in one `update` or
/// many give the same digest.
#[derive(Clone)]
pub struct Hasher(Box<xxhash_rust::xxh3::Xxh3>);

impl Default for Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher {
    pub fn new() -> Self {
        Hasher(Box::new(xxhash_rust::xxh3::Xxh3::new()))
    }

    pub fn update(&mut self, bytes: &[u8]) -> &mut Self {
        self.0.update(bytes);
        self
    }

    pub fn finalize(&self) -> Hash {
        Hash(self.0.digest128().to_be_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_the_reference_xxh3_128() {
        // XXH3_128bits("") from the reference implementation.
        assert_eq!(hash(b"").to_hex(), "99aa06d3014798d86001c324468d497f");
    }

    #[test]
    fn streaming_matches_one_shot() {
        let mut h = Hasher::new();
        h.update(b"shader ").update(b"container");
        assert_eq!(h.finalize(), hash(b"shader container"));
        assert_eq!(hash(b"x").to_hex().len(), 32);
        assert_eq!(Hash::from_bytes(*hash(b"x").as_bytes()), hash(b"x"));
    }

    #[test]
    fn long_inputs_match_reference_xxh3_128() {
        let data: Vec<u8> = (0..20_000usize).map(|i| (i.wrapping_mul(37) ^ (i >> 5)) as u8).collect();
        for len in [240usize, 241, 512, 1024, 1025, 4096, 16_384, 20_000] {
            let input = &data[..len];
            let expected = Hash(xxhash_rust::xxh3::xxh3_128(input).to_be_bytes());
            assert_eq!(hash(input), expected, "len={len}");
        }
    }
}
