//! Zero-copy (`rkyv`) + `zstd` compressed cache codec for shader/pipeline caches.

use rkyv::{Archive, Deserialize, Serialize};

/// Serializes `value` with `rkyv` and compresses with `zstd` (level 3).
pub fn encode_zstd<T>(value: &T) -> Result<Vec<u8>, String>
where
    T: for<'a> Serialize<
        rkyv::api::high::HighSerializer<
            rkyv::util::AlignedVec,
            rkyv::ser::allocator::ArenaHandle<'a>,
            rkyv::rancor::Error,
        >,
    >,
{
    let raw = rkyv::to_bytes::<rkyv::rancor::Error>(value)
        .map_err(|e| format!("rkyv serialize: {e}"))?;
    zstd::encode_all(raw.as_slice(), 3).map_err(|e| format!("zstd encode: {e}"))
}

/// Decompresses `zstd` bytes and validates + deserializes `T` via `rkyv`.
pub fn decode_zstd<T>(compressed: &[u8]) -> Result<T, String>
where
    T: Archive,
    T::Archived: for<'a> rkyv::bytecheck::CheckBytes<
            rkyv::api::high::HighValidator<'a, rkyv::rancor::Error>,
        > + Deserialize<T, rkyv::api::high::HighDeserializer<rkyv::rancor::Error>>,
{
    let raw = zstd::decode_all(compressed).map_err(|e| format!("zstd decode: {e}"))?;
    let mut aligned = rkyv::util::AlignedVec::<16>::new();
    aligned.extend_from_slice(&raw);
    rkyv::from_bytes::<T, rkyv::rancor::Error>(&aligned)
        .map_err(|e| format!("rkyv deserialize: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Archive, Serialize, Deserialize, Debug, PartialEq, Eq)]
    struct Entry {
        hash: u64,
        words: Vec<u32>,
    }

    #[test]
    fn roundtrips_rkyv_zstd() {
        let orig = Entry {
            hash: 0xe370_f602_fa0d_b9b2,
            words: vec![0x0723_0203, 0x0001_0300, 0, 42, 0],
        };
        let bytes = encode_zstd(&orig).expect("encode");
        let got: Entry = decode_zstd(&bytes).expect("decode");
        assert_eq!(got, orig);
    }
}
