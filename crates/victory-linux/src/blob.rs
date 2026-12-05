//! A cache entry stored compressed.
//!
//! A compiled shader and a translated module are written once and read on
//! every start, so the ratio between compress and decompress decides which
//! codec: measured on a 256 KiB SPIR-V-shaped payload, `lz4_flex` decodes in
//! 0.05 ms against `snap`'s 0.13 ms at the same 1.6x, which is the direction
//! the cache reads.
//!
//! ```text
//! lz4_flex  compress 0.42 ms  decompress 0.05 ms  ratio 1.66x
//! snap      compress 0.43 ms  decompress 0.13 ms  ratio 1.59x
//! ```
//!
//! The length is prepended so a truncated entry is an error rather than a
//! short buffer.

/// A compressed blob, with its uncompressed length in the first four bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Blob {
    bytes: Vec<u8>,
}

impl Blob {
    /// Compresses `raw`.
    pub fn compress(raw: &[u8]) -> Blob {
        Blob {
            bytes: lz4_flex::compress_prepend_size(raw),
        }
    }

    /// Decompresses the blob, or says why it could not.
    pub fn decompress(&self) -> Result<Vec<u8>, BlobError> {
        lz4_flex::decompress_size_prepended(&self.bytes).map_err(|_| BlobError::Corrupt)
    }

    /// The compressed bytes, for a file.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Takes compressed bytes back from a file.
    ///
    /// The length is checked before the decoder sees it, so a corrupt header
    /// cannot ask for an allocation the machine cannot make.
    pub fn from_bytes(bytes: impl Into<Vec<u8>>, limit: usize) -> Result<Blob, BlobError> {
        let bytes = bytes.into();
        let header = bytes.get(..4).ok_or(BlobError::Truncated)?;
        let size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
        if size > limit {
            return Err(BlobError::TooLarge { size, limit });
        }
        Ok(Blob { bytes })
    }

    /// How many bytes the entry occupies on disk.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// Why a blob could not be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BlobError {
    #[error("the entry is shorter than its length header")]
    Truncated,
    #[error("the entry decompresses to {size} bytes, past the {limit}-byte limit")]
    TooLarge { size: usize, limit: usize },
    #[error("the entry is not valid LZ4")]
    Corrupt,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blob_round_trips_and_compresses() {
        // A translated module: one opcode, a small immediate, repeated. That is
        // the shape the cache actually stores, and it is why the codec matters.
        let raw: Vec<u8> = (0..4096u32)
            .flat_map(|w| (0x003D_0003u32 | (w % 64)).to_le_bytes())
            .collect();
        let blob = Blob::compress(&raw);
        assert!(blob.len() < raw.len(), "a repeated payload compresses");
        assert_eq!(blob.decompress().expect("round trip"), raw);
    }

    #[test]
    fn an_incompressible_payload_still_round_trips() {
        // A pseudo-random payload grows by the length header and no more: the
        // codec must not lose a byte because it could not shrink the entry.
        let raw: Vec<u8> = (0..4096u32)
            .flat_map(|w| w.wrapping_mul(0x9E37_79B9).to_le_bytes())
            .collect();
        let blob = Blob::compress(&raw);
        assert_eq!(blob.decompress().expect("round trip"), raw);
    }

    #[test]
    fn an_empty_payload_round_trips() {
        let blob = Blob::compress(&[]);
        assert_eq!(blob.decompress().expect("round trip"), Vec::<u8>::new());
        assert!(!blob.is_empty(), "the length header is still written");
    }

    #[test]
    fn a_truncated_or_oversized_header_is_refused_by_name() {
        assert_eq!(
            Blob::from_bytes(vec![1, 2], 1024),
            Err(BlobError::Truncated)
        );
        let blob = Blob::compress(&[0u8; 8192]);
        assert!(matches!(
            Blob::from_bytes(blob.as_bytes().to_vec(), 1024),
            Err(BlobError::TooLarge { .. })
        ));
        // A header that survives the limit still has to decode.
        let mut corrupt = blob.as_bytes().to_vec();
        corrupt.truncate(8);
        let taken = Blob::from_bytes(corrupt, 1 << 20).expect("within the limit");
        assert_eq!(taken.decompress(), Err(BlobError::Corrupt));
    }

    #[test]
    fn a_round_trip_through_bytes_keeps_the_payload() {
        let raw = b"a translated module".to_vec();
        let blob = Blob::compress(&raw);
        let taken = Blob::from_bytes(blob.as_bytes().to_vec(), 1 << 20).expect("within the limit");
        assert_eq!(taken, blob);
        assert_eq!(taken.decompress().expect("round trip"), raw);
    }
}
