//! One stored pipeline's driver binaries, framed and checksummed.
//!
//! A driver is not required to validate the bytes handed to
//! `vkCreatePipelineBinariesKHR` (the extension calls the store "best effort"
//! and says nothing about corrupt data), so a torn or bit-flipped file must be
//! caught here, before the driver sees it. Layout, little-endian:
//!
//! ```text
//! "VPBIN002"                       magic + format version
//! u32 len, bytes                   the pipeline key the entry answers (vkGetPipelineKeyKHR)
//! u32 count                        binaries, in the order vkCreatePipelineBinariesKHR gave them
//!   u32 len, bytes                 the binary's key (vkGetPipelineBinaryDataKHR)
//!   u64 len, bytes                 the binary's data
//! 16 bytes                         XXH3-128 of everything above
//! ```
//!
//! The binary keys are stored because the import needs them: the extension
//! takes `pPipelineBinaryKeys` beside the data, and the *pipeline* key is not
//! a binary key (a pipeline may have several binaries).

/// Magic plus format version: a change of layout is a different magic, so an
/// older file reads as corrupt (and is dropped), never as a wrong entry.
pub const MAGIC: &[u8; 8] = b"VPBIN002";
/// `VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR`.
pub const MAX_KEY: usize = 32;
/// No binary is anywhere near this; a length past it is a torn header.
const MAX_DATA: u64 = 1 << 31;
/// A pipeline with more binaries than this is not one a driver made.
const MAX_BINARIES: u32 = 64;

/// One binary of a pipeline: the driver's key for it and its data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binary {
    pub key: Vec<u8>,
    pub data: Vec<u8>,
}

/// What the store keeps for one pipeline key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// The pipeline key this entry was published under, checked on read so a
    /// file that landed under another name is never imported for this one.
    pub pipeline_key: Vec<u8>,
    pub binaries: Vec<Binary>,
}

/// Why bytes are not an entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Corrupt {
    Magic,
    Truncated,
    Checksum,
    Shape(&'static str),
    /// A whole, checksummed entry for another pipeline key.
    OtherKey,
}

type ParsedEntry = (Vec<u8>, Vec<(Vec<u8>, usize, usize)>);

impl Entry {
    /// Whether this entry can be written: keys within the extension's size,
    /// at least one binary, no empty data.
    pub fn valid(&self) -> Result<(), &'static str> {
        if self.pipeline_key.is_empty() || self.pipeline_key.len() > MAX_KEY {
            return Err("pipeline key size");
        }
        if self.binaries.is_empty() || self.binaries.len() > MAX_BINARIES as usize {
            return Err("binary count");
        }
        for b in &self.binaries {
            if b.key.is_empty() || b.key.len() > MAX_KEY {
                return Err("binary key size");
            }
            if b.data.is_empty() || b.data.len() as u64 > MAX_DATA {
                return Err("binary data size");
            }
        }
        Ok(())
    }

    /// Bytes on disk (call [`Entry::valid`] first).
    pub fn encode(&self) -> Vec<u8> {
        let data: usize = self.binaries.iter().map(|b| b.key.len() + b.data.len() + 12).sum();
        let mut out = Vec::with_capacity(MAGIC.len() + 8 + self.pipeline_key.len() + data + 16);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(self.pipeline_key.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.pipeline_key);
        out.extend_from_slice(&(self.binaries.len() as u32).to_le_bytes());
        for b in &self.binaries {
            out.extend_from_slice(&(b.key.len() as u32).to_le_bytes());
            out.extend_from_slice(&b.key);
            out.extend_from_slice(&(b.data.len() as u64).to_le_bytes());
            out.extend_from_slice(&b.data);
        }
        let sum = victory_core::hash::hash(&out);
        out.extend_from_slice(sum.as_bytes());
        out
    }

    /// The entry in `bytes`, checked whole, for `want` (the pipeline key asked).
    pub fn decode(bytes: &[u8], want: &[u8]) -> Result<Entry, Corrupt> {
        let (pipeline_key, spans) = Self::parse(bytes, want)?;
        let binaries = spans.into_iter().map(|(key, lo, hi)| Binary { key, data: bytes[lo..hi].to_vec() }).collect();
        Ok(Entry { pipeline_key, binaries })
    }

    /// [`Entry::decode`] over a buffer it may consume: the largest binary keeps
    /// the file's own allocation (moved to the front, truncated) instead of a
    /// second copy, so a read holds one copy of the data, not two.
    pub fn decode_owned(mut bytes: Vec<u8>, want: &[u8]) -> Result<Entry, Corrupt> {
        let (pipeline_key, spans) = Self::parse(&bytes, want)?;
        let big = (0..spans.len()).max_by_key(|&i| spans[i].2 - spans[i].1).expect("at least one binary");
        let (big_lo, big_hi) = (spans[big].1, spans[big].2);
        let mut binaries: Vec<Binary> = Vec::with_capacity(spans.len());
        for (i, (key, lo, hi)) in spans.into_iter().enumerate() {
            let data = if i == big { Vec::new() } else { bytes[lo..hi].to_vec() };
            binaries.push(Binary { key, data });
        }
        if big_lo > 0 {
            bytes.copy_within(big_lo..big_hi, 0);
        }
        bytes.truncate(big_hi - big_lo);
        binaries[big].data = bytes;
        Ok(Entry { pipeline_key, binaries })
    }

    /// Checks `bytes` whole; the pipeline key and each binary's `(key, start, end)`.
    fn parse(bytes: &[u8], want: &[u8]) -> Result<ParsedEntry, Corrupt> {
        if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
            return Err(Corrupt::Magic);
        }
        if bytes.len() < MAGIC.len() + 16 {
            return Err(Corrupt::Truncated);
        }
        let (body, sum) = bytes.split_at(bytes.len() - 16);
        if victory_core::hash::hash(body).as_bytes()[..] != sum[..] {
            return Err(Corrupt::Checksum);
        }
        let mut r = Reader { bytes: body, at: MAGIC.len() };
        let pipeline_key = r.key()?;
        let count = r.u32()?;
        if count == 0 || count > MAX_BINARIES {
            return Err(Corrupt::Shape("binary count"));
        }
        let mut spans = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let key = r.key()?;
            let len = r.u64()?;
            if len == 0 || len > MAX_DATA {
                return Err(Corrupt::Shape("binary data size"));
            }
            let lo = r.at;
            r.take(len as usize)?;
            spans.push((key, lo, r.at));
        }
        if r.at != body.len() {
            return Err(Corrupt::Shape("trailing bytes"));
        }
        if pipeline_key != want {
            return Err(Corrupt::OtherKey);
        }
        Ok((pipeline_key, spans))
    }

    /// Bytes of binary data held.
    pub fn data_bytes(&self) -> u64 {
        self.binaries.iter().map(|b| b.data.len() as u64).sum()
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], Corrupt> {
        let end = self.at.checked_add(n).ok_or(Corrupt::Truncated)?;
        let got = self.bytes.get(self.at..end).ok_or(Corrupt::Truncated)?;
        self.at = end;
        Ok(got)
    }
    fn u32(&mut self) -> Result<u32, Corrupt> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }
    fn u64(&mut self) -> Result<u64, Corrupt> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }
    fn key(&mut self) -> Result<Vec<u8>, Corrupt> {
        let len = self.u32()? as usize;
        if len == 0 || len > MAX_KEY {
            return Err(Corrupt::Shape("key size"));
        }
        Ok(self.take(len)?.to_vec())
    }
}
