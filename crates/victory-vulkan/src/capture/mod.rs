//! Frame capture: one presented frame's recorded command streams and the
//! world they ran in, in a versioned file (`VICTORY_CAPTURE`, docs on
//! `victory replay`).
//!
//! - [`container`]: the file (named zstd sections, index, trailer).
//! - [`cmd`], [`encode`], [`decode`]: a stream's commands as plain data.
//! - [`model`]: images, views, buffers, pipelines and memory the commands name.
//! - [`validate`]: whether a capture can be replayed, and what it is missing.
//!
//! Nothing here touches a device: capture and inspection are CPU-only.

pub mod args;
pub mod build;
pub mod cmd;
pub mod container;
pub mod decode;
pub mod encode;
mod fbits;
pub mod model;
pub mod levels;
pub mod readback;
pub mod rebase;
pub mod restore;
pub mod shadow;
pub mod slots;
pub mod twins;
pub mod validate;
pub mod windows;

use std::collections::BTreeMap;
use std::io::{Read, Seek, Write};

pub use cmd::CmdRec;
pub use container::Error;
pub use model::Meta;

const META: &str = "meta.json";
const COMMANDS: &str = "commands.json";

/// A capture held in memory: the parts a writer assembles.
#[derive(Default)]
pub struct Capture {
    pub meta: Meta,
    /// One list per submission, in submission order.
    pub submissions: Vec<Vec<CmdRec>>,
    /// Named byte sections (SPIR-V, memory, image contents).
    pub blobs: BTreeMap<String, Vec<u8>>,
}

impl Capture {
    /// Writes the file; `limit` bounds the raw bytes. Blobs go first so a
    /// bound hit names the section that passed it, and `meta.raw_bytes` is
    /// the total written.
    pub fn write<W: Write + Seek>(&mut self, out: W, limit: u64) -> Result<u64, Error> {
        self.meta.format_version = container::VERSION;
        // Lane and queue kind are the capturer's; the command counts are ours.
        self.meta.submissions.resize_with(self.submissions.len(), Default::default);
        for (m, s) in self.meta.submissions.iter_mut().zip(&self.submissions) {
            m.commands = s.len() as u64;
        }
        let commands = serde_json::to_vec(&self.submissions).map_err(|e| Error::Malformed(e.to_string()))?;
        let blob_bytes: u64 = self.blobs.values().map(|b| b.len() as u64).sum();
        self.meta.raw_bytes = blob_bytes + commands.len() as u64;
        let meta = serde_json::to_vec(&self.meta).map_err(|e| Error::Malformed(e.to_string()))?;
        let mut w = container::Writer::new(out, limit)?;
        w.section(COMMANDS, &commands)?;
        for (name, data) in &self.blobs {
            w.section(name, data)?;
        }
        w.section(META, &meta)?;
        Ok(w.finish()?.0)
    }
}

/// An open capture: meta and commands loaded, blobs read on demand.
pub struct Opened<R: Read + Seek> {
    pub meta: Meta,
    pub submissions: Vec<Vec<CmdRec>>,
    /// What opening fixed up in an older file (`twins::recreate`), one line each.
    pub repairs: Vec<String>,
    reader: container::Reader<R>,
}

impl<R: Read + Seek> Opened<R> {
    /// Opens and checks a capture (magic, version, trailer, meta, commands).
    pub fn open(input: R) -> Result<Self, Error> {
        let mut reader = container::Reader::new(input)?;
        let mut meta: Meta = serde_json::from_slice(&reader.section(META)?)
            .map_err(|e| Error::Malformed(format!("meta.json: {e}")))?;
        if !(container::MIN_VERSION..=container::VERSION).contains(&meta.format_version) {
            return Err(Error::Version { found: meta.format_version, supported: container::VERSION });
        }
        let submissions: Vec<Vec<CmdRec>> = serde_json::from_slice(&reader.section(COMMANDS)?)
            .map_err(|e| Error::Malformed(format!("commands.json: {e}")))?;
        let repairs = twins::recreate(&mut meta, &submissions);
        Ok(Opened { meta, submissions, repairs, reader })
    }

    /// One blob's bytes.
    pub fn blob(&mut self, name: &str) -> Result<Vec<u8>, Error> {
        self.reader.section(name)
    }

    /// One blob inflated into `dst` (exactly its length).
    pub fn blob_into(&mut self, name: &str, dst: &mut [u8]) -> Result<(), Error> {
        self.reader.section_into(name, dst)
    }

    /// Whether a blob exists.
    pub fn has_blob(&self, name: &str) -> bool {
        self.reader.has(name)
    }

    /// The file's size on disk.
    pub fn file_size(&self) -> u64 {
        self.reader.size()
    }
}

/// The switch `VICTORY_CAPTURE_MAX_MIB`'s default: raw bytes a capture may hold.
pub const DEFAULT_LIMIT: u64 = 12 << 30;

#[cfg(test)]
mod tests;

/// The `commands.json` section for `submissions`.
pub fn commands_json(submissions: &[Vec<CmdRec>]) -> Result<Vec<u8>, Error> {
    serde_json::to_vec(submissions).map_err(|e| Error::Malformed(e.to_string()))
}

/// The `meta.json` section.
pub fn meta_json(meta: &Meta) -> Result<Vec<u8>, Error> {
    serde_json::to_vec(meta).map_err(|e| Error::Malformed(e.to_string()))
}
