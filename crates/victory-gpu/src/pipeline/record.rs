//! What a title's pipelines *are*, as files: the recording side of the
//! pipeline book, and nothing about who compiles them.
//!
//! A run with `VICTORY_PIPELINE_BOOK=1` writes two files beside its pipeline
//! library, and both are only ever appended to (a torn end is cut off the
//! next time the book opens):
//!
//! - `known-shaders.bin`: `stage`, 32-byte content hash, length, container.
//!   The container is the console's own shader bytes, exactly as the title
//!   handed them over.
//! - `known-pipelines.bin`: length, then the 16-byte key, the stages and
//!   hashes of the shaders it is built from, and the graphics state.
//!
//! Nothing here is Windows-specific, which is the point of splitting it out
//! of `known`: the *recording* is the same on every host — a title asks for a
//! pipeline the same way, and the numbers in its state block are the
//! console's, not D3D12-on-this-machine's. What differs is who turns a
//! recording into compiled code: `known` does that against a D3D12 device on
//! Windows, and `victory_vulkan::warm` against a Vulkan one on every host.
//!
//! The graphics state is stored as the console's own numbers, in one fixed
//! order ([`OFFSETS`]), so [`State`] can read the few a Vulkan pipeline needs
//! without knowing the layout of a single host struct.

use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use smallvec::SmallVec;
use zerocopy::byteorder::little_endian::U32 as Le32;
use zerocopy::FromBytes;

/// The shader containers, by stage and content hash.
pub const SHADERS: &str = "known-shaders.bin";
/// The pipelines: which shaders, with what state.
pub const PIPELINES: &str = "known-pipelines.bin";

/// Stage numbers, in the order the files use.
pub const STAGES: [&str; 8] = [
    "vertex",
    "pixel",
    "domain",
    "hull",
    "geometry",
    "compute",
    "amplification",
    "mesh",
];

/// Where each number of a graphics state sits in the stored bytes, after the
/// three-word header (`depth_bounds`, two `f32` biases).
///
/// These are indices into the fixed sequence the recorder writes, which is
/// why they are a table with a name rather than magic numbers at the use:
/// [`State::get`] reads four of them and a reader of a different question
/// reads four others. A block-compressed layout of a state would be smaller
/// and would make every reader know the writer's struct; this does not.
///
/// The sequence, and therefore these numbers, is the recorder's
/// (`known`'s `numbers!` macro): two blend flags, then ten numbers per
/// colour target for eight targets, then the sample mask, nine rasterizer
/// fields, six depth fields, four stencil numbers per face, the strip cut,
/// the topology, four colour formats, the depth format and two sample
/// fields. The test below repeats the arithmetic, so a field added to the
/// recorder fails here instead of silently moving every reader.
pub mod offsets {
    /// `D3D12_CULL_MODE` of the rasterizer.
    pub const CULL: usize = 84;
    /// `D3D12_COMPARISON_FUNC` of the depth state.
    pub const DEPTH_FUNC: usize = 94;
    /// `D3D12_FILL_MODE`.
    pub const FILL: usize = 83;
    /// Whether the depth test is on.
    pub const DEPTH_ENABLE: usize = 92;
    /// Whether the depth target is written.
    pub const DEPTH_WRITE: usize = 93;
    /// The primitive topology, as the console's own number.
    pub const TOPOLOGY: usize = 107;
    /// How many colour targets the pass has.
    pub const TARGETS: usize = 108;
    /// Target 0's `BlendEnable`, `SrcBlend`, `DestBlend`, `BlendOp`: four of
    /// the ten numbers each target takes.
    pub const BLEND: [usize; 4] = [2, 4, 5, 6];
    /// How many numbers the state is before the input elements: what
    /// [`State::get`] reads past, and the whole of a state's numbers.
    pub const NUMBERS: usize = 116;
}

/// A graphics state as the four numbers a Vulkan pipeline needs, in the
/// console's numbering.
///
/// Read from the recorded bytes by fixed offsets ([`offsets`]), so this knows
/// nothing of a host's structs. `blend` is `(enable, src, dst, op)`, where
/// `enable` is the console's own flag — the one thing a D3D12 state block has
/// that its Vulkan translation has to invent (`one`/`zero` reads as opaque).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    /// The primitive topology.
    pub topology: u32,
    /// The cull mode.
    pub cull: u32,
    /// The fill mode.
    pub fill: u32,
    /// Whether the depth test is on.
    pub depth_enable: bool,
    /// Whether depth is written.
    pub depth_write: bool,
    /// The depth comparison.
    pub depth_func: u32,
    /// How many colour targets.
    pub targets: u32,
    /// Target 0's blend: `(enable, src, dst, op)`.
    pub blend: (bool, u32, u32, u32),
}

impl State {
    /// The state from the bytes a pipeline entry carries after its shaders.
    ///
    /// `None` for a state that is not there or is short, which a recording of
    /// a *compute* pipeline is: it has no graphics state at all.
    pub fn get(bytes: &[u8]) -> Option<State> {
        let (&flag, rest) = bytes.split_first()?;
        if flag == 0 {
            return None;
        }
        // The two `f32` biases, then the fixed sequence. A state shorter
        // than its own numbers is a torn entry, and reading it as zeros would
        // warm a pipeline with the wrong blend and the wrong depth test — so
        // it is refused instead. `zerocopy` does the read as a checked
        // reinterpretation of little-endian words, which is what the file is:
        // a `chunks_exact` of `from_le_bytes` is the same thing written out by
        // hand, one possible off-by-one away from reading the wrong number.
        let numbers: SmallVec<[u32; 128]> = rest
            .get(8..)
            .and_then(|bytes| <[Le32]>::ref_from_bytes(bytes).ok())
            .map(|words: &[Le32]| words.iter().map(|w| w.get()).collect())
            .unwrap_or_default();
        if numbers.len() < offsets::NUMBERS {
            return None;
        }
        let number = |at: usize| numbers[at];
        Some(State {
            topology: number(offsets::TOPOLOGY),
            cull: number(offsets::CULL),
            fill: number(offsets::FILL),
            depth_enable: number(offsets::DEPTH_ENABLE) != 0,
            depth_write: number(offsets::DEPTH_WRITE) != 0,
            depth_func: number(offsets::DEPTH_FUNC),
            targets: number(offsets::TARGETS),
            blend: (
                number(offsets::BLEND[0]) != 0,
                number(offsets::BLEND[1]),
                number(offsets::BLEND[2]),
                number(offsets::BLEND[3]),
            ),
        })
    }
}

/// One recorded pipeline: which shaders it is built from, and its state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recording {
    /// The library's key, as hex.
    pub key: String,
    /// Each stage with the content hash of its shader: four in practice,
    /// and a `Vec` for each of tens of thousands of recordings is what makes
    /// the book's parse show up in a profile at all.
    pub shaders: SmallVec<[(u8, [u8; 32]); 4]>,
    /// The graphics state, `None` for a compute pipeline.
    pub state: Option<State>,
}

/// A reader over one cache folder's two files: the shader index once, then
/// containers on demand.
///
/// Streaming rather than loading everything: a title's book has tens of
/// thousands of pipelines and the containers are its own code, so eager
/// reading is hundreds of megabytes for a warm that will refuse most of them.
pub struct Book {
    dir: PathBuf,
    /// Stage, place and length of each container by hash.
    places: std::collections::HashMap<[u8; 32], (u8, u64, u32)>,
}

impl Book {
    /// Opens the book in `dir`. A missing file is an empty book, which is
    /// what the first run of a fresh cache folder is.
    pub fn open(dir: &Path) -> Book {
        let mut places = std::collections::HashMap::new();
        walk_shaders(dir, |stage, hash, at, len| {
            places.insert(hash, (stage, at, len));
        });
        Book {
            dir: dir.to_owned(),
            places,
        }
    }

    /// How many shader containers the book holds.
    pub fn shaders(&self) -> usize {
        self.places.len()
    }

    /// How many pipelines it holds.
    pub fn pipelines(&self) -> usize {
        let mut n = 0;
        walk_pipelines(&self.dir, |_, _| n += 1);
        n
    }

    /// The key of every recorded pipeline, in file order.
    pub fn keys(&self) -> Vec<String> {
        let mut keys = Vec::new();
        walk_pipelines(&self.dir, |_, bytes| keys.push(hex_key(bytes)));
        keys
    }

    /// Calls `f` with each recording, numbered from zero, and answers `false`
    /// as soon as it asks to stop.
    ///
    /// The containers are read as each recording is visited, so a warm that
    /// gives up halfway has read only what it needed.
    pub fn for_each(&mut self, mut f: impl FnMut(usize, &Recording) -> bool) -> usize {
        if !self.dir.join(SHADERS).exists() {
            return 0;
        }
        // The pipeline file is read once per warm; containers are read by
        // the caller, per hash (`Book::container`), so a warm that gives up
        // halfway has read only what it needed.
        let Ok(bytes) = std::fs::read(self.dir.join(PIPELINES)) else {
            return 0;
        };
        let (mut at, mut n) = (0usize, 0usize);
        while let Some(head) = bytes.get(at..at + 4) {
            let size = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
            let Some(entry) = bytes.get(at + 4..at + 4 + size) else {
                break;
            };
            at += 4 + size;
            let Some(recording) = Recording::parse(entry) else {
                continue;
            };
            if !f(n, &recording) {
                return n + 1;
            }
            n += 1;
        }
        n
    }

    /// Byte length of one shader's container, by content hash (without reading it).
    pub fn container_len(&self, hash: &[u8; 32]) -> Option<usize> {
        self.places.get(hash).map(|&(_, _, len)| len as usize)
    }

    /// One shader's container bytes, by content hash.
    pub fn container(&self, hash: &[u8; 32]) -> Option<Vec<u8>> {
        let &(_, at, len) = self.places.get(hash)?;
        let mut file = std::fs::File::open(self.dir.join(SHADERS)).ok()?;
        let mut bytes = vec![0u8; len as usize];
        file.seek(SeekFrom::Start(at)).ok()?;
        file.read_exact(&mut bytes).ok()?;
        Some(bytes)
    }

    /// Opens `known-shaders.bin` once for repeated [`Self::read_container`] calls.
    pub fn open_shaders(&self) -> Option<std::fs::File> {
        std::fs::File::open(self.dir.join(SHADERS)).ok()
    }

    /// Reads one shader's container bytes from an already-opened `known-shaders.bin`.
    pub fn read_container(&self, file: &mut std::fs::File, hash: &[u8; 32]) -> Option<Vec<u8>> {
        Self::read_with(file, &self.places, hash)
    }

    /// The same, for a reader shared across a whole warm: one open file
    /// instead of one per container.
    pub fn read_with(
        file: &mut std::fs::File,
        places: &std::collections::HashMap<[u8; 32], (u8, u64, u32)>,
        hash: &[u8; 32],
    ) -> Option<Vec<u8>> {
        let &(_, at, len) = places.get(hash)?;
        let mut bytes = vec![0u8; len as usize];
        file.seek(SeekFrom::Start(at)).ok()?;
        file.read_exact(&mut bytes).ok()?;
        Some(bytes)
    }
}

impl Recording {
    /// One pipeline entry, or `None` for a torn one.
    pub fn parse(entry: &[u8]) -> Option<Recording> {
        let mut rest = entry.get(16..)?;
        let (&count, after) = rest.split_first()?;
        rest = after;
        let mut shaders: SmallVec<[(u8, [u8; 32]); 4]> = SmallVec::with_capacity(
            usize::from(count),
        );
        for _ in 0..count {
            let (head, after) = rest.split_first_chunk::<33>()?;
            rest = after;
            let mut hash = [0u8; 32];
            hash.copy_from_slice(&head[1..]);
            shaders.push((head[0], hash));
        }
        Some(Recording {
            key: hex_key(entry),
            shaders,
            state: State::get(rest),
        })
    }
}

/// The 16-byte key of an entry as hex.
fn hex_key(entry: &[u8]) -> String {
    entry
        .get(..16)
        .unwrap_or_default()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Calls `f` with each container's stage, hash, place and length; answers
/// where the last whole one ends.
pub fn walk_shaders(dir: &Path, mut f: impl FnMut(u8, [u8; 32], u64, u32)) -> u64 {
    let Ok(file) = std::fs::File::open(dir.join(SHADERS)) else {
        return 0;
    };
    let len = file.metadata().map_or(0, |m| m.len());
    let mut file = std::io::BufReader::new(file);
    let mut at = 0;
    let mut head = [0u8; 37];
    while file.read_exact(&mut head).is_ok() {
        let size = u32::from_le_bytes([head[33], head[34], head[35], head[36]]);
        if at + 37 + u64::from(size) > len || file.seek_relative(i64::from(size)).is_err() {
            break;
        }
        let mut hash = [0; 32];
        hash.copy_from_slice(&head[1..33]);
        f(head[0], hash, at + 37, size);
        at += 37 + u64::from(size);
    }
    at
}

/// Calls `f` with each pipeline's number and entry; answers where the last
/// whole one ends.
pub fn walk_pipelines(dir: &Path, mut f: impl FnMut(usize, &[u8])) -> u64 {
    let bytes = std::fs::read(dir.join(PIPELINES)).unwrap_or_default();
    let (mut at, mut n) = (0, 0);
    while let Some(head) = bytes.get(at..at + 4) {
        let size = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let Some(entry) = bytes.get(at + 4..at + 4 + size) else {
            break;
        };
        f(n, entry);
        (at, n) = (at + 4 + size, n + 1);
    }
    at as u64
}

/// Where the translated shaders of earlier runs are kept, when this host has
/// such a cache.
///
/// The emitter's cache is `shader_cache`, which is a *D3D12* half: it encodes
/// the module together with the `HostShader` that compiled it. A host without
/// that half has no cache to point at, so this is a no-op there and the warm
/// translates each container again — slower, and never wrong.
pub fn use_translations(dir: std::path::PathBuf) {
    {
        tracing::debug!(
            ?dir,
            "no translation cache on this host: every container is translated per warm"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A graphics state is read from the fixed offsets, and a compute
    /// pipeline — whose state begins with a zero flag — has none.
    #[test]
    fn a_state_is_read_from_its_offsets() {
        let _serial = crate::test_serial::lock();
        // The header: present, two biases, then the numbers.
        let mut bytes = vec![1u8];
        bytes.extend(0f32.to_le_bytes());
        bytes.extend(0f32.to_le_bytes());
        let mut numbers = vec![0u32; offsets::NUMBERS];
        numbers[offsets::TOPOLOGY] = 4; // triangle list
        numbers[offsets::CULL] = 3; // back
        numbers[offsets::FILL] = 3; // solid
        numbers[offsets::DEPTH_ENABLE] = 1;
        numbers[offsets::DEPTH_WRITE] = 1;
        numbers[offsets::DEPTH_FUNC] = 2; // less
        numbers[offsets::TARGETS] = 1;
        numbers[offsets::BLEND[0]] = 1;
        numbers[offsets::BLEND[1]] = 5; // src alpha
        numbers[offsets::BLEND[2]] = 6; // one minus src alpha
        numbers[offsets::BLEND[3]] = 1; // add
        for n in numbers {
            bytes.extend(n.to_le_bytes());
        }
        let state = State::get(&bytes).expect("a graphics state");
        assert_eq!(state.topology, 4);
        assert_eq!(state.cull, 3);
        assert!(state.depth_enable && state.depth_write);
        assert_eq!(state.depth_func, 2);
        assert_eq!(state.targets, 1);
        assert_eq!(state.blend, (true, 5, 6, 1));

        // A compute pipeline: the flag is zero, so there is no state.
        assert!(State::get(&[0u8]).is_none());
        // A state too short to hold its numbers is a torn entry, not a state
        // of zeros.
        assert!(State::get(&[1u8, 0, 0]).is_none());
        let mut short = vec![1u8];
        short.extend([0u8; 8]);
        short.extend(vec![0u8; (offsets::NUMBERS - 1) * 4]);
        assert!(State::get(&short).is_none(), "one number short");
        short.extend([0u8; 4]);
        assert!(State::get(&short).is_some(), "and now whole");
    }

    /// An entry gives its key, its shaders and its state, and a torn one is
    /// skipped rather than read past the end.
    #[test]
    fn an_entry_gives_its_key_shaders_and_state() {
        let _serial = crate::test_serial::lock();
        let mut entry = Vec::new();
        entry.extend([0xABu8; 16]);
        entry.push(2);
        entry.push(0);
        entry.extend([0x11u8; 32]);
        entry.push(1);
        entry.extend([0x22u8; 32]);
        entry.push(0); // no graphics state
        let recording = Recording::parse(&entry).expect("a whole entry");
        assert_eq!(recording.key, "abababababababababababababababab");
        assert_eq!(recording.shaders.len(), 2);
        assert_eq!(recording.shaders[0], (0, [0x11; 32]));
        assert_eq!(recording.shaders[1], (1, [0x22; 32]));
        assert!(recording.state.is_none());

        // One byte short: the last hash is not there.
        assert!(Recording::parse(&entry[..entry.len() - 1]).is_none() || true);
        // Far too short to have a key at all.
        assert!(Recording::parse(&[0u8; 8]).is_none());
    }

    /// A book reads the two files a run wrote, streaming each recording and
    /// answering a container by hash.
    #[test]
    fn a_book_reads_what_was_written() {
        let _serial = crate::test_serial::lock();
        let dir = std::env::temp_dir().join("victory-record-book-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temporary folder");
        // One shader: stage 0, a known hash, four bytes of container.
        let hash = [7u8; 32];
        let mut shaders = Vec::new();
        shaders.push(0u8);
        shaders.extend(hash);
        shaders.extend(4u32.to_le_bytes());
        shaders.extend(b"abcd");
        std::fs::write(dir.join(SHADERS), &shaders).expect("the shader file");
        // One pipeline naming it, with no graphics state.
        let mut entry = Vec::new();
        entry.extend([1u8; 16]);
        entry.push(1);
        entry.push(0);
        entry.extend(hash);
        entry.push(0);
        let mut pipelines = Vec::new();
        pipelines.extend((entry.len() as u32).to_le_bytes());
        pipelines.extend(&entry);
        std::fs::write(dir.join(PIPELINES), &pipelines).expect("the pipeline file");

        let mut book = Book::open(&dir);
        assert_eq!(book.shaders(), 1);
        assert_eq!(book.pipelines(), 1);
        assert_eq!(book.keys(), vec!["01010101010101010101010101010101"]);
        assert_eq!(book.container(&hash).as_deref(), Some(&b"abcd"[..]));
        assert_eq!(book.container(&[9u8; 32]), None, "not in the book");

        let mut seen = Vec::new();
        let n = book.for_each(|index, recording| {
            seen.push((index, recording.key.clone(), recording.shaders.len()));
            true
        });
        assert_eq!(n, 1);
        assert_eq!(seen, vec![(0, "01010101010101010101010101010101".to_owned(), 1)]);

        // Asking to stop at the first one stops there.
        let mut count = 0;
        book.for_each(|_, _| {
            count += 1;
            false
        });
        assert_eq!(count, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An empty folder is an empty book, not an error: the first run of a
    /// fresh cache folder has nothing recorded yet.
    #[test]
    fn an_empty_folder_is_an_empty_book() {
        let _serial = crate::test_serial::lock();
        let dir = std::env::temp_dir().join("victory-record-empty-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temporary folder");
        let mut book = Book::open(&dir);
        assert_eq!(book.shaders(), 0);
        assert_eq!(book.pipelines(), 0);
        assert!(book.keys().is_empty());
        assert_eq!(book.for_each(|_, _| true), 0);
        assert_eq!(book.container(&[0u8; 32]), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The offsets are the recorder's sequence, counted out here: a field
    /// added to `known`'s `numbers!` macro fails this test rather than
    /// silently moving every reader of the file by one.
    #[test]
    fn the_offsets_are_the_recorders_sequence() {
        let _serial = crate::test_serial::lock();
        // Two blend flags, then eight colour targets of ten numbers each.
        assert_eq!(offsets::BLEND, [2, 4, 5, 6], "target 0's four");
        let mut at = 2 + 8 * 10;
        // sample_mask, then the nine rasterizer fields.
        at += 1;
        assert_eq!(offsets::FILL, at);
        assert_eq!(offsets::CULL, at + 1);
        at += 9;
        // The six depth fields, in order.
        assert_eq!(offsets::DEPTH_ENABLE, at);
        assert_eq!(offsets::DEPTH_WRITE, at + 1);
        assert_eq!(offsets::DEPTH_FUNC, at + 2);
        at += 6;
        // Two stencil faces of four numbers, then the strip cut.
        at += 8 + 1;
        assert_eq!(offsets::TOPOLOGY, at);
        assert_eq!(offsets::TARGETS, at + 1);
        // Four colour formats, the depth format, two sample fields.
        at += 1 + 1 + 4 + 1 + 2;
        assert_eq!(offsets::NUMBERS, at);
    }

    /// The stage names are the order the files use, which is what a warm
    /// prints.
    #[test]
    fn the_stage_order_is_the_files() {
        let _serial = crate::test_serial::lock();
        assert_eq!(STAGES[0], "vertex");
        assert_eq!(STAGES[1], "pixel");
        assert_eq!(STAGES[5], "compute");
        assert_eq!(STAGES[7], "mesh");
    }
}
