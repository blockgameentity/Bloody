//! Which shader container a piece of bare GFX10 code came from.
//!
//! The console's pipeline descriptions (device methods 0x1c8 and 0x218,
//! [`super::description`]) hand over native code with no container: the code
//! the title copied to GPU memory and its own reflection records, but not the
//! root layout, the stage I/O or the export patches the translator needs.
//! Every native program starts with a 24-byte header -- two `v_nop`s whose
//! literals carry the program's 128-bit hash -- and the containers in the
//! title's `shaders.rpf` carry the same header (measured: 100 of 100 code
//! blocks of the first 64 descriptions found their container, compute and
//! graphics alike; the bodies differ past the header, as the title patches
//! its copy). So the header finds the container, and the container goes
//! through the same path as every other pipeline.
//!
//! `shaders.rpf` is an SGD5 archive (`victory_game::sgd5`): every container is
//! deflate-packed, so finding the headers means unpacking all of them. The
//! precompiler (`victory precompile`) already does, and saves
//! what it finds ([`save`]); a run loads that file, and builds the index itself
//! on a thread of its own when there is none or the archive changed.

use rustc_hash::FxHashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use parking_lot::Mutex;

/// The bytes that identify a native program.
pub const HEADER: usize = 24;

/// Where a container is in its archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Stored as is, `size` bytes from `offset`.
    Raw { offset: u64, size: u32 },
    /// An SGD5 record whose marker is at `offset`.
    Packed { offset: u64 },
}

struct Index {
    map: memmap2::Mmap,
    by_header: FxHashMap<[u8; HEADER], Place>,
}

static ARCHIVE: Mutex<Option<(PathBuf, Option<PathBuf>)>> = Mutex::new(None);
static INDEX: OnceLock<Option<Index>> = OnceLock::new();
/// Containers unpacked so far, by record offset: a pipeline built twice
/// inflates once, and the bytes live as long as the run (a few KiB each).
static UNPACKED: Mutex<Option<FxHashMap<u64, &'static [u8]>>> = Mutex::new(None);

/// Indexes the containers in `archive` (the title's `shaders.rpf`) on a thread
/// of its own, from `saved` (the precompiler's file) when it is current.
pub fn use_shader_archive(archive: PathBuf, saved: Option<PathBuf>) {
    *ARCHIVE.lock() = Some((archive, saved));
    let _ = std::thread::Builder::new()
        .name("shader-index".into())
        .spawn(|| {
            let _ = index();
        });
}

/// The index, built on first use; `None` until an archive is named, so a
/// lookup made before [`use_shader_archive`] does not settle it as empty.
fn index() -> Option<&'static Index> {
    if let Some(built) = INDEX.get() {
        return built.as_ref();
    }
    let (path, saved) = ARCHIVE.lock().clone()?;
    INDEX.get_or_init(|| open(&path, saved.as_deref())).as_ref()
}

fn open(path: &Path, saved: Option<&Path>) -> Option<Index> {
    let began = std::time::Instant::now();
    let file = std::fs::File::open(path).ok()?;
    // SAFETY: the archive is a file of the title's install, which nothing
    // writes while it runs; a truncation would be a bus error, as for any
    // mapped read-only asset.
    let map = unsafe { memmap2::Mmap::map(&file) }.ok()?;
    let stamp = stamp(path)?;
    if let Some(saved) = saved {
        super::native_unpacked::open(saved, stamp);
    }
    let (entries, from) = match saved.and_then(|s| load(s, stamp)) {
        Some(entries) => (entries, "the precompiler's index"),
        None => {
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
            let entries = scan(&map, threads);
            // Release the archive pages touched by the full-file linear scan
            // from resident `other.file`; cache hits never touch them again
            // and cache misses fault back only the needed pages.
            crate::host_os::release_mapped_pages(&map);
            if let Some(saved) = saved {
                save(saved, stamp, &entries);
            }
            (entries, "a scan of the archive")
        }
    };
    let by_header: FxHashMap<_, _> = entries.into_iter().collect();
    tracing::info!(
        archive = %path.display(),
        programs = by_header.len(),
        from,
        ms = began.elapsed().as_millis() as u64,
        "the shader archive is indexed by native program"
    );
    Some(Index { map, by_header })
}

/// The headers of the native programs in one container.
pub fn headers(container: &[u8]) -> Vec<[u8; HEADER]> {
    let Ok(parsed) = victory_shader::Container::parse(container) else {
        return Vec::new();
    };
    let Some(part) = parsed.part(victory_shader::FourCC::DXIL) else {
        return Vec::new();
    };
    let Ok(programs) = victory_shader::native::native_programs(part.data) else {
        return Vec::new();
    };
    programs
        .iter()
        .filter_map(|p| p.code.get(..HEADER)?.try_into().ok())
        .collect()
}

/// Every native program header in `file` and where its container is: the
/// SGD5 records (unpacked on `threads` threads) and raw containers alike.
pub fn scan(file: &[u8], threads: usize) -> Vec<([u8; HEADER], Place)> {
    let records: Vec<_> = victory_game::sgd5::records(file).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let found = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                let mut mine = Vec::new();
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(record) = records.get(i) else { break };
                    let Some(bytes) = record.unpack() else { continue };
                    let place = Place::Packed { offset: record.offset as u64 };
                    mine.extend(headers(&bytes).into_iter().map(|h| (h, place)));
                }
                found.lock().extend(mine);
            });
        }
    });
    let mut found = found.into_inner();
    for offset in memchr::memmem::find_iter(file, b"DXBC") {
        let Some(size) = file
            .get(offset + 0x18..offset + 0x1c)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        else {
            continue;
        };
        let Some(bytes) = file.get(offset..offset + size as usize) else {
            continue;
        };
        let place = Place::Raw { offset: offset as u64, size };
        found.extend(headers(bytes).into_iter().map(|h| (h, place)));
    }
    found
}

/// The container whose native program starts with `code`'s header, if the
/// archive has one.
pub(crate) fn container_for(code: &[u8]) -> Option<&'static [u8]> {
    let header: [u8; HEADER] = code.get(..HEADER)?.try_into().ok()?;
    let index = index()?;
    match *index.by_header.get(&header)? {
        Place::Raw { offset, size } => {
            index.map.get(offset as usize..offset as usize + size as usize)
        }
        Place::Packed { offset } => {
            // Unpacked by an earlier run: read where it was kept.
            if let Some(bytes) = super::native_unpacked::get(offset) {
                return Some(bytes);
            }
            if let Some(bytes) = UNPACKED.lock().get_or_insert_with(Default::default).get(&offset) {
                return Some(bytes);
            }
            let record = victory_game::sgd5::record_at(&index.map, offset as usize)?;
            let bytes: &'static [u8] = Box::leak(record.unpack()?.into_boxed_slice());
            UNPACKED.lock().get_or_insert_with(Default::default).insert(offset, bytes);
            super::native_unpacked::note(offset, bytes);
            Some(bytes)
        }
    }
}

/// Unpacks and returns a container from `shaders.rpf` matching the 16-hex content `hash16`.
pub(crate) fn unpack_matching_hash(hash16: &str) -> Option<&'static [u8]> {
    if !twin_index() {
        return scan_for_hash(hash16);
    }
    if let Some(bytes) = super::shader_borrow::kept_as(hash16) {
        return Some(bytes);
    }
    let found = scan_for_hash(hash16);
    // The pass read every kept container again.
    super::native_unpacked::release();
    found
}

/// `VICTORY_TWIN_INDEX=1` (runtime, off, no warm; part of `VICTORY_HOST_SLIM=1`): a container asked for by hash is looked
/// up in the index the boot prefetch made. Without it each new hash (twice in w406, the vignette twins) hashes all 18,974
/// kept containers on the binding thread, and that leaves the 187 MiB file resident for the run after the prefetch let it go.
fn twin_index() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| victory_core::slim::asked("VICTORY_TWIN_INDEX"))
}

fn scan_for_hash(hash16: &str) -> Option<&'static [u8]> {
    let index = index()?;
    let mut seen_offsets = rustc_hash::FxHashSet::default();
    for place in index.by_header.values() {
        let bytes = match *place {
            Place::Raw { offset, size } => {
                index.map.get(offset as usize..offset as usize + size as usize)
            }
            Place::Packed { offset } => {
                if !seen_offsets.insert(offset) {
                    continue;
                }
                if let Some(b) = super::native_unpacked::get(offset) {
                    Some(b)
                } else if let Some(b) = UNPACKED
                    .lock()
                    .get_or_insert_with(Default::default)
                    .get(&offset)
                    .copied()
                {
                    Some(b)
                } else if let Some(record) = victory_game::sgd5::record_at(&index.map, offset as usize)
                    && let Some(unpacked) = record.unpack()
                {
                    let leaked: &'static [u8] = Box::leak(unpacked.into_boxed_slice());
                    UNPACKED
                        .lock()
                        .get_or_insert_with(Default::default)
                        .insert(offset, leaked);
                    super::native_unpacked::note(offset, leaked);
                    Some(leaked)
                } else {
                    None
                }
            }
        };
        if let Some(b) = bytes
            && victory_core::hash::hash(b).to_hex()[..16] == *hash16
        {
            return Some(b);
        }
    }
    None
}

/// The archive's size and modification time: what a saved index is checked
/// against.
pub fn stamp(archive: &Path) -> Option<(u64, u64)> {
    let meta = std::fs::metadata(archive).ok()?;
    let modified = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?;
    Some((meta.len(), modified.as_secs()))
}

const MAGIC: &[u8; 4] = b"VNIX";
const VERSION: u32 = 1;
const ENTRY: usize = HEADER + 1 + 8 + 4;

/// Writes `entries` for an archive of `stamp` to `path`.
///
/// `VNIX`, u32 version, u64 archive size, u64 archive mtime, u32 count, then
/// per entry: the 24-byte header, u8 0 raw / 1 packed, u64 offset, u32 size.
pub fn save(path: &Path, stamp: (u64, u64), entries: &[([u8; HEADER], Place)]) {
    let mut out = Vec::with_capacity(28 + entries.len() * ENTRY);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&stamp.0.to_le_bytes());
    out.extend_from_slice(&stamp.1.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (header, place) in entries {
        out.extend_from_slice(header);
        let (kind, offset, size) = match *place {
            Place::Raw { offset, size } => (0u8, offset, size),
            Place::Packed { offset } => (1u8, offset, 0),
        };
        out.push(kind);
        out.extend_from_slice(&offset.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, out);
}

/// The entries `path` holds, if it was written for an archive of `stamp`.
pub fn load(path: &Path, stamp: (u64, u64)) -> Option<Vec<([u8; HEADER], Place)>> {
    let bytes = std::fs::read(path).ok()?;
    let u32_at = |o: usize| Some(u32::from_le_bytes(bytes.get(o..o + 4)?.try_into().ok()?));
    let u64_at = |o: usize| Some(u64::from_le_bytes(bytes.get(o..o + 8)?.try_into().ok()?));
    if bytes.get(..4)? != MAGIC || u32_at(4)? != VERSION || (u64_at(8)?, u64_at(16)?) != stamp {
        return None;
    }
    let count = u32_at(24)? as usize;
    let body = bytes.get(28..28 + count.checked_mul(ENTRY)?)?;
    Some(
        body.chunks_exact(ENTRY)
            .filter_map(|e| {
                let header: [u8; HEADER] = e[..HEADER].try_into().ok()?;
                let offset = u64::from_le_bytes(e[HEADER + 1..HEADER + 9].try_into().ok()?);
                let size = u32::from_le_bytes(e[HEADER + 9..HEADER + 13].try_into().ok()?);
                let place = match e[HEADER] {
                    0 => Place::Raw { offset, size },
                    1 => Place::Packed { offset },
                    _ => return None,
                };
                Some((header, place))
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_saved_index_reads_back_only_for_its_archive() {
        let _serial = crate::test_serial::lock();
        let dir = std::env::temp_dir().join(format!("vnix-{}", std::process::id()));
        let path = dir.join("shaders.rpf.bin");
        let entries = vec![
            ([1u8; HEADER], Place::Packed { offset: 0x1234 }),
            ([2u8; HEADER], Place::Raw { offset: 0x40, size: 96 }),
        ];
        save(&path, (10, 20), &entries);
        assert_eq!(load(&path, (10, 20)), Some(entries));
        assert_eq!(load(&path, (10, 21)), None, "a changed archive is rescanned");
        let _ = std::fs::remove_dir_all(dir);
    }
}
