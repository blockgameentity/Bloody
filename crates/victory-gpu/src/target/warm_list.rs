//! P11.4: First-N-seconds wanted texture warm list (`warm-textures.bin`).
//!
//! Records placed texture requests made during the first 15 seconds of a boot
//! so subsequent runs can pre-warm high-priority textures ahead of first draw.
//! Default ON; `VICTORY_WARM_TEXTURES=0` opts out.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

const MAGIC: &[u8; 4] = b"VWTX";
const VERSION: u32 = 1;
const RECORD_WINDOW: Duration = Duration::from_secs(15);
const MAX_ENTRIES: usize = 4096;

/// One recorded texture entry in the boot warm list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WarmEntry {
    pub addr: u64,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub mips: u16,
    pub layers: u16,
}

const ENTRY_BYTES: usize = 24;

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_WARM_TEXTURES").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Whether P11.4 warm list recording is enabled (default ON;
/// `VICTORY_WARM_TEXTURES=0` opts out).
#[inline]
pub fn enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

struct Recorder {
    started: Instant,
    entries: Vec<WarmEntry>,
}

static RECORDER: Mutex<Option<Recorder>> = Mutex::new(None);
// Recording ends permanently at the first flush. A stale early check only
// takes the lock, where a racing recorder must check again.
static FINISHED: AtomicBool = AtomicBool::new(false);

/// Records one placed texture requested during the first 15 s of boot.
pub fn record(entry: WarmEntry) {
    if !enabled() || entry.addr == 0 || FINISHED.load(Ordering::Relaxed) {
        return;
    }
    let mut guard = RECORDER.lock();
    if FINISHED.load(Ordering::Relaxed) {
        return;
    }
    let rec = guard.get_or_insert_with(|| Recorder {
        started: Instant::now(),
        entries: Vec::with_capacity(512),
    });
    if rec.started.elapsed() <= RECORD_WINDOW && rec.entries.len() < MAX_ENTRIES {
        rec.entries.push(entry);
        return;
    }
    FINISHED.store(true, Ordering::Relaxed);
    let snapshot = std::mem::take(&mut rec.entries);
    drop(guard);
    if !snapshot.is_empty()
        && let Ok(cfg) = victory_core::Config::load()
        && let Ok(dir) = cfg.cache_subdir("warm")
    {
        let _ = save(&dir.join("warm-textures.bin"), &snapshot);
    }
}

/// Saves `entries` atomically to `path`.
pub fn save(path: &Path, entries: &[WarmEntry]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut buf = Vec::with_capacity(12 + entries.len() * ENTRY_BYTES);
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&VERSION.to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        buf.extend_from_slice(&e.addr.to_le_bytes());
        buf.extend_from_slice(&e.width.to_le_bytes());
        buf.extend_from_slice(&e.height.to_le_bytes());
        buf.extend_from_slice(&e.format.to_le_bytes());
        buf.extend_from_slice(&e.mips.to_le_bytes());
        buf.extend_from_slice(&e.layers.to_le_bytes());
    }
    let tmp = path.with_extension(format!("bin.tmp.{}", std::process::id()));
    std::fs::write(&tmp, &buf)?;
    std::fs::rename(&tmp, path)
}

/// Loads a previously saved warm list from `path`.
pub fn load(path: &Path) -> Vec<WarmEntry> {
    let Ok(bytes) = std::fs::read(path) else {
        return Vec::new();
    };
    if bytes.len() < 12 || &bytes[..4] != MAGIC {
        return Vec::new();
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if ver != VERSION {
        return Vec::new();
    }
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(count.min(MAX_ENTRIES));
    for i in 0..count.min(MAX_ENTRIES) {
        let at = 12 + i * ENTRY_BYTES;
        if at + ENTRY_BYTES > bytes.len() {
            break;
        }
        out.push(WarmEntry {
            addr: u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()),
            width: u32::from_le_bytes(bytes[at + 8..at + 12].try_into().unwrap()),
            height: u32::from_le_bytes(bytes[at + 12..at + 16].try_into().unwrap()),
            format: u32::from_le_bytes(bytes[at + 16..at + 20].try_into().unwrap()),
            mips: u16::from_le_bytes(bytes[at + 20..at + 22].try_into().unwrap()),
            layers: u16::from_le_bytes(bytes[at + 22..at + 24].try_into().unwrap()),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_warm_texture_list() {
        let _serial = crate::test_serial::lock();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("warm-textures.bin");
        let items = vec![
            WarmEntry {
                addr: 0x2000_1000,
                width: 1024,
                height: 1024,
                format: 98,
                mips: 11,
                layers: 1,
            },
            WarmEntry {
                addr: 0x2004_0000,
                width: 512,
                height: 256,
                format: 71,
                mips: 10,
                layers: 6,
            },
        ];
        save(&path, &items).expect("save");
        assert_eq!(load(&path), items);
    }
}
