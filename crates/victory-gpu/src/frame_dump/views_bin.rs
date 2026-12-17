//! `VICTORY_DUMP_VIEW_BIN=<dir>`: the bytes behind each non-image view of a `VICTORY_DUMP_VIEWS`
//! program, as `<dir>/f<frame>/<pixel hash>-t<table>s<slot>-<host address>.bin`, so the `archdiff` tiled-lighting
//! oracle (`ARCHDIFF_TL`) can lay the constant buffers, light lists and lookup tables the program
//! reads under the console's own reference. Each file is written once per dump (same host address and
//! length); `index.txt` beside them gets one line per file:
//!
//! `t<table> slot <slot> off 0x<byte offset> stride <n> len <stamped> full <bytes> host 0x<addr> bytes <written> file <name>[ TRUNCATED]`
//!
//! `VICTORY_DUMP_VIEW_BIN_MAX` (bytes per file, default 4 MiB) bounds one file; a longer view is cut and
//! flagged. The bytes are read from title memory when the frame dump is written, i.e. the frame's
//! post-state (title buffers are host-memory imports, so what the GPU wrote this frame is there once
//! it finished); a buffer the title rewrites after the draw holds the later bytes.

use std::collections::HashMap;
use std::io::Write as _;

use parking_lot::Mutex;

static SEEN: Mutex<Option<HashMap<(u64, u64), String>>> = Mutex::new(None);

/// The file for `(host, want)`: `made` when it is the first to ask (`true`), else the first one's name.
fn claim(seen: &mut Option<HashMap<(u64, u64), String>>, host: u64, want: u64, made: String) -> (String, bool) {
    match seen.get_or_insert_with(HashMap::new).entry((host, want)) {
        std::collections::hash_map::Entry::Occupied(o) => (o.get().clone(), false),
        std::collections::hash_map::Entry::Vacant(v) => (v.insert(made).clone(), true),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_second_block_names_the_first_file() {
        let mut seen = None;
        assert_eq!(super::claim(&mut seen, 0x10, 64, "x-t1s3-10.bin".into()), ("x-t1s3-10.bin".into(), true));
        assert_eq!(super::claim(&mut seen, 0x10, 64, "x-t0s9-10.bin".into()), ("x-t1s3-10.bin".into(), false));
        assert_eq!(super::claim(&mut seen, 0x10, 128, "x-t0s9-10.bin".into()).1, true);
    }
}

/// The frame the running dump is of.
static FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The running dump's directory, if the dump is on.
pub(super) fn dir() -> Option<String> {
    static DIR: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let base = DIR.get_or_init(|| std::env::var("VICTORY_DUMP_VIEW_BIN").ok().filter(|v| !v.is_empty() && v != "0")).as_deref()?;
    Some(format!("{base}/f{}", FRAME.load(std::sync::atomic::Ordering::Relaxed)))
}

/// A dump of `frame` starts: files are written again, into its own directory.
pub(super) fn begin_dump(frame: u64) {
    FRAME.store(frame, std::sync::atomic::Ordering::Relaxed);
    *SEEN.lock() = None;
}

/// The dump's text beside its buffers: the `[VIEWS]` lines say which program read which file.
pub(super) fn end_dump(text: &str) {
    if let Some(dir) = dir()
        && std::path::Path::new(&dir).exists()
    {
        let _ = std::fs::write(format!("{dir}/frame-dump.txt"), text);
    }
}

fn max_bytes() -> usize {
    std::env::var("VICTORY_DUMP_VIEW_BIN_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(4 << 20)
}

/// The tag of a pipeline label for file names: the first 8 hex digits after `pixel:`, else `x`.
pub(super) fn tag(label: &str) -> String {
    label.split("pixel:").nth(1).map_or_else(|| "x".to_owned(), |t| t.chars().take(8).collect())
}

/// Writes the view at title address `host` (`full` bytes, stamped `w`) and returns the note for the dump text.
pub(super) fn write(dir: &str, label: &str, t: usize, slot: u64, host: u64, full: Option<u64>, w: &[u32; 8]) -> String {
    let want = full.unwrap_or(u64::from(w[3])).min(max_bytes() as u64);
    let words = (want / 4) as usize;
    if words == 0 {
        return String::new();
    }
    let made = format!("{}-t{t}s{slot}-{host:x}.bin", tag(label));
    // One file per address and length; a later block naming the same address under another table, slot
    // or program points at the file that was made (the `bin:` line of the dump and the index say so),
    // instead of at a name nothing wrote (b33d: 3 of 4 `bin:` lines of the 2nd and 3rd program).
    let (name, first) = claim(&mut SEEN.lock(), host, want, made);
    let Some(data) = super::preview::read_words(host, words) else {
        return format!("        bin: {words} words at {host:#x} unreadable\n");
    };
    if first {
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        let _ = std::fs::create_dir_all(dir);
        let truncated = full.is_some_and(|f| f > bytes.len() as u64);
        let line = format!(
            "t{t} slot {slot} off {:#x} stride {} len {} full {} host {host:#x} bytes {} file {name}{}\n",
            slot * 32,
            w[6],
            w[3],
            full.unwrap_or(0),
            bytes.len(),
            if truncated { " TRUNCATED" } else { "" }
        );
        if std::fs::write(format!("{dir}/{name}"), &bytes).is_ok()
            && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/index.txt"))
        {
            let _ = f.write_all(line.as_bytes());
        }
    }
    format!("        bin: {} bytes of {host:#x} in {name}\n", words * 4)
}
