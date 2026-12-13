//! One program's buffer views from a `frame-dump.txt` `[VIEWS]` block (`VICTORY_DUMP_VIEWS`) and the
//! `.bin` each names (`VICTORY_DUMP_VIEW_BIN`'s dir).
//!
//! A bin dir shared by several programs (`x-t1s18-<addr>.bin`, the three programs of the
//! indirect-diffuse chain dumped under one name) can only be attributed through the block, which
//! lists `bin: <n> bytes of 0x<addr> in <file>` under every slot.

use std::path::Path;

use super::tl_dump::BufEntry;

fn num(line: &str, key: &str) -> Option<u64> {
    let at = line.find(key)? + key.len();
    let rest = &line[at..];
    let end = rest.find(|c: char| !c.is_ascii_alphanumeric()).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// The buffers of the first `[VIEWS]` block of `compute:<hash>`.
pub(super) fn parse_frame_views(frame_dump: &Path, hash: &str, bins: &Path) -> Vec<BufEntry> {
    let text = std::fs::read_to_string(frame_dump).unwrap_or_default();
    let mut out: Vec<BufEntry> = Vec::new();
    let mut inside = false;
    let mut pending: Option<(u32, u32, u32, u64)> = None;
    for line in text.lines() {
        let t = line.trim_start();
        if t.starts_with("[VIEWS]") {
            inside = t.contains(&format!("compute:{hash}")) && out.is_empty();
            pending = None;
            continue;
        }
        if !inside {
            continue;
        }
        if line.starts_with("  #") {
            inside = false;
            continue;
        }
        if let Some(rest) = t.strip_prefix("table")
            && let Some((tn, after)) = rest.split_once("+0x")
            && let Some(slot_at) = after.find(" slot ")
            && !after.contains("IMAGE")
        {
            let slot: u32 = after[slot_at + 6..].split(':').next().and_then(|s| s.parse().ok()).unwrap_or(u32::MAX);
            pending = Some((tn.parse().unwrap_or(0), slot, num(after, "stride=").unwrap_or(0) as u32, num(after, "full=").unwrap_or(0)));
        } else if let Some(b) = t.strip_prefix("bin: ")
            && let Some((root, slot, stride, full)) = pending.take()
            && let Some(file) = b.rsplit(" in ").next()
        {
            out.push(BufEntry { root, slot, stride, full, file: existing(bins, file.trim()) });
        }
    }
    out
}

/// `(table, byte offset) -> image key` of the IMAGE views of the first `[VIEWS]` block of `compute:<hash>`:
/// two slots of one program can name one image (FinalGather's `+0x1c0` and `+0x1e0`), and the dump
/// of the image index holds it under the slot that was listed first.
pub(super) fn parse_frame_image_keys(frame_dump: &Path, hash: &str) -> std::collections::BTreeMap<(u32, u32), u64> {
    let text = std::fs::read_to_string(frame_dump).unwrap_or_default();
    let mut out = std::collections::BTreeMap::new();
    let mut inside = false;
    let mut seen = false;
    for line in text.lines() {
        let t = line.trim_start();
        if t.starts_with("[VIEWS]") {
            inside = t.contains(&format!("compute:{hash}")) && !seen;
            seen |= inside;
            continue;
        }
        if inside && line.starts_with("  #") {
            inside = false;
        }
        if inside
            && let Some(rest) = t.strip_prefix("table")
            && let Some((tn, after)) = rest.split_once("+0x")
            && after.contains(" IMAGE ")
            && let Some(off) = after.split(' ').next().and_then(|o| u32::from_str_radix(o, 16).ok())
            && let Some(k) = after.find("key=0x")
            && let Ok(key) = u64::from_str_radix(after[k + 6..].split(' ').next().unwrap_or(""), 16)
        {
            out.insert((tn.parse().unwrap_or(0), off), key);
        }
    }
    out
}

/// `name` in `bins`, or, when the dump never wrote that name, the file of the same host address under
/// another table/slot name (`views_bin` once wrote a file only for the first slot that named an
/// address, and the later blocks' `bin:` lines named files that were never made).
fn existing(bins: &Path, name: &str) -> std::path::PathBuf {
    let direct = bins.join(name);
    if direct.exists() {
        return direct;
    }
    let Some(tail) = name.rsplit_once('-').map(|(_, t)| format!("-{t}")) else { return direct };
    std::fs::read_dir(bins)
        .ok()
        .and_then(|d| d.flatten().map(|e| e.path()).find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().ends_with(&tail))))
        .unwrap_or(direct)
}

#[test]
fn a_bin_named_under_another_slot_is_found_by_its_address() {
    let dir = std::env::temp_dir().join(format!("cs_views_alias_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    std::fs::write(dir.join("x-t1s3-f0e33a0000.bin"), [1u8]).unwrap();
    assert!(existing(&dir, "x-t1s9-f0e33a0000.bin").ends_with("x-t1s3-f0e33a0000.bin"));
    assert!(existing(&dir, "x-t1s9-f0e33a1000.bin").ends_with("x-t1s9-f0e33a1000.bin"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn frame_views_block_parses() {
    let dir = std::env::temp_dir().join(format!("cs_views_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let f = dir.join("frame-dump.txt");
    std::fs::write(
        &f,
        "  #1 x compute:aaaa(n)\n    [VIEWS] compute:5f4a(n) (block #3)\n      table1+0x20 slot 1: len=115200 stride=4 dev=0x1 full=115200 room=2\n        bin: 115200 bytes of 0xf3 in x-t1s1-f3.bin\n      table1+0x240 slot 18: len=544 stride=16 dev=0x1 full=544 room=2\n        bin: 544 bytes of 0xf4 in x-t1s18-f4.bin\n      table1+0x1c0 slot 14: IMAGE uav dim=3\n  #2 y compute:bbbb(n)\n    [VIEWS] compute:bbbb(n) (block #4)\n      table0+0x0 slot 0: len=1 stride=4 dev=0x1 full=1 room=2\n        bin: 1 bytes of 0xf4 in x-t0s0.bin\n",
    )
    .unwrap();
    let v = parse_frame_views(&f, "5f4a", &dir);
    assert_eq!(v.iter().map(|b| (b.root, b.slot, b.stride, b.full)).collect::<Vec<_>>(), vec![(1, 1, 4, 115200), (1, 18, 16, 544)]);
    assert!(v[1].file.ends_with("x-t1s18-f4.bin"));
    let _ = std::fs::remove_dir_all(&dir);
}
