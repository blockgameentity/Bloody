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

/// Keep images and buffers from the same dispatch, even if its table contains only images.
/// Block numbers are the global numbers printed in frame-dump.txt.
pub(super) fn block<'a>(text: &'a str, hash: &str, number: Option<u32>) -> Option<&'a str> {
    let prefix = format!("[VIEWS] compute:{hash}");
    let suffix = number.map(|n| format!("(block #{n})"));
    let mut lines = text.split_inclusive('\n');
    let mut start = 0;
    for line in lines.by_ref() {
        start += line.len();
        if line.trim_start().starts_with(&prefix)
            && suffix.as_ref().is_none_or(|s| line.trim_end().ends_with(s))
        {
            let len = lines.take_while(|l| !l.starts_with("  #") && !l.trim_start().starts_with("[VIEWS]"))
                .map(str::len).sum::<usize>();
            return Some(&text[start..start + len]);
        }
    }
    None
}

pub(super) fn parse_frame_views(text: &str, bins: &Path) -> Vec<BufEntry> {
    let mut out = Vec::new();
    let mut pending = None;
    for line in text.lines() {
        let t = line.trim_start();
        if t.starts_with("table") {
            pending = None;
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
            && let Some(file) = b.rsplit_once(" in ").map(|(_, file)| file)
        {
            out.push(BufEntry { root, slot, stride, full, file: existing(bins, file.trim()) });
        }
    }
    out
}

pub(super) fn parse_frame_image_keys(text: &str) -> std::collections::BTreeMap<(u32, u32), u64> {
    let mut out = std::collections::BTreeMap::new();
    for line in text.lines() {
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix("table")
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
    let text = std::fs::read_to_string(&f).unwrap();
    let v = parse_frame_views(block(&text, "5f4a", None).unwrap(), &dir);
    assert_eq!(v.iter().map(|b| (b.root, b.slot, b.stride, b.full)).collect::<Vec<_>>(), vec![(1, 1, 4, 115200), (1, 18, 16, 544)]);
    assert!(v[1].file.ends_with("x-t1s18-f4.bin"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn repeated_dispatches_do_not_mix_tables() {
    let text = "    [VIEWS] compute:abcd(test) (block #5)
      table0+0x20 slot 1: IMAGE srv key=0x11 dim=3
    [VIEWS] compute:abcd(test) (block #6)
      table0+0x20 slot 1: IMAGE srv key=0x22 dim=3
      table0+0x40 slot 2: len=4 stride=4 full=4
        bin: 4 bytes of 0xff in second.bin
";
    let first = block(text, "abcd", None).unwrap();
    assert!(parse_frame_views(first, Path::new(".")).is_empty());
    assert_eq!(parse_frame_image_keys(first)[&(0, 32)], 0x11);
    let second = block(text, "abcd", Some(6)).unwrap();
    assert_eq!(parse_frame_image_keys(second)[&(0, 32)], 0x22);
    assert_eq!(parse_frame_views(second, Path::new("."))[0].slot, 2);
    assert!(block(text, "abcd", Some(7)).is_none());
}

/// Words published for the selected dispatch, before the next dispatch header.
pub(super) fn slot1(text: &str) -> Option<Vec<u32>> {
    let line = text.lines().find_map(|l| l.trim().strip_prefix("constants slot1=["))?;
    line.strip_suffix(']')?.split(',').map(|s| s.trim().parse().ok()).collect()
}

#[test]
fn constants_are_local_to_the_dispatch() {
    let dump = "    [VIEWS] compute:aaaa(x) (block #1)
      constants slot1=[1, 0]
  #2 sub=4
    [VIEWS] compute:aaaa(x) (block #2)
      constants slot1=[0, 4294967295]
";
    assert_eq!(slot1(block(dump, "aaaa", None).unwrap()), Some(vec![1, 0]));
    assert_eq!(slot1(block(dump, "aaaa", Some(2)).unwrap()), Some(vec![0, u32::MAX]));
    assert_eq!(slot1("constants slot1=[0, broken]"), None);
}
