//! The input side of `ARCHDIFF_TL` (`tl_oracle.rs`): what a live load dumped for a tiled-lighting
//! draw, parsed. Two sources, both written by the title's own run:
//!
//! * images: `VICTORY_DUMP_IMAGES` -> `<at-dir>/images/index.txt` + `.raw` (`img_dump`);
//! * buffers: `VICTORY_DUMP_VIEW_BIN=<dir>` (`victory-gpu` `frame_dump/views_bin.rs`) -> `<dir>/index.txt` + `.bin`.
//!
//! Both are keyed by the root table and slot the program reads (`table<t>+0x<slot * 32>`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::fake::{Backing, Side};

/// A dumped image: its table slot and the file.
pub(super) struct ImageEntry {
    pub root: u32,
    pub slot: u32,
    pub w: u32,
    pub h: u32,
    pub vkfmt: i32,
    pub view_dxgi: u32,
    pub key: u64,
    pub raw: PathBuf,
    /// The shader the dump was taken for (`CS_GenerateMaterialMasks`, `VS_TiledLighting`).
    pub label: String,
}

/// A dumped buffer view.
pub(super) struct BufEntry {
    pub root: u32,
    pub slot: u32,
    pub stride: u32,
    pub full: u64,
    pub file: PathBuf,
}

/// `key<number>` inside `line` (decimal or `0x` hex).
fn num(line: &str, key: &str) -> Option<u64> {
    let at = line.find(key)? + key.len();
    let rest = &line[at..];
    let end = rest.find(|c: char| !c.is_ascii_alphanumeric()).unwrap_or(rest.len());
    let t = &rest[..end];
    t.strip_prefix("0x").map_or_else(|| t.parse().ok(), |h| u64::from_str_radix(h, 16).ok())
}

/// The directory holding an `img_dump` `index.txt`: `dir` itself, `<dir>/images`, or the newest `<dir>/at-*/images`.
pub(super) fn images_dir(dir: &Path) -> Option<PathBuf> {
    if dir.join("index.txt").exists() {
        return Some(dir.to_owned());
    }
    if dir.join("images/index.txt").exists() {
        return Some(dir.join("images"));
    }
    let mut ats: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(|p| p.join("images/index.txt").exists()).collect();
    ats.sort();
    ats.pop().map(|p| p.join("images"))
}

/// The `VICTORY_DUMP_VIEW_BIN` directory for an `ARCHDIFF_TL` dump: `<dir>/views` itself when it holds an
/// `index.txt`, else the newest per-frame subdirectory (`views/f5010`) that does.
pub(super) fn views_dir(root: &Path) -> PathBuf {
    let v = root.join("views");
    if v.join("index.txt").exists() {
        return v;
    }
    // The dump sits beside `at-<s>/` (`<out>/views`), so look one level up too.
    let up = root.parent().map(|p| p.join("views"));
    for base in std::iter::once(v.clone()).chain(up) {
        let mut subs: Vec<PathBuf> =
            std::fs::read_dir(&base).ok().into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.join("index.txt").exists()).collect();
        subs.sort_by_key(|p| p.file_name().and_then(|n| n.to_str()).and_then(|n| n.trim_start_matches('f').parse::<u64>().ok()).unwrap_or(0));
        if let Some(last) = subs.pop() {
            return last;
        }
    }
    v
}

/// Every image of an `img_dump` index, in file order.
pub(super) fn parse_images(dir: &Path) -> Vec<ImageEntry> {
    let text = std::fs::read_to_string(dir.join("index.txt")).unwrap_or_default();
    let mut out = Vec::new();
    let mut lines = text.lines();
    while let Some(head) = lines.next() {
        // RT0 pair statistics and constant-buffer notes are single lines. Only
        // consume a detail line after recognizing an actual table entry.
        let Some(arrow) = head.find(" -> ") else { continue };
        let Some(rs) = head[..arrow].split_whitespace().rev().nth(1).and_then(|v| v.strip_prefix('r')) else { continue };
        let Some((root, rest)) = rs.split_once('s') else { continue };
        let Some((slot, _)) = rest.split_once('-') else { continue };
        let (Ok(root), Ok(slot)) = (root.parse(), slot.parse()) else { continue };
        let Some(detail) = lines.next() else { break };
        let size = head[..arrow].rsplit(' ').next().unwrap_or("");
        let (w, h) = size.split_once('x').map_or((0, 0), |(a, b)| (a.parse().unwrap_or(0), b.parse().unwrap_or(0)));
        let base = head[arrow + 4..].rsplit('/').next().unwrap_or("").trim();
        out.push(ImageEntry {
            root,
            slot,
            w,
            h,
            vkfmt: num(detail, "vkfmt=").unwrap_or(0) as i32,
            view_dxgi: num(detail, "view_dxgi=").unwrap_or(0) as u32,
            key: num(detail, "key=").unwrap_or(0),
            raw: dir.join(format!("{base}.raw")),
            label: head.split(' ').next().unwrap_or("").to_owned(),
        });
    }
    out
}

/// Every buffer of a `views_bin` index.
pub(super) fn parse_buffers(dir: &Path) -> Vec<BufEntry> {
    let text = std::fs::read_to_string(dir.join("index.txt")).unwrap_or_default();
    text.lines()
        .filter_map(|l| {
            let w: Vec<&str> = l.split_whitespace().collect();
            let after = |k: &str| w.iter().position(|x| *x == k).and_then(|i| w.get(i + 1)).copied();
            Some(BufEntry {
                root: w.first()?.strip_prefix('t')?.parse().ok()?,
                slot: after("slot")?.parse().ok()?,
                stride: after("stride")?.parse().ok()?,
                full: after("full")?.parse().ok()?,
                file: dir.join(after("file")?),
            })
        })
        .collect()
}

/// The buffers one program's `[VIEWS]` block of `<views dir>/frame-dump.txt` names, by (root, slot) of *that*
/// program. `views_bin` writes one file per (host address, length), named for the first block that asked, and
/// `index.txt` lists it under that block's slot: a second program's slot with the same buffer (the hair TL
/// program reads the standard TL program's light lists from other slots) has no `index.txt` line of its own.
/// `hash` is the pixel program's hash prefix (`ce74af93`); the first block of that program counts.
pub(super) fn parse_block_buffers(dir: &Path, hash: &str) -> Vec<BufEntry> {
    let text = std::fs::read_to_string(dir.join("frame-dump.txt")).unwrap_or_default();
    let mut out = Vec::new();
    let (mut inside, mut seen) = (false, false);
    let mut cur: Option<(u32, u32, u32, u64)> = None;
    for l in text.lines() {
        if l.trim_start().starts_with("[VIEWS]") {
            if inside {
                break;
            }
            inside = !seen && l.contains(&format!("pixel:{hash}"));
            seen |= inside;
            continue;
        }
        if !inside {
            continue;
        }
        let t = l.trim_start();
        if let Some(rest) = t.strip_prefix("table")
            && let Some((root, rest)) = rest.split_once('+')
            && let Some((_, rest)) = rest.split_once(" slot ")
            && let Some((slot, info)) = rest.split_once(':')
        {
            cur = match (root.parse(), slot.trim().parse()) {
                (Ok(r), Ok(s)) if !info.contains("IMAGE") => Some((r, s, num(info, "stride=").unwrap_or(0) as u32, num(info, "full=").unwrap_or(0))),
                _ => None,
            };
        } else if let Some(b) = t.strip_prefix("bin: ")
            && let Some((root, slot, stride, full)) = cur.take()
            && let Some(name) = b.split(" in ").nth(1)
            && !b.contains("unreadable")
        {
            out.push(BufEntry { root, slot, stride, full, file: dir.join(name.trim()) });
        }
    }
    out
}

/// The words the console reference reads: descriptors laid in the table windows (the native side
/// only) and the dumped buffers' bytes; everything else falls through to the seeded fake memory.
#[derive(Default)]
pub(super) struct TlBacking {
    pub desc: BTreeMap<u64, u32>,
    /// `(start, bytes)` sorted by start.
    pub regions: Vec<(u64, Vec<u8>)>,
}

impl TlBacking {
    pub fn region(&mut self, start: u64, bytes: Vec<u8>) {
        self.regions.push((start, bytes));
        self.regions.sort_by_key(|r| r.0);
    }
}

impl Backing for TlBacking {
    fn word(&mut self, side: Side, a: u64) -> Option<u32> {
        if side == Side::Native
            && let Some(w) = self.desc.get(&a)
        {
            return Some(*w);
        }
        let i = self.regions.partition_point(|r| r.0 <= a).checked_sub(1)?;
        let (start, bytes) = &self.regions[i];
        let o = (a - start) as usize;
        let b = bytes.get(o..o + 4)?;
        Some(u32::from_le_bytes(b.try_into().ok()?))
    }
}

#[test]
fn index_lines_parse() {
    let dir = std::env::temp_dir().join(format!("tl_dump_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    std::fs::write(
        dir.join("index.txt"),
        "RT0 pair 000 changed_pixels=1\nabc(PS) frame=9240 rt0 1x1 -> color\n  RT0 key=0x1 vkfmt=97\n8a(CS_X) frame=9240 r0s54-srv 2560x1440 -> some/dir/images/092-X-r0s54-srv\n  table+0x6c0 IMAGE srv dim=3 dxgi=19 2560x1440 view_dxgi=22 vk_image=0x1 vkfmt=130 2560x1440\n",
    )
    .unwrap();
    let v = parse_images(&dir);
    assert_eq!(v.len(), 1);
    assert_eq!((v[0].root, v[0].slot, v[0].w, v[0].h, v[0].vkfmt, v[0].view_dxgi), (0, 54, 2560, 1440, 130, 22));
    assert!(v[0].raw.ends_with("092-X-r0s54-srv.raw"));
    std::fs::write(dir.join("index.txt"), "t0 slot 2 off 0x40 stride 416 len 998400 full 998400 host 0x351ba360 bytes 4096 file a-t0s2-x.bin TRUNCATED\n").unwrap();
    let b = parse_buffers(&dir);
    assert_eq!((b[0].root, b[0].slot, b[0].stride, b[0].full), (0, 2, 416, 998400));
    let mut bk = TlBacking::default();
    bk.region(0x1000, vec![1, 0, 0, 0, 2, 0, 0, 0]);
    assert_eq!(bk.word(Side::Native, 0x1004), Some(2));
    assert_eq!(bk.word(Side::Native, 0x2000), None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_programs_own_block_names_the_files_another_programs_block_wrote() {
    let dir = std::env::temp_dir().join(format!("tl_block_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    std::fs::write(
        dir.join("frame-dump.txt"),
        "    [VIEWS] vertex:aa(VS)+pixel:70b2acaf11(STD)\n      table0+0x40 slot 2: len=64 stride=16 dev=0x1 full=64 room=1 host=0x10 pool=false tiled=false\n        bin: 64 bytes of 0x10 in 70b2acaf-t0s2-10.bin\n\
         \x20   [VIEWS] vertex:aa(VS)+pixel:ce74af93ee(HAIR) (block #1)\n      table0+0x1700 slot 184: len=64 stride=16 dev=0x1 full=128 room=1 host=0x10 pool=false tiled=false\n        bin: 64 bytes of 0x10 in 70b2acaf-t0s2-10.bin\n\
         \x20     table0+0x1720 slot 185: IMAGE srv dim=3 dxgi=83 4x4\n      table1+0x20 slot 1: len=8 stride=4 dev=0x1 full=8 room=1 host=0x20 pool=false tiled=false\n        bin: 1 words at 0x20 unreadable\n\
         \x20   [VIEWS] vertex:aa(VS)+pixel:ffff0000(OTHER)\n      table0+0x0 slot 0: len=4 stride=4 dev=0x1 full=4 room=1 host=0x30 pool=false tiled=false\n        bin: 4 bytes of 0x30 in x.bin\n",
    )
    .unwrap();
    let v = parse_block_buffers(&dir, "ce74af93");
    assert_eq!(v.len(), 1);
    assert_eq!((v[0].root, v[0].slot, v[0].stride, v[0].full), (0, 184, 16, 128));
    assert!(v[0].file.ends_with("70b2acaf-t0s2-10.bin"));
    assert_eq!(parse_block_buffers(&dir, "70b2acaf")[0].slot, 2);
    let _ = std::fs::remove_dir_all(&dir);
}
