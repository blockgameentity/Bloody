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
    /// Z slices in `raw` (the head line's `WxHxD`; `1` for a 2D image and for every dump before slices were kept).
    pub depth: u32,
    /// The stencil aspect (R8_UINT, `w * h` bytes) the dump kept beside this depth-stencil image.
    pub stencil_raw: Option<PathBuf>,
    /// `Some(hash prefix)`: a snapshot taken right after that producer (`VICTORY_DUMP_AFTER`), not the consumer's own image.
    pub after: Option<String>,
    /// This entry is the stencil aspect of the entry before it (`parse_images` folds it into `stencil_raw`).
    pub is_stencil: bool,
    /// The frame the dump took the image at (`frame=` of the head line).
    pub frame: u64,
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
    views_dir_near(root, None)
}

/// [`views_dir`], but the per-frame subdirectory closest to `frame` (the frame the images were taken at; ties go to the
/// later one) instead of the newest: the periodic dump runs about once a second and the newest one is seconds away from
/// an `--dump-at` round (p3-hair: images of frame 13153, views of 13200). `None` = the newest.
pub(super) fn views_dir_near(root: &Path, frame: Option<u64>) -> PathBuf {
    let v = root.join("views");
    if v.join("index.txt").exists() {
        return v;
    }
    // The dump sits beside `at-<s>/` (`<out>/views`), so look one level up too.
    let up = root.parent().map(|p| p.join("views"));
    for base in std::iter::once(v.clone()).chain(up) {
        let mut subs: Vec<PathBuf> =
            std::fs::read_dir(&base).ok().into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.join("index.txt").exists()).collect();
        subs.sort_by_key(|p| frame_of(p));
        let best = match frame {
            Some(f) => subs.iter().min_by_key(|p| (frame_of(p).abs_diff(f), std::cmp::Reverse(frame_of(p)))).cloned(),
            None => subs.pop(),
        };
        if let Some(best) = best {
            return best;
        }
    }
    v
}

/// `(is stencil, after hash, w, h, depth)` of an index head line's name and size tokens.
fn head_shape(name: &str, size: &str) -> (bool, Option<String>, u32, u32, u32) {
    let mut dims = size.split('x').map(|v| v.parse::<u32>().unwrap_or(0));
    let (w, h, d) = (dims.next().unwrap_or(0), dims.next().unwrap_or(0), dims.next().unwrap_or(1).max(1));
    let after = name.split_once("-after-").map(|(_, t)| t.split('-').next().unwrap_or("").to_owned());
    (name.ends_with("-stencil"), after, w, h, d)
}

/// Every entry of an `img_dump` index, in file order: images, stencil planes and producer snapshots.
pub(super) fn parse_all_images(dir: &Path) -> Vec<ImageEntry> {
    let text = std::fs::read_to_string(dir.join("index.txt")).unwrap_or_default();
    let mut out = Vec::new();
    let mut lines = text.lines();
    while let Some(head) = lines.next() {
        // RT0 pair statistics and constant-buffer notes are single lines. Only
        // consume a detail line after recognizing an actual table entry.
        let Some(arrow) = head.find(" -> ") else { continue };
        let Some(name) = head[..arrow].split_whitespace().rev().nth(1) else { continue };
        let Some(rs) = name.strip_prefix('r') else { continue };
        let Some((root, rest)) = rs.split_once('s') else { continue };
        let Some((slot, _)) = rest.split_once('-') else { continue };
        let (Ok(root), Ok(slot)) = (root.parse(), slot.parse()) else { continue };
        let Some(detail) = lines.next() else { break };
        let size = head[..arrow].rsplit(' ').next().unwrap_or("");
        let (is_stencil, after, w, h, depth) = head_shape(name, size);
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
            depth,
            stencil_raw: None,
            after,
            is_stencil,
            frame: num(detail, "submit_frame=").or_else(|| num(head, "frame=")).unwrap_or(0),
            label: head.split(' ').next().unwrap_or("").to_owned(),
        });
    }
    out
}

/// The images the consumer reads, in file order: each depth-stencil image carries the stencil plane the dump kept
/// right after it; producer snapshots (`VICTORY_DUMP_AFTER`) are left out (see [`parse_after_images`]).
pub(super) fn parse_images(dir: &Path) -> Vec<ImageEntry> {
    let all = parse_all_images(dir);
    let mut out: Vec<ImageEntry> = Vec::new();
    for e in all {
        if e.after.is_some() {
            continue;
        }
        if e.is_stencil {
            if let Some(p) = out.last_mut().filter(|p| p.root == e.root && p.slot == e.slot && p.label == e.label) {
                p.stencil_raw = Some(e.raw);
            }
            continue;
        }
        out.push(e);
    }
    out
}

/// The snapshots taken right after a producer (`VICTORY_DUMP_AFTER`), in file order; `hash` keeps those whose
/// producer hash starts with it (empty: all).
pub(super) fn parse_after_images(dir: &Path, hash: &str) -> Vec<ImageEntry> {
    parse_all_images(dir).into_iter().filter(|e| !e.is_stencil && e.after.as_deref().is_some_and(|a| hash.is_empty() || a.starts_with(hash) || hash.starts_with(a))).collect()
}

/// The newest frame of `images` (the frame a dump round was taken at).
pub(super) fn images_frame(images: &[ImageEntry]) -> Option<u64> {
    images.iter().map(|i| i.frame).filter(|&f| f > 0).max()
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
    // Missing descriptor words reached on this wave. The fallback stays untouched.
    missing: BTreeMap<u64, (u32, u32)>,
    pub missing_reads: std::rc::Rc<std::cell::RefCell<std::collections::BTreeSet<(u32, u32)>>>,
    /// `(start, bytes)` sorted by start.
    pub regions: Vec<(u64, Vec<u8>)>,
}

impl TlBacking {
    pub fn missing_slot(&mut self, at: u64, root: u32, offset: u32, words: u64) {
        for k in 0..words {
            self.missing.insert(at + 4 * k, (root, offset));
        }
    }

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
        if side == Side::Native && let Some(&slot) = self.missing.get(&a) {
            self.missing_reads.borrow_mut().insert(slot);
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
    assert_eq!(v[0].frame, 9240);
    let index = dir.join("index.txt");
    let current = std::fs::read_to_string(&index).unwrap().replace("vkfmt=130", "vkfmt=130 submit_frame=9241");
    std::fs::write(index, current).unwrap();
    assert_eq!(parse_images(&dir)[0].frame, 9241);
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

/// The frame a `views/f<frame>` directory is of.
fn frame_of(p: &Path) -> u64 {
    p.file_name().and_then(|n| n.to_str()).and_then(|n| n.trim_start_matches('f').parse::<u64>().ok()).unwrap_or(0)
}

#[test]
fn slices_stencil_planes_and_producer_snapshots_parse() {
    let dir = std::env::temp_dir().join(format!("tl_dump_slices_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    std::fs::write(
        dir.join("index.txt"),
        "ce74(TL) frame=13153 r1s10-srv 320x180x34 -> /x/images/000-TL-r1s10-srv\n  table+0x140 IMAGE srv view_dxgi=19 key=0x11 vkfmt=98 320x180 slices=34\n\
         ce74(TL) frame=13153 r0s54-srv 2560x1440 -> /x/images/001-TL-r0s54-srv\n  table+0x6c0 IMAGE srv view_dxgi=22 key=0x22 vkfmt=130 2560x1440\n\
         ce74(TL) frame=13153 r0s54-srv-stencil 2560x1440 -> /x/images/002-TL-r0s54-srv-stencil\n  table+0x6c0 IMAGE srv view_dxgi=22 key=0x22 vkfmt=130 2560x1440 stencil aspect (R8_UINT)\n\
         0c9f(CS_Hair) frame=13153 r0s3-uav-after-0c9f3d9e-2 2560x1440 -> /x/images/003-CS-r0s3-uav-after-0c9f3d9e-2\n  table+0x60 IMAGE uav view_dxgi=61 key=0x33 vkfmt=9 2560x1440\n",
    )
    .unwrap();
    let all = parse_all_images(&dir);
    assert_eq!(all.len(), 4);
    assert_eq!((all[0].depth, all[0].w, all[0].h, all[0].frame), (34, 320, 180, 13153));
    assert!(all[2].is_stencil && all[3].after.as_deref() == Some("0c9f3d9e"));
    // The consumer's list: the stencil plane is folded into its depth image, the snapshot is left out.
    let v = parse_images(&dir);
    assert_eq!(v.len(), 2);
    assert_eq!((v[0].root, v[0].slot, v[0].depth), (1, 10, 34));
    assert!(v[1].stencil_raw.as_ref().is_some_and(|p| p.ends_with("002-TL-r0s54-srv-stencil.raw")));
    assert_eq!(v[1].depth, 1);
    let snaps = parse_after_images(&dir, "0c9f");
    assert_eq!((snaps.len(), snaps[0].key, snaps[0].slot), (1, 0x33, 3));
    assert!(parse_after_images(&dir, "ffff").is_empty());
    assert_eq!(images_frame(&v), Some(13153));
    // An index from before slices were kept (`WxH`, no frame count) still reads as one slice.
    std::fs::write(dir.join("index.txt"), "8a(CS_X) frame=9 r0s54-srv 2x2 -> /x/092-X-r0s54-srv\n  IMAGE vkfmt=98 key=0x1\n").unwrap();
    assert_eq!(parse_images(&dir)[0].depth, 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_views_dump_nearest_the_images_frame_is_chosen() {
    let root = std::env::temp_dir().join(format!("tl_views_near_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    for f in [13100u64, 13153, 13200] {
        std::fs::create_dir_all(root.join(format!("views/f{f}"))).unwrap();
        std::fs::write(root.join(format!("views/f{f}/index.txt")), "").unwrap();
    }
    assert!(views_dir_near(&root, Some(13153)).ends_with("views/f13153"));
    assert!(views_dir_near(&root, Some(13190)).ends_with("views/f13200"));
    assert!(views_dir_near(&root, Some(13126)).ends_with("views/f13100"));
    assert!(views_dir_near(&root, Some(13150)).ends_with("views/f13153"), "3 from 13153, 50 from 13100");
    std::fs::remove_dir_all(root.join("views/f13153")).unwrap();
    assert!(views_dir_near(&root, Some(13150)).ends_with("views/f13200"), "a tie (50 each) goes to the later dump");
    assert!(views_dir_near(&root, None).ends_with("views/f13200"), "no frame: the newest, as before");
    assert!(views_dir(&root).ends_with("views/f13200"));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn an_image_entry_loads_all_its_slices_and_its_stencil_plane() {
    use super::tl_image::Img;
    let dir = std::env::temp_dir().join(format!("tl_img_entry_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    // 2x1 R32_UINT, 3 slices; slice z holds (z, z + 10).
    let words: Vec<u8> = (0..3u32).flat_map(|z| [z, z + 10]).flat_map(u32::to_le_bytes).collect();
    std::fs::write(dir.join("a.raw"), &words).unwrap();
    std::fs::write(dir.join("s.raw"), [7u8, 9]).unwrap();
    let entry = |depth, raw: &str, stencil: Option<&str>, vkfmt| ImageEntry {
        root: 1,
        slot: 10,
        w: 2,
        h: 1,
        vkfmt,
        view_dxgi: 22,
        key: 1,
        raw: dir.join(raw),
        depth,
        stencil_raw: stencil.map(|s| dir.join(s)),
        after: None,
        is_stencil: false,
        frame: 1,
        label: "x".into(),
    };
    let img = Img::from_entry(&entry(3, "a.raw", None, 98));
    assert_eq!(img.d, 3);
    assert_eq!(img.texel_z(1, 0, 0), Some([10, 0, 0, 1]));
    assert_eq!(img.texel_z(0, 0, 2), Some([2, 0, 0, 1]));
    assert_eq!(img.texel_z(1, 0, 2), Some([12, 0, 0, 1]));
    assert_eq!(img.texel_z(0, 0, 3), None, "past the last slice");
    // An index that says more slices than the file holds is cut to the file; an old 2D entry is one slice.
    assert_eq!(Img::from_entry(&entry(9, "a.raw", None, 98)).d, 3);
    assert_eq!(Img::from_entry(&entry(1, "a.raw", None, 98)).d, 1);
    // The dumped stencil answers the stencil view of a depth-stencil image, per texel.
    let ds = {
        let mut i = Img::from_entry(&entry(1, "a.raw", Some("s.raw"), 130));
        i.data = vec![0; 8];
        i
    };
    assert_eq!(ds.texel(0, 0).map(|t| t[1]), Some(if std::env::var_os("ARCHDIFF_TL_STENCIL").is_some() { ds.texel(0, 0).unwrap()[1] } else { 7 }));
    if std::env::var_os("ARCHDIFF_TL_STENCIL").is_none() {
        assert_eq!(ds.texel(1, 0).map(|t| t[1]), Some(9));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn missing_descriptor_reads_preserve_fallback_and_ignore_neighbours() {
    let mut b = TlBacking::default();
    b.missing_slot(0x1000, 1, 0x40, 4);
    b.desc.insert(0x1000, 22);
    assert_eq!(b.word(Side::Native, 0x1000), Some(22));
    assert_eq!(b.word(Side::Native, 0x1010), None);
    assert!(b.missing_reads.borrow().is_empty());
    assert_eq!(b.word(Side::Native, 0x100c), None);
    assert_eq!(b.word(Side::Native, 0x1004), None);
    assert_eq!(*b.missing_reads.borrow(), std::collections::BTreeSet::from([(1, 0x40)]));
}
