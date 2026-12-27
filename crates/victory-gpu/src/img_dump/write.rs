//! Writing an image dump's files once the queue completed its copies, one image at a time.
//!
//! Runs on the `img-dump-write` thread, never on the submit path (the old code encoded 35 PNGs
//! inside `completed_on`). Each image is read through [`Bytes`]: a view of the host staging, or
//! one reused host window the device staging is copied into piece by piece
//! ([`victory_vulkan::buffer_drain`]); its raw, PNG and cells files are written and its
//! transient buffers dropped before the next is read.

use std::sync::mpsc;
use std::time::Duration;

use super::{Entry, Job, attachment, constants, texels};

/// A piece of the job's staging as the host sees it.
pub(super) trait Bytes {
    /// `len` bytes at `off`, valid until the next call.
    fn range(&mut self, off: u64, len: u64) -> Result<&[u8], String>;
}

/// The host staging itself.
struct Host<'a> {
    all: &'a [u8],
}

impl Bytes for Host<'_> {
    fn range(&mut self, off: u64, len: u64) -> Result<&[u8], String> {
        self.all
            .get(off as usize..)
            .and_then(|s| s.get(..len as usize))
            .ok_or_else(|| format!("{len} bytes at {off} are past the staging's {}", self.all.len()))
    }
}

/// Device staging read through one host window.
struct Window<'a> {
    device: &'a victory_vulkan::device::Device,
    source: &'a victory_vulkan::copy_memory::Staging,
    window: victory_vulkan::copy_memory::Staging,
}

/// How long a copy into the window may take, and how long the queue lock may be waited for.
const COPY_CEILING: Duration = Duration::from_secs(10);
const LOCK_TRIES: u32 = 200;

impl Bytes for Window<'_> {
    fn range(&mut self, off: u64, len: u64) -> Result<&[u8], String> {
        let mut tries = 0;
        let drain = loop {
            // The title submits on this queue: take the lock for the one submission, never wait on the card inside it.
            let got = crate::target::shown_async::with_submitting_bounded(Duration::from_millis(10), || {
                victory_vulkan::buffer_drain::begin(self.device, self.source.buffer(), off, &self.window, len)
            });
            match got {
                Some(made) => break made?,
                None if tries < LOCK_TRIES => tries += 1,
                None => return Err("the submit lock stayed busy: the dump piece is skipped".into()),
            }
        };
        drain.wait_bounded(COPY_CEILING)?;
        // SAFETY: the fence passed, so the copy wrote the window and nothing else touches it.
        Ok(unsafe { self.window.bytes(len as usize) })
    }
}

/// The most host bytes any one read of the job needs: the largest image, the pair of RT0 images
/// taken at once, or the constants region.
pub(super) fn window_need(entries: &[Entry], cb: Option<&constants::Snapshot>) -> u64 {
    let mut need = entries.iter().map(|e| e.bytes).max().unwrap_or(0);
    if let [after, before, ..] = entries
        && before.name == "rt0-before"
    {
        need = need.max(before.offset + before.bytes - after.offset);
    }
    if let (Some(cb), true) = (cb, !entries.is_empty()) {
        need = need.max(cb.end() - cb.start());
    }
    need
}

fn worker() -> &'static mpsc::Sender<Job> {
    static TX: std::sync::OnceLock<mpsc::Sender<Job>> = std::sync::OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("img-dump-write".into())
            .spawn(move || {
                for job in rx {
                    let cell = super::config().as_ref().map_or(0, |c| c.cell);
                    write(job, cell);
                }
            })
            .expect("image dump writer thread");
        tx
    })
}

/// Hands a completed job to the writer thread; returns at once.
pub(super) fn submit(job: Job) {
    if let Err(lost) = worker().send(job) {
        tracing::warn!("image dump: the writer thread is gone, {} dropped", lost.0.label);
    }
}

/// Writes `job`'s files and gives its staging and budget back (at the end of the call).
pub(super) fn write(job: Job, cell: usize) {
    let Job { frame, dir, label, entries, constants, held } = job;
    if held.on_device() {
        let Some(queue) = crate::record::shared() else { return };
        let need = window_need(&entries, constants.as_ref()).max(16);
        let window = match victory_vulkan::copy_memory::Staging::new(queue.device(), need.next_multiple_of(1 << 20)) {
            Ok(w) => w,
            Err(why) => {
                tracing::warn!(%why, need, "image dump: the host window was refused, {label} not written");
                return;
            }
        };
        // The window is booked in the job's host reservation, which lives to the end of this call.
        let mut bytes = Window { device: queue.device(), source: &held.staging, window };
        write_files(&dir, &label, frame, &entries, constants.as_ref(), cell, &mut bytes);
    } else {
        let total = constants.as_ref().map_or_else(|| entries.last().map_or(0, |e| e.offset + e.bytes), constants::Snapshot::end) as usize;
        // SAFETY: the queue completed the submission that copied into it.
        let all = unsafe { held.staging.bytes(total) };
        write_files(&dir, &label, frame, &entries, constants.as_ref(), cell, &mut Host { all });
    }
}

fn write_files(
    dir: &std::path::Path,
    label: &str,
    frame: u64,
    entries: &[Entry],
    cb: Option<&constants::Snapshot>,
    cell: usize,
    bytes: &mut dyn Bytes,
) {
    if let Err(e) = std::fs::create_dir_all(dir) {
        tracing::warn!("image dump: {}: {e}", dir.display());
        return;
    }
    let short: String = label
        .rsplit(['(', ':'])
        .next()
        .unwrap_or("")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .take(40)
        .collect();
    let short = if short.is_empty() { "work".into() } else { short };
    let seq = std::fs::read_dir(dir).map_or(0, |d| d.count() / 3);
    let mut index = String::new();
    if let Some(cb) = cb {
        let first = cb.start();
        match bytes.range(first, cb.end() - first) {
            Ok(region) => index.push_str(&cb.write(dir, seq, first, region)),
            Err(why) => index.push_str(&format!("constants not read: {why}\n")),
        }
    }
    if let [after, before, ..] = entries
        && before.name == "rt0-before"
        && let Some(fmt) = after.fmt
    {
        match bytes.range(after.offset, before.offset + before.bytes - after.offset) {
            Ok(both) => {
                let data = |e: &Entry| &both[(e.offset - after.offset) as usize..][..e.bytes as usize];
                let delta = attachment::changes(data(after), data(before), after.width as usize, fmt.bytes());
                let bounds = delta.bounds.map_or_else(|| "none".into(), |[x, y, r, b]| format!("{x},{y}..{r},{b}"));
                index.push_str(&format!(
                    "RT0 pair {seq:03} changed_pixels={} max_changed_in_row={} bounds={bounds} changed_to_zero={}\n",
                    delta.total, delta.widest, delta.all_zero
                ));
            }
            Err(why) => index.push_str(&format!("RT0 pair {seq:03} not read: {why}\n")),
        }
    }
    let mut empty = 0usize;
    for (n, e) in entries.iter().enumerate() {
        let base = dir.join(format!("{:03}-{short}-{}", seq + n, e.name));
        let data = match bytes.range(e.offset, e.bytes) {
            Ok(data) => data,
            Err(why) => {
                tracing::warn!(%why, image = %e.name, "image dump: an image was not read");
                index.push_str(&format!("{label} frame={frame} {} not read: {why}\n", e.name));
                continue;
            }
        };
        let (lines, was_empty) = write_image(&base, label, frame, e, data, cell);
        index.push_str(&lines);
        empty += usize::from(was_empty);
    }
    use std::io::Write as _;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("index.txt")) {
        let _ = f.write_all(index.as_bytes());
    }
    tracing::info!("image dump: {} image(s) of {label} at frame {frame} -> {} ({empty} all zero)", entries.len(), dir.display());
}

/// One image's raw, cells and PNG files; its index lines. The PNG's pixel buffers are dropped on return.
fn write_image(base: &std::path::Path, label: &str, frame: u64, e: &Entry, bytes: &[u8], cell: usize) -> (String, bool) {
    let (w, h) = (e.width as usize, e.height as usize);
    let _ = std::fs::write(base.with_extension("raw"), bytes);
    let content = texels::content_line(bytes);
    let empty = content.contains("EMPTY");
    let index = format!("{label} frame={frame} {} {} -> {}\n  {}\n{content}", e.name, super::layout::size_token(e.width, e.height, e.depth), base.display(), e.desc);
    let Some(fmt) = e.fmt else {
        let block = victory_vulkan::footprint::block_size(super::handles::format(e.image.1)).map_or(16, |b| b.2);
        let first = super::dds::chain(e.width, e.height, 1, block)[0].1 as u32;
        if let Some(mut file) = super::dds::header(e.image.1, e.width, e.height, e.levels, first) {
            file.extend_from_slice(bytes);
            let _ = std::fs::write(base.with_extension("dds"), file);
        }
        let levels = super::dds::levels_line(bytes, e.width, e.height, e.levels, block);
        // Three files an image, as for the others: the next number is counted from them.
        let _ = std::fs::write(base.with_extension("levels.txt"), &levels);
        return (index + &levels, empty);
    };
    // A multi-slice entry: the png and the cells show slice 0, `.slices.txt` lists every slice.
    if e.depth > 1 {
        let _ = std::fs::write(base.with_extension("slices.txt"), super::layout::slice_summary(fmt, bytes, e.width, e.height, e.depth));
    }
    let title = format!("{label} frame {frame} {}\n{}", e.name, e.desc);
    let _ = std::fs::write(base.with_extension("cells.txt"), texels::report(&title, fmt, bytes, w, h, cell));
    let k = (320 / w.max(1)).clamp(1, 32);
    let (px, pw, ph) = texels::enlarge(&texels::rgba(fmt, bytes, w, h), w, h, k);
    let _ = std::fs::write(base.with_extension("png"), victory_vulkan::png::rgba_png(pw as u32, ph as u32, &px));
    (index, empty)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(name: &str, w: u32, h: u32, offset: u64) -> Entry {
        Entry {
            name: name.into(),
            width: w,
            height: h,
            depth: 1,
            levels: 1,
            stencil: false,
            fmt: texels::classify(37),
            image: (0, 37),
            offset,
            bytes: u64::from(w) * u64::from(h) * 4,
            desc: "test".into(),
        }
    }

    /// A staging buffer that only answers through one window, as the device path does.
    struct Fake {
        data: Vec<u8>,
        window: usize,
        reads: Vec<(u64, u64)>,
        held_window: Vec<u8>,
    }

    impl Bytes for Fake {
        fn range(&mut self, off: u64, len: u64) -> Result<&[u8], String> {
            assert!(len as usize <= self.window, "a {len} byte read does not fit the {} byte window", self.window);
            self.reads.push((off, len));
            // The window is overwritten by every read, like the real one.
            self.held_window = self.data[off as usize..(off + len) as usize].to_vec();
            Ok(&self.held_window)
        }
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("victory-img-dump-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn the_window_is_the_largest_image_and_a_pair_is_read_as_one_piece() {
        let a = entry("r0s1-srv", 64, 64, 0);
        let b = entry("r0s2-srv", 128, 128, a.offset + a.bytes);
        assert_eq!(window_need(&[a, b], None), 128 * 128 * 4);
        let after = entry("rt0", 32, 32, 0);
        let before = entry("rt0-before", 32, 32, after.bytes.next_multiple_of(16));
        let span = before.offset + before.bytes;
        assert_eq!(window_need(&[after, before], None), span);
        assert_eq!(window_need(&[], None), 0);
    }

    #[test]
    fn every_image_is_read_alone_through_one_window_in_order_and_written() {
        let _serial = crate::test_serial::lock();
        let mut entries = Vec::new();
        let mut at = 0u64;
        for (i, (w, h)) in [(64u32, 64u32), (16, 16), (128, 32), (8, 8)].into_iter().enumerate() {
            let e = entry(&format!("r0s{i}-srv"), w, h, at);
            at = (e.offset + e.bytes).next_multiple_of(16);
            entries.push(e);
        }
        // Distinct bytes per image, so a mixed-up offset shows in the raw files.
        let data: Vec<u8> = (0..at as usize).map(|i| (i / 7 % 251) as u8).collect();
        let window = window_need(&entries, None) as usize;
        let mut fake = Fake { data: data.clone(), window, reads: Vec::new(), held_window: Vec::new() };
        let dir = scratch("order");
        write_files(&dir, "abcd(CS_Test)", 7, &entries, None, 0, &mut fake);
        let expect: Vec<(u64, u64)> = entries.iter().map(|e| (e.offset, e.bytes)).collect();
        assert_eq!(fake.reads, expect, "one read per image, in recorded order, none larger than the window");
        for (n, e) in entries.iter().enumerate() {
            let raw = std::fs::read(dir.join(format!("{n:03}-CS_Test-{}.raw", e.name))).expect("raw file");
            assert_eq!(raw, data[e.offset as usize..(e.offset + e.bytes) as usize], "image {n}");
            assert!(dir.join(format!("{n:03}-CS_Test-{}.png", e.name)).exists());
            assert!(dir.join(format!("{n:03}-CS_Test-{}.cells.txt", e.name)).exists());
        }
        let index = std::fs::read_to_string(dir.join("index.txt")).unwrap();
        assert_eq!(index.matches("frame=7").count(), 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_pair_of_rt0_images_is_compared_from_one_read_and_both_are_written() {
        let _serial = crate::test_serial::lock();
        let after = entry("rt0", 32, 32, 0);
        let before = entry("rt0-before", 32, 32, after.bytes.next_multiple_of(16));
        let end = (before.offset + before.bytes) as usize;
        let mut data = vec![0u8; end];
        data[40..44].copy_from_slice(&[9, 9, 9, 9]);
        let entries = vec![after, before];
        let mut fake = Fake { data, window: end, reads: Vec::new(), held_window: Vec::new() };
        let dir = scratch("pair");
        write_files(&dir, "abcd(PS_Test)", 3, &entries, None, 0, &mut fake);
        assert_eq!(fake.reads[0], (0, end as u64), "the pair is one read");
        assert_eq!(fake.reads.len(), 3);
        let index = std::fs::read_to_string(dir.join("index.txt")).unwrap();
        assert!(index.contains("changed_pixels=1"), "{index}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_3d_entry_writes_every_slice_and_names_its_depth_in_the_index() {
        let _serial = crate::test_serial::lock();
        let mut e = entry("r1s10-srv", 4, 2, 0);
        e.depth = 3;
        e.bytes = 4 * 2 * 4 * 3;
        let data: Vec<u8> = (0..e.bytes as usize).map(|i| i as u8).collect();
        let mut fake = Fake { data: data.clone(), window: data.len(), reads: Vec::new(), held_window: Vec::new() };
        let dir = scratch("slices");
        write_files(&dir, "abcd(CS_Test)", 5, std::slice::from_ref(&e), None, 0, &mut fake);
        assert_eq!(std::fs::read(dir.join("000-CS_Test-r1s10-srv.raw")).unwrap(), data, "every slice, in order");
        let slices = std::fs::read_to_string(dir.join("000-CS_Test-r1s10-srv.slices.txt")).unwrap();
        assert!(slices.contains("3 slices of 4x2") && slices.contains("slice 2:"), "{slices}");
        let index = std::fs::read_to_string(dir.join("index.txt")).unwrap();
        assert!(index.contains("r1s10-srv 4x2x3 -> "), "{index}");
        // A 2D entry keeps WxH and writes no slices file.
        let flat = entry("r0s1-srv", 4, 2, 0);
        write_files(&dir, "abcd(CS_Test)", 6, &[flat], None, 0, &mut Fake { data: vec![0u8; 64], window: 4096, reads: Vec::new(), held_window: Vec::new() });
        let index = std::fs::read_to_string(dir.join("index.txt")).unwrap();
        assert!(index.contains("r0s1-srv 4x2 -> "), "{index}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_unreadable_piece_is_named_and_the_rest_is_still_written() {
        struct Flaky(u32);
        impl Bytes for Flaky {
            fn range(&mut self, _off: u64, _len: u64) -> Result<&[u8], String> {
                self.0 += 1;
                if self.0 == 1 { Err("the submit lock stayed busy".into()) } else { Ok(&[0u8; 64 * 4]) }
            }
        }
        let _serial = crate::test_serial::lock();
        let entries = vec![entry("r0s0-srv", 8, 8, 0), entry("r0s1-srv", 8, 8, 256)];
        let dir = scratch("flaky");
        write_files(&dir, "abcd(CS_Test)", 1, &entries, None, 0, &mut Flaky(0));
        let index = std::fs::read_to_string(dir.join("index.txt")).unwrap();
        assert!(index.contains("not read: the submit lock stayed busy"), "{index}");
        assert!(dir.join("001-CS_Test-r0s1-srv.png").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
