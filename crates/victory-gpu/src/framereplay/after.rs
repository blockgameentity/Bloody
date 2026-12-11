//! What the replay's own GPU left in the indirect records of a stream, read back from the
//! replay's mappings once the stream finished.
//!
//! A world frame's mesh draws read group counts the culling compute of the same stream
//! writes (`wcap-6` submission 75: 499 `draw_mesh_tasks_indirect`, all `[0, 1, 1]` after the
//! frame and at submission). Neither copy says what the replay drew; this does: per stream,
//! how many indirect draws found a non-zero record after the stream, and how many groups.

use std::fmt::Write as _;

use victory_vulkan::capture::CmdRec;
use victory_vulkan::capture::args::{self, Kind};

use super::exec::Mem;

/// One stream's indirect draws as the replay left them.
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct Stream {
    pub draws: usize,
    /// Draws with at least one non-empty record.
    pub live: usize,
    /// Mesh-task groups (or vertices x instances) over all records.
    pub work: u64,
    pub unreadable: usize,
}

/// The work one record asks for: `x * y * z` groups, `count * instances` vertices.
fn work(kind: Kind, record: &[u8]) -> u64 {
    let w: Vec<u64> = record.chunks_exact(4).map(|b| u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))).collect();
    match kind {
        Kind::Groups => w.iter().take(3).product(),
        Kind::Draw | Kind::DrawIndexed => w.first().copied().unwrap_or(0) * w.get(1).copied().unwrap_or(0),
    }
}

/// Reads back every indirect draw record of `sub` (dispatches are not counted).
pub(crate) fn read(sub: &[CmdRec], mem: &mut dyn Mem) -> Stream {
    let mut s = Stream::default();
    for rec in sub {
        if matches!(rec, CmdRec::DispatchIndirect { .. }) {
            continue;
        }
        let Some((kind, buffer, offset, count)) = args::of(rec) else { continue };
        s.draws += 1;
        let stride = kind.stride();
        let Some(bytes) = mem.bytes(buffer, offset, stride * u64::from(count.max(1))) else {
            s.unreadable += 1;
            continue;
        };
        let total: u64 = bytes.chunks(stride as usize).map(|r| work(kind, r)).sum();
        if total > 0 {
            s.live += 1;
        }
        s.work = s.work.saturating_add(total);
    }
    s
}

/// The report: totals, then each stream that has indirect draws.
pub(crate) fn report(text: &mut String, streams: &[(usize, Stream)]) {
    let draws: usize = streams.iter().map(|(_, s)| s.draws).sum();
    if draws == 0 {
        return;
    }
    let live: usize = streams.iter().map(|(_, s)| s.live).sum();
    let unreadable: usize = streams.iter().map(|(_, s)| s.unreadable).sum();
    let _ = writeln!(text, "indirect draws as the replay's GPU left their records: {live} of {draws} non-empty ({unreadable} unreadable)");
    let rows: Vec<String> = streams
        .iter()
        .filter(|(_, s)| s.draws > 0)
        .map(|(si, s)| format!("{si}:{}/{} ({} work)", s.live, s.draws, s.work))
        .collect();
    let _ = writeln!(text, "  by stream (non-empty/draws): {}", rows.join(" "));
}


/// One stream's digest after it finished: a hash of the root-target spans its submission kept
/// (what its root pointers name: constants, UAVs, culling output) and one of its indirect
/// records. Two replays of one capture that differ at a stream name the first stream whose
/// results are not deterministic (`digests.txt`, `digest-spans.txt` in `--out`).
/// `back` moves the replay's own device addresses back to the capture's first, so two replays
/// whose imports landed at different addresses still hash alike.
pub(crate) fn digest(
    si: usize,
    sub: &[CmdRec],
    kept: &[victory_vulkan::capture::model::HostData],
    mem: &mut dyn Mem,
    back: &super::reloc::Moves,
    spans: &mut String,
    dump: Option<&std::path::Path>,
) -> String {
    let mut roots = xxhash_rust::xxh3::Xxh3::new();
    let mut n = 0;
    for h in kept.iter().filter(|h| h.submission as usize == si) {
        let (hash, set) = mem.bytes(h.buffer, h.offset, h.len).map_or((0, 0), |b| {
            let skip = b.as_ptr().align_offset(8).min(b.len());
            let mut copy = b.to_vec();
            super::reloc::words(&mut copy[skip..], back);
            if let Some(dir) = dump {
                let _ = std::fs::create_dir_all(dir);
                let _ = std::fs::write(dir.join(format!("{si}-{:x}.bin", h.title)), &copy);
            }
            let ordered = xxhash_rust::xxh3::xxh3_64(&copy);
            mask_addresses(&mut copy[skip..]);
            (ordered, multiset(&copy))
        });
        // The order-free hash is the one compared: culling appends through atomics, so its
        // output order differs between two correct runs.
        roots.update(&set.to_le_bytes());
        n += 1;
        let _ = writeln!(spans, "{si} {:#x} {} {set:016x} ordered {hash:016x}", h.title, h.len);
    }
    let mut records = xxhash_rust::xxh3::Xxh3::new();
    let mut m = 0;
    for rec in sub {
        let Some((kind, buffer, offset, count)) = args::of(rec) else { continue };
        if let Some(b) = mem.bytes(buffer, offset, kind.stride() * u64::from(count.max(1))) {
            records.update(b);
        }
        m += 1;
    }
    format!("stream {si} roots {:016x} ({n} spans) records {:016x} ({m})", roots.digest(), records.digest())
}

/// `VICTORY_REPLAY_DIGEST_VS=<digests.txt>` of another replay of the same capture: the first
/// stream whose digest differs, or that all agree.
pub(crate) fn compare_digests(mine: &[String], theirs: &str) -> String {
    let theirs: Vec<&str> = theirs.lines().collect();
    match mine.iter().zip(&theirs).find(|(a, b)| a.as_str() != **b) {
        Some((a, b)) => format!("digest: FIRST DIFFERENCE at {a}  (other replay: {b})"),
        None => format!("digest: all {} streams agree with the other replay", mine.len().min(theirs.len())),
    }
}

/// A hash of the bytes' `u32` words as a multiset: equal for two buffers holding the same
/// words in another order (an append buffer filled through atomics), different otherwise.
pub(crate) fn multiset(bytes: &[u8]) -> u64 {
    bytes.chunks_exact(4).fold(0u64, |acc, w| {
        let mut z = u64::from(u32::from_le_bytes([w[0], w[1], w[2], w[3]])).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        acc.wrapping_add(z ^ (z >> 31))
    })
}

/// Zeroes every aligned `u64` in `[2^28, 2^48)`: a device address. The GPU writes addresses of
/// the replay's own buffers into its output (culling writes buffer addresses), and those land
/// elsewhere in each replay process (`rp-d7`/`rp-d8`: every differing word of stream 1 was one,
/// `0x2_b351900c` vs `0x1_2e48900c`). A heuristic: a data pair with a small high dword is
/// masked too. Answers how many words were masked.
pub(crate) fn mask_addresses(bytes: &mut [u8]) -> usize {
    let mut n = 0;
    for chunk in bytes.chunks_exact_mut(8) {
        let w = u64::from_le_bytes((&*chunk).try_into().unwrap());
        if (1 << 28..1 << 48).contains(&w) {
            chunk.fill(0);
            n += 1;
        }
    }
    n
}
#[cfg(test)]
mod tests {
    use super::*;

    struct Buf(Vec<u8>);
    impl Mem for Buf {
        fn bytes(&mut self, buffer: u64, offset: u64, len: u64) -> Option<&mut [u8]> {
            (buffer == 1).then_some(())?;
            self.0.get_mut(offset as usize..(offset + len) as usize)
        }
    }

    fn words(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn counts_the_draws_the_gpu_gave_work_and_skips_dispatches() {
        let _serial = crate::test_serial::lock();
        let mut mem = Buf([words(&[0, 1, 1]), words(&[623, 1, 1]), words(&[4, 2, 1])].concat());
        let sub = [
            CmdRec::DrawMeshTasksIndirect { buffer: 1, offset: 0, count: 1 },
            CmdRec::DrawMeshTasksIndirect { buffer: 1, offset: 12, count: 1 },
            CmdRec::DispatchIndirect { buffer: 1, offset: 24 },
            CmdRec::DrawMeshTasksIndirect { buffer: 9, offset: 0, count: 1 },
        ];
        let s = read(&sub, &mut mem);
        assert_eq!(s, Stream { draws: 3, live: 1, work: 623, unreadable: 1 });
        let mut text = String::new();
        report(&mut text, &[(75, s)]);
        assert!(text.contains("1 of 3 non-empty (1 unreadable)"), "{text}");
        assert!(text.contains("75:1/3 (623 work)"), "{text}");
    }

    #[test]
    fn device_addresses_are_masked_and_data_kept() {
        let _serial = crate::test_serial::lock();
        let mut b = [0x2_b351_900cu64, 0x3f80_0000_3f80_0000, 7, 0xe1e0_0001].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        assert_eq!(mask_addresses(&mut b), 2);
        let w: Vec<u64> = b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(w, [0, 0x3f80_0000_3f80_0000, 7, 0]);
    }

    #[test]
    fn the_multiset_hash_ignores_order_only() {
        let _serial = crate::test_serial::lock();
        let a = words(&[1, 2, 3]);
        assert_eq!(multiset(&a), multiset(&words(&[3, 1, 2])));
        assert_ne!(multiset(&a), multiset(&words(&[1, 2, 4])));
        assert_ne!(multiset(&a), multiset(&words(&[1, 2, 3, 0])));
    }

    #[test]
    fn digests_name_the_first_stream_that_differs() {
        let _serial = crate::test_serial::lock();
        let mine = vec!["stream 0 roots 1".to_owned(), "stream 1 roots 2".to_owned()];
        assert!(compare_digests(&mine, "stream 0 roots 1\nstream 1 roots 9\n").contains("FIRST DIFFERENCE at stream 1 roots 2"));
        assert!(compare_digests(&mine, "stream 0 roots 1\nstream 1 roots 2\n").contains("all 2 streams agree"));
    }
}
