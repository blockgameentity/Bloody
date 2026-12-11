//! Which kept root targets (`Meta::host_data`) the replay writes back before their stream.
//!
//! Kept bytes hold the capturing process's device addresses: they are relocated on the way
//! back like the mapped memory was at load (`reloc`). Unmoved, every view a kept descriptor
//! table names pointed at the old imports (`wcap-6` streams 0..150: G-buffer 0.28 % non-zero
//! unmoved, 70.8 % moved; with no write-back the culling inputs are after-frame bytes and
//! stream 105 asked for 13.8M mesh groups, stream 163 ran away).
//!
//! The capture keeps a span when the *host* records the submission, before the GPU ran the
//! streams queued ahead of it, so a buffer an earlier stream's GPU writes is kept stale;
//! `untouched` skips those, but measured worse (22.4 % on the same frame), so it is opt-in.
//!
//! `VICTORY_REPLAY_HOST_DATA`:
//! - `all` (default): every span, at every keep, its device addresses relocated;
//! - `untouched`: a span is written back only if its bytes in the replay are still what they
//!   were before the frame or after the replay's last write-back of it; a span the replay's
//!   GPU changed is left as the GPU wrote it (counted);
//! - `first`: each title range at its first keep only;
//! - `0`: none (memory as read after the frame).

use std::collections::{HashMap, HashSet};

use victory_vulkan::capture::model::HostData;
use xxhash_rust::xxh3::xxh3_64;

use super::exec::Mem;
use super::reloc::{self, Moves};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Untouched,
    All,
    First,
}

impl Mode {
    /// `None` = no write-back.
    pub(crate) fn from_env() -> Option<Self> {
        match std::env::var("VICTORY_REPLAY_HOST_DATA").unwrap_or_default().trim() {
            "0" => None,
            "untouched" => Some(Self::Untouched),
            "first" => Some(Self::First),
            _ => Some(Self::All),
        }
    }
}

type Key = (u64, u64, u64);

fn key(h: &HostData) -> Key {
    (h.buffer, h.offset, h.len)
}

pub(crate) struct Restore {
    pub mode: Mode,
    seen: HashSet<(u64, u64)>,
    /// `untouched`: the hash each span's bytes should still have if the GPU left them alone.
    expect: HashMap<Key, u64>,
    /// The capture's device addresses in kept bytes are the capturing process's: moved like the
    /// mapped memory's were at load (`reloc`), or every view a kept descriptor table names points
    /// at the old imports (`wcap-6` G-buffer 0.28 % with them unmoved).
    moves: Moves,
    pub relocated: usize,
    pub written: usize,
    pub missed: usize,
    /// Spans the replay's GPU had changed, left as it wrote them.
    pub gpu_kept: usize,
}

impl Restore {
    /// Before the first stream: remembers what every span holds before the frame (`untouched`).
    pub(crate) fn new(mode: Mode, kept: &[HostData], mem: &mut dyn Mem, moves: Moves) -> Self {
        let mut expect = HashMap::new();
        if mode == Mode::Untouched {
            for h in kept {
                if let Some(b) = mem.bytes(h.buffer, h.offset, h.len) {
                    expect.entry(key(h)).or_insert_with(|| xxh3_64(b));
                }
            }
        }
        Self { mode, seen: HashSet::new(), expect, moves, relocated: 0, written: 0, missed: 0, gpu_kept: 0 }
    }

    /// Writes back the spans kept at stream `si`.
    pub(crate) fn apply(&mut self, si: usize, kept: &[HostData], section: &[u8], mem: &mut dyn Mem) {
        for h in kept.iter().filter(|h| h.submission as usize == si) {
            if self.mode == Mode::First && !self.seen.insert((h.title, h.len)) {
                continue;
            }
            let (Some(src), Some(dst)) = (section.get(h.at as usize..(h.at + h.len) as usize), mem.bytes(h.buffer, h.offset, h.len))
            else {
                self.missed += 1;
                continue;
            };
            if self.mode == Mode::Untouched {
                let now = xxh3_64(dst);
                if self.expect.get(&key(h)).is_some_and(|e| *e != now) {
                    // The replay's GPU wrote it since: its bytes are this frame's, the kept ones older.
                    self.expect.insert(key(h), now);
                    self.gpu_kept += 1;
                    continue;
                }
            }
            dst.copy_from_slice(src);
            // Words are aligned in host memory, as `memory::relocate_mapped` takes them.
            let skip = dst.as_ptr().align_offset(8).min(dst.len());
            self.relocated += reloc::words(&mut dst[skip..], &self.moves);
            if self.mode == Mode::Untouched {
                self.expect.insert(key(h), xxh3_64(dst));
            }
            self.written += 1;
        }
    }

    pub(crate) fn summary(&self, kept: usize) -> String {
        format!(
            "root targets at submission ({:?}): {kept} kept, {} spans written back over the frame's ({} words relocated), {} left as the replay's GPU wrote them, {} in no captured range",
            self.mode, self.written, self.relocated, self.gpu_kept, self.missed
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Buf(Vec<u8>);
    impl Mem for Buf {
        fn bytes(&mut self, buffer: u64, offset: u64, len: u64) -> Option<&mut [u8]> {
            (buffer == 7).then_some(())?;
            self.0.get_mut(offset as usize..(offset + len) as usize)
        }
    }

    fn span(submission: u32, offset: u64, title: u64, len: u64, at: u64) -> HostData {
        HostData { submission, buffer: 7, offset, title, len, at }
    }

    #[test]
    fn untouched_leaves_a_span_the_gpu_wrote_and_restores_the_rest() {
        let _serial = crate::test_serial::lock();
        // Span A (bytes 0..2) is kept at streams 1 and 2; span B (4..6) at stream 3.
        let kept = [span(1, 0, 0x100, 2, 0), span(2, 0, 0x100, 2, 2), span(3, 4, 0x200, 2, 4)];
        let section = [1u8, 2, 8, 9, 5, 6];
        let mut mem = Buf(vec![0; 8]);
        let mut r = Restore::new(Mode::Untouched, &kept, &mut mem, Vec::new());
        r.apply(1, &kept, &section, &mut mem);
        assert_eq!(mem.0[..2], [1, 2]);
        r.apply(2, &kept, &section, &mut mem);
        assert_eq!(mem.0[..2], [8, 9], "untouched since our own write-back: the later keep applies");
        mem.0[4] = 42; // an earlier stream's GPU wrote span B
        r.apply(3, &kept, &section, &mut mem);
        assert_eq!(mem.0[4..6], [42, 0], "B was changed by the GPU before its keep: left alone");
        assert_eq!((r.written, r.gpu_kept, r.missed), (2, 1, 0));
        // `all` writes it regardless.
        let kept2 = [span(3, 4, 0x200, 2, 4)];
        let mut mem = Buf(vec![0; 8]);
        let mut all = Restore::new(Mode::All, &kept2, &mut mem, Vec::new());
        mem.0[4] = 42;
        all.apply(3, &kept2, &section, &mut mem);
        assert_eq!(mem.0[4..6], [5, 6]);
    }

    #[test]
    fn a_kept_device_address_is_moved_like_the_mapped_memory() {
        let _serial = crate::test_serial::lock();
        let kept = [span(1, 0, 0x100, 8, 0)];
        let section = 0x1000_0010u64.to_le_bytes();
        let mut mem = Buf(vec![0; 8]);
        let mut r = Restore::new(Mode::All, &kept, &mut mem, vec![(0x1000_0000, 0x100, 0x5000_0000)]);
        r.apply(1, &kept, &section, &mut mem);
        assert_eq!(u64::from_le_bytes(mem.0[..8].try_into().unwrap()), 0x5000_0010);
        assert_eq!(r.relocated, 1);
    }
}
