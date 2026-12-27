//! The shadow's device-local buffer and the byte moves between it and the title's backing.
//!
//! Title bytes are only ever touched through the backing memfd (`phys::backing_io`: `pread` / `pwrite`, or a fresh
//! shared mapping with `VICTORY_BACKING_IO=0`), never by their title address: the interior pages are `PROT_NONE`
//! while the shadow lives, and the edge pages belong to the CPU's neighbours.

use std::sync::Arc;

use victory_vulkan::device_heap::{DeviceHeap, Lane};

use crate::devmem::backing::Held;
use crate::phys::PhysRun;

/// Alignment the shadow keeps of its first byte: a view's base is as aligned in the shadow as it was in
/// the title (D3D12 buffers are 256-byte aligned at most; a shader may issue vector loads on it).
pub(super) const KEEP_ALIGN: u64 = 256;

/// One stretch of the range backed by one run of title pages.
pub(super) struct Seg {
    /// Offset of the stretch in the shadowed range.
    pub off: u64,
    pub len: u64,
    pub backing: u64,
    /// Offset of the stretch in the backing.
    pub at: u64,
    pub held: Arc<Held>,
}

/// The shadow's VRAM: a device heap whose window starts `lead` bytes in, so the range's first byte
/// keeps its title address modulo [`KEEP_ALIGN`].
pub(super) struct Buf {
    heap: DeviceHeap,
    pub(super) buffer: u64,
    /// Device address of heap offset 0.
    pub(super) address: u64,
    pub(super) lead: u64,
}

// SAFETY: the heap is `Class::Device` (never mapped: no pointer inside); its Vulkan handles are plain
// ids, used under the transfer queue's lock for copies and destroyed once, in `Drop`, after
// `remap::retire_unlisted` saw the GPU past every submission that may name them.
unsafe impl Send for Buf {}
// SAFETY: as above; every `&self` method only records copies under the queue's lock.
unsafe impl Sync for Buf {}

pub(super) fn device() -> Result<&'static victory_vulkan::device::Device, String> {
    crate::record::shared().map(|q| q.device()).ok_or_else(|| "no device".to_string())
}

impl Buf {
    /// Device memory for `len` bytes that will answer title address `start`.
    pub(super) fn make(start: u64, len: u64) -> Result<Buf, String> {
        let heap = DeviceHeap::new_all_queues(device()?, len + KEEP_ALIGN)?;
        let (buffer, address, size) = heap.placement();
        if address == 0 || size < len + KEEP_ALIGN {
            return Err("a device heap without an address".into());
        }
        let lead = start.wrapping_sub(address) & (KEEP_ALIGN - 1);
        Ok(Buf { heap, buffer, address, lead })
    }

    /// Device address of the range's first byte.
    pub(super) fn first(&self) -> u64 {
        self.address + self.lead
    }

    /// Writes `bytes` at `off` in the range.
    pub(super) fn upload(&self, off: u64, bytes: &[u8]) -> Result<(), String> {
        self.heap.upload_on(device()?, Lane::Transfer, self.lead + off, bytes)
    }

    /// `len` staged bytes at `from`, to `off` in the range (`together.rs`).
    pub(super) fn put(&self, off: u64, from: u64, len: u64) -> victory_vulkan::scatter::Put<'_> {
        victory_vulkan::scatter::Put { heap: &self.heap, offset: self.lead + off, from, len }
    }

    /// Update disjoint changed bytes without a queue wait per counter.
    pub(super) fn upload_patches(&self, patches: &[(u64, Vec<u8>)]) -> Result<(), String> {
        self.heap.upload_patches(device()?, Lane::Transfer, self.lead, patches)
    }

    /// The first `len` bytes of the range, for a gathered read.
    pub(super) fn span(&self, len: u64) -> victory_vulkan::gather::Span<'_> {
        victory_vulkan::gather::Span { heap: &self.heap, offset: self.lead, len }
    }

    /// Reads `out.len()` bytes from `off` in the range.
    pub(super) fn read(&self, off: u64, out: &mut [u8]) -> Result<(), String> {
        self.heap.read_on(device()?, Lane::Transfer, self.lead + off, out)
    }
}

impl crate::remap::Unlist for Arc<Buf> {
    fn unlist(&self) -> bool {
        self.unlist_among(1)
    }

    fn owners(&self) -> (usize, usize) {
        (Arc::as_ptr(self) as usize, Arc::strong_count(self))
    }

    fn unlist_among(&self, retired: usize) -> bool {
        if Arc::strong_count(self) != retired {
            return false;
        }
        self.heap.unlist();
        true
    }
}

/// The stretches of `[start, start + len)` in the backing, in title order. `None`: some byte is not
/// physical pages (a texture's view, a heap): not ours to shadow.
pub(super) fn segments(start: u64, len: u64, runs: &dyn Fn(u64) -> Option<PhysRun>) -> Option<Vec<(PhysRun, u64, u64)>> {
    let end = start.checked_add(len)?;
    let (mut at, mut out) = (start, Vec::new());
    while at < end {
        let r = runs(at).filter(|r| r.fd >= 0 && r.va <= at && at < r.va + r.len)?;
        let n = (r.va + r.len).min(end) - at;
        out.push((r.clone(), at - start, n));
        at += n;
    }
    Some(out)
}

/// Runs `f` on the backing bytes `at..at+n` of `held`: read with `pread`, no mapping of ours (`phys::backing_io`;
/// `VICTORY_BACKING_IO=0` maps the memfd as before).
pub(super) fn with_bytes<R>(held: &Held, at: u64, n: u64, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
    crate::phys::backing_io::read_with(held.fd(), at, n, f)
}

/// Writes `bytes` at the backing offset `at` of `held` (`pwrite`).
pub(super) fn put_bytes(held: &Held, at: u64, bytes: &[u8]) -> Option<()> {
    crate::phys::backing_io::write(held.fd(), at, bytes).then_some(())
}

/// The backing bytes of one stretch.
pub(super) fn read_seg(s: &Seg) -> Option<Vec<u8>> {
    with_bytes(&s.held, s.at, s.len, |b| b.to_vec())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn run(va: u64, offset: u64, len: u64) -> PhysRun {
        PhysRun { va, offset, len, backing: 1, fd: 3, size: 1 << 30, keep: Arc::new(()) }
    }

    #[test]
    fn segments_follow_the_runs_and_stop_where_no_page_is() {
        let runs = vec![run(0x1000, 0, 0x3000), run(0x4000, 0x9000, 0x2000)];
        let find = |a: u64| runs.iter().find(|r| r.va <= a && a < r.va + r.len).cloned();
        let s = segments(0x2800, 0x2000, &find).unwrap();
        let shape: Vec<(u64, u64, u64)> = s.iter().map(|(r, off, n)| (r.offset + (0x2800 + off - r.va), *off, *n)).collect();
        assert_eq!(shape, vec![(0x1800, 0, 0x1800), (0x9000, 0x1800, 0x800)]);
        assert!(segments(0x5000, 0x2000, &find).is_none(), "past the last run");
        assert!(segments(0x800, 0x100, &find).is_none(), "before the first");
        assert!(segments(u64::MAX - 1, 8, &find).is_none());
    }

    #[test]
    fn bytes_go_through_a_mapping_of_the_memfd_not_the_title_address() {
        // SAFETY: a fresh memfd of our own.
        let fd = unsafe { libc::memfd_create(c"shadow-test".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0);
        // SAFETY: sizing our own memfd.
        assert_eq!(unsafe { libc::ftruncate(fd, 1 << 20) }, 0);
        let r = PhysRun { va: 0x7000_0000, offset: 0, len: 1 << 20, backing: 9, fd, size: 1 << 20, keep: Arc::new(()) };
        let held = Held::of(&r).unwrap();
        let s = Seg { off: 0, len: 6, backing: 9, at: 0x1ffd, held };
        put_bytes(&s.held, s.at, &[1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(read_seg(&s).unwrap(), vec![1, 2, 3, 4, 5, 6]);
        // The write crossed a page edge and is visible at the next offsets of another stretch.
        let t = Seg { off: 0, len: 2, backing: 9, at: 0x2000, held: s.held.clone() };
        assert_eq!(read_seg(&t).unwrap(), vec![4, 5]);
        // SAFETY: our own descriptor.
        unsafe { libc::close(fd) };
    }
}
