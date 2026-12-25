//! Many small ranges of device heaps read back with one submission, over and over, without allocating.
//!
//! [`crate::device_heap::DeviceHeap::read_on`] makes a staging allocation, a command pool and a fence for each call and frees
//! them after it. Done 230 times a second (the small shadows' refresh: 58 shadows, four times a second) that kept the
//! driver's locks and the address-space lock busy: `vkQueueSubmit` on the title's queue went from 44 us to 115 us a call
//! (w278 against w282, 2026-12-25). A [`Gather`] keeps its buffer, pool and fence.

use ash::vk;

use crate::device::Device;
use crate::device_heap::DeviceHeap;
use crate::staging::memory::HostBuffer;

/// `len` bytes at `offset` of `heap`.
pub struct Span<'a> {
    pub heap: &'a DeviceHeap,
    pub offset: u64,
    pub len: u64,
}

struct Kept {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    staging: HostBuffer,
}

/// The kept objects; made at the first read, on the transfer queue.
#[derive(Default)]
pub struct Gather {
    kept: Option<Kept>,
}

/// Where each length starts in the staging buffer (4-byte aligned) and the whole size.
fn pack(lens: impl Iterator<Item = u64>) -> (Vec<u64>, u64) {
    let mut at = 0u64;
    let starts = lens
        .map(|len| {
            let here = at;
            at += len.next_multiple_of(4);
            here
        })
        .collect();
    (starts, at)
}

impl Gather {
    /// The bytes of every span, in order. Waits for the copy.
    pub fn read(&mut self, device: &Device, spans: &[Span<'_>]) -> Result<Vec<Vec<u8>>, String> {
        let (starts, total) = pack(spans.iter().map(|s| s.len));
        if total == 0 {
            return Ok(vec![Vec::new(); spans.len()]);
        }
        let mut buffers = Vec::with_capacity(spans.len());
        for s in spans {
            let (buffer, _, size) = s.heap.placement();
            if buffer == 0 || s.offset.checked_add(s.len).is_none_or(|end| end > size) {
                return Err("a span outside its device heap".into());
            }
            buffers.push(<vk::Buffer as vk::Handle>::from_raw(buffer));
        }
        let mut kept = match self.kept.take() {
            Some(k) if k.staging.size() >= total => k,
            old => {
                if let Some(k) = old {
                    destroy(device, k);
                }
                make(device, total.next_power_of_two().max(64 << 10))?
            }
        };
        match run(device, &mut kept, spans, &buffers, &starts) {
            Ok(out) => {
                self.kept = Some(kept);
                Ok(out)
            }
            Err((why, true)) => {
                destroy(device, kept);
                Err(why)
            }
            // The copy may still run: its objects leak rather than die under it.
            Err((why, false)) => {
                std::mem::forget(kept);
                Err(why)
            }
        }
    }
}

fn make(device: &Device, bytes: u64) -> Result<Kept, String> {
    let d = device.device();
    let info = vk::CommandPoolCreateInfo::default().queue_family_index(device.transfer_family()).flags(vk::CommandPoolCreateFlags::TRANSIENT);
    let mut staging = HostBuffer::new(device, bytes)?;
    // SAFETY: fresh objects of this device, destroyed in `destroy` once no submission uses them.
    unsafe {
        let made = d.create_command_pool(&info, None).and_then(|pool| {
            let alloc = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
            d.allocate_command_buffers(&alloc)
                .and_then(|cbs| d.create_fence(&vk::FenceCreateInfo::default(), None).map(|fence| (pool, cbs[0], fence)))
                .inspect_err(|_| d.destroy_command_pool(pool, None))
        });
        match made {
            Ok((pool, cb, fence)) => Ok(Kept { pool, cb, fence, staging }),
            Err(e) => {
                staging.destroy_in_place(d);
                Err(e.to_string())
            }
        }
    }
}

fn destroy(device: &Device, mut k: Kept) {
    let d = device.device();
    // SAFETY: the caller saw every submission of these objects complete (or never made one).
    unsafe {
        d.destroy_fence(k.fence, None);
        d.destroy_command_pool(k.pool, None);
        k.staging.destroy_in_place(d);
    }
}

/// The error says whether the objects are idle (`true`: nothing was submitted).
fn run(device: &Device, k: &mut Kept, spans: &[Span<'_>], buffers: &[vk::Buffer], starts: &[u64]) -> Result<Vec<Vec<u8>>, (String, bool)> {
    let d = device.device();
    let idle = |e: vk::Result| (e.to_string(), true);
    let all = vk::PipelineStageFlags::ALL_COMMANDS;
    let before = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
    let after = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
    // SAFETY: the last submission of `k` was waited for; the heaps live through the call (`spans` borrows them); the queue is
    // used under its lock.
    unsafe {
        d.reset_command_pool(k.pool, vk::CommandPoolResetFlags::empty()).map_err(idle)?;
        d.reset_fences(&[k.fence]).map_err(idle)?;
        d.begin_command_buffer(k.cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(idle)?;
        d.cmd_pipeline_barrier(k.cb, all, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &before, &[], &[]);
        for ((s, &buffer), &at) in spans.iter().zip(buffers).zip(starts) {
            if s.len != 0 {
                d.cmd_copy_buffer(k.cb, buffer, k.staging.buffer(), &[vk::BufferCopy { src_offset: s.offset, dst_offset: at, size: s.len }]);
            }
        }
        d.cmd_pipeline_barrier(k.cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &after, &[], &[]);
        d.end_command_buffer(k.cb).map_err(idle)?;
        {
            let Some(_q) = device.try_transfer_access_for(std::time::Duration::from_secs(2)) else {
                return Err(("the transfer queue stayed locked".into(), true));
            };
            d.queue_submit(device.transfer_queue(), &[vk::SubmitInfo::default().command_buffers(&[k.cb])], k.fence).map_err(idle)?;
        }
        d.wait_for_fences(&[k.fence], true, 20_000_000_000).map_err(|e| (format!("gathered read: {e}"), false))?;
        let mut out = Vec::with_capacity(spans.len());
        for (s, &at) in spans.iter().zip(starts) {
            let bytes = k.staging.bytes_mut(at, s.len).ok_or_else(|| ("staging buffer is not mapped".to_string(), true))?;
            out.push(bytes.to_vec());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_are_packed_without_overlap() {
        assert_eq!(pack([4, 52, 3, 0, 80].into_iter()), (vec![0, 4, 56, 60, 60], 140));
        assert_eq!(pack(std::iter::empty()), (vec![], 0));
    }

    /// Two heaps, unaligned offsets, a second read that reuses the objects and one that outgrows them. Skips without a device.
    #[test]
    fn gathered_bytes_are_the_heaps_bytes() {
        let Ok(Some(device)) = crate::device::create(c"gather_test", &[]) else {
            return;
        };
        let (Ok(a), Ok(b)) = (DeviceHeap::new_all_queues(&device, 256 << 10), DeviceHeap::new_all_queues(&device, 4 << 10)) else {
            return;
        };
        let data: Vec<u8> = (0..200_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 11) as u8).collect();
        a.upload(&device, 0, &data).unwrap();
        b.upload(&device, 0, &data[..4096]).unwrap();
        let mut g = Gather::default();
        for big in [80u64, 100, 150_000] {
            let got = g
                .read(&device, &[Span { heap: &a, offset: 20, len: big }, Span { heap: &b, offset: 1000, len: 52 }, Span { heap: &a, offset: 4, len: 4 }])
                .unwrap();
            assert!(got[0] == data[20..20 + big as usize]);
            assert_eq!(got[1], data[1000..1052]);
            assert_eq!(got[2], data[4..8]);
        }
        assert!(g.read(&device, &[Span { heap: &b, offset: 4 << 20, len: 4 }]).is_err());
        destroy(&device, g.kept.take().unwrap());
    }
}
