//! Bytes of many device heaps written with one submission from one kept staging buffer: the way there of what
//! [`crate::gather`] is the way back.
//!
//! [`crate::device_heap::DeviceHeap::upload_on`] allocates, maps and frees a staging buffer, a command pool and a fence for each call, submits on the
//! transfer queue (first in, first out with every texture upload) and waits. A [`Scatter`] keeps its objects, and goes to the tile copy queue
//! (`device/tile_queue.rs`) where the device has one, else to the transfer queue (the primary one where there is none).

use std::time::Duration;

use ash::vk;

use crate::device::Device;
use crate::device_heap::DeviceHeap;
use crate::staging::memory::HostBuffer;

const LOCK_WAIT: Duration = Duration::from_secs(2);
const FENCE_WAIT_NS: u64 = 20_000_000_000;

/// `len` staged bytes at `from`, to `offset` of `heap` (made with [`DeviceHeap::new_all_queues`]).
pub struct Put<'a> {
    pub heap: &'a DeviceHeap,
    pub offset: u64,
    pub from: u64,
    pub len: u64,
}

pub struct Scatter {
    raw: crate::device::DeviceTable,
    staging: HostBuffer,
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    /// A submission did not end in time: its objects leak rather than die under it.
    stuck: bool,
}

fn checked(puts: &[Put<'_>], staged: u64) -> Result<Vec<(vk::Buffer, vk::BufferCopy)>, String> {
    let inside = |at: u64, len: u64, size: u64| at.checked_add(len).is_some_and(|end| end <= size);
    puts.iter()
        .filter(|p| p.len > 0)
        .map(|p| {
            let (buffer, _, size) = p.heap.placement();
            if buffer == 0 || !inside(p.offset, p.len, size) || !inside(p.from, p.len, staged) {
                return Err("a copy outside its device heap or the staging buffer".to_string());
            }
            Ok((<vk::Buffer as vk::Handle>::from_raw(buffer), vk::BufferCopy { src_offset: p.from, dst_offset: p.offset, size: p.len }))
        })
        .collect()
}

impl Scatter {
    #[track_caller]
    pub fn new(device: &Device, bytes: u64) -> Result<Scatter, String> {
        let d = device.device();
        let mut staging = HostBuffer::new(device, bytes)?;
        // The tile copy queue is one of the transfer family's.
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(device.transfer_family()).flags(vk::CommandPoolCreateFlags::TRANSIENT);
        // SAFETY: fresh objects of this device, destroyed in `Drop` once no submission uses them.
        unsafe {
            let made = d.create_command_pool(&info, None).and_then(|pool| {
                let alloc = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
                d.allocate_command_buffers(&alloc)
                    .and_then(|cbs| d.create_fence(&vk::FenceCreateInfo::default(), None).map(|fence| (pool, cbs[0], fence)))
                    .inspect_err(|_| d.destroy_command_pool(pool, None))
            });
            match made {
                Ok((pool, cb, fence)) => Ok(Scatter { raw: crate::device::DeviceTable::of(d), staging, pool, cb, fence, stuck: false }),
                Err(e) => {
                    staging.destroy_in_place(d);
                    Err(e.to_string())
                }
            }
        }
    }

    pub fn size(&self) -> u64 {
        self.staging.size()
    }

    /// The staging bytes. `None`: a submission may still read them.
    pub fn bytes_mut(&mut self) -> Option<&mut [u8]> {
        if self.stuck {
            return None;
        }
        // SAFETY: every submission was waited for, and `&mut self` is the only way to the bytes.
        unsafe { self.staging.bytes_mut(0, self.staging.size()) }
    }

    /// Whether a submission did not end in time: of no use any more.
    pub fn stuck(&self) -> bool {
        self.stuck
    }

    /// One submission for all of `puts`; waits for it.
    pub fn send(&mut self, device: &Device, puts: &[Put<'_>]) -> Result<(), String> {
        if self.stuck {
            return Err("an earlier copy did not end".into());
        }
        let copies = checked(puts, self.size())?;
        if copies.is_empty() {
            return Ok(());
        }
        let d = device.device();
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        let full = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the last submission of these objects was waited for; `puts` borrows the heaps through the call; the queue is of the pool's family and used under
        // its lock.
        unsafe {
            d.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty()).map_err(|e| e.to_string())?;
            d.reset_fences(&[self.fence]).map_err(|e| e.to_string())?;
            d.begin_command_buffer(self.cb, &begin).map_err(|e| e.to_string())?;
            d.cmd_pipeline_barrier(self.cb, all, all, vk::DependencyFlags::empty(), &full, &[], &[]);
            for same in copies.chunk_by(|a, b| a.0 == b.0) {
                let regions: Vec<vk::BufferCopy> = same.iter().map(|c| c.1).collect();
                d.cmd_copy_buffer(self.cb, self.staging.buffer(), same[0].0, &regions);
            }
            d.cmd_pipeline_barrier(self.cb, all, all, vk::DependencyFlags::empty(), &full, &[], &[]);
            d.end_command_buffer(self.cb).map_err(|e| e.to_string())?;
            {
                let (queue, lock) = match device.tile_copy_lane() {
                    Some((_, queue, lock)) => (queue, lock.try_lock_for(LOCK_WAIT)),
                    None => (device.transfer_queue(), device.try_transfer_access_for(LOCK_WAIT)),
                };
                let Some(_q) = lock else { return Err("the copy queue stayed locked".into()) };
                d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[self.cb])], self.fence).map_err(|e| e.to_string())?;
            }
            d.wait_for_fences(&[self.fence], true, FENCE_WAIT_NS).map_err(|e| {
                self.stuck = true;
                format!("scattered copy: {e}")
            })
        }
    }
}

impl Drop for Scatter {
    fn drop(&mut self) {
        if self.stuck {
            return;
        }
        // SAFETY: every submission of these objects was waited for.
        unsafe {
            self.raw.destroy_fence(self.fence, None);
            self.raw.destroy_command_pool(self.pool, None);
            self.staging.destroy_in_place(&self.raw);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two heaps, unaligned offsets, several stretches of one heap, and the objects used twice. Skips without a device.
    #[test]
    fn scattered_bytes_arrive_where_they_belong() {
        let Ok(Some(device)) = crate::device::create(c"scatter_test", &[]) else {
            return;
        };
        let (Ok(a), Ok(b)) = (DeviceHeap::new_all_queues(&device, 256 << 10), DeviceHeap::new_all_queues(&device, 8 << 10)) else {
            return;
        };
        let mut s = Scatter::new(&device, 128 << 10).unwrap();
        for round in 0..2u64 {
            let data: Vec<u8> = (0..100_000u64).map(|i| ((i + round).wrapping_mul(2_654_435_761) >> 11) as u8).collect();
            s.bytes_mut().unwrap()[..data.len()].copy_from_slice(&data);
            let put = |heap, offset, from, len| Put { heap, offset, from, len };
            s.send(&device, &[put(&a, 13, 0, 70_001), put(&a, 90_000, 70_016, 9_000), put(&b, 100, 80_000, 5_003), put(&b, 0, 0, 0)]).unwrap();
            for (heap, at, from, len) in [(&a, 13, 0usize, 70_001usize), (&a, 90_000, 70_016, 9_000), (&b, 100, 80_000, 5_003)] {
                let mut back = vec![0u8; len];
                heap.read(&device, at, &mut back).unwrap();
                assert!(back == data[from..from + len]);
            }
        }
        assert!(s.send(&device, &[Put { heap: &b, offset: 1 << 20, from: 0, len: 4 }]).is_err());
        assert!(s.send(&device, &[Put { heap: &a, offset: 0, from: s.size(), len: 4 }]).is_err() && !s.stuck());
    }
}
