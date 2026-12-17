//! Query only fresh compactable BLASes. The timeline is already complete at
//! readback, so no additional GPU wait or mapped staging copy is necessary.
use super::{Arc, CommandBuffer, Device, Object, vk};
use std::sync::atomic::Ordering;

pub(super) struct Sizes {
    device: &'static Device,
    pool: vk::QueryPool,
    objects: Vec<Arc<Object>>,
}
impl Sizes {
    pub fn new(device: &'static Device, objects: Vec<Arc<Object>>) -> Option<Arc<Self>> {
        if objects.is_empty() {
            return None;
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
            .query_count(objects.len().try_into().ok()?);
        // SAFETY: the pool belongs to this queue's device, which supports AS.
        let pool = unsafe { device.device().create_query_pool(&info, None) }.ok()?;
        Some(Arc::new(Self { device, pool, objects }))
    }
    pub fn record(&self, cb: &CommandBuffer<'_>) {
        let handles: Vec<_> = self.objects.iter().map(|o| o.structure.handle).collect();
        // SAFETY: recorded immediately after the group's build barrier, once
        // per prepared submission. The flight owns both pool and structures.
        unsafe {
            cb.device()
                .cmd_reset_query_pool(cb.raw(), self.pool, 0, handles.len() as u32);
            self.device
                .accel()
                .unwrap()
                .cmd_write_acceleration_structures_properties(
                    cb.raw(),
                    &handles,
                    vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                    self.pool,
                    0,
                );
        }
    }
    pub fn retired(&self) {
        let mut bytes = vec![0u64; self.objects.len()];
        // SAFETY: the submitting graphics timeline has passed this batch.
        let result = unsafe {
            self.device
                .device()
                .get_query_pool_results(self.pool, 0, &mut bytes, vk::QueryResultFlags::TYPE_64)
        };
        if result.is_err() {
            return;
        }
        for (size, obj) in bytes.into_iter().zip(&self.objects) {
            if size > 0 && size <= obj.storage.size {
                obj.compacted.store(size, Ordering::Relaxed);
            }
        }
    }
}
impl Drop for Sizes {
    fn drop(&mut self) {
        // SAFETY: never submitted or the last submission has retired.
        unsafe {
            self.device.device().destroy_query_pool(self.pool, None);
        }
    }
}
