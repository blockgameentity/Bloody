//! Which pipelines are mesh pipelines.

use super::*;

/// Fast non-cryptographic hasher for raw `u64` Vulkan handles (avoids SipHash).
#[derive(Clone, Copy, Default)]
pub(crate) struct U64BuildHasher;

#[derive(Default)]
pub(crate) struct U64Hasher(pub(super) u64);

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

#[inline(always)]
pub(crate) fn hash_u64(x: u64) -> u64 {
    let z = x.wrapping_mul(FX_K);
    z ^ (z >> 32)
}

impl std::hash::Hasher for U64Hasher {
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(FX_K);
        }
        self.0 = h;
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0 = hash_u64(self.0.rotate_left(5) ^ i);
    }

    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
}

impl std::hash::BuildHasher for U64BuildHasher {
    type Hasher = U64Hasher;

    #[inline(always)]
    fn build_hasher(&self) -> Self::Hasher {
        U64Hasher(0)
    }
}

pub(super) const MESH_SHARDS: usize = 16;

#[repr(align(64))]
pub(super) struct MeshShard {
    pub(super) count: std::sync::atomic::AtomicUsize,
    pub(super) set: parking_lot::RwLock<Option<std::collections::HashSet<u64, U64BuildHasher>>>,
}

impl MeshShard {
    pub(super) const fn new() -> Self {
        Self {
            count: std::sync::atomic::AtomicUsize::new(0),
            set: parking_lot::RwLock::new(None),
        }
    }

    pub(super) fn insert(&self, raw: u64) -> bool {
        let mut guard = self.set.write();
        let set = guard.get_or_insert_with(|| std::collections::HashSet::with_hasher(U64BuildHasher));
        if set.insert(raw) {
            self.count.fetch_add(1, std::sync::atomic::Ordering::Release);
            true
        } else {
            false
        }
    }

    pub(super) fn remove(&self, raw: u64) -> bool {
        if self.count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return false;
        }
        let mut guard = self.set.write();
        if let Some(set) = guard.as_mut()
            && set.remove(&raw)
        {
            self.count.fetch_sub(1, std::sync::atomic::Ordering::Release);
            true
        } else {
            false
        }
    }

    #[inline(always)]
    pub(super) fn contains(&self, raw: u64) -> bool {
        if self.count.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return false;
        }
        self.set
            .read()
            .as_ref()
            .is_some_and(|set| set.contains(&raw))
    }
}

/// Sharded registry of live graphics pipelines built with `VK_EXT_mesh_shader`.
static MESH_PIPELINES: [MeshShard; MESH_SHARDS] = [const { MeshShard::new() }; MESH_SHARDS];
static MESH_PIPELINE_TOTAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline(always)]
fn mesh_shard(raw: u64) -> &'static MeshShard {
    &MESH_PIPELINES[(hash_u64(raw) as usize) & (MESH_SHARDS - 1)]
}

pub(crate) fn register_mesh_pipeline(pipeline: vk::Pipeline) {
    use ash::vk::Handle;
    let raw = pipeline.as_raw();
    if raw == 0 {
        return;
    }
    if mesh_shard(raw).insert(raw) {
        MESH_PIPELINE_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

pub(crate) fn unregister_mesh_pipeline(pipeline: vk::Pipeline) {
    use ash::vk::Handle;
    let raw = pipeline.as_raw();
    if raw == 0 || MESH_PIPELINE_TOTAL.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    if mesh_shard(raw).remove(raw) {
        MESH_PIPELINE_TOTAL.fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
}

/// Whether `pipeline` was created with a `Stage::Mesh` (`VK_EXT_mesh_shader`).
#[inline(always)]
pub(crate) fn is_mesh_pipeline(pipeline: vk::Pipeline) -> bool {
    use ash::vk::Handle;
    let raw = pipeline.as_raw();
    if raw == 0 || MESH_PIPELINE_TOTAL.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    mesh_shard(raw).contains(raw)
}
