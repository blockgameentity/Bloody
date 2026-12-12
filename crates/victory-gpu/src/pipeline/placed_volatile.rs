//! Small placed textures the title's CPU rewrites in place, every frame, with no
//! call that says so.
//!
//! A placed texture's image is made once from title memory and kept by address
//! (`textures::PLACED_SLOTS`); only a remap marks it stale (`target::memory_changed`).
//! The title's CPU occlusion buffer (`depth_pyramid:CS_InitDepthPyramidWithCpuOcclusion*`
//! root 0 slot 1: R32_FLOAT 128x72, 7 mips, ~49 KiB) is rasterised by the CPU each
//! frame into the same memory, so its image stayed the frame it was first made from:
//! the depth pyramid was seeded with stale occluders and the batch culling dropped
//! the large geometry behind them (G-buffer faces missing, edges and props kept).
//!
//! Here a CPU-written placed texture of at most `VICTORY_PLACED_VOLATILE_KIB`
//! (default 256, `0` = off) is hashed at most once a frame on a cache hit; a hash
//! unlike the one its image was made from makes the hit stale, and the image is
//! made again from the memory as it is now. Textures the GPU writes are never
//! checked (their memory is not what they show).

use std::collections::HashMap;
use std::sync::OnceLock;

use parking_lot::Mutex;

use crate::resource::ResourceDesc;

/// Placed textures made again because the CPU rewrote them.
static REMADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `addr -> (hash of the bytes the image was made from, frame last checked)`.
static SEEN: Mutex<Option<HashMap<u64, (u64, u64)>>> = Mutex::new(None);

/// The largest texture checked, in bytes (`0` = off).
fn limit() -> u64 {
    static KIB: OnceLock<u64> = OnceLock::new();
    1024 * *KIB.get_or_init(|| {
        std::env::var("VICTORY_PLACED_VOLATILE_KIB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256)
    })
}

/// The bytes to hash for a placed texture at `addr`, when it is one this module checks.
fn span(addr: u64, desc: &ResourceDesc) -> Option<&'static [u8]> {
    if desc.gpu_writable() {
        return None;
    }
    let len = crate::resource::texture_layout(desc)?.size;
    if len == 0 || len > limit() {
        return None;
    }
    // Only bytes that are mapped now: a texture whose memory went away is the
    // remap path's business.
    if crate::resource::readable_end(addr)? < addr.checked_add(len)? {
        return None;
    }
    // SAFETY: `readable_end` says `addr..addr + len` is mapped and readable.
    Some(unsafe { std::slice::from_raw_parts(addr as *const u8, len as usize) })
}

/// Whether a placed texture is one this module checks once a frame (so a cache
/// that skips its stamp must not skip that check).
pub(crate) fn checked(addr: u64, desc: &ResourceDesc) -> bool {
    !desc.gpu_writable() && crate::resource::texture_layout(desc).is_some_and(|l| l.size != 0 && l.size <= limit()) && addr != 0
}

fn hash(bytes: &[u8]) -> u64 {
    xxhash_rust::xxh3::xxh3_64(bytes)
}

/// Notes the bytes an image for the placed texture at `addr` was just made from.
pub(super) fn made(addr: u64, desc: &ResourceDesc) {
    let Some(bytes) = span(addr, desc) else { return };
    let h = hash(bytes);
    SEEN.lock().get_or_insert_with(HashMap::new).insert(addr, (h, crate::frame::current()));
}

/// Whether the CPU rewrote the placed texture at `addr` since its image was made.
/// Checked at most once a frame per texture.
pub(super) fn rewritten(addr: u64, desc: &ResourceDesc) -> bool {
    let frame = crate::frame::current();
    {
        let mut seen = SEEN.lock();
        match seen.as_mut().and_then(|s| s.get_mut(&addr)) {
            None => return false,
            Some((_, checked)) if *checked == frame => return false,
            Some((_, checked)) => *checked = frame,
        }
    }
    let Some(bytes) = span(addr, desc) else { return false };
    let now = hash(bytes);
    let mut seen = SEEN.lock();
    let Some((then, _)) = seen.as_mut().and_then(|s| s.get_mut(&addr)) else { return false };
    if *then == now {
        return false;
    }
    *then = now;
    let n = REMADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        tracing::info!(remade = n, addr = format_args!("{addr:#x}"), "a placed texture the CPU rewrote is made again from its memory");
    }
    true
}

/// Forgets `addr` (its image was retired for another reason).
pub(super) fn forget(addr: u64) {
    if let Some(seen) = SEEN.lock().as_mut() {
        seen.remove(&addr);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_bytes_hash_alike_and_a_rewrite_does_not() {
        let a = vec![0u8; 4096];
        let mut b = a.clone();
        assert_eq!(hash(&a), hash(&b));
        b[4000] = 1;
        assert_ne!(hash(&a), hash(&b));
    }
}
