//! VRAM ledger by class (`docs/design/memfoot.md`): what the live images cost,
//! split into read-only textures made from title memory (the bytes the title
//! also holds in host RAM: duplicated) and every other image (render targets,
//! UAV textures, depth: not duplicated, not evictable). Published as
//! `footprint.*` counters at every dump, so a world load's VRAM needs no
//! guesswork.

use std::sync::{Arc, Once};

use rustc_hash::FxHashMap;

use super::{DESCRIPTIONS, TARGETS, UPLOADED};

/// One target entry collected from `TARGETS` before deduplicating aliases.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sample {
    pub image_key: u64,
    pub vram_bytes: u64,
    /// Driver `VkMemoryRequirements::size` for dedicated images (0 when `in_block`).
    pub alloc_bytes: u64,
    pub uploaded: bool,
    pub writable: bool,
    pub gpu_written: bool,
    pub in_block: bool,
    pub o14_eligible: bool,
    /// Not bound, stamped or drawn to for [`IDLE_FRAMES`].
    pub idle: bool,
}

#[derive(Default, Clone, Copy, Debug)]
struct UniqueImage {
    vram_bytes: u64,
    alloc_bytes: u64,
    uploaded: bool,
    writable: bool,
    gpu_written: bool,
    in_block: bool,
    o14_eligible: bool,
    idle: bool,
}

/// Byte totals of one pass over the live unique `VkImage`s.
#[derive(Default, Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) struct Ledger {
    pub textures_n: u64,
    pub textures_bytes: u64,
    pub writable_n: u64,
    pub writable_bytes: u64,
    pub other_n: u64,
    pub other_bytes: u64,
    /// Bytes of images of at least 16 MiB each (render-target-sized), any class.
    pub big_bytes: u64,
    /// Uploaded read-only textures the O14 clamp would have halved (>= 1024, >= 3 mips): what
    /// full resolution costs. With the clamp on (`VICTORY_MIP_CLAMP=1`) these hold a quarter of that.
    pub o14_eligible_n: u64,
    pub o14_eligible_bytes: u64,
    /// Duplicate `Target` keys that aliased an already-counted `VkImage`.
    pub aliases_deduped_n: u64,
    /// Unique images actually written through a storage bind (`hazard::gpu_written`).
    pub gpu_written_n: u64,
    pub gpu_written_bytes: u64,
    /// Unique images flagged `desc.gpu_writable()` that were also uploaded from title memory.
    pub writable_uploaded_n: u64,
    pub writable_uploaded_bytes: u64,
    /// Unique images backed by shared 256 MiB blocks (`Memory::Block`).
    pub block_n: u64,
    pub block_bytes: u64,
    /// Unique images backed by dedicated `vkAllocateMemory` (`Memory::Dedicated`).
    pub dedicated_n: u64,
    pub dedicated_bytes: u64,
    /// Driver `VkMemoryRequirements::size` summed over unique dedicated images.
    pub dedicated_alloc_bytes: u64,
    /// Dedicated images idle under every key for [`IDLE_FRAMES`] (diagnostic only).
    pub dedicated_idle_n: u64,
    pub dedicated_idle_bytes: u64,
    /// Dedicated images >= 64 MiB (forced dedicated by `DEDICATED_ABOVE`).
    pub dedicated_big_bytes: u64,
    /// Writable images idle under every key. Only a bind, stamp or draw is seen: a view stamped once and
    /// sampled through the heap since looks idle too, and the image may hold the only copy of its texels.
    /// A figure to look into, not bytes that may be freed.
    pub writable_idle_n: u64,
    pub writable_idle_bytes: u64,
}

const BIG: u64 = 16 << 20;
const DEDICATED_BIG: u64 = 64 << 20;
const IDLE_FRAMES: u64 = 600;

/// Adds one unique image: `uploaded` (made from title memory), `writable` (the GPU
/// may write it per `ResourceDesc`), its estimated VRAM bytes.
pub(crate) fn add(l: &mut Ledger, uploaded: bool, writable: bool, bytes: u64) {
    if writable {
        l.writable_n += 1;
        l.writable_bytes += bytes;
    } else if uploaded {
        l.textures_n += 1;
        l.textures_bytes += bytes;
    } else {
        l.other_n += 1;
        l.other_bytes += bytes;
    }
    if bytes >= BIG {
        l.big_bytes += bytes;
    }
}

/// Folds target entries by unique `VkImage` handle (`image_key`) so aliased
/// resources sharing a single image are counted exactly once.
pub(crate) fn summarize(samples: impl IntoIterator<Item = Sample>) -> Ledger {
    use std::collections::hash_map::Entry;
    let mut unique: FxHashMap<u64, UniqueImage> = FxHashMap::default();
    let mut aliases_deduped_n = 0u64;
    for s in samples {
        match unique.entry(s.image_key) {
            Entry::Vacant(slot) => {
                slot.insert(UniqueImage {
                    vram_bytes: s.vram_bytes,
                    alloc_bytes: s.alloc_bytes,
                    uploaded: s.uploaded,
                    writable: s.writable,
                    gpu_written: s.gpu_written,
                    in_block: s.in_block,
                    o14_eligible: s.o14_eligible,
                    idle: s.idle,
                });
            }
            Entry::Occupied(mut slot) => {
                aliases_deduped_n += 1;
                let u = slot.get_mut();
                u.vram_bytes = u.vram_bytes.max(s.vram_bytes);
                u.alloc_bytes = u.alloc_bytes.max(s.alloc_bytes);
                u.uploaded |= s.uploaded;
                u.writable |= s.writable;
                u.gpu_written |= s.gpu_written;
                u.in_block |= s.in_block;
                u.o14_eligible |= s.o14_eligible;
                u.idle &= s.idle;
            }
        }
    }
    let mut l = Ledger {
        aliases_deduped_n,
        ..Ledger::default()
    };
    for u in unique.into_values() {
        add(&mut l, u.uploaded, u.writable, u.vram_bytes);
        if u.uploaded && !u.writable && u.o14_eligible {
            l.o14_eligible_n += 1;
            l.o14_eligible_bytes += u.vram_bytes;
        }
        if u.gpu_written {
            l.gpu_written_n += 1;
            l.gpu_written_bytes += u.vram_bytes;
        }
        if u.writable && u.idle {
            l.writable_idle_n += 1;
            l.writable_idle_bytes += u.vram_bytes;
        }
        if u.writable && u.uploaded {
            l.writable_uploaded_n += 1;
            l.writable_uploaded_bytes += u.vram_bytes;
        }
        if u.in_block {
            l.block_n += 1;
            l.block_bytes += u.vram_bytes;
        } else {
            l.dedicated_n += 1;
            l.dedicated_bytes += u.vram_bytes;
            let alloc = u.alloc_bytes.max(u.vram_bytes);
            l.dedicated_alloc_bytes += alloc;
            if u.idle {
                l.dedicated_idle_n += 1;
                l.dedicated_idle_bytes += alloc;
            }
            if alloc >= DEDICATED_BIG {
                l.dedicated_big_bytes += alloc;
            }
        }
    }
    l
}

fn scan() -> Ledger {
    let mut entries = Vec::new();
    let now = crate::frame::current();
    TARGETS.for_each(|key, t| {
        let raw = t.image.raw();
        let image_key = if raw != 0 {
            raw
        } else {
            Arc::as_ptr(&t._tracked) as usize as u64
        };
        let last = t.last_used_frame.load(std::sync::atomic::Ordering::Relaxed);
        let idle = now.saturating_sub(last) >= IDLE_FRAMES;
        let in_block = t.image.memory().is_block();
        let alloc_bytes = if in_block { 0 } else { t.image.allocated_bytes() };
        entries.push((key, image_key, t.vram_bytes, alloc_bytes, in_block, idle));
    });
    if entries.is_empty() {
        return Ledger::default();
    }
    let samples = entries.into_iter().map(|(key, image_key, vram_bytes, alloc_bytes, in_block, idle)| {
        let uploaded = UPLOADED.contains(key);
        let desc = DESCRIPTIONS.get(key);
        let writable = desc.is_some_and(|d| d.gpu_writable());
        let gpu_written = crate::hazard::gpu_written(key);
        let o14_eligible = uploaded && !writable && desc.is_some_and(|d| d.mip_clamp_eligible());
        Sample {
            image_key,
            vram_bytes,
            alloc_bytes,
            uploaded,
            writable,
            gpu_written,
            in_block,
            o14_eligible,
            idle,
        }
    });
    summarize(samples)
}

fn fields(out: &mut Vec<(String, u64)>) {
    let l = scan();
    super::feedback::fields(out);
    super::readonly_cap::fields(out);
    for (name, v) in [
        ("textures_n", l.textures_n),
        ("textures_bytes", l.textures_bytes),
        ("writable_n", l.writable_n),
        ("writable_bytes", l.writable_bytes),
        ("other_n", l.other_n),
        ("other_bytes", l.other_bytes),
        ("big_bytes", l.big_bytes),
        ("o14_eligible_n", l.o14_eligible_n),
        ("o14_eligible_bytes", l.o14_eligible_bytes),
        ("aliases_deduped_n", l.aliases_deduped_n),
        ("gpu_written_n", l.gpu_written_n),
        ("gpu_written_bytes", l.gpu_written_bytes),
        ("writable_uploaded_n", l.writable_uploaded_n),
        ("writable_uploaded_bytes", l.writable_uploaded_bytes),
        ("block_n", l.block_n),
        ("block_bytes", l.block_bytes),
        ("dedicated_n", l.dedicated_n),
        ("dedicated_bytes", l.dedicated_bytes),
        ("dedicated_alloc_bytes", l.dedicated_alloc_bytes),
        ("dedicated_overhead_bytes", l.dedicated_alloc_bytes.saturating_sub(l.dedicated_bytes)),
        ("dedicated_idle_n", l.dedicated_idle_n),
        ("dedicated_idle_bytes", l.dedicated_idle_bytes),
        ("dedicated_big_bytes", l.dedicated_big_bytes),
        ("writable_idle_n", l.writable_idle_n),
        ("writable_idle_bytes", l.writable_idle_bytes),
        ("evict_reopened_slots", super::residency::reopened_slots()),
    ] {
        out.push((format!("footprint.vram.{name}"), v));
    }
}

/// Registers the ledger with the counters dump (idempotent, cheap).
pub(crate) fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_are_exclusive_and_writable_wins() {
        let _serial = crate::test_serial::lock();
        let mut l = Ledger::default();
        add(&mut l, true, false, 100);
        add(&mut l, true, true, 40 << 20);
        add(&mut l, false, true, 7);
        add(&mut l, false, false, 3);
        assert_eq!((l.textures_n, l.textures_bytes), (1, 100));
        assert_eq!((l.writable_n, l.writable_bytes), (2, (40 << 20) + 7));
        assert_eq!((l.other_n, l.other_bytes), (1, 3));
        assert_eq!(l.big_bytes, 40 << 20);
    }

    #[test]
    fn summarize_dedups_aliased_images_and_tracks_written_and_backing() {
        let l = summarize([
            // Two aliases sharing VkImage 0x10 (16 MiB): read-only + writable -> counted once as writable.
            Sample {
                image_key: 0x10,
                vram_bytes: 16 << 20,
                alloc_bytes: 0,
                uploaded: true,
                writable: false,
                gpu_written: false,
                in_block: true,
                o14_eligible: true,
                idle: false,
            },
            Sample {
                image_key: 0x10,
                vram_bytes: 16 << 20,
                alloc_bytes: 0,
                uploaded: false,
                writable: true,
                gpu_written: false,
                in_block: true,
                o14_eligible: false,
                idle: false,
            },
            // Read-only texture written via storage bind (hazard::gpu_written = true) in a block.
            Sample {
                image_key: 0x20,
                vram_bytes: 4 << 20,
                alloc_bytes: 0,
                uploaded: true,
                writable: false,
                gpu_written: true,
                in_block: true,
                o14_eligible: true,
                idle: false,
            },
            // Two aliases sharing dedicated writable+uploaded image 0x30 (32 MiB texels, 40 MiB alloc).
            Sample {
                image_key: 0x30,
                vram_bytes: 32 << 20,
                alloc_bytes: 40 << 20,
                uploaded: true,
                writable: true,
                gpu_written: true,
                in_block: false,
                o14_eligible: false,
                idle: false,
            },
            Sample {
                image_key: 0x30,
                vram_bytes: 32 << 20,
                alloc_bytes: 40 << 20,
                uploaded: true,
                writable: true,
                gpu_written: false,
                in_block: false,
                o14_eligible: false,
                idle: false,
            },
            // Other (neither uploaded nor writable) dedicated image (72 MiB alloc, idle).
            Sample {
                image_key: 0x40,
                vram_bytes: 2 << 20,
                alloc_bytes: 72 << 20,
                uploaded: false,
                writable: false,
                gpu_written: false,
                in_block: false,
                o14_eligible: false,
                idle: true,
            },
        ]);
        assert_eq!(l.aliases_deduped_n, 2);
        assert_eq!((l.textures_n, l.textures_bytes), (1, 4 << 20));
        assert_eq!((l.writable_n, l.writable_bytes), (2, 48 << 20));
        assert_eq!((l.other_n, l.other_bytes), (1, 2 << 20));
        assert_eq!(l.big_bytes, 48 << 20);
        // O14 excludes 0x10 because its alias is writable.
        assert_eq!((l.o14_eligible_n, l.o14_eligible_bytes), (1, 4 << 20));
        assert_eq!((l.gpu_written_n, l.gpu_written_bytes), (2, 36 << 20));
        assert_eq!((l.writable_uploaded_n, l.writable_uploaded_bytes), (2, 48 << 20));
        assert_eq!((l.block_n, l.block_bytes), (2, 20 << 20));
        assert_eq!((l.dedicated_n, l.dedicated_bytes), (2, 34 << 20));
        assert_eq!(l.dedicated_alloc_bytes, 112 << 20);
        assert_eq!((l.dedicated_idle_n, l.dedicated_idle_bytes), (1, 72 << 20));
        assert_eq!(l.dedicated_big_bytes, 72 << 20);
    }

    #[test]
    fn a_writable_image_is_idle_only_when_every_key_of_it_is() {
        let sample = |image_key, writable: bool, idle| Sample {
            image_key,
            vram_bytes: 1 << 20,
            alloc_bytes: 1 << 20,
            uploaded: !writable,
            writable,
            gpu_written: false,
            in_block: false,
            o14_eligible: false,
            idle,
        };
        let l = summarize([
            sample(1, true, true),
            sample(2, true, true),
            sample(2, true, false),
            sample(3, true, false),
            sample(4, false, true),
        ]);
        assert_eq!((l.writable_n, l.writable_idle_n, l.writable_idle_bytes), (3, 1, 1 << 20));
    }
}
