//! VRAM ledger by class (`docs/design/memfoot.md`): what the live images cost,
//! split into read-only textures made from title memory (the bytes the title
//! also holds in host RAM: duplicated) and every other image (render targets,
//! UAV textures, depth: not duplicated, not evictable). Published as
//! `footprint.*` counters at every dump, so a world load's VRAM needs no
//! guesswork.

use std::sync::Once;

use super::{DESCRIPTIONS, TARGETS, UPLOADED};

/// Byte totals of one pass over the live images.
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
}

const BIG: u64 = 16 << 20;

/// Adds one image: `uploaded` (made from title memory), `writable` (the GPU
/// may write it), its estimated VRAM bytes.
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

fn scan() -> Ledger {
    let mut l = Ledger::default();
    let mut entries = Vec::new();
    TARGETS.for_each(|key, t| entries.push((key, t.vram_bytes)));
    if entries.is_empty() {
        return l;
    }
    let uploaded = UPLOADED.lock();
    let descs = DESCRIPTIONS.lock();
    for (key, vram_bytes) in entries {
        let up = uploaded.as_ref().is_some_and(|u| u.contains(&key));
        let writable = descs
            .as_ref()
            .and_then(|d| d.get(&key))
            .is_some_and(|d| d.gpu_writable());
        add(&mut l, up, writable, vram_bytes);
        if up && !writable && descs.as_ref().and_then(|d| d.get(&key)).is_some_and(|d| d.mip_clamp_eligible()) {
            l.o14_eligible_n += 1;
            l.o14_eligible_bytes += vram_bytes;
        }
    }
    l
}

fn fields(out: &mut Vec<(String, u64)>) {
    let l = scan();
    super::feedback::fields(out);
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
}
