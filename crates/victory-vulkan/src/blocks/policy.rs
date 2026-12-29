//! How big the next image block is and which block an image goes in.
//!
//! A block goes back to the driver only when its last image does, so what a pool holds and no image
//! uses is the free space of its blocks: 0.22-0.66 GiB of 5.5-6 GiB in w314..w325 (2026-12-26), where
//! all 24 blocks of a run were still held at its end. A smaller block empties sooner and the newest,
//! part-filled one costs less. The first gigabytes stay in [`BLOCK`]s, which are never given back in
//! practice, so the number of `VkDeviceMemory` objects stays near what it was.
//!
//! `blocks::replay_tests` replays a make/free sequence with the counts of w323 over these rules.

use std::sync::OnceLock;

use super::{BLOCK, Block, DEDICATED_ABOVE, Key, Request, slab};

const MIB: u64 = 1 << 20;

/// Which of the blocks with room is tried first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    /// The one whose largest hole is smallest (PLAN §10).
    Tightest,
    /// The one made first: the newest blocks are left to run empty.
    Oldest,
}

impl Order {
    /// The block with the smallest rank is tried first.
    pub(super) fn rank(self, key: Key, block: &Block) -> (u64, Key) {
        match self {
            Order::Tightest => (block.allocation.largest_free(), key),
            Order::Oldest => (0, key),
        }
    }
}

/// The rules of one pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Policy {
    /// Bytes of a block once a memory type's blocks reserve [`Policy::after`] bytes.
    pub small: u64,
    pub after: u64,
    pub order: Order,
    /// Small images share 64 KiB classes ([`slab`]).
    pub slabs: bool,
    /// Medium images in `[64 KiB, 512 KiB)` also use exact-aligned slabs (`VICTORY_IMAGE_SLABS_MEDIUM=1`).
    pub medium_slabs: bool,
    /// `VICTORY_VRAM_COMPACT_4K=1`: compact zero-tail small slabs, extended `[512, 1024) KiB`
    /// 2-slot slabs, oldest-first block packing, and earlier transition to 64 MiB blocks.
    pub compact_4k: bool,
}

impl Policy {
    /// One block size, tightest hole first: what every run did until 2026-12-26.
    #[cfg(test)]
    pub const OLD: Policy = Policy { small: BLOCK, after: 0, order: Order::Tightest, slabs: false, medium_slabs: false, compact_4k: false };
    pub const DEFAULT: Policy = Policy { small: 64 * MIB, after: 4096 * MIB, order: Order::Tightest, slabs: false, medium_slabs: false, compact_4k: false };

    /// Bytes of the next block of a memory type whose blocks reserve `reserved` bytes, for an image
    /// of `want`.
    pub fn block_size(&self, reserved: u64, want: u64) -> u64 {
        let size = if reserved >= self.after { self.small } else { BLOCK };
        size.max(want)
    }

    /// The slot `request` takes in a slab, `None` when it gets a range of the block.
    pub fn slot(&self, request: &Request) -> Option<u64> {
        if self.slabs { slab::slot_size_for(request, self.medium_slabs, self.compact_4k) } else { None }
    }

    /// What is asked of a block for `request`: a slab, or the image itself.
    pub fn ask(&self, request: &Request) -> Request {
        self.slot(request).map_or(*request, |slot| slab::request_for_slot_mode(request, slot, self.compact_4k))
    }

    /// [`Policy::slabs`] is on unless `VICTORY_IMAGE_SLABS=0`. The images then need about half the bytes and would
    /// never leave the large first blocks, so small ones start at 1 GiB unless `_SMALL_AFTER_MIB` says otherwise.
    pub fn with_slabs(self, value: Option<&str>) -> Policy {
        if value.is_some_and(|v| v.trim() == "0") {
            return self;
        }
        let after = if self.after == Policy::DEFAULT.after { 1024 * MIB } else { self.after };
        Policy { slabs: true, after, ..self }
    }

    /// Medium-image slabs (`VICTORY_IMAGE_SLABS_MEDIUM` / `VICTORY_VRAM_TRIM`, default ON since
    /// `r200-w1-rt-clean`: -46.5% image_block rounding; `=0|off|false` disables).
    pub fn with_medium_slabs(self, medium: Option<&str>, trim: Option<&str>) -> Policy {
        if !self.slabs {
            return Policy { medium_slabs: false, ..self };
        }
        let on = match medium.map(str::trim) {
            Some("1" | "on" | "true") => true,
            Some("0" | "off" | "false") => false,
            _ => !trim.is_some_and(|v| matches!(v.trim(), "0" | "off" | "false")),
        };
        Policy { medium_slabs: on, ..self }
    }

    /// Applies `VICTORY_VRAM_COMPACT_4K` (default OFF; accepts `1|on|true`): shrinks small slabs
    /// to zero-tail `192..960 KiB` spans, extends exact slabs to `[512, 1024) KiB`, packs older
    /// blocks first so newer tail blocks drain cleanly, and starts 64 MiB blocks at 512 MiB.
    pub fn with_compact_4k(self, value: Option<&str>) -> Policy {
        if !self.slabs || !crate::vram_ledger::parse_compact_4k(value) {
            return self;
        }
        let after = self.after.min(512 * MIB);
        Policy {
            medium_slabs: true,
            compact_4k: true,
            order: Order::Oldest,
            after,
            ..self
        }
    }

    /// `VICTORY_IMAGE_BLOCK_SMALL_MIB` (`0` = one size, 256 MiB), `_SMALL_AFTER_MIB`, `_ORDER`.
    /// A block smaller than the largest image that shares one would only ever hold that image.
    pub fn parse(small: Option<&str>, after: Option<&str>, order: Option<&str>) -> Policy {
        let mib = |v: Option<&str>| v.and_then(|v| v.trim().parse::<u64>().ok());
        let mut policy = Policy::DEFAULT;
        match mib(small) {
            Some(0) => policy.small = BLOCK,
            Some(n) => policy.small = n.saturating_mul(MIB).clamp(DEDICATED_ABOVE, BLOCK),
            None => {}
        }
        if let Some(n) = mib(after) {
            policy.after = n.saturating_mul(MIB);
        }
        match order.map(str::trim) {
            Some("oldest") => policy.order = Order::Oldest,
            Some("tightest") => policy.order = Order::Tightest,
            _ => {}
        }
        policy
    }
}

/// The rules of this process.
pub(crate) fn current() -> Policy {
    static POLICY: OnceLock<Policy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let var = |name: &str| std::env::var(name).ok();
        let policy = Policy::parse(
            var("VICTORY_IMAGE_BLOCK_SMALL_MIB").as_deref(),
            var("VICTORY_IMAGE_BLOCK_SMALL_AFTER_MIB").as_deref(),
            var("VICTORY_IMAGE_BLOCK_ORDER").as_deref(),
        )
        .with_slabs(var("VICTORY_IMAGE_SLABS").as_deref())
        .with_medium_slabs(
            var("VICTORY_IMAGE_SLABS_MEDIUM").as_deref(),
            var("VICTORY_VRAM_TRIM").as_deref(),
        )
        .with_compact_4k(var("VICTORY_VRAM_COMPACT_4K").as_deref());
        tracing::info!(?policy, "image blocks (VICTORY_IMAGE_BLOCK_SMALL_MIB=0: every block is 256 MiB)");
        policy
    })
}
