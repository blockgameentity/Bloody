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
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use ash::vk;

use super::{BLOCK, Block, DEDICATED_ABOVE, Key, Request, memory_types, slab};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
/// Threshold below which a discrete GPU is treated as small-VRAM (e.g. GTX 1060 6 GB).
const SMALL_DISCRETE_MAX_BYTES: u64 = 8 * GIB;
/// Minimum small block size under `VICTORY_MEM_SLIM_V3=1` (images larger than this get `size.max(want)`).
pub(crate) const SLIM_MIN_BLOCK: u64 = 16 * MIB;

/// Parses a boolean runtime switch (`1|on|true`, trimmed ASCII case-insensitive).
pub fn parse_mem_slim_v3(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    )
}

/// Process-wide cached `VICTORY_MEM_SLIM_V3` state (`0` = unset, `1` = off, `2` = on).
static MEM_SLIM_V3: AtomicU8 = AtomicU8::new(0);

/// Whether `VICTORY_MEM_SLIM_V3=1` is active for this process (default OFF).
///
/// Runtime-only (no shader cache key change), single relaxed atomic load after init.
#[inline]
pub fn mem_slim_v3() -> bool {
    match MEM_SLIM_V3.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_mem_slim_v3(),
    }
}

#[cold]
fn init_mem_slim_v3() -> bool {
    let on = parse_mem_slim_v3(std::env::var("VICTORY_MEM_SLIM_V3").ok().as_deref());
    MEM_SLIM_V3.store(if on { 2 } else { 1 }, Relaxed);
    if on {
        tracing::info!(
            "VICTORY_MEM_SLIM_V3=1 enabled: fine zero-tail slabs, auto-scaled blocks/staging, \
             prompt empty-block/overflow/dead-target reclaim"
        );
    }
    on
}

/// GPU memory tier used to auto-scale block and staging sizes under `VICTORY_MEM_SLIM_V3=1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuClass {
    /// Legacy defaults when `VICTORY_MEM_SLIM_V3` is off.
    Legacy,
    /// Discrete GPU with <= 8 GiB VRAM (e.g. GTX 1060 6 GB).
    SmallDiscrete,
    /// Unified memory APU (e.g. Steam Deck 16 GB shared LPDDR5).
    Uma,
    /// Discrete GPU with > 8 GiB VRAM (e.g. RTX 4090 24 GB).
    LargeDiscrete,
}

/// Block and staging sizing chosen for one adapter and switch state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BudgetProfile {
    pub class: GpuClass,
    pub vram_bytes: u64,
    pub initial_block_bytes: u64,
    pub small_block_bytes: u64,
    pub small_after_bytes: u64,
    pub staging_ring_mib: u64,
    pub staging_overflow_mib: u64,
}

impl BudgetProfile {
    /// Unchanged legacy defaults when `VICTORY_MEM_SLIM_V3` is off.
    pub const LEGACY: Self = Self {
        class: GpuClass::Legacy,
        vram_bytes: 0,
        initial_block_bytes: BLOCK,
        small_block_bytes: 64 * MIB,
        small_after_bytes: 1024 * MIB,
        staging_ring_mib: 128,
        staging_overflow_mib: 512,
    };

    /// Pure budget profile computation for CPU unit tests and runtime init.
    pub const fn for_gpu(uma: bool, vram_bytes: u64, slim_on: bool) -> Self {
        if !slim_on {
            return Self::LEGACY;
        }
        if uma {
            Self {
                class: GpuClass::Uma,
                vram_bytes,
                initial_block_bytes: 64 * MIB,
                small_block_bytes: 32 * MIB,
                small_after_bytes: 256 * MIB,
                staging_ring_mib: 32,
                staging_overflow_mib: 128,
            }
        } else if vram_bytes > 0 && vram_bytes <= SMALL_DISCRETE_MAX_BYTES {
            Self {
                class: GpuClass::SmallDiscrete,
                vram_bytes,
                initial_block_bytes: 64 * MIB,
                small_block_bytes: 16 * MIB,
                small_after_bytes: 128 * MIB,
                staging_ring_mib: 32,
                staging_overflow_mib: 128,
            }
        } else {
            Self {
                class: GpuClass::LargeDiscrete,
                vram_bytes,
                initial_block_bytes: 128 * MIB,
                small_block_bytes: 32 * MIB,
                small_after_bytes: 256 * MIB,
                staging_ring_mib: 64,
                staging_overflow_mib: 256,
            }
        }
    }

    /// Reads `DEVICE_LOCAL` heap size and UMA status from Vulkan memory properties.
    pub fn from_memory_properties(props: &vk::PhysicalDeviceMemoryProperties, slim_on: bool) -> Self {
        let types = &props.memory_types[..props.memory_type_count as usize];
        let vram_bytes = types
            .iter()
            .filter(|t| t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
            .map(|t| memory_types::heap_bytes(props, t.heap_index))
            .max()
            .unwrap_or(0);
        Self::for_gpu(memory_types::is_uma(props), vram_bytes, slim_on)
    }
}

static BUDGET_PROFILE: OnceLock<BudgetProfile> = OnceLock::new();

/// Records the adapter's memory profile once the Vulkan device is available.
pub fn configure_budget_profile(props: &vk::PhysicalDeviceMemoryProperties) -> BudgetProfile {
    let slim = mem_slim_v3();
    *BUDGET_PROFILE.get_or_init(|| {
        let p = BudgetProfile::from_memory_properties(props, slim);
        if slim {
            tracing::info!(
                class = ?p.class,
                vram_mib = p.vram_bytes >> 20,
                initial_block_mib = p.initial_block_bytes >> 20,
                small_block_mib = p.small_block_bytes >> 20,
                small_after_mib = p.small_after_bytes >> 20,
                staging_ring_mib = p.staging_ring_mib,
                staging_overflow_mib = p.staging_overflow_mib,
                "VICTORY_MEM_SLIM_V3: configured adapter budget profile"
            );
        }
        p
    })
}

/// Active budget profile (falls back to `LargeDiscrete` slim defaults before device init).
pub fn budget_profile(props: &vk::PhysicalDeviceMemoryProperties) -> BudgetProfile {
    if !mem_slim_v3() {
        return BudgetProfile::LEGACY;
    }
    configure_budget_profile(props)
}

fn active_profile_if_set() -> Option<BudgetProfile> {
    BUDGET_PROFILE.get().copied()
}

/// Which of the blocks with room is tried first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    /// The one whose largest hole is smallest (PLAN §10).
    Tightest,
    /// The one made first: the newest blocks are left to run empty.
    Oldest,
    /// The one with the fewest total free bytes left: fills nearly-full blocks so sparse ones drain.
    Fullest,
}

impl Order {
    /// The block with the smallest rank is tried first.
    pub(super) fn rank(self, key: Key, block: &Block) -> (u64, Key) {
        match self {
            Order::Tightest => (block.allocation.largest_free(), key),
            Order::Oldest => (0, key),
            Order::Fullest => (block.allocation.free_bytes(), key),
        }
    }
}

/// The rules of one pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Policy {
    /// Bytes of an initial block before a memory type reaches [`Policy::after`].
    pub initial: u64,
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
    /// `VICTORY_MEM_SLIM_V3=1`: 2 KiB small steps, halved medium steps, `[1024, 2048) KiB`
    /// exact 2-slot slabs, adapter-scaled initial/small blocks, and fuller-block packing.
    pub mem_slim_v3: bool,
}

impl Policy {
    /// One block size, tightest hole first: what every run did until 2026-12-26.
    #[cfg(test)]
    pub const OLD: Policy = Policy {
        initial: BLOCK,
        small: BLOCK,
        after: 0,
        order: Order::Tightest,
        slabs: false,
        medium_slabs: false,
        compact_4k: false,
        mem_slim_v3: false,
    };
    pub const DEFAULT: Policy = Policy {
        initial: BLOCK,
        small: 64 * MIB,
        after: 4096 * MIB,
        order: Order::Tightest,
        slabs: false,
        medium_slabs: false,
        compact_4k: false,
        mem_slim_v3: false,
    };

    /// Bytes of the next block of a memory type whose blocks reserve `reserved` bytes, for an image
    /// of `want`.
    pub fn block_size(&self, reserved: u64, want: u64) -> u64 {
        let size = if reserved >= self.after { self.small } else { self.initial };
        size.max(want)
    }

    /// The slot `request` takes in a slab, `None` when it gets a range of the block.
    pub fn slot(&self, request: &Request) -> Option<u64> {
        if self.slabs {
            slab::slot_size_v3(request, self.medium_slabs, self.compact_4k, self.mem_slim_v3)
        } else {
            None
        }
    }

    /// What is asked of a block for `request`: a slab, or the image itself.
    pub fn ask(&self, request: &Request) -> Request {
        self.slot(request)
            .map_or(*request, |slot| slab::request_for_slot_v3(request, slot, self.compact_4k, self.mem_slim_v3))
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

    /// Applies `VICTORY_MEM_SLIM_V3=1` (default OFF; accepts `1|on|true`): enables finer zero-tail
    /// slabs up to 2 MiB, adapter-scaled initial/small block sizes (honoring explicit env overrides),
    /// and fuller-block packing so nearly-empty blocks drain back to the driver sooner.
    pub fn with_mem_slim_v3(
        self,
        on: bool,
        profile: BudgetProfile,
        small_overridden: bool,
        after_overridden: bool,
        order_overridden: bool,
    ) -> Policy {
        if !self.slabs || !on {
            return self;
        }
        let initial = self.initial.min(profile.initial_block_bytes).max(SLIM_MIN_BLOCK);
        let small = if small_overridden {
            self.small
        } else {
            self.small.min(profile.small_block_bytes).max(SLIM_MIN_BLOCK)
        };
        let after = if after_overridden {
            self.after
        } else {
            self.after.min(profile.small_after_bytes)
        };
        let order = if order_overridden { self.order } else { Order::Fullest };
        Policy {
            initial,
            small,
            after,
            order,
            medium_slabs: true,
            compact_4k: true,
            mem_slim_v3: true,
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
            Some("fullest") => policy.order = Order::Fullest,
            _ => {}
        }
        policy
    }
}

/// The rules of this process.
pub(crate) fn current() -> Policy {
    static BASE: OnceLock<(Policy, bool, bool, bool)> = OnceLock::new();
    let (base, small_set, after_set, order_set) = *BASE.get_or_init(|| {
        let var = |name: &str| std::env::var(name).ok();
        let small = var("VICTORY_IMAGE_BLOCK_SMALL_MIB");
        let after = var("VICTORY_IMAGE_BLOCK_SMALL_AFTER_MIB");
        let order = var("VICTORY_IMAGE_BLOCK_ORDER");
        let policy = Policy::parse(small.as_deref(), after.as_deref(), order.as_deref())
            .with_slabs(var("VICTORY_IMAGE_SLABS").as_deref())
            .with_medium_slabs(
                var("VICTORY_IMAGE_SLABS_MEDIUM").as_deref(),
                var("VICTORY_VRAM_TRIM").as_deref(),
            )
            .with_compact_4k(var("VICTORY_VRAM_COMPACT_4K").as_deref());
        tracing::info!(?policy, "image blocks (VICTORY_IMAGE_BLOCK_SMALL_MIB=0: every block is 256 MiB)");
        (
            policy,
            small.is_some_and(|v| !v.trim().is_empty()),
            after.is_some_and(|v| !v.trim().is_empty()),
            order.is_some_and(|v| !v.trim().is_empty()),
        )
    });
    if !mem_slim_v3() {
        return base;
    }
    let profile = active_profile_if_set().unwrap_or_else(|| BudgetProfile::for_gpu(false, 0, true));
    base.with_mem_slim_v3(true, profile, small_set, after_set, order_set)
}
