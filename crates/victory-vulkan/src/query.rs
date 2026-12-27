//! Query pools: the counters a console title reads back.
//!
//! A console title asks for occlusion results and pipeline statistics
//! through a query heap and reads them into a buffer it owns. Vulkan's
//! model matches (a `VkQueryPool` plus `vkCmdCopyQueryPoolResults`), so
//! what is left to decide is the *translation* of the console's query types
//! and of the result layout the title expects — both pure functions, so
//! they are testable without a driver.
//!
//! The layout matters because the title reads the buffer itself: the
//! console writes one 64-bit word per occlusion query and a packed struct
//! per statistics query, so this module computes exactly those sizes rather
//! than letting Vulkan's 32-bit occlusion words reach the title.

use ash::vk;

use crate::device::Device;

/// A console query type, by what it counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// How many of the samples passed the depth test.
    Occlusion,
    /// How many samples were counted for a binary occlusion query.
    BinaryOcclusion,
    /// How many primitives reached the pipeline, how many were clipped,
    /// and so on.
    PipelineStatistics,
    /// The value the GPU clock had, in ticks.
    Timestamp,
    /// One of the title's own counters, which this backend makes no
    /// promises about.
    Custom,
}

/// Every statistic a core query pool can count.
///
/// Spelled out because `ash` has no `ALL`. The task and mesh shader
/// counters are extension-only, and a core query pool rejects them, so they
/// are deliberately absent: a caller that enables those extensions adds
/// them itself.
pub fn every_statistic() -> vk::QueryPipelineStatisticFlags {
    use vk::QueryPipelineStatisticFlags as F;
    F::INPUT_ASSEMBLY_VERTICES
        | F::INPUT_ASSEMBLY_PRIMITIVES
        | F::VERTEX_SHADER_INVOCATIONS
        | F::GEOMETRY_SHADER_INVOCATIONS
        | F::GEOMETRY_SHADER_PRIMITIVES
        | F::CLIPPING_INVOCATIONS
        | F::CLIPPING_PRIMITIVES
        | F::FRAGMENT_SHADER_INVOCATIONS
        | F::TESSELLATION_CONTROL_SHADER_PATCHES
        | F::TESSELLATION_EVALUATION_SHADER_INVOCATIONS
        | F::COMPUTE_SHADER_INVOCATIONS
}

impl Kind {
    /// The Vulkan query type this is.
    ///
    /// A binary occlusion query has no Vulkan equivalent that yields a
    /// count, so it becomes a plain occlusion query: the count is then zero
    /// or the sample count, which is all a binary query reports anyway.
    pub fn vulkan(self) -> vk::QueryType {
        match self {
            Kind::Occlusion | Kind::BinaryOcclusion => vk::QueryType::OCCLUSION,
            Kind::PipelineStatistics => vk::QueryType::PIPELINE_STATISTICS,
            Kind::Timestamp => vk::QueryType::TIMESTAMP,
            Kind::Custom => vk::QueryType::OCCLUSION,
        }
    }

    /// The statistics this query counts, empty for every non-statistics
    /// kind (which Vulkan requires).
    pub fn statistics(self) -> vk::QueryPipelineStatisticFlags {
        if self == Kind::PipelineStatistics {
            every_statistic()
        } else {
            vk::QueryPipelineStatisticFlags::empty()
        }
    }

    /// How many `u32` words one result of this kind occupies in the buffer
    /// the title reads.
    ///
    /// A console occlusion result is 64-bit (a GPU counts more samples than
    /// 32 bits hold, and the title reads a `u64`), so it is two words even
    /// though Vulkan would hand back one.
    pub fn words(self) -> u32 {
        match self {
            Kind::Occlusion | Kind::BinaryOcclusion => 2,
            Kind::Timestamp => 2,
            Kind::PipelineStatistics => 7,
            Kind::Custom => 2,
        }
    }

    /// Whether Vulkan hands the result back as 64-bit words.
    pub fn wide(self) -> bool {
        matches!(
            self,
            Kind::Occlusion | Kind::BinaryOcclusion | Kind::Timestamp
        )
    }
}

/// The stride between consecutive results, in bytes.
pub fn stride(kind: Kind) -> u64 {
    u64::from(kind.words()) * 4
}

/// The offset of query `index`'s result in a buffer of `kind` results, or
/// `None` when even the offset alone would not fit in a `u64`.
pub fn offset(kind: Kind, index: u32) -> Option<u64> {
    u64::from(index).checked_mul(stride(kind))
}

/// The size a buffer needs for `count` results of `kind`, saturating at
/// `u64::MAX` because `count` comes from a title and need not be sane.
pub fn needed(kind: Kind, count: u32) -> u64 {
    u64::from(count).saturating_mul(stride(kind))
}

/// The `vkQueryPoolCreateInfo` for `count` queries of `kind`.
pub fn create_info(kind: Kind, count: u32) -> vk::QueryPoolCreateInfo<'static> {
    vk::QueryPoolCreateInfo::default()
        .query_type(kind.vulkan())
        .query_count(count)
        .pipeline_statistics(kind.statistics())
}

/// Whether a query is ready to be read.
///
/// `vkGetQueryPoolResults` answers `NOT_READY` before the GPU has written
/// the result, which is not a failure: a caller polls, so this says which
/// answer means "ask again".
pub fn ready(result: vk::Result) -> Result<bool, String> {
    match result {
        vk::Result::SUCCESS => Ok(true),
        vk::Result::NOT_READY => Ok(false),
        other => Err(format!("vkGetQueryPoolResults: {other:?}")),
    }
}

/// [`ready`] for the binding's `VkResult<()>`, which is what a results read
/// answers: `Ok` is ready, `NOT_READY` is "ask again", and anything else is
/// a failure with its name.
fn outcome(result: Result<(), vk::Result>) -> Result<bool, String> {
    match result {
        Ok(()) => Ok(true),
        Err(e) => ready(e),
    }
}

/// A console query heap: `count` queries of one kind, and where their
/// results land.
///
/// A title owns the *results buffer* and reads it itself, which is why the
/// console's result layout ([`stride`], [`needed`]) is this module's
/// business and Vulkan's 32-bit occlusion words are not: the copy that fills
/// the buffer asks for 64-bit results, so what a title reads is the shape it
/// expects rather than whatever the driver would have written.
pub struct Pool {
    device: crate::device::DeviceTable,
    pool: vk::QueryPool,
    kind: Kind,
    count: u32,
}

impl Pool {
    /// `count` queries of `kind`.
    ///
    /// A count of zero is refused: a pool with no queries has nothing to
    /// record into, and a title that asks for one is a title whose count came
    /// from a struct it did not read.
    pub fn new(device: &Device, kind: Kind, count: u32) -> Result<Pool, String> {
        if count == 0 {
            return Err("a query pool needs at least one query".to_owned());
        }
        // A timestamp query needs the queue to support timestamps, which is
        // a property of the family rather than of the pool; without it the
        // results are all zero and the reason is invisible, so it is said
        // here.
        if kind == Kind::Timestamp && !timestamped(device) {
            return Err(
                "this queue family does not write timestamps, so a timestamp query would \
                 read zero"
                    .to_owned(),
            );
        }
        let info = create_info(kind, count);
        // SAFETY: the create info borrows nothing that does not outlive the
        // call, and the device is live.
        let pool = unsafe { device.device().create_query_pool(&info, None) }
            .map_err(|e| format!("vkCreateQueryPool({count} of {kind:?}): {e}"))?;
        Ok(Pool {
            device: crate::device::DeviceTable::of(device.device()),
            pool,
            kind,
            count,
        })
    }

    /// The handle a recording call names.
    pub fn handle(&self) -> vk::QueryPool {
        self.pool
    }

    /// What these queries count.
    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// How many queries the pool holds.
    pub fn count(&self) -> u32 {
        self.count
    }

    /// The bytes a results buffer needs, which is the console's layout.
    pub fn bytes(&self) -> u64 {
        needed(self.kind, self.count)
    }

    /// Reads one query's result as a `u64`: occlusion samples, a statistics
    /// word, a timestamp tick.
    ///
    /// `Ok(None)` means the GPU has not written it yet, which a caller that
    /// polls treats as "ask again" rather than as an error — the console's
    /// `GetData` with `D3D12_QUERY_DATA_FLAG_NONE` does the same.
    pub fn get(&self, index: u32) -> Result<Option<u64>, String> {
        if index >= self.count {
            return Err(format!("no query {index}: the pool holds {}", self.count));
        }
        let mut words = [0u64; 1];
        // SAFETY: `words` is one 64-bit slot and the binding derives the
        // stride (`size_of::<u64>`) and the count (one) from it.
        let answered = unsafe {
            self.device.get_query_pool_results(
                self.pool,
                index,
                &mut words,
                vk::QueryResultFlags::TYPE_64,
            )
        };
        match outcome(answered) {
            Ok(true) => Ok(Some(words[0])),
            Ok(false) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Reads every result, in order.
    ///
    /// A query the GPU has not reached answers `None` in its slot rather than
    /// stopping the read: a title that reads a heap's results while the last
    /// few are still running gets what exists.
    pub fn all(&self) -> Result<Vec<Option<u64>>, String> {
        let mut words = vec![0u64; self.count as usize];
        // SAFETY: `words` has exactly `count` 64-bit slots, which is the
        // layout the flags ask for.
        let answered = unsafe {
            self.device.get_query_pool_results(
                self.pool,
                0,
                &mut words,
                vk::QueryResultFlags::TYPE_64,
            )
        };
        match outcome(answered) {
            Ok(true) => Ok(words.into_iter().map(Some).collect()),
            // Not ready as a whole: ask one at a time, so the caller still
            // gets the results the GPU did finish.
            Ok(false) => (0..self.count).map(|i| self.get(i)).collect(),
            Err(e) => Err(e),
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // SAFETY: the pool was created by this object on this device, and the
        // clone keeps the device alive until after this call.
        unsafe { self.device.destroy_query_pool(self.pool, None) };
    }
}

/// Whether the device's queue family writes timestamps.
///
/// `timestampValidBits` is per family: a family with zero writes nothing, and
/// a query it is asked to write reads zero — which looks like a stopped clock
/// rather than a missing capability.
pub fn timestamped(device: &Device) -> bool {
    // SAFETY: the adapter belongs to this device's instance and the call
    // returns the family list rather than filling an output array.
    let families = unsafe {
        device
            .instance()
            .get_physical_device_queue_family_properties(device.physical())
    };
    families
        .get(device.queue_family() as usize)
        .is_some_and(|family| family.timestamp_valid_bits > 0)
}

/// The nanoseconds per timestamp tick, for turning a tick into a time.
///
/// `timestampPeriod` is the adapter's; the console's clock ticks at a fixed
/// rate, so a run that reports a duration has to divide by this and not
/// assume.
pub fn period_ns(device: &Device) -> f64 {
    // SAFETY: the adapter belongs to this device's instance.
    let properties = unsafe {
        device
            .instance()
            .get_physical_device_properties(device.physical())
    };
    f64::from(properties.limits.timestamp_period)
}

impl crate::command::CommandBuffer<'_> {
    /// [`reset_queries`](Self::reset_queries) by handle, for
    /// [`crate::stream`]: a stream names a pool by the handle its owner
    /// created, so the batch reset works on the handle alone.
    pub fn reset_queries_handle(&self, pool: vk::QueryPool, first: u32, count: u32) {
        if count == 0 {
            return;
        }
        // SAFETY: recording is open and the range is inside `pool`.
        unsafe {
            self.device()
                .cmd_reset_query_pool(self.raw(), pool, first, count)
        };
    }

    /// [`begin_query`](Self::begin_query) by handle, for [`crate::stream`].
    pub fn begin_query_handle(&self, pool: vk::QueryPool, index: u32, precise: bool) {
        let flags = if precise {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        // SAFETY: recording is open and `index` is inside `pool`.
        unsafe {
            self.device()
                .cmd_begin_query(self.raw(), pool, index, flags)
        };
    }

    /// [`end_query`](Self::end_query) by handle, for [`crate::stream`].
    pub fn end_query_handle(&self, pool: vk::QueryPool, index: u32) {
        // SAFETY: recording is open and `index` was begun.
        unsafe { self.device().cmd_end_query(self.raw(), pool, index) };
    }

    /// [`write_timestamp`](Self::write_timestamp) by handle, for
    /// [`crate::stream`].
    pub fn write_timestamp_handle(&self, pool: vk::QueryPool, index: u32) {
        // SAFETY: recording is open and `pool` is a timestamp pool.
        unsafe {
            self.device().cmd_write_timestamp(
                self.raw(),
                vk::PipelineStageFlags::ALL_COMMANDS,
                pool,
                index,
            )
        };
    }

    /// [`copy_query_results`](Self::copy_query_results) by handle and
    /// stride, for [`crate::stream`]: a stream that was recorded with no
    /// driver still knows the layout the console expects.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_query_results_handle(
        &self,
        pool: vk::QueryPool,
        first: u32,
        count: u32,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        stride: vk::DeviceSize,
    ) {
        if count == 0 {
            return;
        }
        // SAFETY: recording is open, the destination has room for
        // `count * stride` bytes at `offset`, and both handles belong to this
        // device.
        unsafe {
            self.device().cmd_copy_query_pool_results(
                self.raw(),
                pool,
                first,
                count,
                buffer,
                offset,
                stride,
                vk::QueryResultFlags::TYPE_64,
            )
        };
    }

    /// Resets `first..first + count` of `pool`.
    ///
    /// Recorded rather than issued on the host: the reset has to happen on
    /// the queue before the writes, or a previous frame's results are what
    /// this one reads. `first` and `count` are the caller's, because a title
    /// resets the range it is about to use.
    pub fn reset_queries(&self, pool: &Pool, first: u32, count: u32) {
        if count == 0 {
            return;
        }
        // SAFETY: recording is open, and the range is inside a pool this
        // device made (checked by the caller's own arithmetic; a range past
        // the end is a validation error naming the numbers).
        unsafe {
            self.device()
                .cmd_reset_query_pool(self.raw(), pool.handle(), first, count)
        };
    }

    /// Starts query `index` of `pool`.
    ///
    /// `precise` maps to `PRECISE` for occlusion queries: the console counts
    /// samples, and an imprecise query lets the driver count whole pixels.
    pub fn begin_query(&self, pool: &Pool, index: u32, precise: bool) {
        let flags = if precise {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        // SAFETY: recording is open and `index` is inside the pool (a title
        // that passes another index is refused by the driver, which names
        // it).
        unsafe {
            self.device()
                .cmd_begin_query(self.raw(), pool.handle(), index, flags)
        };
    }

    /// Ends query `index` of `pool`: the work between begin and end is what
    /// it counted.
    pub fn end_query(&self, pool: &Pool, index: u32) {
        // SAFETY: recording is open and `index` was begun by a
        // `begin_query` that returned.
        unsafe {
            self.device()
                .cmd_end_query(self.raw(), pool.handle(), index)
        };
    }

    /// Writes a timestamp into query `index`.
    ///
    /// The stage is `ALL_COMMANDS`, which is what a console timestamp means:
    /// every command recorded before it has finished, and none after it has
    /// started.
    pub fn write_timestamp(&self, pool: &Pool, index: u32) {
        // SAFETY: recording is open, the pool is a timestamp pool (a caller
        // that passes another kind is refused by the driver), and the stage
        // is a valid one.
        unsafe {
            self.device().cmd_write_timestamp(
                self.raw(),
                vk::PipelineStageFlags::ALL_COMMANDS,
                pool.handle(),
                index,
            )
        };
    }

    /// Copies `count` results from `first` into `buffer`, at `offset`.
    ///
    /// The stride and the 64-bit flag are the console's layout rather than
    /// Vulkan's default: a title reads one 64-bit word per occlusion query,
    /// and a copy that wrote 32-bit words would leave half the buffer stale.
    pub fn copy_query_results(
        &self,
        pool: &Pool,
        first: u32,
        count: u32,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
    ) {
        if count == 0 {
            return;
        }
        let flags = vk::QueryResultFlags::TYPE_64;
        // SAFETY: recording is open, the buffer is at least
        // `offset + pool.stride * count` bytes (the caller's buffer is the
        // one the title reads, and `Pool::bytes` is how it sized it), and
        // the pool is this device's.
        unsafe {
            self.device().cmd_copy_query_pool_results(
                self.raw(),
                pool.handle(),
                first,
                count,
                buffer,
                offset,
                stride(pool.kind()),
                flags,
            )
        };
    }
}
