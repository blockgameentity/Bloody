//! The query pools of [`super`]: one set per timestamp pool, so per ring slot, with that pool's life: reset when the slot is
//! recorded, read once its submission has been waited for.

use ash::vk;

use super::{Counts, Kind, MAX_QUERIES, Scope, Scopes};
use crate::open_pass::OpenPass;
use crate::stream::Command;
use crate::timestamps::TimestampPool;

/// The four statistics of a pool, which Vulkan writes in the order of their bits ([`Counts::of`]).
pub(super) fn statistics(kind: Kind) -> vk::QueryPipelineStatisticFlags {
    use vk::QueryPipelineStatisticFlags as F;
    let both = F::CLIPPING_INVOCATIONS | F::CLIPPING_PRIMITIVES | F::FRAGMENT_SHADER_INVOCATIONS;
    match kind {
        Kind::Vertex => both | F::VERTEX_SHADER_INVOCATIONS,
        Kind::Mesh => both | F::MESH_SHADER_INVOCATIONS_EXT,
    }
}

struct Pool {
    stats: vk::QueryPool,
    /// `MESH_PRIMITIVES_GENERATED`; null for vertex pipelines.
    prims: vk::QueryPool,
    cap: u32,
}

/// The queries of a stream with `need` draws, and the size of the pool made for them.
pub(super) fn capacity(need: u32) -> u32 {
    need.min(MAX_QUERIES).next_power_of_two().max(64)
}

/// The draw queries of one timestamp pool.
pub struct DrawStats {
    device: crate::device::DeviceTable,
    pools: [Option<Pool>; 2],
    scopes: Scopes,
    /// The slot's recording belongs to a measured frame.
    on: bool,
}

/// One span as the GPU ran it.
#[derive(Clone, Copy, Debug)]
pub struct Measured {
    pub scope: Scope,
    pub counts: Counts,
    pub ms: f64,
}

impl DrawStats {
    fn create(&self, kind: Kind, cap: u32) -> Result<Pool, vk::Result> {
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::PIPELINE_STATISTICS)
            .query_count(cap)
            .pipeline_statistics(statistics(kind));
        // SAFETY: a valid create info on a live device that enabled the statistics' features (`Kind::granted`).
        let stats = unsafe { self.device.create_query_pool(&info, None) }?;
        let mut pool = Pool { stats, prims: vk::QueryPool::null(), cap };
        if kind == Kind::Mesh {
            let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::MESH_PRIMITIVES_GENERATED_EXT).query_count(cap);
            // SAFETY: as above, `meshShaderQueries` is enabled.
            match unsafe { self.device.create_query_pool(&info, None) } {
                Ok(prims) => pool.prims = prims,
                Err(why) => {
                    self.destroy(&pool);
                    return Err(why);
                }
            }
        }
        Ok(pool)
    }

    fn destroy(&self, pool: &Pool) {
        // SAFETY: made by this object on this device; its slot's last submission has completed. Null is ignored.
        unsafe {
            self.device.destroy_query_pool(pool.stats, None);
            self.device.destroy_query_pool(pool.prims, None);
        }
    }

    /// Makes room for `need` queries of `kind`; how many there are.
    fn ensure(&mut self, kind: Kind, need: u32) -> u32 {
        if need == 0 || !kind.granted() {
            return 0;
        }
        let at = kind as usize;
        let cap = capacity(need);
        if self.pools[at].as_ref().is_none_or(|p| p.cap < cap) {
            if let Some(old) = self.pools[at].take() {
                self.destroy(&old);
            }
            match self.create(kind, cap) {
                Ok(pool) => self.pools[at] = Some(pool),
                Err(why) => {
                    tracing::warn!(%why, ?kind, cap, "draw stats: no query pool");
                    return 0;
                }
            }
        }
        need.min(cap)
    }

    fn start(&mut self, cb: vk::CommandBuffer, commands: &[Command]) -> bool {
        let need = super::needed(commands);
        let caps = [self.ensure(Kind::Vertex, need[0]), self.ensure(Kind::Mesh, need[1])];
        let host = crate::timestamps::HOST_RESET.load(std::sync::atomic::Ordering::Relaxed);
        for (pool, n) in self.pools.iter().zip(caps) {
            let Some(pool) = pool.as_ref().filter(|_| n != 0) else { continue };
            for handle in [pool.stats, pool.prims].into_iter().filter(|h| *h != vk::QueryPool::null()) {
                // SAFETY: `n` is within the pool, whose last submission has completed; `cb` is recording outside a pass.
                unsafe {
                    if host {
                        self.device.reset_query_pool(handle, 0, n);
                    } else {
                        self.device.cmd_reset_query_pool(cb, handle, 0, n);
                    }
                }
            }
        }
        self.scopes = Scopes::new(caps);
        need != [0, 0]
    }

    fn begin(&self, cb: vk::CommandBuffer, scope: &Scope) {
        let Some(pool) = &self.pools[scope.kind as usize] else { return };
        // SAFETY: `cb` is recording inside a pass, the query was reset and is used once, and no other of its type is active.
        unsafe {
            self.device.cmd_begin_query(cb, pool.stats, scope.query, vk::QueryControlFlags::empty());
            if pool.prims != vk::QueryPool::null() {
                self.device.cmd_begin_query(cb, pool.prims, scope.query, vk::QueryControlFlags::empty());
            }
        }
    }

    fn end(&self, cb: vk::CommandBuffer, scope: &Scope) {
        let Some(pool) = &self.pools[scope.kind as usize] else { return };
        // SAFETY: `begin` began it in the pass that is still open (`Scopes::before`).
        unsafe {
            if pool.prims != vk::QueryPool::null() {
                self.device.cmd_end_query(cb, pool.prims, scope.query);
            }
            self.device.cmd_end_query(cb, pool.stats, scope.query);
        }
    }

    /// The counters of the first `n` spans of `kind`; `None` while any is not available. Never waits.
    fn read(&self, kind: Kind) -> Option<Vec<Counts>> {
        let n = self.scopes.used[kind as usize] as usize;
        if n == 0 {
            return Some(Vec::new());
        }
        let pool = self.pools[kind as usize].as_ref()?;
        let mut raw = vec![[0u64; 4]; n];
        let mut made = vec![0u64; n];
        // SAFETY: `n` queries of four (one) 64-bit values each, and the slices hold exactly that.
        unsafe {
            self.device.get_query_pool_results(pool.stats, 0, &mut raw, vk::QueryResultFlags::TYPE_64).ok()?;
            if pool.prims != vk::QueryPool::null() {
                self.device.get_query_pool_results(pool.prims, 0, &mut made, vk::QueryResultFlags::TYPE_64).ok()?;
            }
        }
        Some(raw.into_iter().zip(made).map(|(r, m)| Counts::of(kind, r, m)).collect())
    }
}

impl Drop for DrawStats {
    fn drop(&mut self) {
        for pool in self.pools.iter().flatten() {
            self.destroy(pool);
        }
    }
}

impl TimestampPool {
    /// Says which frame the pool's next recording belongs to; forgets the last one's spans, so read them first.
    pub fn sample_draws(&mut self, frame: u64) {
        let on = super::enabled() && frame.is_multiple_of(super::every()) && (Kind::Vertex.granted() || Kind::Mesh.granted());
        if on && self.draws.is_none() {
            let device = crate::device::DeviceTable::of(self.raw_device());
            self.draws = Some(Box::new(DrawStats { device, pools: [None, None], scopes: Scopes::default(), on }));
        }
        if let Some(d) = &mut self.draws {
            d.on = on;
            d.scopes = Scopes::default();
        }
    }

    /// At the start of a command buffer, outside any pass. Whether its draws are measured.
    pub(crate) fn draws_start(&mut self, cb: vk::CommandBuffer, commands: &[Command]) -> bool {
        self.draws.as_mut().is_some_and(|d| d.on && d.start(cb, commands))
    }

    /// [`Scopes::before`], recorded. A dispatch under a pipeline bound before the last draws gets its mark back.
    pub(crate) fn draws_before(&mut self, cb: vk::CommandBuffer, command: &Command, batch: bool) {
        let Some(d) = self.draws.as_mut() else { return };
        if let Some(scope) = d.scopes.before(command, batch) {
            d.end(cb, &scope);
        }
        let compute = d.scopes.compute;
        if compute != 0 && matches!(command, Command::Dispatch { .. } | Command::DispatchIndirect { .. }) {
            self.mark(cb, compute);
        }
    }

    /// In front of a draw that will be recorded in the open pass.
    pub(crate) fn draws_draw(&mut self, cb: vk::CommandBuffer, command: &Command, mesh: bool, open: &OpenPass) {
        let Some(scope) = self.draws.as_mut().and_then(|d| d.scopes.draw(command, mesh, super::target_of(open))) else { return };
        let mark = self.mark_at(cb, scope.pipeline);
        if let Some(d) = self.draws.as_mut() {
            d.scopes.marked(mark);
            d.begin(cb, &scope);
        }
    }

    /// After the last command, before the pass that may still be open is closed.
    pub(crate) fn draws_finish(&mut self, cb: vk::CommandBuffer) {
        if let Some(d) = self.draws.as_mut()
            && let Some(scope) = d.scopes.end()
        {
            d.end(cb, &scope);
        }
    }

    /// The spans of the recording whose `ticks` [`Self::resolve_into`] just read, and the draws left out. `None`: nothing was
    /// measured, or a query has no answer.
    pub fn draw_spans(&self, ticks: &[u64]) -> Option<(Vec<Measured>, u64)> {
        let d = self.draws.as_ref().filter(|d| d.on)?;
        let mut lost = d.scopes.lost;
        if d.scopes.done.is_empty() && lost == 0 {
            return None;
        }
        let counts = [d.read(Kind::Vertex)?, d.read(Kind::Mesh)?];
        let ticks = &ticks[..ticks.len().min(self.marks_len())];
        let mut out = Vec::with_capacity(d.scopes.done.len());
        for (scope, ms) in d.scopes.done.iter().zip(super::times(&d.scopes.done, ticks, self.period_ns())) {
            match (ms, counts[scope.kind as usize].get(scope.query as usize)) {
                (Some(ms), Some(&counts)) => out.push(Measured { scope: *scope, counts, ms }),
                _ => lost += scope.draws,
            }
        }
        Some((out, lost))
    }
}
