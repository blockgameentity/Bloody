//! `VICTORY_DRAW_STATS=<n>` (off by default, a diagnostic; needs `VICTORY_GPU_TIMESTAMPS=1`): does a pipeline's GPU time
//! follow its pixels, its primitives, its mesh workgroups or the number of its draws?
//!
//! One frame in n, each run of draws between two binds is a *span*: a pipeline statistics query around the draws, a
//! `MESH_PRIMITIVES_GENERATED` query beside it for mesh pipelines, and the timestamp mark of the bind in front of it.
//! `victory-gpu` adds the spans up by pipeline and writes `draw-stats.tsv` ([`table`]).
//!
//! # What makes the queries legal
//!
//! * Begin and end lie in one render pass instance: [`Scopes::before`] ends the span in front of every command that is
//!   not a draw or plain state, and in front of an indirect clamp batch: only those can close a pass.
//! * One query of a type at a time: a span ends before the next begins, and none begins while a query of the stream is open.
//! * Vertex and mesh pipelines have pools of their own: with a vertex pipeline no query may count mesh invocations, with a
//!   mesh pipeline none may count vertex invocations.
//! * Pools are reset at the start of the command buffer, outside any pass, and read when the ring slot is recorded again,
//!   after its submission was waited for ([`pools`]). A pool holds as many queries as the stream has draws, at most
//!   [`MAX_QUERIES`]; draws beyond that are counted as left out.
//!
//! The device does not enable task shaders, so there is no task statistic.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

use ash::vk;
use ash::vk::Handle;

use crate::open_pass::OpenPass;
use crate::stream::Command;

pub mod pools;
pub mod table;

/// The most queries of a pool, whatever the stream holds.
pub const MAX_QUERIES: u32 = 4096;

/// `VICTORY_DRAW_STATS`: one frame in this many is measured; 0 = off.
pub fn every() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| std::env::var("VICTORY_DRAW_STATS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// Whether draws are measured. Not together with what records draws again or puts marks of its own between them, nor with a
/// mark shared by several pipelines.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        every() != 0
            && crate::timestamps::mode() == crate::timestamps::Mode::PerBind
            && crate::timestamps::hot_top() == 0
            && !crate::mark_kinds::enabled()
            && !crate::repeat_probe::enabled()
            && !crate::repeat_probe::draws::enabled()
    })
}

const CORE: u8 = 1;
const MESH: u8 = 2;

/// The features the device was made with.
static GRANTED: AtomicU8 = AtomicU8::new(0);

/// The query features to enable on a new device: none unless the switch is on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Offered {
    /// `pipelineStatisticsQuery`.
    pub(crate) core: bool,
    /// `meshShaderQueries`, with the above.
    pub(crate) mesh: bool,
}

/// Asks the adapter. `mesh_shader`: the device will have `VK_EXT_mesh_shader`.
pub(crate) fn offered(instance: &ash::Instance, physical: vk::PhysicalDevice, mesh_shader: bool) -> Offered {
    if !enabled() {
        if every() != 0 {
            tracing::warn!(
                "draw stats: off. They need VICTORY_GPU_TIMESTAMPS=1 without VICTORY_GPU_TS_HOT, VICTORY_GPU_MARKS=kinds or \
                 VICTORY_REPEAT_PROBE"
            );
        }
        return Offered::default();
    }
    let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
    let mut query = vk::PhysicalDeviceFeatures2::default();
    if mesh_shader {
        query.p_next = std::ptr::from_mut(&mut mesh).cast::<std::ffi::c_void>();
    }
    // SAFETY: `physical` belongs to `instance`, and the feature structs live across this query.
    unsafe { instance.get_physical_device_features2(physical, &mut query) };
    let core = query.features.pipeline_statistics_query == vk::TRUE;
    let offered = Offered { core, mesh: core && mesh_shader && mesh.mesh_shader_queries == vk::TRUE };
    tracing::info!(every = every(), statistics = offered.core, mesh = offered.mesh, "draw stats: query features");
    GRANTED.store((u8::from(offered.core) * CORE) | (u8::from(offered.mesh) * MESH), Ordering::Relaxed);
    offered
}

/// Which pool a draw's query is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Vertex,
    Mesh,
}

impl Kind {
    fn granted(self) -> bool {
        let bit = if self == Kind::Mesh { MESH } else { CORE };
        GRANTED.load(Ordering::Relaxed) & bit != 0
    }
}

/// What the command itself says about its draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Asked {
    kind: Kind,
    draws: u64,
    /// `draws` is the most a count in memory allows.
    at_most: bool,
    /// Mesh workgroups, when they are not in memory.
    groups: Option<u64>,
}

fn asked(command: &Command) -> Option<Asked> {
    let vertex = |draws: u64, at_most| Some(Asked { kind: Kind::Vertex, draws, at_most, groups: None });
    let mesh = |draws: u64, at_most, groups| Some(Asked { kind: Kind::Mesh, draws, at_most, groups });
    match command {
        Command::Draw { .. } | Command::DrawIndexed { .. } => vertex(1, false),
        Command::MultiDraw { draws, .. } => vertex(draws.len() as u64, false),
        Command::MultiDrawIndexed { draws, .. } => vertex(draws.len() as u64, false),
        Command::DrawIndirect { count, .. } | Command::DrawIndexedIndirect { count, .. } => vertex(u64::from(*count), false),
        Command::DrawIndirectCount { max_count, .. } | Command::DrawIndexedIndirectCount { max_count, .. } => {
            vertex(u64::from(*max_count), true)
        }
        Command::DrawMeshTasks { x, y, z } => mesh(1, false, Some(u64::from(*x) * u64::from(*y) * u64::from(*z))),
        Command::DrawMeshTasksIndirect { count, .. } => mesh(u64::from(*count), false, None),
        Command::DrawMeshTasksIndirectCount { max_count, .. } => mesh(u64::from(*max_count), true, None),
        _ => None,
    }
}

/// How many draw commands of each [`Kind`] a stream holds: no stream needs more queries than that.
fn needed(commands: &[Command]) -> [u32; 2] {
    let mut n = [0u32; 2];
    for a in commands.iter().filter_map(asked) {
        n[a.kind as usize] += 1;
    }
    n
}

/// A run of draws of one pipeline in one pass, and the query and mark that measure it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scope {
    pub pipeline: u64,
    pub kind: Kind,
    /// Index in the pool(s) of `kind`.
    pub query: u32,
    /// The timestamp in front of it; `None`: the timestamp pool was full.
    pub mark: Option<u32>,
    pub draws: u64,
    /// How many of `draws` are the most a count in memory allows.
    pub at_most: u64,
    /// Workgroups of a run whose counts are all in the commands.
    pub groups: Option<u64>,
    /// The first attachment's view (0 = not known) and the pass's pixels.
    pub target: u64,
    pub pixels: u64,
}

fn target_of(open: &OpenPass) -> (u64, u64) {
    let view = open.color_views.first().copied().or(open.depth_view).map_or(0, Handle::as_raw);
    let pixels = u64::from(open.extent.width) * u64::from(open.extent.height);
    (view, if view == 0 { 0 } else { pixels })
}

/// Where the queries of one command buffer begin and end: no device in here.
#[derive(Debug, Default)]
pub struct Scopes {
    done: Vec<Scope>,
    /// The last of `done` has begun and not ended.
    open: bool,
    used: [u32; 2],
    caps: [u32; 2],
    graphics: u64,
    compute: u64,
    /// Queries of the stream itself that are open.
    queries: u32,
    /// Draws without a query.
    lost: u64,
}

impl Scopes {
    fn new(caps: [u32; 2]) -> Scopes {
        Scopes { caps, ..Scopes::default() }
    }

    fn end(&mut self) -> Option<Scope> {
        std::mem::take(&mut self.open).then(|| self.done.last().copied()).flatten()
    }

    /// In front of every command of the replay, before anything is recorded for it: the span to end, if the command may
    /// end the pass or changes the pipeline. `batch`: an indirect clamp batch runs in front of it, outside the pass.
    fn before(&mut self, command: &Command, batch: bool) -> Option<Scope> {
        let bind = matches!(command, Command::BindPipeline { .. });
        let stays = crate::stream_opt::is_draw(command) || crate::stream_opt::is_pure_state(command) && !bind;
        let ended = if stays && !batch { None } else { self.end() };
        match command {
            Command::BindPipeline { point: vk::PipelineBindPoint::GRAPHICS, pipeline, .. } => self.graphics = pipeline.as_raw(),
            Command::BindPipeline { point: vk::PipelineBindPoint::COMPUTE, pipeline, .. } => self.compute = pipeline.as_raw(),
            Command::BeginQuery { .. } => self.queries += 1,
            Command::EndQuery { .. } => self.queries = self.queries.saturating_sub(1),
            _ => {}
        }
        ended
    }

    /// A draw the open pass takes: the span to begin in front of it, or `None` when it joins the open one or goes without.
    /// `mesh`: a mesh pipeline is bound.
    fn draw(&mut self, command: &Command, mesh: bool, (target, pixels): (u64, u64)) -> Option<Scope> {
        let a = asked(command).filter(|a| (a.kind == Kind::Mesh) == mesh)?;
        let at_most = if a.at_most { a.draws } else { 0 };
        if self.open
            && let Some(s) = self.done.last_mut()
        {
            s.draws += a.draws;
            s.at_most += at_most;
            s.groups = s.groups.zip(a.groups).map(|(x, y)| x + y);
            return None;
        }
        let k = a.kind as usize;
        if self.queries != 0 || self.graphics == 0 || self.used[k] >= self.caps[k] {
            self.lost += a.draws;
            return None;
        }
        let scope = Scope {
            pipeline: self.graphics,
            kind: a.kind,
            query: self.used[k],
            mark: None,
            draws: a.draws,
            at_most,
            groups: a.groups,
            target,
            pixels,
        };
        self.used[k] += 1;
        self.done.push(scope);
        self.open = true;
        Some(scope)
    }

    fn marked(&mut self, mark: Option<u32>) {
        if let Some(s) = self.done.last_mut() {
            s.mark = mark;
        }
    }
}

/// The counters of one span, the same for both kinds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Vertex or mesh shader invocations.
    pub shader: u64,
    /// Primitives the mesh shader made, or that reached the clipper of a vertex pipeline.
    pub prims: u64,
    /// Primitives that came out of the clipper.
    pub clipped: u64,
    pub fragments: u64,
}

impl Counts {
    /// `raw` in the order of the pool's statistic bits ([`pools`]), `made` the mesh primitives.
    fn of(kind: Kind, raw: [u64; 4], made: u64) -> Counts {
        match kind {
            Kind::Vertex => Counts { shader: raw[0], prims: raw[1], clipped: raw[2], fragments: raw[3] },
            Kind::Mesh => Counts { shader: raw[3], prims: made, clipped: raw[1], fragments: raw[2] },
        }
    }
}

/// The milliseconds of each span: its mark's interval. Spans that share a mark are one interval, given to the first.
fn times(scopes: &[Scope], ticks: &[u64], period_ns: f32) -> Vec<Option<f64>> {
    let mut last = None;
    scopes
        .iter()
        .map(|s| {
            let at = s.mark? as usize;
            let (from, to) = (*ticks.get(at)?, *ticks.get(at + 1)?);
            let again = last.replace(at) == Some(at);
            Some(if again { 0.0 } else { crate::timestamps::ticks_to_ms(from, to, period_ns) })
        })
        .collect()
}

#[cfg(test)]
#[path = "draw_stats/tests.rs"]
mod tests;
