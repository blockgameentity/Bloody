//! The repeat probe for depth-only mesh draws: what of a shadow or prepass draw is mesh work, raster work or cache misses.
//!
//! Every n-th such draw of a pipeline (`VICTORY_REPEAT_PROBE_DRAWS=<n>`, default `VICTORY_REPEAT_PROBE`'s n, `=0` none; take
//! an odd n, or a pipeline drawn 16 times a frame is always sampled at the same draw) is recorded as [`STEPS`] says. A
//! barrier may not stand inside a dynamic rendering pass, so each part is a pass of its own over the same depth view,
//! loaded and stored, and [`EMPTY`] is the price of such a pass with nothing in it. With `c, w, t, m, e` = cold, warm,
//! twice, mesh, empty: mesh work `m - e` (the scissor is empty: task to primitive setup run, no pixel is made), raster and
//! depth `w - m`, misses `c - w`, and `(t - e) / (w - e)` = 1 for latency, 2 for full units.
//!
//! # Why the picture stays
//!
//! The same pipeline over the same memory gives the same fragments in the same order (Vulkan's repeatability rule), and the
//! shaders write no memory ([`program`]). So one draw is a function `F` of each sample's depth `D` and stencil `S`, and the
//! repeats are safe when `F(F(D, S)) = F(D, S)`. There is no colour target, query or conditional block. Depth, where the
//! draw's fragments at the sample that pass the stencil test have depths `z1..zn`:
//!
//! * depth test or depth write off, `NEVER`: `D` is not written.
//! * `EQUAL`: only the value that is there is written.
//! * `LESS`, `LESS_OR_EQUAL`: `F(D) = min(D, z1..zn)`; `GREATER`, `GREATER_OR_EQUAL`: the maximum. A minimum taken twice is
//!   the same minimum.
//! * `ALWAYS`: `F(D) = zn`. `NOT_EQUAL`: a fragment that fails equals `D`, so `D = zi` after each one and `F(D) = zn` too.
//!
//! That needs the set of fragments that pass the stencil test to be the same in the repeat. Two kinds of state are accepted:
//!
//! * stencil test off, write mask 0, or all ops `KEEP` on both faces: `S` never changes, so neither does any stencil answer;
//! * compare `ALWAYS` on both faces (every fragment passes the stencil test), the same ops on both, pass op `ZERO` or
//!   `REPLACE` (one value `v`, whatever `S` was) and depth-fail op `KEEP` or the pass op. With the pass op: `S = v` if there is
//!   any fragment. With `KEEP`: `S = v` if any fragment passed the depth test. If none passed, `D` and `S` are unchanged and
//!   the repeat is the same run again; if one did, `S` is `v` already and the repeat can only write `v`.
//!
//! Refused: `INCREMENT_*`, `DECREMENT_*`, `INVERT` (they count the draws); a depth-fail op that is neither (after `LESS` the
//! repeat's fragments fail where the first ones passed); writes under a compare that reads `S`; depth bounds (they read the
//! depth the draw wrote); any state the stream has not set itself. The tests run every accepted state over every small
//! fragment list.
//!
//! The repeat's raster is the title's only where the depth test answers as before. Under `LESS`, `GREATER` and `NOT_EQUAL`
//! with writes all visible fragments fail the second time: those samples carry [`FEWER`], and their `c - w` holds the lost depth
//! writes too. Under `LESS_OR_EQUAL` and `GREATER_OR_EQUAL` only overdraw is lost.

use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::OnceLock;

use ash::vk;
use ash::vk::Handle;
use parking_lot::Mutex;

use super::{AFTER, COLD, TWICE, WARM};
use crate::command::{Barrier, CommandBuffer};
use crate::dynamic::DynamicState;
use crate::stream::Command;
use crate::target_layout::OpenPass;

/// Set in the label of a draw's part, beside the part and the pipeline handle.
pub const DRAW: u64 = 1 << 56;
/// The repeats of this draw pass the depth test less often than the title's.
pub const FEWER: u64 = 1 << 57;
/// One draw under an empty scissor.
pub const MESH: u64 = 5 << 60;
/// The pass with no draw in it.
pub const EMPTY: u64 = 6 << 60;

/// The parts in order, and how many draws run under each. The title's own draw is the first.
const STEPS: [(u64, u32); 6] = [(COLD, 1), (WARM, 1), (TWICE, 2), (MESH, 1), (EMPTY, 0), (AFTER, 0)];

fn every() -> u32 {
    static EVERY: OnceLock<u32> = OnceLock::new();
    *EVERY.get_or_init(|| {
        let own = std::env::var("VICTORY_REPEAT_PROBE_DRAWS").ok().and_then(|v| v.trim().parse().ok());
        own.unwrap_or_else(super::every)
    })
}

/// Whether draws are probed.
pub fn enabled() -> bool {
    every() != 0
}

/// Draws seen, by pipeline whose shaders write no memory.
static SEEN: Mutex<Option<HashMap<u64, u32>>> = Mutex::new(None);

/// A graphics pipeline was made: `keeps_memory` = none of its shaders writes a buffer or image. Said of every one, since a
/// handle can come back for another program.
pub fn program(pipeline: vk::Pipeline, keeps_memory: bool) {
    let mut seen = SEEN.lock();
    let seen = seen.get_or_insert_with(HashMap::new);
    if keeps_memory && pipeline != vk::Pipeline::null() {
        seen.insert(pipeline.as_raw(), 0);
    } else {
        seen.remove(&pipeline.as_raw());
    }
}

/// `to` is `from`'s program linked again.
pub fn same_program(from: vk::Pipeline, to: vk::Pipeline) {
    if enabled() {
        let known = SEEN.lock().as_ref().is_some_and(|m| m.contains_key(&from.as_raw()));
        program(to, known);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Face {
    fail: vk::StencilOp,
    pass: vk::StencilOp,
    depth_fail: vk::StencilOp,
    compare: vk::CompareOp,
}

/// The depth and stencil state the stream has set; `None` = not by this stream.
#[derive(Clone, Copy, Debug, Default)]
struct State {
    test: Option<bool>,
    write: Option<bool>,
    compare: Option<vk::CompareOp>,
    bounds: bool,
    stencil: Option<bool>,
    front: Option<Face>,
    back: Option<Face>,
    write_mask: Option<u32>,
}

impl State {
    fn note(&mut self, d: &DynamicState) {
        match *d {
            DynamicState::DepthTest(on) => self.test = Some(on),
            DynamicState::DepthWrite(on) => self.write = Some(on),
            DynamicState::DepthCompare(op) => self.compare = Some(op),
            DynamicState::DepthBoundsTest(on) => self.bounds = on,
            DynamicState::DepthBounds { .. } => {}
            DynamicState::StencilTest(on) => self.stencil = Some(on),
            DynamicState::StencilWriteMask(mask) => self.write_mask = Some(mask),
            DynamicState::StencilOp { faces, fail, pass, depth_fail, compare } => {
                let face = Some(Face { fail, pass, depth_fail, compare });
                if faces.contains(vk::StencilFaceFlags::FRONT) {
                    self.front = face;
                }
                if faces.contains(vk::StencilFaceFlags::BACK) {
                    self.back = face;
                }
            }
            _ => {}
        }
    }

    /// Whether a draw under this state may run again (module docs): `Ok(fewer)`, or why not.
    fn repeats(&self) -> Result<bool, &'static str> {
        const UNSET: &str = "depth or stencil state this stream has not set";
        if self.bounds {
            return Err("depth bounds");
        }
        let writes = self.test.ok_or(UNSET)? && self.write.ok_or(UNSET)?;
        let compare = self.compare.ok_or(UNSET)?;
        if self.stencil.ok_or(UNSET)? && self.write_mask.ok_or(UNSET)? & 0xff != 0 {
            let (front, back) = (self.front.ok_or(UNSET)?, self.back.ok_or(UNSET)?);
            let keep = vk::StencilOp::KEEP;
            let keeps = |f: Face| f.fail == keep && f.pass == keep && f.depth_fail == keep;
            let sets = front == back
                && front.compare == vk::CompareOp::ALWAYS
                && matches!(front.pass, vk::StencilOp::ZERO | vk::StencilOp::REPLACE)
                && (front.depth_fail == keep || front.depth_fail == front.pass);
            if !(keeps(front) && keeps(back)) && !sets {
                return Err("a stencil write that a second draw could change");
            }
        }
        Ok(writes && matches!(compare, vk::CompareOp::LESS | vk::CompareOp::GREATER | vk::CompareOp::NOT_EQUAL))
    }
}

/// What a stream's replay has said that decides whether its next draw may be probed.
pub(crate) struct Probe {
    on: bool,
    state: State,
    pipeline: vk::Pipeline,
    queries: u32,
    conditional: bool,
}

impl Probe {
    /// `timed`: the command buffer has a mark at each bind.
    pub(crate) fn new(timed: bool) -> Probe {
        Probe {
            on: timed && enabled() && crate::timestamps::mode() == crate::timestamps::Mode::PerBind,
            state: State::default(),
            pipeline: vk::Pipeline::null(),
            queries: 0,
            conditional: false,
        }
    }

    pub(crate) fn note(&mut self, command: &Command) {
        if !self.on {
            return;
        }
        match command {
            Command::Dynamic(d) => self.state.note(d),
            Command::BindPipeline { point: vk::PipelineBindPoint::GRAPHICS, pipeline, .. } => self.pipeline = *pipeline,
            // Binds a pipeline with a depth state of its own.
            Command::CopyDepthFromImage(_) => self.state = State::default(),
            Command::BeginQuery { .. } => self.queries += 1,
            Command::EndQuery { .. } => self.queries = self.queries.saturating_sub(1),
            Command::BeginConditional { .. } => self.conditional = true,
            Command::EndConditional => self.conditional = false,
            _ => {}
        }
    }

    /// `Ok(fewer)` when `draw` in the pass `open` may be repeated.
    fn accepts(&self, draw: &Command, open: &OpenPass) -> Result<bool, &'static str> {
        let mesh = matches!(
            draw,
            Command::DrawMeshTasks { .. } | Command::DrawMeshTasksIndirect { .. } | Command::DrawMeshTasksIndirectCount { .. }
        );
        if !mesh {
            return Err("not a mesh draw");
        }
        if !open.color.is_empty() || open.depth.is_none() || open.depth_view.is_none() {
            return Err("not a depth-only pass");
        }
        if self.queries != 0 || self.conditional {
            return Err("a query or a conditional block is open");
        }
        self.state.repeats()
    }

    /// The label of `draw`'s parts when it is to be probed now.
    pub(crate) fn wants(&self, draw: &Command, open: &OpenPass) -> Option<u64> {
        if !self.on {
            return None;
        }
        let fewer = match self.accepts(draw, open) {
            Ok(fewer) => fewer,
            Err(why) => {
                if open.color.is_empty() && open.depth.is_some() {
                    refused(why);
                }
                return None;
            }
        };
        let raw = self.pipeline.as_raw();
        let due = match SEEN.lock().as_mut().and_then(|m| m.get_mut(&raw)) {
            Some(n) => super::due(n, every()),
            None => {
                refused("a shader that writes memory, or could not be read");
                return None;
            }
        };
        due.then_some(raw | DRAW | if fewer { FEWER } else { 0 })
    }
}

/// Logs each reason once.
fn refused(why: &'static str) {
    static SAID: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);
    if SAID.lock().get_or_insert_with(HashSet::new).insert(why) {
        tracing::info!(why, "repeat probe: draws of depth-only passes left out");
    }
}

/// What [`record`] asks its caller to put into the open pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Put {
    /// Viewport, scissor, stencil reference, pipeline and sets, as in force at the draw.
    State,
    Draw,
}

/// Records the parts of a probed draw in place of the draw. The pass is open before and after, over the same view and with the
/// title's state.
pub(crate) fn record(
    commands: &CommandBuffer<'_>,
    marks: &mut crate::timestamps::TimestampPool,
    label: u64,
    open: &OpenPass,
    scissors: usize,
    mut put: impl FnMut(Put) -> Result<(), String>,
) -> Result<(), String> {
    let depth = open.depth.zip(open.depth_view).map(|((_, format), view)| {
        let stencil = crate::format::aspect(format).contains(vk::ImageAspectFlags::STENCIL);
        (view, vk::AttachmentLoadOp::LOAD, stencil.then_some(vk::AttachmentLoadOp::LOAD))
    });
    let between = [Barrier::Memory {
        src_access: vk::AccessFlags2::MEMORY_WRITE,
        dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
    }];
    for (part, times) in STEPS {
        commands.end_rendering();
        commands.barrier(&between);
        marks.mark(commands.raw(), label | part);
        commands.begin_rendering_loads_split(&[], depth, open.extent, &[]);
        put(Put::State)?;
        if part == MESH {
            commands.set_scissor(&vec![vk::Rect2D::default(); scissors.max(1)]);
        }
        for _ in 0..times {
            put(Put::Draw)?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "draws_tests.rs"]
mod tests;
