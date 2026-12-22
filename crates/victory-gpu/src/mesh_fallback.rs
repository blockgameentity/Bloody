//! The compute mesh fallback at run time (`VICTORY_MESH_FALLBACK=compute`; forced when the
//! device has no mesh shader). Emitter side: `victory_spirv_emit::emitter::mesh_compute`
//! (compute form), `victory_spirv_emit::mesh_pull` (pull vertex shader); design in
//! `docs/design/pascal.md`.
//!
//! A title's `DispatchMesh` / `ExecuteIndirect(DispatchMesh)` becomes, in the list's stream:
//!
//! ```text
//! barrier(before write)            previous draw's reads of the scratch are done
//! [copy zeros over the commands]   indirect only: groups beyond the GPU's count stay empty
//! [barrier(before dispatch)]
//! bind compute pipeline (the mesh program's compute form), sets at the draw's slice
//! dispatch / dispatch_indirect     one workgroup = one meshlet, writes slot = workgroup id
//! barrier(before read)
//! sets at the draw's slice (graphics), bind index buffer (scratch)
//! draw_indexed_indirect(cap)       one command per meshlet; the pull VS + the title's PS
//! sets at the list's own slice, the title's index buffer and compute bind again
//! ```
//!
//! The draw's slice is a copy of the list's graphics root arguments with the scratch addresses
//! in slots 56-59 (`MESH_*_SLOT`), written per draw because every draw reuses one scratch region.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use parking_lot::Mutex;
use victory_spirv_emit::emitter::mesh_compute::{
    COMMAND_BYTES, MESH_CAP_SLOT, MESH_CMD_SLOT, MESH_INDEX_SLOT, MESH_VERTEX_SLOT,
};
use victory_spirv_emit::mesh_pull::SlotLayout;
use victory_vulkan::mesh_scratch::{self, Hazard, MAX_GROUPS, Scratch};
use victory_vulkan::stream::Command;

use crate::object::This;
use crate::pipeline::hook_switch::Switch;

/// `VICTORY_MESH_FALLBACK_MEMO=0`: every ask reads the environment, as `emit::mesh_fallback` does.
pub(crate) static MEMO: Switch = Switch::new("VICTORY_MESH_FALLBACK_MEMO");

/// The device has no mesh stage ([`force`]).
static FORCED: AtomicBool = AtomicBool::new(false);

/// Every mesh program from now on is the compute form: the emitter is told, and so is [`enabled`].
pub(crate) fn force() {
    FORCED.store(true, Ordering::Relaxed);
    victory_shader::emit::set_mesh_fallback_forced(true);
}

/// Whether mesh draws go through the compute fallback. Asked on every compute bind and mesh draw:
/// an environment read there takes std's env lock and scans the whole environment.
pub(crate) fn enabled() -> bool {
    if !MEMO.on() {
        return victory_shader::emit::mesh_fallback();
    }
    static ENV: OnceLock<bool> = OnceLock::new();
    FORCED.load(Ordering::Relaxed)
        || *ENV.get_or_init(|| std::env::var("VICTORY_MESH_FALLBACK").is_ok_and(|v| v == "compute"))
}

const ALIGN: u64 = 256;

fn align(v: u64) -> u64 {
    v.div_ceil(ALIGN) * ALIGN
}

/// Where one draw's areas sit in the scratch (offsets from its start).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Workgroups (meshlet slots) the areas hold; the compute form stores nothing for slot >= cap.
    pub cap: u32,
    pub cmd: u64,
    pub idx: u64,
    pub vtx: u64,
    /// Bytes of the index area (`cap * max_primitives * 12`).
    pub index_bytes: u64,
    /// One past the last byte used.
    pub end: u64,
}

/// The layout of `wanted` workgroups of `layout` in `scratch_bytes`, capped to what fits.
pub(crate) fn plan(layout: SlotLayout, wanted: u64, scratch_bytes: u64) -> Option<Plan> {
    let per = COMMAND_BYTES + layout.index_bytes() + layout.vertex_bytes();
    let fits = scratch_bytes.checked_sub(3 * ALIGN)? / per;
    let cap = wanted.min(fits).min(MAX_GROUPS);
    if cap == 0 {
        return None;
    }
    let cmd = 0;
    let idx = align(cmd + cap * COMMAND_BYTES);
    let vtx = align(idx + cap * layout.index_bytes());
    let end = vtx + cap * layout.vertex_bytes();
    Some(Plan { cap: cap as u32, cmd, idx, vtx, index_bytes: cap * layout.index_bytes(), end })
}

/// The parameter slots one draw publishes (`MESH_*_SLOT`): the cap and the three addresses.
pub(crate) fn slot_words(base: u64, plan: &Plan) -> [(u32, u64); 4] {
    [
        (MESH_CAP_SLOT, u64::from(plan.cap)),
        (MESH_CMD_SLOT, base + plan.cmd),
        (MESH_INDEX_SLOT, base + plan.idx),
        (MESH_VERTEX_SLOT, base + plan.vtx),
    ]
}

/// What dispatches the workgroups.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Work {
    Direct { x: u32, y: u32, z: u32 },
    /// Group counts in a buffer (`DispatchMesh` arguments, 3 x u32).
    Indirect { buffer: u64, offset: u64 },
}

/// The commands that replace one mesh draw (see the module doc). `restore` follows them.
pub(crate) fn sequence(
    scratch: &Scratch,
    plan: &Plan,
    work: Work,
    compute_bind: Command,
    compute_sets: Command,
    graphics_sets: Command,
    restore: Vec<Command>,
) -> Vec<Command> {
    let mut out = vec![mesh_scratch::barrier(Hazard::BeforeWrite)];
    if matches!(work, Work::Indirect { .. }) {
        out.push(mesh_scratch::zero(scratch.buffer, plan.cmd, scratch.zero, u64::from(plan.cap) * COMMAND_BYTES));
        out.push(mesh_scratch::barrier(Hazard::BeforeDispatch));
    }
    out.push(compute_bind);
    out.push(compute_sets);
    let draws = match work {
        Work::Direct { x, y, z } => {
            out.push(Command::Dispatch { x, y, z });
            (u64::from(x) * u64::from(y) * u64::from(z)).min(u64::from(plan.cap)) as u32
        }
        Work::Indirect { buffer, offset } => {
            out.push(Command::DispatchIndirect { buffer: victory_vulkan::stream::handles::buffer(buffer), offset });
            plan.cap
        }
    };
    out.push(mesh_scratch::barrier(Hazard::BeforeRead));
    out.push(graphics_sets);
    out.push(mesh_scratch::bind_index(scratch.buffer, plan.idx, plan.index_bytes));
    out.push(mesh_scratch::draw_indirect(scratch.buffer, plan.cmd, draws));
    out.extend(restore);
    out
}

/// A mesh program's slot geometry, from its translation (remembered by hash).
fn geometry(shader: &crate::pipeline::Shader) -> Option<SlotLayout> {
    static MEMO: OnceLock<Mutex<HashMap<String, Option<SlotLayout>>>> = OnceLock::new();
    let hash = shader.hash().to_string();
    if let Some(known) = MEMO.get_or_init(Default::default).lock().get(&hash) {
        return *known;
    }
    let layout = victory_shaders::fast_cache::translate_or_cached(shader.hash(), shader.container())
        .ok()
        .and_then(|(t, _)| SlotLayout::of(&t.mesh_pull));
    MEMO.get_or_init(Default::default).lock().insert(hash, layout);
    layout
}

/// A title's compute bind per list: put back after a mesh draw's own dispatch.
fn compute_binds() -> &'static Mutex<HashMap<usize, Option<Command>>> {
    static M: OnceLock<Mutex<HashMap<usize, Option<Command>>>> = OnceLock::new();
    M.get_or_init(Default::default)
}

/// The list bound `command` (or no pipeline) at the compute point.
pub(crate) fn note_compute_bind(this: This, command: Option<Command>) {
    if enabled() {
        compute_binds().lock().insert(this as usize, command);
    }
}

fn dropped(why: &str) {
    use std::sync::atomic::AtomicU64;
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        tracing::warn!(dropped = n, why, "a mesh draw was not recorded (compute mesh fallback)");
    }
}

/// Records one mesh draw through the fallback. `true` when the call is handled (including
/// "dropped because a pipeline is still compiling"), so the caller records nothing else.
pub(crate) fn record(this: This, work: Work) -> bool {
    use crate::list::roots;
    use victory_vulkan::stream::handles::{compute, graphics};
    let draw = crate::pipeline::draw_state::snapshot(this);
    let Some((gbind, shaders)) = draw.bind.as_ref() else { return true };
    if !mesh_scratch::is_bound(gbind) {
        return true;
    }
    let Some(mesh) = shaders.iter().find(|s| s.stage == "mesh") else { return true };
    let Some(layout) = geometry(mesh) else {
        dropped("no compute form");
        return true;
    };
    let Some(queue) = crate::record::shared() else { return true };
    let Some(scratch) = mesh_scratch::scratch(queue.device()) else { return true };
    let wanted = match work {
        Work::Direct { x, y, z } => u64::from(x) * u64::from(y) * u64::from(z),
        Work::Indirect { .. } => MAX_GROUPS,
    };
    if wanted == 0 {
        return true;
    }
    let Some(plan) = plan(layout, wanted, scratch.bytes) else {
        dropped("scratch too small for one meshlet");
        return true;
    };
    let _ab = crate::ab::list_scope(this as usize);
    let Some(cbind) = crate::pipeline::compute::bind_mesh_command(shaders) else { return true };
    let Some(slice) = roots::publish_with(this, &slot_words(scratch.address, &plan)) else { return true };
    let (Some(compute_sets), Some(graphics_sets)) = (
        crate::pipeline::vulkan::sets_command_for(slice, compute()),
        crate::pipeline::vulkan::sets_command_for(slice, graphics()),
    ) else {
        return true;
    };
    let mut restore = Vec::new();
    if let Some(own) = crate::pipeline::vulkan::sets_command_at(roots::ensure_published(this, false)) {
        restore.push(own);
    }
    if let Some(index) = draw.index.clone() {
        restore.push(index);
    }
    if let Some(Some(bind)) = compute_binds().lock().get(&(this as usize)).cloned() {
        restore.push(bind);
        if let Some(sets) = crate::pipeline::compute::sets_command(roots::ensure_published(this, true)) {
            restore.push(sets);
        }
    }
    let commands = sequence(&scratch, &plan, work, cbind, compute_sets, graphics_sets, restore);
    if let Some(mut list) = crate::list::vulkan(this) {
        list.stream_mut().extend(commands);
    }
    true
}

#[cfg(test)]
mod tests;
