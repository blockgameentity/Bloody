//! Serves stencil views from the `R8_UINT` twin and fills the real stencil plane only before something uses it
//! (`VICTORY_STENCIL_LAZY`, on by default, `=0` = off, runtime, no warm).
//!
//! `CS_GenerateMaterialMasks` writes the stencil of the 2560x1440 lighting mask (DXGI 118, `D24_UNORM_S8_UINT` here) through its
//! twin, and every UAV end copied the twin into the plane: ~250 us, twice a frame. No draw tests that stencil (w242..w301); six
//! compute programs read it through a stencil view (DXGI 120). With the switch the view shows the twin ([`serve`]), and the copies the
//! recorder leaves at the UAV ends become marks: [`apply`] walks every submission under the graphics submit lock, where the order is
//! final, and keeps for each pair (twin, plane) which side is *newest*.
//!
//! - A mark makes the twin newest; its copy is taken out and a barrier for the twin stays (the copy's own barrier used to order it).
//! - A draw that may test the stencil, or a copy out of the plane, gets the copy just before it.
//! - A stencil clear, a draw that may write stencil or a copy into the plane makes the plane newest; it is copied back into the
//!   twin before the next command that could sample it.
//!
//! A new twin is cleared before anything uses it: a plane that was never written has nothing to copy into it. What a failed submission
//! did to the pairs is taken back, and a copy the recorder had to refuse is owed again.
//!
//! The twin is made at the first stencil *view*, not at the first UAV, so no descriptor names the plane of a served image. Where one
//! does ([`plane_viewed`]) its image's copies stay where they were. What the walk does not know counts as a use.
//! A dump of the attachment itself (not of a view) may show an old stencil plane.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;
use parking_lot::Mutex;
use victory_vulkan::command::Barrier;
use victory_vulkan::depth_copy::{DepthCopy, DepthCopyMode};
use victory_vulkan::device::Device;
use victory_vulkan::dynamic::DynamicState;
use victory_vulkan::stream::{ClearValue, Command, Stream, handles};
use victory_vulkan::view_shape::ViewShape;

use super::{TARGETS, This, UPLOADED};

/// What a walk decided, as counter indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Did {
    /// A copy at a UAV end that was taken out.
    LeftOut,
    /// Copies kept at a UAV end: a descriptor names the plane; two twins share one plane.
    KeptPlaneView,
    KeptShared,
    /// Copies made on demand, twin to plane.
    ForDraw,
    ForClear,
    ForCopy,
    ForPlaneView,
    /// The plane into the twin.
    Back,
    /// A new twin's own clear.
    Cleared,
    /// A copy the recorder could not make; it is owed again.
    Refused,
}

const NAMES: [&str; 10] = [
    "left_out",
    "kept.plane_view",
    "kept.shared",
    "demand.draw",
    "demand.clear",
    "demand.copy",
    "demand.plane_view",
    "back",
    "twin_cleared",
    "refused",
];

static DID: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];
static SERVED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static WALK_NS: AtomicU64 = AtomicU64::new(0);
static STATE: Mutex<State> = Mutex::new(State::new());

/// The switch. Off where the submissions have no one order ([`super::twin_window::one_order`]) and with a frame capture, which
/// describes no stencil twin.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_STENCIL_LAZY").is_none_or(|v| v != "0")
            && super::twin_window::one_order()
            && crate::framecap::dir().is_none();
        if on {
            crate::counters::register_provider(counts);
            victory_vulkan::stencil_copy::watch_refusals();
        }
        on
    })
}

fn counts(out: &mut Vec<(String, u64)>) {
    for (name, n) in NAMES.iter().zip(&DID) {
        out.push((format!("stencil_lazy.{name}"), n.load(Relaxed)));
    }
    out.push(("stencil_lazy.views_served".into(), SERVED.load(Relaxed)));
    out.push(("stencil_lazy.views_refused".into(), REFUSED.load(Relaxed)));
    out.push(("stencil_lazy.walk_us".into(), WALK_NS.load(Relaxed) / 1000));
}

/// Whether stencil views of such an image come from a twin: a mask the title writes through UAVs. The scene depth
/// (`D32_SFLOAT_S8_UINT`) stays out: draws write its stencil, and each pass would cost a copy back.
fn eligible(format: vk::Format, mips: u32, layers: u32, flags: u32, shape: ViewShape) -> bool {
    const UNORDERED_ACCESS: u32 = 4;
    format == vk::Format::D24_UNORM_S8_UINT && mips == 1 && layers == 1 && flags & UNORDERED_ACCESS != 0 && shape.is_plain()
}

/// The twin's view for a stencil view (with `shape`'s mapping) of committed texture `resource`, whose image exists. The twin is
/// made here if it does not. `None`: the caller hands out the plane, which is noted.
pub(super) fn serve(device: &Device, resource: This, shape: ViewShape) -> Option<u64> {
    let raw = try_serve(device, resource, shape);
    if raw.is_none() {
        plane_viewed(resource as usize);
    }
    raw
}

fn try_serve(device: &Device, resource: This, shape: ViewShape) -> Option<u64> {
    let key = resource as usize;
    let flags = crate::resource::texture_memory(resource)?.1.shape_summary().5;
    let image = TARGETS.with_ref(key, |t| std::sync::Arc::clone(&t.image))?;
    let d = image.description();
    // An image also filled from title memory changes outside every list.
    if UPLOADED.contains(key) || !eligible(d.format, d.mip_levels(), d.array_layers(), flags, shape) {
        return None;
    }
    const X24_G8_UAV: u32 = 62;
    super::depth_twin::storage_view_for_depth(device, key, &image, X24_G8_UAV, 0, ViewShape::PLAIN)?;
    let raw = TARGETS.with_mut(key, |t| t.stencil_uav_twin.as_mut()?.sampled_view(device, shape.swizzle)).flatten()?;
    SERVED.fetch_add(1, Relaxed);
    Some(raw)
}

/// A descriptor names the stencil plane of target `key`: from now on that plane must be current whenever a shader may read it.
pub(crate) fn plane_viewed(key: usize) {
    if !on() {
        return;
    }
    let Some(image) = TARGETS.with_ref(key, |t| handles::image(t.image.raw())) else { return };
    REFUSED.fetch_add(1, Relaxed);
    let mut state = STATE.lock();
    if !state.plane_views.contains(&image) {
        state.plane_views.push(image);
    }
}

/// A stencil twin was made. What the plane holds is copied into it first.
pub(super) fn made(copy: &DepthCopy) {
    if on() {
        STATE.lock().made(copy);
    }
}

/// A stencil twin's image is about to be destroyed; its handle may come back as another image.
pub(super) fn gone(twin: handles::Image) {
    if on() {
        STATE.lock().twin_gone(twin);
    }
}

/// The stencil plane of a retired target is about to be destroyed; its handle may come back as another image.
pub(super) fn plane_gone(plane: &std::sync::Arc<victory_vulkan::image::Image>) {
    // Another target may share the image and its descriptors.
    if on() && std::sync::Arc::strong_count(plane) == 1 {
        STATE.lock().plane_gone(handles::image(plane.raw()));
    }
}

/// The submission [`apply`] walked last did not run. Same lock as [`apply`].
pub(crate) fn failed() {
    if on() {
        // Its refused copies are taken back with the rest.
        victory_vulkan::stencil_copy::take_refused();
        STATE.lock().failed();
    }
}

/// Rewrites a submission's stencil copies. Called in issue order, under the graphics submit lock.
pub(crate) fn apply(streams: &mut [Stream]) {
    if !on() {
        return;
    }
    let began = std::time::Instant::now();
    let count = |did: Did| {
        DID[did as usize].fetch_add(1, Relaxed);
    };
    let refused = victory_vulkan::stencil_copy::take_refused();
    let mut state = STATE.lock();
    state.begin(&refused, count);
    if !state.pairs.is_empty() {
        for stream in streams {
            let edits = state.walk(stream.commands(), count);
            if !edits.is_empty() {
                *stream = Stream::from_commands(edited(std::mem::take(stream).into_commands(), edits));
            }
        }
    }
    drop(state);
    WALK_NS.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
}

/// One change to a command list, at an index of the old list.
enum Edit {
    Remove,
    /// Before the command at the index (at its end for the length).
    Insert(Command),
}

/// `commands` with `edits` (ascending by index) made.
fn edited(commands: Vec<Command>, edits: Vec<(usize, Edit)>) -> Vec<Command> {
    let mut out = Vec::with_capacity(commands.len() + edits.len());
    let mut edits = edits.into_iter().peekable();
    let mut at = |i: usize, out: &mut Vec<Command>| {
        let mut keep = true;
        while let Some((_, edit)) = edits.next_if(|(j, _)| *j == i) {
            match edit {
                Edit::Remove => keep = false,
                Edit::Insert(c) => out.push(c),
            }
        }
        keep
    };
    let len = commands.len();
    for (i, c) in commands.into_iter().enumerate() {
        if at(i, &mut out) {
            out.push(c);
        }
    }
    at(len, &mut out);
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Same,
    Twin,
    Plane,
}

/// A stencil twin and the plane it stands for.
struct Pair {
    /// The copy twin -> plane, as the recorder makes it.
    copy: DepthCopy,
    newest: Side,
    /// The twin holds defined bytes: its clear was put into a submission.
    cleared: bool,
}

impl Pair {
    fn back(&self) -> Command {
        let c = self.copy;
        Command::CopyDepthFromImage(DepthCopy {
            src_image: c.dst_image,
            src_view: c.dst_view,
            src_format: c.dst_format,
            dst_image: c.src_image,
            dst_view: c.src_view,
            dst_format: c.src_format,
            ..c
        })
    }
}

/// What a pass has as its depth-stencil attachment.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Attached {
    None,
    Image(handles::Image),
    /// A pass that names views, not images.
    Unknown,
}

impl Attached {
    fn is(self, image: handles::Image) -> bool {
        self == Attached::Unknown || self == Attached::Image(image)
    }
}

/// The dynamic stencil state of a command list. `None`: not set in it, so anything.
#[derive(Default)]
struct Stencil {
    test: Option<bool>,
    write_mask: Option<u32>,
    /// Front and back: every operation is `KEEP`.
    keeps: [Option<bool>; 2],
}

impl Stencil {
    fn note(&mut self, state: &DynamicState) {
        match state {
            DynamicState::StencilTest(on) => self.test = Some(*on),
            DynamicState::StencilWriteMask(mask) => self.write_mask = Some(*mask),
            DynamicState::StencilOp { faces, fail, pass, depth_fail, .. } => {
                let keeps = [fail, pass, depth_fail].iter().all(|op| **op == vk::StencilOp::KEEP);
                for (at, face) in [vk::StencilFaceFlags::FRONT, vk::StencilFaceFlags::BACK].into_iter().enumerate() {
                    if faces.contains(face) {
                        self.keeps[at] = Some(keeps);
                    }
                }
            }
            _ => {}
        }
    }

    fn tests(&self) -> bool {
        self.test != Some(false)
    }

    fn writes(&self) -> bool {
        self.tests() && self.write_mask.is_none_or(|m| m & 0xff != 0) && self.keeps != [Some(true); 2]
    }
}

/// What the submissions issued so far left in every pair.
struct State {
    pairs: Vec<Pair>,
    /// Images whose stencil plane a descriptor names.
    plane_views: Vec<handles::Image>,
    /// Each pair (by twin) as it was before the last submission: its newest side, and whether it was cleared.
    before: Vec<(handles::Image, Side, bool)>,
}

/// Makes `twin`'s last shader writes visible to every shader and to the copies.
fn written(twin: handles::Image) -> Command {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let readers = S::PRE_RASTERIZATION_SHADERS | S::FRAGMENT_SHADER | S::COMPUTE_SHADER | S::COPY;
    twin_barrier(twin, (S::COMPUTE_SHADER, A::SHADER_WRITE), (readers, A::SHADER_READ | A::TRANSFER_READ))
}

/// Orders everything after a new twin's clear.
fn cleared(twin: handles::Image) -> Command {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let users = S::PRE_RASTERIZATION_SHADERS | S::FRAGMENT_SHADER | S::COMPUTE_SHADER | S::ALL_TRANSFER;
    let access = A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE;
    twin_barrier(twin, (S::ALL_TRANSFER, A::TRANSFER_WRITE), (users, access))
}

/// Holds the next UAV writes to `twin` back until a copy out of it is done.
fn copied(twin: handles::Image) -> Command {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    twin_barrier(twin, (S::COPY, A::NONE), (S::COMPUTE_SHADER, A::SHADER_READ | A::SHADER_WRITE))
}

fn twin_barrier(
    image: handles::Image,
    (src, src_access): (vk::PipelineStageFlags2, vk::AccessFlags2),
    (dst, dst_access): (vk::PipelineStageFlags2, vk::AccessFlags2),
) -> Command {
    let (from, to) = (vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL);
    Command::Barrier(vec![Barrier::Image { image, aspect: vk::ImageAspectFlags::COLOR, from, to, src, dst, src_access, dst_access }])
}

/// The edits of one walk, and who counts them.
struct Out<F> {
    edits: Vec<(usize, Edit)>,
    did: F,
}

impl<F: FnMut(Did)> Out<F> {
    fn insert(&mut self, at: usize, command: Command) {
        self.edits.push((at, Edit::Insert(command)));
    }

    /// Makes `pair`'s plane current before command `at`.
    fn demand(&mut self, at: usize, pair: &mut Pair, why: Did) {
        if pair.newest == Side::Twin {
            self.insert(at, Command::CopyDepthFromImage(pair.copy));
            self.insert(at, copied(pair.copy.src_image));
            pair.newest = Side::Same;
            (self.did)(why);
        }
    }
}

impl State {
    const fn new() -> State {
        State { pairs: Vec::new(), plane_views: Vec::new(), before: Vec::new() }
    }

    /// A submission begins. `refused`: the copies (from, to) of the last one that the recorder could not make.
    fn begin(&mut self, refused: &[(handles::Image, handles::Image)], mut did: impl FnMut(Did)) {
        for &(from, to) in refused {
            // A side that was written after the lost copy is newest already.
            for p in self.pairs.iter_mut().filter(|p| p.newest == Side::Same) {
                let ends = (p.copy.src_image, p.copy.dst_image);
                p.newest = if ends == (from, to) {
                    Side::Twin
                } else if ends == (to, from) {
                    Side::Plane
                } else {
                    continue;
                };
                did(Did::Refused);
            }
        }
        self.before.clear();
        self.before.extend(self.pairs.iter().map(|p| (p.copy.src_image, p.newest, p.cleared)));
    }

    /// Nothing of the last submission ran.
    fn failed(&mut self) {
        for (twin, newest, cleared) in self.before.drain(..) {
            for p in self.pairs.iter_mut().filter(|p| p.copy.src_image == twin) {
                (p.newest, p.cleared) = (newest, cleared);
            }
        }
    }

    fn twin_gone(&mut self, twin: handles::Image) {
        self.pairs.retain(|p| p.copy.src_image != twin);
        self.before.retain(|b| b.0 != twin);
    }

    fn plane_gone(&mut self, plane: handles::Image) {
        self.plane_views.retain(|i| *i != plane);
    }

    fn made(&mut self, copy: &DepthCopy) {
        self.twin_gone(copy.src_image);
        self.pairs.push(Pair { copy: *copy, newest: Side::Plane, cleared: false });
    }

    /// `image`'s stencil plane is written before anything else reads it: all of it, or a part (`whole` false).
    fn plane_written<F: FnMut(Did)>(&mut self, at: usize, image: handles::Image, whole: bool, why: Did, out: &mut Out<F>) {
        for p in self.pairs.iter_mut().filter(|p| p.copy.dst_image == image) {
            if !whole {
                out.demand(at, p, why);
            }
            p.newest = Side::Plane;
        }
    }

    /// Walks one command buffer's commands and returns the changes, ascending by index.
    fn walk(&mut self, commands: &[Command], did: impl FnMut(Did)) -> Vec<(usize, Edit)> {
        let mut out = Out { edits: Vec::new(), did };
        let mut attached = Attached::None;
        let mut stencil = Stencil::default();
        // A new twin holds whatever its memory held, and its plane may have nothing to copy into it.
        for p in self.pairs.iter_mut().filter(|p| !p.cleared) {
            let (image, layout) = (p.copy.src_image, vk::ImageLayout::GENERAL);
            out.insert(0, Command::ClearColorImage { image, layout, color: [0.0; 4] });
            out.insert(0, cleared(image));
            p.cleared = true;
            (out.did)(Did::Cleared);
        }
        // A view of a plane handed out since the last submission: the plane has to be right from here on.
        for p in self.pairs.iter_mut().filter(|p| self.plane_views.contains(&p.copy.dst_image)) {
            out.demand(0, p, Did::ForPlaneView);
        }
        for (i, c) in commands.iter().enumerate() {
            // Draws of the pass that wrote the plane cannot sample it before a barrier; everything else may.
            let inside = matches!(kind(c), Kind::Draw | Kind::State);
            for p in self.pairs.iter_mut().filter(|p| p.newest == Side::Plane) {
                if !(inside && attached.is(p.copy.dst_image)) {
                    out.insert(i, p.back());
                    p.newest = Side::Same;
                    (out.did)(Did::Back);
                }
            }
            match c {
                Command::Dynamic(state) => stencil.note(state),
                Command::BeginTarget { depth, .. } => {
                    attached = depth.map_or(Attached::None, |(image, _, _)| Attached::Image(image));
                }
                Command::BeginRendering { .. } => attached = Attached::Unknown,
                Command::EndRendering => attached = Attached::None,
                Command::CopyDepthFromImage(copy) if copy.mode == DepthCopyMode::Stencil8 && copy.extent != (0, 0) => {
                    self.uav_ended(i, copy, &mut out);
                }
                // The other modes read and write the depth plane alone.
                Command::CopyDepthFromImage(_) => {}
                Command::ClearTarget { image, value, area, .. } => {
                    if !matches!(value, ClearValue::DepthStencil { stencil: None, .. }) {
                        let whole = area.as_ref().is_none_or(|a| a.is_full());
                        self.plane_written(i, *image, whole, Did::ForClear, &mut out);
                    }
                }
                Command::CopyImage { from, to, .. } => self.copied(i, Some(*from), Some(*to), &mut out),
                Command::CopyImageRegion(r) => self.copied(i, Some(r.from), Some(r.to), &mut out),
                Command::CopyBufferToImage { image, .. } => self.copied(i, None, Some(*image), &mut out),
                Command::CopyImageToBuffer(r) if r.stencil => self.copied(i, Some(r.image), None, &mut out),
                Command::ClearColorImage { image, .. } => self.twin_written(*image),
                _ if kind(c) == Kind::Draw && stencil.tests() => {
                    for p in self.pairs.iter_mut().filter(|p| attached.is(p.copy.dst_image)) {
                        out.demand(i, p, Did::ForDraw);
                        if stencil.writes() {
                            p.newest = Side::Plane;
                        }
                    }
                }
                _ => {}
            }
        }
        for p in self.pairs.iter_mut().filter(|p| p.newest == Side::Plane) {
            out.insert(commands.len(), p.back());
            p.newest = Side::Same;
            (out.did)(Did::Back);
        }
        out.edits
    }

    fn twin_written(&mut self, image: handles::Image) {
        self.pairs.iter_mut().filter(|p| p.copy.src_image == image).for_each(|p| p.newest = Side::Twin);
    }

    fn copied<F: FnMut(Did)>(&mut self, at: usize, from: Option<handles::Image>, to: Option<handles::Image>, out: &mut Out<F>) {
        for p in self.pairs.iter_mut().filter(|p| Some(p.copy.dst_image) == from) {
            out.demand(at, p, Did::ForCopy);
        }
        if let Some(to) = to {
            self.plane_written(at, to, false, Did::ForCopy, out);
            self.twin_written(to);
        }
    }

    /// The recorder's copy at the end of the UAV writes to a twin.
    fn uav_ended<F: FnMut(Did)>(&mut self, at: usize, copy: &DepthCopy, out: &mut Out<F>) {
        let (twin, plane) = (copy.src_image, copy.dst_image);
        // An unknown twin: its copy stays as it is.
        let Some(mine) = self.pairs.iter().position(|p| p.copy.src_image == twin && p.copy.dst_image == plane) else { return };
        let shared = self.pairs.iter().filter(|p| p.copy.dst_image == plane).count() > 1;
        out.insert(at, written(twin));
        let kept = if self.plane_views.contains(&plane) {
            Some(Did::KeptPlaneView)
        } else {
            shared.then_some(Did::KeptShared)
        };
        if kept.is_none() {
            out.edits.push((at, Edit::Remove));
            self.pairs[mine].newest = Side::Twin;
        } else {
            for (i, p) in self.pairs.iter_mut().enumerate().filter(|(_, p)| p.copy.dst_image == plane) {
                p.newest = if i == mine { Side::Same } else { Side::Plane };
            }
        }
        (out.did)(kept.unwrap_or(Did::LeftOut));
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Draw,
    /// Sets state; samples nothing and ends no pass.
    State,
    Other,
}

fn kind(c: &Command) -> Kind {
    match c {
        Command::Draw { .. }
        | Command::DrawIndexed { .. }
        | Command::DrawIndirect { .. }
        | Command::DrawIndexedIndirect { .. }
        | Command::DrawIndirectCount { .. }
        | Command::DrawIndexedIndirectCount { .. }
        | Command::DrawMeshTasks { .. }
        | Command::DrawMeshTasksIndirect { .. }
        | Command::DrawMeshTasksIndirectCount { .. }
        | Command::MultiDraw { .. }
        | Command::MultiDrawIndexed { .. } => Kind::Draw,
        Command::BindPipeline { .. }
        | Command::PushConstants { .. }
        | Command::BindHeaps(_)
        | Command::SetDescriptorOffsets { .. }
        | Command::BindDescriptorSets { .. }
        | Command::PushDescriptorBuffer { .. }
        | Command::SetViewport(_)
        | Command::SetScissor(_)
        | Command::SetStencilReference(_)
        | Command::Dynamic(_)
        | Command::BindVertexBuffers { .. }
        | Command::BindIndexBuffer { .. }
        | Command::DispatchHint(_)
        | Command::WriteTimestamp { .. }
        // The end itself samples nothing; what follows it gets the copy, outside the pass.
        | Command::EndRendering
        // Clears of the open pass's attachments: a copy between them and its draws would split it.
        | Command::ClearTarget { .. } => Kind::State,
        _ => Kind::Other,
    }
}

#[cfg(test)]
#[path = "twin_stencil_tests.rs"]
mod tests;
