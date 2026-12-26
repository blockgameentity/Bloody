//! Leaves out a stencil twin's copy when the depth image already holds the twin's bytes (`VICTORY_TWIN_WINDOW=1`, off by default).
//!
//! The title's `CS_MaterialTilesInitial` rewrites the depth plane of the 2560x1440 material mask through a UAV, and both its barriers name the
//! whole resource (range `ffffffff`), so [`super::barrier_planes`] cannot leave the stencil out: the stencil twin, unchanged since
//! `CS_GenerateMaterialMasks`, was copied a second time, 0.25 ms a frame on the RTX 4090 (w308).
//!
//! The first version judged one list's commands between the two barriers and skipped nothing in w309..w322: the title binds
//! the pipeline *before* the barrier that begins the window (w301, first frame: bind .437225, begin .437504, end .437666), so the window
//! held a dispatch of an unknown program. It also could not see what other lists did.
//!
//! Now the recorder only leaves a mark where a window begins ([`begin`]), and [`apply`] walks the commands of every submission
//! under the graphics submit lock, where their order is final. A pair (twin, depth image) is *stale* unless the last thing
//! that could touch either's stencil was a copy of the twin. A copy is left out only when its window's begin was seen and the pair is not
//! stale; whatever the walk does not understand makes it stale. A mark is a [`DepthCopy`] of no texels, taken out again here;
//! the frame dump and the capture look at a submission before this and still show marks and left-out copies:
//! capture and replay with the switch off.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_vulkan::command::Barrier;
use victory_vulkan::depth_copy::{DepthCopy, DepthCopyMode};
use victory_vulkan::stream::{ClearValue, Command, Stream, handles};

use super::This;

/// Programs that write no stencil twin. `CS_MaterialTilesInitial` stores to six images (table offsets 0xa0..0x140): the first is the depth
/// twin and the other five were none of this resource in w301 (`frame-jobs.txt`). That is a fact of the title's bindings, not of the program.
const DEPTH_ONLY: [&str; 1] = ["9c6a0916b376a83f"];

/// Why a pair is stale, or its copy was kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Why {
    /// No copy of this pair was seen yet, or what was known is forgotten.
    First,
    /// The window ended without a begin in submission order.
    NoBegin,
    /// A dispatch in the window of a program not known to write depth alone.
    Program,
    /// A command in the window that is not understood.
    Command,
    /// A pass with one of the images attached.
    Pass,
    Clear,
    Copy,
    /// A transition that discards the image.
    Discard,
    /// The recorder met a barrier it could not read: a begin may be missing.
    Unread,
}

const REASONS: [&str; 9] = ["first", "no_begin", "program", "command", "pass", "clear", "copy", "discard", "unread_barrier"];

static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
static KEPT: [AtomicU64; REASONS.len()] = [const { AtomicU64::new(0) }; REASONS.len()];
static WALK_NS: AtomicU64 = AtomicU64::new(0);
static UNREAD: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<State> = Mutex::new(State { pairs: Vec::new() });

/// Whether a walk at submission sees every command that runs, in order. Not with a compute lane of its own (two lanes have no one
/// order), with the isolator (it drops commands after the walk) or with `VICTORY_DISPATCH_REOPEN=0` (it drops copies inside a pass).
pub(super) fn one_order() -> bool {
    std::env::var_os("VICTORY_DISPATCH_REOPEN").is_none_or(|v| v != "0")
        && !crate::record::submit2::async_compute_enabled()
        && !crate::isolator::active()
}

/// The switch.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TWIN_WINDOW").is_some_and(|v| v == "1") && one_order();
        if on {
            crate::counters::register_provider(counts);
        }
        on
    })
}

fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("twin_window.stencil_left_out".into(), LEFT_OUT.load(Relaxed)));
    for (name, n) in REASONS.iter().zip(&KEPT) {
        out.push((format!("twin_window.stencil_kept.{name}"), n.load(Relaxed)));
    }
    out.push(("twin_window.walk_us".into(), WALK_NS.load(Relaxed) / 1000));
}

/// The mark to record where a barrier lets shaders write `resource`. `from_uav`: they already could before it.
/// `None`: nothing to mark (off, no stencil twin, or an image also filled from title memory outside any list).
pub(crate) fn begin(resource: This, from_uav: bool) -> Option<Command> {
    if !on() || super::UPLOADED.contains(resource as usize) {
        return None;
    }
    super::depth_twin::stencil_twin_copy(resource).map(|c| mark(c, from_uav))
}

fn mark(copy: DepthCopy, from_uav: bool) -> Command {
    Command::CopyDepthFromImage(DepthCopy { extent: (0, 0), src_offset: (u32::from(from_uav), 0), ..copy })
}

/// A barrier the recorder could not read: from here on every copy is kept.
pub(crate) fn barrier_unread() {
    if on() {
        UNREAD.store(true, Relaxed);
    }
}

/// A stencil twin was made: Vulkan may have given it or its target the handle of a destroyed image.
pub(super) fn twin_made(copy: &DepthCopy) {
    if on() {
        STATE.lock().pairs.retain(|p| !p.has(copy.src_image) && !p.has(copy.dst_image));
    }
}

/// A submission failed: nothing is known of what it did.
pub(crate) fn failed() {
    if on() {
        STATE.lock().pairs.clear();
    }
}

/// Takes the marks and the unneeded stencil copies out of a submission. Called in issue order, under the graphics submit lock.
pub(crate) fn apply(streams: &mut [Stream]) {
    if !on() {
        return;
    }
    let began = std::time::Instant::now();
    let unread = UNREAD.load(Relaxed);
    let mut state = STATE.lock();
    for stream in streams {
        let gone = state.walk(stream.commands(), unread, crate::frame_dump::pipeline_label, |kept| {
            let counter = kept.map_or(&LEFT_OUT, |why| &KEPT[why as usize]);
            counter.fetch_add(1, Relaxed);
        });
        if !gone.is_empty() {
            *stream = without(std::mem::take(stream), &gone);
        }
    }
    drop(state);
    WALK_NS.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
}

/// `stream` less the commands at `gone` (ascending).
fn without(stream: Stream, gone: &[usize]) -> Stream {
    let mut gone = gone.iter().copied().peekable();
    let left = stream.into_commands().into_iter().enumerate().filter(|(i, _)| gone.next_if_eq(i).is_none());
    Stream::from_commands(left.map(|(_, c)| c).collect())
}

/// A stencil twin and the depth image it is copied into.
struct Pair {
    src: handles::Image,
    dst: handles::Image,
    /// Shaders may write the twin: the begin of a window was seen, its end was not.
    open: bool,
    /// `None`: the image's stencil holds the twin's bytes.
    stale: Option<Why>,
}

impl Pair {
    fn has(&self, image: handles::Image) -> bool {
        self.src == image || self.dst == image
    }

    fn spoil(&mut self, why: Why) {
        self.stale.get_or_insert(why);
    }
}

/// What the submissions issued so far left in every pair.
struct State {
    pairs: Vec<Pair>,
}

impl State {
    fn pair(&mut self, copy: &DepthCopy) -> &mut Pair {
        let (src, dst) = (copy.src_image, copy.dst_image);
        let at = self.pairs.iter().position(|p| p.src == src && p.dst == dst).unwrap_or_else(|| {
            // Targets come and go; a forgotten pair costs one copy.
            if self.pairs.len() >= 64 {
                self.pairs.clear();
            }
            self.pairs.push(Pair { src, dst, open: false, stale: Some(Why::First) });
            self.pairs.len() - 1
        });
        &mut self.pairs[at]
    }

    /// `image` was written by something other than its pair's copy.
    fn wrote(&mut self, image: handles::Image, why: Why) {
        self.pairs.iter_mut().filter(|p| p.has(image)).for_each(|p| p.spoil(why));
    }

    fn spoil_open(&mut self, why: Why) {
        self.pairs.iter_mut().filter(|p| p.open).for_each(|p| p.spoil(why));
    }

    /// One command buffer's commands: the indices to take out. `decided` hears of each copy: why it stays, `None` = left out.
    /// `label`: a pipeline's `compute:<hash>(...)`.
    fn walk(
        &mut self,
        commands: &[Command],
        unread: bool,
        label: impl Fn(u64) -> Option<String>,
        mut decided: impl FnMut(Option<Why>),
    ) -> Vec<usize> {
        let mut gone = Vec::new();
        // The pipeline is often bound before the barrier that begins the window, so binds are followed everywhere.
        let mut compute = 0u64;
        // The depth image of the pass last opened: a copy inside it is followed by the rest of its draws.
        let mut attached = None;
        for (i, c) in commands.iter().enumerate() {
            match c {
                Command::BindPipeline { point, pipeline, .. } => {
                    if *point == handles::compute() {
                        compute = handles::pipeline_raw(*pipeline);
                    }
                }
                Command::Dispatch { .. } | Command::DispatchIndirect { .. } => {
                    if self.pairs.iter().any(|p| p.open && p.stale.is_none()) && !depth_only(label(compute)) {
                        self.spoil_open(Why::Program);
                    }
                }
                Command::CopyDepthFromImage(copy) if copy.mode == DepthCopyMode::Stencil8 => {
                    let pair = self.pair(copy);
                    if copy.extent == (0, 0) {
                        if copy.src_offset.0 != 0 && !pair.open {
                            pair.spoil(Why::NoBegin);
                        }
                        pair.open = true;
                        gone.push(i);
                        continue;
                    }
                    let why = if unread {
                        Some(Why::Unread)
                    } else if !pair.open {
                        Some(Why::NoBegin)
                    } else {
                        pair.stale
                    };
                    pair.open = false;
                    decided(why);
                    if why.is_none() {
                        gone.push(i);
                        continue;
                    }
                    pair.stale = (attached == Some(copy.dst_image)).then_some(Why::Pass);
                    // Another twin of the same image is no longer what the image holds.
                    let (src, dst) = (copy.src_image, copy.dst_image);
                    self.pairs.iter_mut().filter(|p| p.src != src && p.has(dst)).for_each(|p| p.spoil(Why::Copy));
                }
                // The other modes draw the depth plane and load the stencil (`depth_copy_plan`).
                Command::CopyDepthFromImage(copy) => {
                    let dst = copy.dst_image;
                    self.pairs.iter_mut().filter(|p| p.src == dst).for_each(|p| p.spoil(Why::Copy));
                }
                Command::BeginTarget { color, depth, .. } => {
                    attached = depth.map(|(image, _, _)| image);
                    for image in color.iter().map(|&(image, _, _)| image).chain(attached) {
                        self.wrote(image, Why::Pass);
                    }
                }
                // Names views, not images.
                Command::BeginRendering { .. } => self.pairs.iter_mut().for_each(|p| p.spoil(Why::Pass)),
                Command::EndRendering => attached = None,
                Command::ClearTarget { image, value, .. } => {
                    if !matches!(value, ClearValue::DepthStencil { stencil: None, .. }) {
                        self.wrote(*image, Why::Clear);
                    }
                }
                Command::ClearColorImage { image, .. } => self.wrote(*image, Why::Clear),
                Command::CopyImage { to, .. } => self.wrote(*to, Why::Copy),
                Command::CopyImageRegion(r) => self.wrote(r.to, Why::Copy),
                Command::CopyBufferToImage { image, .. } => self.wrote(*image, Why::Copy),
                Command::Barrier(barriers) => {
                    for b in barriers {
                        if let Barrier::Image { image, from, .. } = b
                            && *from == ash::vk::ImageLayout::UNDEFINED
                        {
                            self.wrote(*image, Why::Discard);
                        }
                    }
                }
                // State, and writes to buffers: no image changes.
                Command::PushConstants { .. }
                | Command::BindHeaps(_)
                | Command::SetDescriptorOffsets { .. }
                | Command::BindDescriptorSets { .. }
                | Command::PushDescriptorBuffer { .. }
                | Command::DispatchHint(_)
                | Command::SetViewport(_)
                | Command::SetScissor(_)
                | Command::SetStencilReference(_)
                | Command::Dynamic(_)
                | Command::BindVertexBuffers { .. }
                | Command::BindIndexBuffer { .. }
                | Command::CopyBuffer { .. }
                | Command::CopyMemory(_)
                | Command::CopyImageToBuffer(_)
                | Command::WriteTimestamp { .. } => {}
                // A draw's attachments were judged where its pass opened; inside a window it may also write the twin.
                _ => self.spoil_open(Why::Command),
            }
        }
        gone
    }
}

/// Whether the program of pipeline label `label` writes no more than the depth plane.
fn depth_only(label: Option<String>) -> bool {
    label.is_some_and(|l| l.strip_prefix("compute:").is_some_and(|h| DEPTH_ONLY.iter().any(|d| h.starts_with(d))))
}

#[cfg(test)]
#[path = "twin_window_tests.rs"]
mod tests;
