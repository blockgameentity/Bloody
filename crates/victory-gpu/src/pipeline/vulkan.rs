//! A title pipeline on this target's Vulkan device: what a console
//! `SetPipelineState` is worth here.
//!
//! Without this, a bind was a counter: `list/state.rs` records how many times
//! the title *asked* to bind a pipeline, and `CommandBuffer::can_draw` refuses
//! every draw because no `vkCmdBindPipeline` was ever recorded. The frame line
//! said so -- "0 rendering passes opened, 0 pipelines bound (a draw needs one
//! of each)" -- and named only the half it could not fix.
//!
//! This is that half. A title pipeline's containers are translated to SPIR-V
//! by the emitter every host already has, made into modules on the recorder's
//! own device, and fixed into a `victory_vulkan::pipeline::Pipeline` against
//! the layout every emitted module declares. Doing it on the first *bind*
//! rather than at creation is decision 0007's: the title creates tens of
//! thousands of pipelines while it loads and draws with a few thousand. Each
//! is kept for the life of the process (a bound pipeline's handle is named by
//! streams still in flight, so it is never destroyed), which leaks one
//! `VkPipeline` per pipeline the title ever binds and nothing else.
//!
//! What this does not do yet: the rendering pass. A bind is legal outside one,
//! and the counter it moves is the half of the blocked reason this module owns.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

use victory_vulkan::device::Device;
use victory_vulkan::pipeline::{Bound, Graphics, Layout, Pipeline, Stage};
use victory_vulkan::stream::Command;
use victory_vulkan::stream::handles::Point;

use super::Shader;

/// Every pipeline made so far, by the stages and hashes it is built from.
/// An entry with `None` is a pipeline that was asked for and refused, kept so
/// that a title binding it every frame costs one lookup and no second warning.
static MADE: OnceLock<Mutex<HashMap<String, Option<Arc<Pipeline>>>>> = OnceLock::new();

/// The layout every emitted module is written against.
static LAYOUT: OnceLock<Option<Layout>> = OnceLock::new();

/// The descriptor sets every pipeline binds, and the parameters block they
/// point at: one per process, alongside [`MADE`], so a set outlives every
/// stream still in flight that names it.
///
/// It is one `Bound` for all pipelines because they share one `Layout`, and a
/// descriptor set is compatible with exactly the layout it was allocated from.
/// The parameters block inside it is zeroed and nothing writes it yet, which
/// is the whole of what this change claims: the draw is no longer refused for
/// having no set bound.
pub(super) static BOUND: OnceLock<Option<Arc<Bound>>> = OnceLock::new();

/// Pipelines made, and refused, since the start: what a report says instead of
/// leaving a pipeline that never appeared to be guessed at.
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Pipelines asked for before any pass existed: not failures, but not
/// pipelines either. A report distinguishes the two.
static WITHOUT_FORMATS: AtomicU64 = AtomicU64::new(0);

/// How many binds arrived before a pass existed, so a report can say the
/// difference between "refused" and "not yet".
pub(crate) fn waiting() -> u64 {
    WITHOUT_FORMATS.load(Ordering::Relaxed)
}

/// `(made, refused)`.
pub(crate) fn counts() -> (u64, u64) {
    (
        COUNTS[0].load(Ordering::Relaxed),
        COUNTS[1].load(Ordering::Relaxed),
    )
}

/// The bind command for the pipeline the title last set, whatever list it was
/// set on.
///
/// A console title's pipeline state is *title-wide*; Vulkan's is per command
/// buffer, and `Record::execute_streams` gives each list its own buffer. The
/// stream dump makes the consequence plain: the lists that draw read
/// `end_rendering,begin_target,draw` with **no bind at all**, because the bind
/// went to whichever list `SetPipelineState` was called on. Replaying a bind
/// differently inside one stream cannot bridge two buffers.
///
/// So the bind is kept as state and re-emitted into each list as it is
/// submitted, which is the only place that can still change the buffer.
///
/// Keyed by nothing on purpose: an earlier version keyed it by the title
/// pipeline's address and never matched (`have_command=false`), because an
/// interface query can hand back a different pointer for the same object.
/// The shaders travel with it, not just the command: a pipeline is fixed to the
/// attachment formats of the pass it was made for under dynamic rendering, and
/// a pass with a depth attachment will not take one made without it
/// (`VUID-vkCmdDraw-dynamicRenderingUnusedAttachments-08914`). The list a bind
/// is re-inserted into knows those formats; the remembered command does not.
static LAST_BIND: Mutex<Option<(Command, Vec<Arc<Shader>>)>> = Mutex::new(None);

/// The topology class [`LAST_BIND`] was made for, so a list it is re-inserted
/// into gets the pipeline of the same primitive (`super::topology`).
static LAST_TOPOLOGY: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(4);

/// Remembers `command` as the bind in force for later lists, and the shaders
/// it was made from.
pub(crate) fn remember_bind(shaders: &[Arc<Shader>], command: Command) {
    super::probe::wrote(0);
    LAST_TOPOLOGY.store(super::topology::current(), Ordering::Relaxed);
    *LAST_BIND.lock() = Some((command, shaders.to_vec()));
}

/// The pipeline (its shader hashes) each command list last bound itself: what
/// [`crossed`] holds a re-bind from the process-wide [`current_bind`] against.
static LIST_BINDS: Mutex<Option<std::collections::HashMap<usize, Vec<String>>>> = Mutex::new(None);

/// Notes the pipeline `list` bound.
pub(crate) fn note_list_bind(list: usize, shaders: &[Arc<Shader>]) {
    let hashes = shaders.iter().map(|s| s.hash().to_owned()).collect();
    LIST_BINDS.lock().get_or_insert_with(Default::default).insert(list, hashes);
}

/// Whether re-binding `shaders` on `list` (a topology or stride change takes
/// the bind in force process-wide) re-binds a pipeline another list bound,
/// not `list`'s own: counted, the first few named with their thread.
pub(crate) fn crossed(list: usize, shaders: &[Arc<Shader>]) -> bool {
    let own = LIST_BINDS.lock().as_ref().and_then(|m| m.get(&list).cloned());
    let Some(own) = own else {
        return false;
    };
    let these: Vec<String> = shaders.iter().map(|s| s.hash().to_owned()).collect();
    if own == these {
        return false;
    }
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        tracing::warn!(
            n,
            list = format_args!("{list:#x}"),
            own = ?own,
            rebinding = ?these,
            thread = ?std::thread::current().name(),
            "a re-bind takes another list's pipeline (the bind in force is process-wide)"
        );
    }
    true
}

/// The bind in force and its shaders, if a title pipeline has been made one.
pub(crate) fn current_bind() -> Option<(Command, Vec<Arc<Shader>>)> {
    LAST_BIND.lock().clone()
}

/// One warning per distinct refusal: a title that binds a pipeline it cannot
/// have does so every frame.
pub(super) fn refused(shaders: &[Arc<Shader>], why: &str) {
    super::compute::dump_refused(shaders);
    let n = COUNTS[1].fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        tracing::warn!(stages = ?shaders, why, "no Vulkan pipeline for a title pipeline");
    }
}

/// The stream command that binds the pipeline standing for `shaders`, making
/// it on first use, or `None` where this target cannot make one.
///
/// Always on: a title pipeline that is not translated is a draw that never
/// happens, so the translation is part of the bind rather than a switch. It
/// was one while every pipeline the first frames bind was refused -- a
/// `VICTORY_VULKAN_PIPELINES=0` comparison was the only way to boot at all --
/// and now that the emitter gets through them the switch has nothing left to
/// compare.
///
/// The pass is part of the pipeline: under dynamic rendering a pipeline's
/// attachment formats are checked against the pass it is drawn in, so the
/// formats the title's last `OMSetRenderTargets` named are what this builds
/// it for, and two passes with different formats are two pipelines.
pub(crate) fn bind_command(shaders: &[Arc<Shader>]) -> Option<Command> {
    if shaders.is_empty() {
        return None;
    }
    // The formats of the pass this bind will be drawn in, which are the
    // target formats the title last set -- never the window's.
    //
    // There is no swapchain in this path: the title draws into its own
    // targets, and a pipeline whose colour attachment is the *window's*
    // format while the pass names `R32G32B32A32_SFLOAT` is exactly what
    // `vkCmdDraw-None-08600` and `-08910`/`-08914`
    // (`dynamicRenderingUnusedAttachments`) report. Measured: the first
    // pipeline a title binds is built with `formats=None` -- the window's
    // format -- and every draw in the pass it is bound into is refused.
    //
    // A title that binds before it has set any target has no pass to build
    // for, and a pipeline built against a guess is worse than none: the draw
    // is refused by name here rather than by the driver later.
    // No target formats yet: refused for now, and made for real when a pass
    // opens.
    //
    // The title binds its pipelines before its first `OMSetRenderTargets`, so
    // at that moment there is no pass to build for -- and a pipeline built for
    // the window's format instead is `vkCmdDraw-None-08600`, which is what the
    // first version did. The answer is neither: refuse *now* and let the next
    // bind that arrives after a pass opens build it, which is what `MADE`'s
    // "refused" entry has to stop being.
    let Some((color, depth)) = crate::target::formats() else {
        // Not remembered as a refusal: this one is expected, and the same
        // pipeline is made on the next bind once a pass exists.
        if std::env::var_os("VICTORY_PIPELINE_WAIT").is_some() {
            tracing::info!(shaders = ?shaders, "a pipeline waits for its first pass");
        }
        WITHOUT_FORMATS.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    super::probe::reading("bind_command");
    bind_for(shaders, &color, depth, super::topology::current())
}

/// The stream command that binds the pipeline standing for `shaders` **in a
/// pass with these attachment formats**, making it on first use.
///
/// Separate from [`bind_command`] because the formats are the pass's, and a
/// caller that is inserting a bind into a list knows which pass it is inserting
/// into. Two passes of one title pipeline are two host pipelines.
pub(crate) fn bind_for(
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
) -> Option<Command> {
    if shaders.is_empty() || super::skipped_among(shaders).is_some() {
        return None;
    }
    let key = key_with_vertex(
        shaders,
        color,
        depth,
        topology,
        STRIDE.lock().unwrap_or(0),
        &input_elements(),
    );
    let mut made = MADE.get_or_init(|| Mutex::new(HashMap::new())).lock();
    made.entry(key)
        .or_insert_with(|| make(shaders, color, depth, topology))
        .as_ref()
        .map(|pipeline| pipeline.bind_command())
}

/// The bind for the pass `command` opens, when `command` says what its
/// attachment formats are, or `None` when it does not.
///
/// `BeginTarget` names the images and their formats; `BeginRendering` names
/// views only. A caller inserting a bind into a list has the opening command in
/// hand and this is the whole of what it can say about which pipeline is legal
/// there.
pub(crate) fn bind_in(shaders: &[Arc<Shader>], command: &Command) -> Option<Command> {
    let Command::BeginTarget { color, depth, .. } = command else {
        return None;
    };
    // `as_raw` rather than the type's name: this crate has no `ash`, and a
    // format is a word here for the same reason it is one in `key`.
    let color: Vec<i32> = color.iter().map(|(_, _, format)| format.as_raw()).collect();
    bind_for(
        shaders,
        &color,
        depth.map(|(_, _, format)| format.as_raw()),
        LAST_TOPOLOGY.load(Ordering::Relaxed),
    )
}

/// The command that binds the descriptor sets every pipeline here uses, or
/// `None` where they could not be made.
///
/// It follows [`bind_command`]'s pipeline bind and goes nowhere without it: a
/// draw with a pipeline bound and none of its sets is
/// `VUID-vkCmdDraw-None-08600`, which is what every draw recorded before this
/// was. The layout is the same one for every pipeline ([`LAYOUT`]) and so are
/// the sets ([`BOUND`]), which is why this takes no arguments.
pub(crate) fn sets_command() -> Option<Command> {
    sets_command_at(victory_vulkan::pipeline::last_parameters_offset())
}

pub(crate) use super::textures::{bind_placed_texture, bind_sampled_texture};

/// Same as [`sets_command`], binding the parameters ring at `offset`.
pub(crate) fn sets_command_at(offset: u32) -> Option<Command> {
    sets_command_for(offset, victory_vulkan::stream::handles::graphics())
}

/// [`sets_command_at`] at either bind point: a dispatch reads its sets from
/// the compute point, which a graphics bind does not touch.
pub(crate) fn sets_command_for(offset: u32, point: Point) -> Option<Command> {
    let bound = BOUND.get()?.as_ref()?;
    let layout = LAYOUT.get()?.as_ref()?;
    if bound.uses_push_descriptor() {
        Some(Command::PushDescriptorBuffer {
            point,
            layout: layout.handle(),
            set: victory_vulkan::pipeline::PARAMETERS_SET,
            binding: victory_vulkan::pipeline::PARAMETERS_BINDING,
            buffer: bound.parameters_buffer(),
            offset: u64::from(offset),
            range: victory_vulkan::pipeline::PARAMETERS_SLICE_BYTES,
            sampled_set: bound.sampled_set(),
        })
    } else {
        Some(Command::BindDescriptorSets {
            point,
            layout: layout.handle(),
            first_set: bound.first_set(),
            sets: bound.all().to_vec(),
            dynamic_offsets: vec![offset],
        })
    }
}

/// The one layout every pipeline here is made against, with its descriptor
/// sets made: a bind without them is a draw or dispatch the validator refuses.
pub(super) fn layout_with_sets(device: &Device, shaders: &[Arc<Shader>]) -> Option<&'static Layout> {
    let Some(layout) = LAYOUT.get_or_init(|| Layout::new(device).ok()).as_ref() else {
        refused(shaders, "vkCreatePipelineLayout refused the parameter block");
        return None;
    };
    if bound(device, layout).is_none() {
        refused(shaders, "no descriptor sets, so a draw would have none bound");
        return None;
    }
    Some(layout)
}

/// The sets every pipeline binds, made on first use against `layout`.
///
/// Made once, beside [`MADE`], because a set names its layout and there is one
/// layout: two would be two pools and two parameter blocks for the same
/// shaders. A refusal is remembered the same way a refused pipeline is.
fn bound(device: &Device, layout: &Layout) -> Option<Arc<Bound>> {
    BOUND
        .get_or_init(|| match Bound::new(device, layout) {
            Ok(bound) => {
                tracing::info!(
                    sets = bound.all().len(),
                    first_set = bound.first_set(),
                    "the descriptor sets a title pipeline binds"
                );
                Some(Arc::new(bound))
            }
            Err(why) => {
                tracing::warn!(why, "no descriptor sets for any title pipeline");
                None
            }
        })
        .clone()
}

/// The stride of the vertex buffer the title last bound, and how many
/// distinct strides it has stated.
///
/// A pipeline's vertex input binding description carries the stride, so the
/// pipeline cannot be made before the title has bound a vertex buffer -- which
/// it does, before it draws (`IASetVertexBuffers` at `0x180`). `None` until
/// then: a pipeline made without it would read every vertex from offset zero.
pub(crate) fn set_stride(bytes: u32) -> bool {
    if bytes == 0 {
        return false;
    }
    let mut cur = STRIDE.lock();
    super::probe::wrote(1);
    let changed = *cur != Some(bytes);
    *cur = Some(bytes);
    changed
}

static STRIDE: Mutex<Option<u32>> = Mutex::new(None);

/// The input elements the title last described: `(DXGI_FORMAT, byte offset,
/// input slot)` per attribute, in the order it listed them.
static ELEMENTS: Mutex<Vec<(u32, u32, u32)>> = Mutex::new(Vec::new());

/// The bound pipeline's `CB_BLEND0_CONTROL`, when a console description named
/// it ([`set_blend`]).
static BLEND: Mutex<Option<u32>> = Mutex::new(None);

/// Records the blend the pipeline being bound was described with.
pub(crate) fn set_blend(blend: Option<u32>) {
    super::probe::wrote(3);
    *BLEND.lock() = blend;
}

/// The bound pipeline's depth and stencil words, when a console
/// description named them ([`set_depth_stencil`]).
static DEPTH_STENCIL: Mutex<Option<[u32; 3]>> = Mutex::new(None);

/// Records the depth and stencil state the pipeline being bound was
/// described with.
pub(crate) fn set_depth_stencil(words: Option<[u32; 3]>) {
    super::probe::wrote(4);
    *DEPTH_STENCIL.lock() = words;
}

/// Records the currently bound pipeline's input layout.
pub(crate) fn set_input_elements(elements: Vec<(u32, u32, u32)>) {
    super::probe::wrote(2);
    *ELEMENTS.lock() = elements;
}

/// The input layout in force, if the currently bound pipeline described one.
pub(crate) fn input_elements() -> Vec<(u32, u32, u32)> {
    ELEMENTS.lock().clone()
}

/// The pipeline a title pipeline's containers make, or `None`.
fn make(
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
) -> Option<Arc<Pipeline>> {
    let queue = crate::record::shared()?;
    let recorder = queue.lock();
    let device = recorder.device();
    let layout = layout_with_sets(device, shaders)?;
    let mut modules = Vec::new();
    let mut dump_stages: Vec<(String, String, Vec<u8>)> = Vec::new();
    let mut attributes: Vec<(u32, u8)> = Vec::new();
    let mut outputs: Option<Vec<u32>> = None;
    let shape = super::topology::of(topology);
    for shader in shaders {
        // The console's graphics stages that Vulkan takes as they are. A
        // domain, hull or geometry shader is not made here: its stage needs
        // state this module has no way to state yet, and a pipeline built
        // without it would draw the wrong thing rather than nothing.
        let stage = match shader.stage {
            "vertex" => 0u8,
            "pixel" => 1,
            _ => continue,
        };
        let hash = shader.hash();
        let (translation, cached) =
            match victory_shaders::fast_cache::translate_or_cached(hash, shader.container())
            {
                Ok(pair) => pair,
                Err(e) => {
                    refused(
                        shaders,
                        &format!("{} {hash} does not translate: {e}", shader.stage),
                    );
                    return None;
                }
            };
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            if stage == 0 {
                let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 6 || n.is_power_of_two() {
                    tracing::info!(
                        vertex_shaders = n,
                        hash = %hash,
                        cached,
                        attributes = translation.vertex_inputs.len(),
                        locations = ?translation.vertex_inputs,
                        root_cbvs = ?translation.root_cbvs,
                        root_srvs = ?translation.root_srvs,
                        "what a vertex shader reads"
                    );
                }
            }
        }
        // `VICTORY_SPIRV_DUMP=dir` writes every emitted module there: the
        // remaining question -- a picture that never appears with every state
        // and every number correct -- is a question about the module, and
        // `spirv-dis`/`spirv-val` are what answer it.
        if let Some(dir) = std::env::var_os("VICTORY_SPIRV_DUMP") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            let path = dir.join(format!("{}-{hash}.spv", shader.stage));
            let _ = std::fs::write(&path, &translation.spirv);
        }
        let module = match device.shader_module(&translation.spirv) {
            Ok(module) => module,
            Err(e) => {
                refused(shaders, &format!("{} {hash} is not a module: {e}", shader.stage));
                return None;
            }
        };
        let flags = match victory_vulkan::warm::stage_of(stage) {
            Ok(flags) => flags,
            Err(e) => {
                refused(shaders, &e);
                return None;
            }
        };
        // The vertex attributes this stage declares, for the pipeline's
        // input descriptions: the hardware does the console's fetch, so the
        // pipeline must name exactly the locations the module declares.
        if stage == 0 && translation.vertex_inputs.len() > attributes.len() {
            attributes = translation.vertex_inputs.clone();
        }
        if stage == 0 {
            outputs = Some(translation.vertex_outputs.clone());
        }
        dump_stages.push((
            shader.stage.to_owned(),
            hash.to_string(),
            translation.spirv,
        ));
        modules.push((flags, module));
    }
    // A rectangle list: the stage that completes each rectangle's fourth
    // corner from the vertex shader's outputs (`super::topology`).
    // With no vertex stage there is nothing to complete, and the pipeline is
    // refused below for that.
    if let (true, Some(outputs)) = (shape.rects, outputs) {
        let spirv = victory_spirv_emit::rect_gs::rect_list_gs(&outputs);
        let made = device.shader_module(&spirv).and_then(|module| {
            victory_vulkan::warm::stage_of(4).map(|flags| (flags, module))
        });
        match made {
            Ok(stage) => modules.push(stage),
            Err(e) => {
                refused(shaders, &format!("the rectangle stage is not a module: {e}"));
                return None;
            }
        }
    }
    if modules.is_empty() {
        refused(shaders, "no vertex or pixel stage to build a graphics pipeline from");
        return None;
    }
    let stages: Vec<Stage<'_>> = modules
        .iter()
        .map(|(stage, module)| Stage {
            stage: *stage,
            module,
        })
        .collect();
    use victory_vulkan::stream::handles::format;
    let color: Vec<_> = color.iter().map(|bits| format(*bits)).collect();
    let depth = depth.map(format);
    // The stride the title stated for its vertex buffer. No stride, no vertex
    // input: a binding of zero stride reads every vertex from one address.
    let stride = STRIDE.lock().unwrap_or(0);
    // The title's own layout, when it stated one: each element's format and
    // byte offset for the location its row became. A location with no element
    // keeps the `vec4` the emitter declared, which is what an interpolated
    // attribute without a declared input would be.
    let elements = input_elements();
    // Said once per process: a vertex pipeline with no attributes at all is
    // the shape that says the whole vertex input is a decoy, and it is worth
    // one line rather than a guess.
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        static SAID: AtomicBool = AtomicBool::new(false);
        if attributes.is_empty() && !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                stride,
                elements = elements.len(),
                "a vertex pipeline declares no attributes: its positions come from \
                 the root parameters, not from a vertex input"
            );
        }
    }
    // A location the title did not describe: its attributes share the stride
    // evenly, so each one is `stride / count` bytes and starts where the last
    // one ended. The old fallback of `location * 16` assumed four floats a
    // channel, and with this title's 24-byte stride and three attributes it
    // read location 2 from offset 32 -- past the end of the vertex, so every
    // position came from the next vertex's bytes.
    // The layout of a vertex nobody described, read off the bytes themselves.
    //
    // This title's bring-up vertex is 24 bytes -- six dwords -- that read as
    // `(-1, 1, 0, ffffffff, 0, 0)` and `(-1, -1, 0, ffffffff, 0, 1)`: a
    // clip-space position in the first three floats, one packed dword, then two
    // floats. Splitting 24 evenly over three attributes gave `R32G32` at 0, 8
    // and 16, so the reading position was `(x, y, NaN)` -- `0xffffffff` read as
    // a float is a NaN -- and a triangle with a NaN in it covers nothing, which
    // is the black frame.
    //
    // So the first attribute takes a position's three floats (or fewer, when the
    // vertex is small), and the rest share what is left in whole floats with the
    // remainder on the last. That describes this vertex as
    // `R32G32B32@0, R32@12, R32G32@16` -- the bytes as they are.
    // Every declared attribute is a `vec4` (that is what the emitter declares),
    // and a vertex is `stride` bytes: give each location in turn as many dwords
    // as are left, never fewer than one and never more than four. A location
    // whose four components are not all present reads the missing ones as zero
    // and one, which Vulkan supplies for an unspecified component -- so a
    // location that only has two dwords of its own is not read out of the next
    // vertex.
    // A vertex's dwords go to the locations in declaration order, but the
    // *first* one is a clip position and takes four: the title's vertex
    // `(-1, 1, 0, ffffffff, 0, 0)` is `x, y, z` then a packed word, and a
    // position read as two components has `z = 0` and `w = 0` -- a point at
    // infinity, discarded, and a black frame with no validation error to say
    // why. The rest share what is left, in whole dwords, capped at four.
    let floats = (stride / 4) as usize;
    // Start from each attribute's actual shader component count (`1..=4`).
    // When the unpacked float count exceeds the vertex buffer stride (e.g.
    // 24-byte `[pos:3, rgba8:4, uv:2]` or 16-byte `[color:4, factor:4, pos:2]`),
    // pack 4-component attributes into 1-dword `R8G8B8A8_UNORM` until they fit.
    let mut sizes: Vec<usize> = attributes
        .iter()
        .map(|&(_, comps)| usize::from(comps).clamp(1, 4))
        .collect();
    while sizes.iter().sum::<usize>() > floats && floats > 0 {
        if let Some(s) = sizes.iter_mut().find(|s| **s == 4) {
            *s = 1;
        } else if let Some(s) = sizes.iter_mut().max() && *s > 1 {
            *s -= 1;
        } else {
            break;
        }
    }
    let width = |n: usize| match n {
        // A 1-dword attribute in a packed DXGI/Scaleform vertex is `R8G8B8A8_UNORM`
        // (DXGI 28): byte 2 is `.z` (Scaleform batch index), byte 3 is `.w` (AA alpha).
        1 => victory_vulkan::stream::handles::format(37),  // R8G8B8A8_UNORM
        2 => victory_vulkan::stream::handles::format(103), // R32G32_SFLOAT
        3 => victory_vulkan::stream::handles::format(106), // R32G32B32_SFLOAT
        _ => victory_vulkan::stream::handles::format(109), // R32G32B32A32_SFLOAT
    };
    let use_pso = elements.len() == attributes.len() && !elements.is_empty();
    let mut offset = 0u32;
    let described: Vec<(u32, u8, i32, u32)> = attributes
        .iter()
        .enumerate()
        .map(|(at, &(location, _))| {
            if use_pso {
                let (dxgi_fmt, describe_offset, _) = elements[at];
                let vk_fmt = victory_vulkan::format::from_console(dxgi_fmt)
                    .map(victory_vulkan::stream::handles::format_bits)
                    .unwrap_or(109);
                (location, 4, vk_fmt, describe_offset)
            } else {
                let n = sizes.get(at).copied().unwrap_or(1).clamp(1, 4);
                let at_offset = offset;
                offset += (n as u32) * 4;
                (location, n as u8, width(n).as_raw(), at_offset)
            }
        })
        .collect();
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SAID: AtomicU64 = AtomicU64::new(0);
        if !described.is_empty() && SAID.fetch_add(1, Ordering::Relaxed) < 16 {
            tracing::warn!(
                stages = ?shaders,
                stride,
                from_pso = !elements.is_empty(),
                described = ?described,
                "the vertex input a pipeline is built with"
            );
        }
    }
    let vertex = if stride == 0 {
        Default::default()
    } else {
        victory_vulkan::pipeline::VertexInput {
            attributes: described,
            stride,
        }
    };
    let began = std::time::Instant::now();
    // Read once, before the call: a guard taken inside the `match` scrutinee
    // lives to the end of the whole `match`, and taking it again in an arm
    // deadlocked every run (parking_lot is not re-entrant).
    let (title_blend, title_depth) = (*BLEND.lock(), *DEPTH_STENCIL.lock());
    match Pipeline::graphics(
        device,
        layout,
        &stages,
        &color,
        depth,
        Graphics {
            vertex,
            // The title's primitive: a strip drawn as a list is triangles that
            // cover nothing, and a rectangle list is a triangle list into the
            // stage above.
            topology: victory_vulkan::translate::topology(shape.vulkan).ok(),
            // `VICTORY_DEPTH_TEST=off` builds every pipeline with no depth
            // test and no depth write. A pass over a depth target clears it to
            // 1.0, so a fragment that fails the compare writes nothing -- and
            // this is the switch that separates "the depth rejects every
            // fragment" from "the draw covers no pixels", which are the last
            // two candidates now that the clear paints and a forced fragment
            // does not.
            depth: if std::env::var_os("VICTORY_DEPTH_TEST").is_some_and(|v| v == "off") {
                None
            } else {
                // The console's own default: 0 is LESS_OR_EQUAL, which a
                // fragment inside the clip volume passes against a far-plane
                // clear.
                depth.map(|_| victory_vulkan::translate::compare(0).unwrap_or_default())
            },
            // The title's own depth and stencil when its description named
            // them (`VICTORY_DEPTH_TEST=off` still wins: no depth at all).
            depth_stencil: title_depth
                .map(victory_vulkan::depth_stencil::DepthStencil::from_words),
            // The title's own blend when its description named one: a guess by
            // vertex stride (alpha blending at 16 bytes, none otherwise) drew
            // Scaleform's 20-byte text vertices opaque, every glyph a box.
            blend: match title_blend {
                Some(control) => victory_vulkan::translate::gfx10_blend(control),
                None if stride == 16 => Some(victory_vulkan::pipeline::Blend {
                    src: victory_vulkan::translate::blend_factor(5).unwrap(),
                    dst: victory_vulkan::translate::blend_factor(6).unwrap(),
                    op: victory_vulkan::translate::blend_op(1).unwrap(),
                    alpha: None,
                }),
                None => None,
            },
            ..Default::default()
        },
        Default::default(),
    ) {
        Ok(pipeline) => {
            crate::frame_dump::register_pipeline(
                victory_vulkan::stream::handles::pipeline_raw(pipeline.handle()),
                topology,
                format!(
                    "blend={} z={}",
                    title_blend.map_or_else(|| "-".to_owned(), |b| format!("{b:08x}")),
                    title_depth
                        .map_or_else(|| "-".to_owned(), |[d, s, m]| format!("{d:08x}.{s:x}.{m:08x}")),
                ),
                dump_stages,
            );
            let n = COUNTS[0].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::info!(
                    pipelines = n,
                    stages = ?shaders,
                    ms = began.elapsed().as_secs_f64() * 1e3,
                    "a title pipeline is now a Vulkan pipeline"
                );
            }
            Some(Arc::new(pipeline))
        }
        Err(e) => {
            refused(shaders, &e);
            None
        }
    }
}

/// Includes vertex stride and input-element layout in the pipeline cache key so
/// two draws or PSOs with different vertex layouts never collide.
fn key_with_vertex(
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    stride: u32,
    elements: &[(u32, u32, u32)],
) -> String {
    let mut k = key(shaders, color, depth, topology);
    k.push_str(&format!("@s{stride}"));
    if let Some(blend) = *BLEND.lock() {
        k.push_str(&format!("@b{blend:x}"));
    }
    if let Some([d, s, m]) = *DEPTH_STENCIL.lock() {
        k.push_str(&format!("@z{d:x}.{s:x}.{m:x}"));
    }
    for &(fmt, off, slot) in elements {
        k.push_str(&format!(",{fmt}:{off}:{slot}"));
    }
    k
}

/// The stages and hashes a pipeline is built from, which is what makes two
/// title pipelines the same pipeline here.
fn key(shaders: &[Arc<Shader>], color: &[i32], depth: Option<i32>, topology: u32) -> String {
    let mut key = String::with_capacity(shaders.len() * 24 + 8 * color.len() + 8);
    for shader in shaders {
        key.push_str(shader.stage);
        key.push(':');
        key.push_str(shader.hash());
        key.push(';');
    }
    // The pass's formats, which a pipeline is fixed to: two draws of one
    // title pipeline into two differently formatted targets are two host
    // pipelines, and sharing one would be the validation error dynamic
    // rendering reports rather than a wrong colour.
    key.push('|');
    for bits in color {
        key.push_str(&format!("{bits:08x},"));
    }
    if let Some(bits) = depth {
        key.push('/');
        key.push_str(&format!("{bits:08x}"));
    }
    key.push_str(&format!("#{topology}"));
    key
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_names_the_stages_hashes_and_the_pass() {
        // No shaders is still a pass: the formats are what make two pipelines
        // of the same shaders different host pipelines.
        assert_eq!(key(&[], &[], None, 4), "|#4");
        assert_eq!(key(&[], &[0x25], Some(0x7e), 4), "|00000025,/0000007e#4");
        assert_ne!(key(&[], &[0x25], None, 4), key(&[], &[0x25], None, 17));
    }

    #[test]
    fn a_bind_needs_a_shader() {
        assert!(bind_command(&[]).is_none());
    }
}
