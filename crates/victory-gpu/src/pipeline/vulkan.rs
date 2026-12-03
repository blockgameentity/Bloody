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
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use rustc_hash::FxHasher;

use victory_vulkan::device::Device;
use victory_vulkan::pipeline::{Bound, Graphics, Layout, Pipeline, Stage};
use victory_vulkan::stream::Command;
use victory_vulkan::stream::handles::Point;

use super::Shader;
use super::draw_state::State;
use crate::object::This;

/// Every pipeline made so far, by the stages and hashes it is built from.
/// An entry with `None` is a pipeline that was asked for and refused, kept so
/// that a title binding it every frame costs one lookup and no second warning.
static MADE: OnceLock<Mutex<HashMap<u128, Made, BuildHasherDefault<FxHasher>>>> = OnceLock::new();

/// One pipeline's slot: the map is locked to find or add it and not while it
/// is built, so a compile blocks only the lookups of that same pipeline.
type Made = Arc<OnceLock<Option<Arc<Pipeline>>>>;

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

/// Remembers `command` as the bind in force on list `this`, and the shaders it
/// was made from.
///
/// A console title's pipeline state belongs to the list it was set on, and each
/// list here becomes its own Vulkan command buffer. The bind is kept as that
/// list's state ([`super::draw_state`]) and re-emitted into the list's passes
/// when it is submitted, which is the only place that can still change the
/// buffer. The shaders travel with it, not just the command: a pipeline is
/// fixed to the attachment formats of the pass it was made for under dynamic
/// rendering, and a pass with a depth attachment will not take one made
/// without it (`VUID-vkCmdDraw-dynamicRenderingUnusedAttachments-08914`). The
/// list a bind is re-inserted into knows those formats; the remembered command
/// does not.
pub(crate) fn remember_bind(this: This, shaders: &super::draw_state::Shaders, command: Command) {
    super::draw_state::edit(this, |d| {
        d.bind_topology = Some(d.topology_class());
        d.bind = Some((command, Arc::clone(shaders)));
    });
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
pub(crate) fn bind_command(draw: &State, shaders: &[Arc<Shader>]) -> Option<Command> {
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
    let Some(formats) = &draw.formats else {
        // Not remembered as a refusal: this one is expected, and the same
        // pipeline is made on the next bind once a pass exists.
        static SAY: OnceLock<bool> = OnceLock::new();
        if *SAY.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT").is_some()) {
            tracing::info!(shaders = ?shaders, "a pipeline waits for its first pass");
        }
        WITHOUT_FORMATS.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let (color, depth) = (&formats.0, formats.1);
    bind_for(draw, shaders, color, depth, draw.topology_class())
}

/// The stream command that binds the pipeline standing for `shaders` **in a
/// pass with these attachment formats**, making it on first use.
///
/// Separate from [`bind_command`] because the formats are the pass's, and a
/// caller that is inserting a bind into a list knows which pass it is inserting
/// into. Two passes of one title pipeline are two host pipelines.
pub(crate) fn bind_for(
    draw: &State,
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
        draw,
    );
    super::counters::lookup();
    let slot = MADE.get_or_init(|| Mutex::new(HashMap::default())).lock().entry(key).or_default().clone();
    // The slot is initialised once per key: that is the miss.
    slot.get_or_init(|| {
        super::counters::miss(draw, shaders, color, depth, topology);
        let made = make(draw, shaders, color, depth, topology);
        super::counters::publish();
        made
    })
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
pub(crate) fn bind_in(draw: &State, shaders: &[Arc<Shader>], command: &Command) -> Option<Command> {
    let Command::BeginTarget { color, depth, .. } = command else {
        return None;
    };
    // `as_raw` rather than the type's name: this crate has no `ash`, and a
    // format is a word here for the same reason it is one in `key`.
    let color: smallvec::SmallVec<[i32; 8]> = color.iter().map(|(_, _, format)| format.as_raw()).collect();
    bind_for(
        draw,
        shaders,
        &color,
        depth.map(|(_, _, format)| format.as_raw()),
        draw.bind_topology.unwrap_or(draw.topology_class()),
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

/// The pipeline a title pipeline's containers make, or `None`.
fn make(
    draw: &State,
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
) -> Option<Arc<Pipeline>> {
    let queue = crate::record::shared()?;
    let device = queue.device();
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
    let stride = draw.stride.unwrap_or(0);
    // The title's own layout, when it stated one: each element's format and
    // byte offset for the location its row became. A location with no element
    // keeps the `vec4` the emitter declared, which is what an interpolated
    // attribute without a declared input would be.
    let elements = draw.elements.clone();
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
        if !described.is_empty() && SAID.fetch_add(1, Ordering::Relaxed) < 200 {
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
    let (title_blend, title_depth) = (draw.blend, draw.depth_stencil);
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
                    "blend={} z={} s={stride}",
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

/// What makes two binds the same host pipeline: the stages and their hashes,
/// the pass's formats (a pipeline is fixed to them: two draws of one title
/// pipeline into two differently formatted targets are two host pipelines,
/// and sharing one would be the validation error dynamic rendering reports
/// rather than a wrong colour), the topology class, and the vertex layout the
/// list stated (stride, input elements, blend, depth and stencil), so two
/// draws or PSOs with different vertex layouts never collide.
///
/// A 128-bit XXH3 digest of those, streamed: this is asked on every pipeline
/// bind and every pass a list injects one into, and the string it used to be
/// (a dozen `format!`s, hashed with SipHash) was most of what a bind cost.
fn key_with_vertex(
    shaders: &[Arc<Shader>],
    color: &[i32],
    depth: Option<i32>,
    topology: u32,
    draw: &State,
) -> u128 {
    use xxhash_rust::xxh3::Xxh3;
    let mut h = Xxh3::new();
    let mut word = |h: &mut Xxh3, w: u32| h.update(&w.to_le_bytes());
    // A count before each list, a tag before each option: no two inputs
    // stream the same bytes.
    word(&mut h, shaders.len() as u32);
    for shader in shaders {
        h.update(shader.stage.as_bytes());
        h.update(&[0]);
        h.update(shader.hash().as_bytes());
        h.update(&[0]);
    }
    word(&mut h, color.len() as u32);
    for &bits in color {
        word(&mut h, bits as u32);
    }
    word(&mut h, u32::from(depth.is_some()));
    word(&mut h, depth.unwrap_or(0) as u32);
    word(&mut h, topology);
    word(&mut h, draw.stride.unwrap_or(0));
    word(&mut h, draw.blend.map_or(0, |_| 1));
    word(&mut h, draw.blend.unwrap_or(0));
    match draw.depth_stencil {
        Some(words) => {
            word(&mut h, 1);
            for w in words {
                word(&mut h, w);
            }
        }
        None => word(&mut h, 0),
    }
    word(&mut h, draw.elements.len() as u32);
    for &(format, offset, slot) in draw.elements.iter() {
        word(&mut h, format);
        word(&mut h, offset);
        word(&mut h, slot);
    }
    h.digest128()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_names_the_pass_and_the_vertex_layout() {
        let d = State::default();
        let key = |color: &[i32], depth, topology, d: &State| key_with_vertex(&[], color, depth, topology, d);
        // No shaders is still a pass: the formats are what make two pipelines
        // of the same shaders different host pipelines.
        assert_eq!(key(&[0x25], Some(0x7e), 4, &d), key(&[0x25], Some(0x7e), 4, &d));
        assert_ne!(key(&[0x25], None, 4, &d), key(&[0x25], None, 17, &d));
        assert_ne!(key(&[0x25], None, 4, &d), key(&[0x25], Some(0), 4, &d));
        assert_ne!(key(&[0x25], None, 4, &d), key(&[0x25, 0], None, 4, &d));
        let strided = State { stride: Some(16), ..State::default() };
        assert_ne!(key(&[], None, 4, &d), key(&[], None, 4, &strided));
        let blended = State { blend: Some(0), ..State::default() };
        assert_ne!(key(&[], None, 4, &d), key(&[], None, 4, &blended));
        let laid = State { elements: [(1, 0, 0)].into(), ..State::default() };
        assert_ne!(key(&[], None, 4, &d), key(&[], None, 4, &laid));
    }

    #[test]
    fn a_bind_needs_a_shader() {
        assert!(bind_command(&State::default(), &[]).is_none());
    }
}
