//! `SetPipelineState`.

use super::*;

#[path = "set_pipeline_fast.rs"]
mod fast;

pub(super) extern "win64" fn set_pipeline(this: This, pipeline: This) {
    if defer::take(this, || defer::Op::Pipeline(pipeline)) {
        return;
    }
    crate::probe!("set_pipeline");
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_RECORD_PIPELINE);
    crate::pipeline::bound(pipeline);
    crate::gpu_writes::uses::bound(this as usize, pipeline);
    // A compute or graphics pipeline's facts (`pipeline::bind_facts`): the same bind without what its container fixed.
    if !victory_vulkan::mesh_probe::loop_limit_count()
        && let Some(facts) = crate::pipeline::bind_facts::get(pipeline)
    {
        match facts {
            crate::pipeline::bind_facts::Facts::Compute(c) => compute_bind::bind(this, pipeline, c),
            crate::pipeline::bind_facts::Facts::Graphics(g) => {
                crate::reuse_census::other_bind(this as usize);
                graphics_bind(this, pipeline, g);
            }
        }
        return;
    }
    crate::reuse_census::other_bind(this as usize);
    // Counted before it is dropped: with no host there is no `vk::Pipeline`
    // to bind, but whether the *title* asked is what a report has to be able
    // to tell apart from a title that never binds anything.
    {
        // The bind the counter only counted. A title pipeline becomes a
        // Vulkan pipeline on its first use, and the list records the bind --
        // so a draw that reaches `can_draw` has one, and the frame line's
        // "pipelines bound" is a number that moves. The pipeline is made
        // before the list is locked: making one takes the queue's lock.
        let shaders = crate::pipeline::shaders_of(pipeline);
        let shaders = crate::pipeline::pc_graphics::effective_shaders(&shaders);
        // A compute pipeline binds at the compute point, with its own root
        // arguments' sets, and leaves the graphics bind in force alone.
        // `VICTORY_SKIP_PIPELINES`: a skipped pipeline binds as one that could
        // not be made, so its draws and dispatches are dropped. The host
        // path checks it in `draw.rs`; without this the switch did nothing
        // on a Vulkan target, and a bisect with it measured nothing.
        let skip_why = crate::pipeline::skip_reason(pipeline);
        let skipped = skip_why.is_some();
        bake::bound(this, crate::pipeline::compute::is_compute(&shaders), bake::among(shaders.iter().map(|s| s.hash())));
        crate::screen::note_bind(shaders.iter().map(|s| (s.stage, s.hash())));
        crate::settled_movie::note_bind_for_movie(shaders.iter().map(|s| (s.stage, s.hash())));
        // `VICTORY_LOOP_LIMIT_COUNT=1`: name every bound program's bucket for `loop limit hit: <hash> <name> N`.
        if victory_vulkan::mesh_probe::loop_limit_count() {
            for s in shaders.iter() {
                let hash = s.hash().to_string();
                victory_vulkan::mesh_probe::note(&hash, &format!("{} {}", &hash[..hash.len().min(16)], victory_shaders::names::label(&hash)));
            }
        }
        if !crate::pipeline::compute::is_compute(&shaders) {
            crate::taint::set_graphics(this as usize, shaders.iter().map(|s| (s.stage, s.hash().to_string())));
            crate::bvh_audit::note_graphics_bind(this as usize, shaders.iter().map(|s| (s.stage, s.hash())));
            if crate::phys::vram_shadow::audit::all_enabled() {
                crate::phys::vram_shadow::audit::note_graphics_bind(this as usize, shaders.iter().map(|s| (s.stage, s.hash())));
            }
            if victory_vulkan::mesh_probe::enabled()
                && let Some(ms) = shaders.iter().find(|s| s.stage == "mesh")
            {
                let hash = ms.hash().to_string();
                victory_vulkan::mesh_probe::note(&hash, &victory_shaders::names::label(&hash));
            }
        }
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_BOOKS);
        if crate::pipeline::compute::is_compute(&shaders) {
            let _ab = crate::ab::list_scope(this as usize);
            let command = crate::pipeline::compute::bind_command(&shaders).filter(|_| !skipped);
            victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_KEY);
            // A bind that binds nothing leaves the tables set under it unstamped; a live one pays them (`roots::owed`).
            roots::owed::set_compute_state(this, command.is_none());
            if crate::list::hooks_memo_v3::enabled() {
                roots::note_compute_pipeline(this, command.is_some());
                if command.is_none() && (skip_why.is_none() || !crate::list::hooks_memo_v3::policy_free()) {
                    crate::list::hooks_memo_v3::note_pending_frame(crate::frame::current());
                }
            }
            if let Some(cs) = shaders.iter().find(|s| s.stage == "compute") {
                let bound = if command.is_some() {
                    crate::taint::Bound::Ready
                } else if let Some(why) = skip_why {
                    crate::taint::Bound::Policy(why)
                } else {
                    crate::taint::Bound::Pending
                };
                crate::target::note_compute_bound(&cs.hash().to_string());
                crate::taint::set_pipeline(this as usize, &cs.hash().to_string(), cs.container(), bound);
                crate::bvh_audit::note_compute_bind(this as usize, cs.hash());
                crate::dispatch_hint::set_pipeline(this as usize, &cs.hash().to_string(), cs.container());
                crate::skin_alloc::set_pipeline(this as usize, &cs.hash().to_string(), command.is_some());
                crate::indirect_audit::note_compute_pipeline(
                    this as usize,
                    cs.hash(),
                    command.is_some(),
                );
                if crate::phys::vram_shadow::audit::all_enabled() {
                    crate::phys::vram_shadow::audit::note_compute_shader(cs.hash(), cs.container());
                }
            }
            victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_BOOKS);
            let sets = command
                .as_ref()
                .and_then(|_| crate::pipeline::compute::sets_command(roots::ensure_published(this, true)));
            victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_ROOTS);
            if let Some(mut list) = vulkan(this) {
                match command {
                    Some(command) => {
                        crate::mesh_fallback::note_compute_bind(this, Some(command.clone()));
                        list.stream_mut().push(command);
                        if let Some(sets) = sets {
                            list.stream_mut().push(sets);
                        }
                    }
                    // As for graphics: no dispatch through the one before.
                    None => {
                        crate::mesh_fallback::note_compute_bind(this, None);
                        list.stream_mut().push(victory_vulkan::stream::Command::unbind(
                            victory_vulkan::stream::handles::compute(),
                        ));
                    }
                }
            }
            state::saw_pipeline();
            return;
        }
        let writes: std::sync::Arc<[u8]> = crate::pipeline::writes_of(pipeline).into();
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_ALLOC);
        let draw = crate::pipeline::draw_state::edit_and_snapshot(this, |d| {
            d.elements = crate::pipeline::input_elements_of(pipeline);
            d.blend = crate::pipeline::blend_of(pipeline);
            d.blend_rest = crate::pipeline::blend_rest_of(pipeline);
            d.writes = writes;
            d.depth_stencil = crate::pipeline::depth_of(pipeline);
            d.raster = crate::pipeline::raster_of(pipeline);
            d.depth_bias = crate::pipeline::depth_bias_of(pipeline);
            d.depth_clip = crate::pipeline::depth_clip_of(pipeline);
            // The console resets the quad sample mask at every SetPipelineState.
            d.quad_bits = None;
            d.int_inputs = crate::pipeline::vertex_layout::integer_inputs(&d.elements);
        });
        finish_graphics_bind(this, &shaders, skipped, skip_why, draw, None);
    }
}

fn graphics_bind(this: This, pipeline: This, gfx: &crate::pipeline::bind_facts::Graphics) {
    let (shaders, screen_bits) = gfx.shaders_and_screen_bits();
    let (skipped, skip_why) = gfx.skipped(pipeline);
    bake::bound(this, false, gfx.bake);
    if crate::screen::log_enabled() {
        crate::screen::note_bind(shaders.iter().map(|s| (s.stage, s.hash())));
    } else {
        crate::screen::note_bind_bits(screen_bits);
    }
    crate::settled_movie::note_bind_for_movie(shaders.iter().map(|s| (s.stage, s.hash())));
    crate::taint::set_graphics(this as usize, shaders.iter().map(|s| (s.stage, s.hash().to_string())));
    crate::bvh_audit::note_graphics_bind(this as usize, shaders.iter().map(|s| (s.stage, s.hash())));
    if crate::phys::vram_shadow::audit::all_enabled() {
        crate::phys::vram_shadow::audit::note_graphics_bind(this as usize, shaders.iter().map(|s| (s.stage, s.hash())));
    }
    if victory_vulkan::mesh_probe::enabled()
        && let Some(hash) = gfx.mesh_hash.as_deref()
    {
        victory_vulkan::mesh_probe::note(hash, &victory_shaders::names::label(hash));
    }
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_BOOKS);
    let writes = gfx.writes(pipeline);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_ALLOC);
    let draw = crate::pipeline::draw_state::edit_and_snapshot(this, |d| {
        d.elements = std::sync::Arc::clone(&gfx.elements);
        d.blend = gfx.blend;
        d.blend_rest = std::sync::Arc::clone(&gfx.blend_rest);
        d.writes = writes;
        d.depth_stencil = gfx.depth_stencil;
        d.raster = gfx.raster;
        d.depth_bias = gfx.depth_bias;
        d.depth_clip = gfx.depth_clip;
        // The console resets the quad sample mask at every SetPipelineState.
        d.quad_bits = None;
        d.int_inputs = gfx.int_inputs;
    });
    finish_graphics_bind(this, shaders, skipped, skip_why, draw, Some(&gfx.keys));
}

fn finish_graphics_bind(
    this: This,
    shaders: &crate::pipeline::draw_state::Shaders,
    skipped: bool,
    skip_why: Option<&'static str>,
    draw: crate::pipeline::draw_state::Draw,
    keys: Option<&crate::pipeline::vulkan::kept::Keys>,
) {
    let _ab = crate::ab::list_scope(this as usize);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_STATE);
    if draw.depth_bias.is_some() && !skipped {
        crate::pipeline::depth_bias::note_bind(&draw);
    }
    if draw.depth_clip.is_some() && !skipped {
        crate::pipeline::depth_clip::note_bind(&draw);
    }
    if draw.depth_stencil.is_some_and(|d| d[0] & 8 != 0) && !skipped {
        crate::pipeline::depth_bounds::note_bind();
    }
    if !draw.blend_rest.is_empty() && !skipped {
        crate::pipeline::independent_blend::note_bind();
    }
    let command = if let Some(cmd) = fast::try_bind(&draw, shaders, skipped) {
        Some(cmd)
    } else {
        let cmd = match keys {
            Some(keys) => crate::pipeline::vulkan::kept::bind_checked(&draw, shaders, keys, skipped),
            None => crate::pipeline::vulkan::kept::bind(&draw, shaders, None).filter(|_| !skipped),
        };
        if let Some(ref c) = cmd {
            fast::remember(&draw, shaders, skipped, c);
        }
        cmd
    };
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_KEY);
    if let Some(command) = command {
        set_policy_draw(this, crate::work_books::DRAW_NONE);
        // Our snapshot is let go before the list's state changes: a state
        // still shared is copied whole by the change.
        drop(draw);
        // Kept as the list's state as well: its submission re-emits it
        // into each pass. With `VICTORY_BIND_ONE_LOCK` it is filed below, with the delta: nothing in between reads it.
        let one_lock = crate::pipeline::draw_state::BIND_ONE_LOCK.on();
        if !one_lock {
            crate::pipeline::vulkan::remember_bind(this, shaders, command.clone());
        }
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_STATE);
        // What the pipeline no longer bakes, for this list's stream.
        let offset = roots::ensure_published(this, false);
        let sets = crate::pipeline::vulkan::sets_command_at(offset);
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_ROOTS);
        if let Some(mut list) = vulkan(this) {
            let stream = list.stream_mut();
            let filed = one_lock.then(|| command.clone());
            stream.push(command);
            // The sets its shaders read, right after the bind: a draw with
            // a pipeline and no descriptor set is `-08600`.
            if let Some(sets) = sets {
                stream.push(sets);
            }
            match filed {
                Some(command) => crate::pipeline::draw_state::set_bind_and_delta(this, command, shaders, |c| stream.push(c)),
                None => crate::pipeline::dynamic::delta_into(this, stream),
            }
        } else if one_lock {
            crate::pipeline::vulkan::remember_bind(this, shaders, command);
        }
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_DELTA);
        state::pushed_pipeline();
    } else {
        let policy = if skipped {
            crate::work_books::draw_policy(skip_why)
        } else {
            crate::work_books::DRAW_NONE
        };
        set_policy_draw(this, policy);
        // A pipeline this target could not make: none is bound from here,
        // so the draws after it are refused rather than run through the
        // pipeline before it. Measured: with the previous pipeline left
        // bound, every draw of a refused pipeline (the title binds
        // thousands it describes without a container) painted the target
        // with the last blit's shaders.
        let none = victory_vulkan::stream::Command::unbind(
            victory_vulkan::stream::handles::graphics(),
        );
        // A pipeline bound before this list's first `OMSetRenderTargets`
        // is not refused, it is waiting for a pass to be built for
        // (`vulkan::bind_command`): the list has no pass open, so no draw
        // can run through an earlier pipeline, and submission puts the
        // real bind in at the top of each pass (`inject::passes`). A null
        // bind pushed here only made the recorder warn on every bind
        // (thousands a run, one pipeline). A pipeline that is refused
        // for another reason still unbinds, and is named.
        let waiting = !skipped && !shaders.is_empty() && draw.formats.is_none();
        if !waiting {
            crate::pipeline::unbound::note("set_pipeline", &draw, shaders, skipped);
        }
        drop(draw);
        crate::pipeline::vulkan::remember_bind(this, shaders, none.clone());
        if !waiting && let Some(mut list) = vulkan(this) {
            list.stream_mut().push(none);
            crate::pipeline::dynamic::bias_into(this, list.stream_mut());
            crate::pipeline::draw_state::note_null_bind(this);
        }
    }
    state::saw_pipeline();
}
