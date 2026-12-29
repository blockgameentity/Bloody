//! `SetPipelineState` of a compute pipeline, from the facts the pipeline fixed (`pipeline::bind_facts`).
//!
//! The same calls as the compute branch of `set_pipeline`, in the same order and with the same
//! arguments, minus what a compute pipeline cannot change: `effective_shaders` swaps only pixel stages,
//! `screen::note_bind` and `settled_movie::note_bind_for_movie` look at pixel/vertex stages only, and
//! the graphics books are not touched by a compute bind. `VICTORY_BIND_FACTS=0` gives the old branch.

use super::{This, roots, state, vulkan};
use crate::pipeline::bind_facts::Compute;
use victory_vulkan::stream::Command;

/// The bind's answer: the command (made pipeline, not skipped), or `None`.
fn command_of(f: &Compute, skipped: bool) -> Option<Command> {
    if skipped {
        return None;
    }
    match f.slot.made() {
        Some(made) => made,
        // Not made yet: `bind_command` starts or waits on the compile as before.
        None => crate::pipeline::compute::bind_command(std::slice::from_ref(&f.shader)),
    }
}

/// Binds `pipeline` (facts `f`) on list `this`.
pub(super) fn bind(this: This, pipeline: This, f: &Compute) {
    let (skipped, why) = f.skipped(pipeline);
    super::bake::bound(this, true, f.bake);
    let _ab = crate::ab::list_scope(this as usize);
    let command = command_of(f, skipped);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_KEY);
    roots::owed::set_compute_state(this, command.is_none());
    let bound = if command.is_some() {
        crate::taint::Bound::Ready
    } else if let Some(why) = why {
        crate::work_books::policy_bind(&f.left_out, &f.hash, why);
        crate::taint::Bound::Policy(why)
    } else {
        crate::taint::Bound::Pending
    };
    if super::hooks_memo_v3::enabled() {
        roots::note_compute_pipeline(this, command.is_some());
        if matches!(bound, crate::taint::Bound::Pending)
            || (matches!(bound, crate::taint::Bound::Policy(_)) && !super::hooks_memo_v3::policy_free())
        {
            super::hooks_memo_v3::note_pending_frame(crate::frame::current());
        }
    }
    if victory_vulkan::repeat_probe::enabled()
        && let Some(Command::BindPipeline { pipeline, .. }) = &command
        && !f.accumulates()
    {
        victory_vulkan::repeat_probe::allow(*pipeline);
    }
    let list = this as usize;
    let fast = super::dispatch_lean::hooks_slim_v2::enabled()
        || crate::pipeline::hook_switch::BIND_DESC_FAST.on();
    crate::reuse_census::compute_bind(list, std::ptr::from_ref(f) as usize, bound);
    if fast {
        crate::target::note_compute_bound_arc(&f.hash);
    } else {
        crate::target::note_compute_bound(&f.hash);
    }
    crate::taint::set_pipeline_facts(list, &f.hash, || f.accumulates(), bound);
    crate::bvh_audit::note_compute_bind(list, &f.hash);
    if let Some(parts) = &f.hint {
        if fast {
            crate::dispatch_hint::set_bound_fast(list, parts);
        } else {
            crate::dispatch_hint::set_bound(list, parts);
        }
    }
    if fast {
        crate::skin_alloc::set_pipeline_fast(list, &f.hash, command.is_some(), f.is_ring);
    } else {
        crate::skin_alloc::set_pipeline(list, &f.hash, command.is_some());
    }
    crate::indirect_audit::note_compute_pipeline_arc(list, &f.hash, command.is_some());
    if crate::phys::vram_shadow::audit::all_enabled() {
        crate::phys::vram_shadow::audit::note_compute_shader(&f.hash, f.shader.container());
    }
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_BOOKS);
    let sets = command
        .as_ref()
        .and_then(|_| crate::pipeline::compute::sets_command(roots::ensure_published(this, true)));
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_ROOTS);
    if !this.is_null() && crate::mesh_fallback::enabled() {
        crate::mesh_fallback::note_compute_bind(this, command.clone());
    }
    if let Some(mut list) = vulkan(this) {
        let stream = list.stream_mut();
        match command {
            Some(command) => {
                stream.push(command);
                if let Some(sets) = sets {
                    stream.push(sets);
                }
            }
            None => {
                stream.push(Command::unbind(victory_vulkan::stream::handles::compute()));
            }
        }
    }
    state::saw_pipeline();
}

#[cfg(all(test, target_os = "linux"))]
#[path = "hook_env_probe.rs"]
mod hook_env_probe;

#[cfg(all(test, target_os = "linux"))]
#[path = "bind_hooks_bench.rs"]
mod bind_hooks_bench;

#[cfg(test)]
#[path = "bind_hooks_tests.rs"]
mod bind_hooks_tests;

#[cfg(all(test, target_os = "linux"))]
#[path = "bind_desc_fast_tests.rs"]
mod bind_desc_fast_tests;
