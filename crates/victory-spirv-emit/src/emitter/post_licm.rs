//! Everything `driver::assemble` does to a module after the loop-invariant hoist ([`super::licm`]), and the hoist's
//! choice between its two builds under `VICTORY_LICM_VARS=auto` ([`super::licm_vars`], [`super::licm_cost`]).

use super::gvn::Roles;
use super::licm::Hoisted;
use crate::module::Stage;
use victory_shader::ir::Program;

/// The hoist and the rest of the pipeline, to the finished module. `licm` is whether the hoist is on;
/// `program` is the decoded native program, for what the module no longer says about it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_all(
    stage: Stage,
    program: &Program,
    spirv: Vec<u8>,
    roles: &Roles,
    protected: &victory_spirv::det::HashSet<u32>,
    interlock: bool,
    licm: bool,
    mut tick: impl FnMut(&str),
) -> Vec<u8> {
    let fresh = super::read_load_cse::wants_fresh(program);
    finish_all_mode(stage, program, spirv, roles, protected, interlock, licm, true, fresh, &mut tick)
}

/// Same as [`finish_all`], stopping right before [`apply_post_passes`] and `interlock::wrap`
/// so callers can checkpoint base SPIR-V and replay post-emit passes cheaply.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_base(
    stage: Stage,
    program: &Program,
    spirv: Vec<u8>,
    roles: &Roles,
    protected: &victory_spirv::det::HashSet<u32>,
    interlock: bool,
    licm: bool,
    mut tick: impl FnMut(&str),
) -> Vec<u8> {
    let fresh = super::read_load_cse::wants_fresh(program);
    finish_all_mode(stage, program, spirv, roles, protected, interlock, licm, false, fresh, &mut tick)
}

#[allow(clippy::too_many_arguments)]
fn finish_all_mode(
    stage: Stage,
    program: &Program,
    spirv: Vec<u8>,
    roles: &Roles,
    protected: &victory_spirv::det::HashSet<u32>,
    interlock: bool,
    licm: bool,
    run_post: bool,
    fresh: bool,
    tick: &mut impl FnMut(&str),
) -> Vec<u8> {
    if !licm {
        tick("licm");
        return finish(stage, program, spirv, roles, protected, interlock, false, fresh, run_post);
    }
    let hoisted = super::licm::variants(spirv, roles);
    tick("licm");
    match hoisted {
        Hoisted::One(m) => finish(stage, program, m, roles, protected, interlock, true, fresh, run_post),
        // `VICTORY_LICM_VARS=auto`: avoid finishing `vars` when `plain` already strictly
        // dominates every loop and total cost at hoist exit with only movable resolve/load
        // helper calls differing and `plain.len() <= vars.len()`.
        Hoisted::Two { plain, vars } => {
            if plain_dominates_pre_inline(&plain, &vars, roles) {
                return finish(stage, program, plain, roles, protected, interlock, true, fresh, run_post);
            }
            let (plain, vars) = (
                finish(stage, program, plain, roles, protected, interlock, true, fresh, run_post),
                finish(stage, program, vars, roles, protected, interlock, true, fresh, run_post),
            );
            super::licm_cost::pick(plain, vars)
        }
    }
}

/// Counts `OpFunctionCall`s in the entry function whose callee is not a movable `table`/`loads` helper.
fn other_calls(spirv: &[u8], roles: &Roles) -> Option<usize> {
    use victory_spirv::ops::Op;
    let all = victory_spirv::parse::parse(spirv)?;
    let main = all.iter().find(|i| i.op == Op::EntryPoint as u32)?.operands()[1];
    let start = all.iter().position(|i| i.op == Op::Function as u32 && i.operands()[1] == main)?;
    let stop = start + all[start..].iter().position(|i| i.op == Op::FunctionEnd as u32)?;
    let mut n = 0usize;
    for i in &all[start + 1..stop] {
        if i.op == Op::FunctionCall as u32 {
            let f = i.operands()[2];
            if !roles.table.contains(&f) && !roles.loads.contains(&f) {
                n += 1;
            }
        }
    }
    Some(n)
}

/// Returns `true` when `plain` strictly dominates `vars` right after `licm::variants`:
/// `plain.len() <= vars.len()`, identical outermost loop set, identical non-movable call count,
/// no loop pays more loads or calls in `plain`, and `vars` has strictly more calls in total.
fn plain_dominates_pre_inline(plain: &[u8], vars: &[u8], roles: &Roles) -> bool {
    if plain.len() > vars.len() {
        return false;
    }
    let (Some(p_other), Some(v_other)) = (other_calls(plain, roles), other_calls(vars, roles)) else {
        return false;
    };
    if p_other != v_other {
        return false;
    }
    let (Some(p), Some(v)) = (super::licm_cost::profile(plain), super::licm_cost::profile(vars)) else {
        return false;
    };
    let ok = p.per_loop.len() == v.per_loop.len()
        && p.total.loads <= v.total.loads
        && p.total.calls < v.total.calls
        && p.per_loop
            .iter()
            .all(|(h, pc)| v.per_loop.get(h).is_some_and(|vc| pc.loads <= vc.loads && pc.calls <= vc.calls));
    if ok && std::env::var_os("VICTORY_LICM_TRACE").is_some() {
        eprintln!(
            "LICM auto: plain (early-rejected vars: plain {:?}, variable-aware {:?})",
            p.total, v.total
        );
    }
    ok
}

/// Entry point into [`finish_with`] when `lane_auto` replays from the earliest affected pass.
#[derive(Clone, Copy)]
enum Resume {
    Full,
    FromInloopLca(bool),
    FromLaneBatch,
    Tail,
}

/// The passes after the hoist; `hoisted`: the hoist ran, so the lane-condition pass runs again.
#[allow(clippy::too_many_arguments)]
fn finish(
    stage: Stage,
    program: &Program,
    spirv: Vec<u8>,
    roles: &Roles,
    protected: &victory_spirv::det::HashSet<u32>,
    interlock: bool,
    hoisted: bool,
    fresh: bool,
    run_post: bool,
) -> Vec<u8> {
    finish_with(stage, program, spirv, roles, protected, interlock, hoisted, fresh, run_post, Resume::Full)
}

#[allow(clippy::too_many_arguments)]
fn finish_with(
    stage: Stage,
    program: &Program,
    mut spirv: Vec<u8>,
    roles: &Roles,
    protected: &victory_spirv::det::HashSet<u32>,
    interlock: bool,
    hoisted: bool,
    fresh: bool,
    run_post: bool,
    resume: Resume,
) -> Vec<u8> {
    use super::lane_auto::Replay;
    let replay = if matches!(resume, Resume::Full) { super::lane_auto::replay() } else { Replay::None };
    let mut checkpoint_inloop: Option<(Vec<u8>, bool)> = None;
    let mut checkpoint_batch: Option<Vec<u8>> = None;
    if !matches!(resume, Resume::Tail) {
        let mut above_cap = match resume {
            Resume::FromInloopLca(cap) => cap,
            _ => false,
        };
        if matches!(resume, Resume::Full) {
            if hoisted {
                super::compute_opt::apply_lca(stage, &mut spirv, roles);
            }
            super::typed_unswitch::apply(&mut spirv, &roles.format_word, &roles.format_extracts);
            super::typed_once::apply(&mut spirv, roles);
            super::typed_zero_st::apply(&mut spirv);
            if super::dead_calls::enabled() {
                spirv = super::dead_calls::run(spirv);
            }
            super::resolve_hoist::hoist_root_reach(&mut spirv, roles);
            above_cap = super::inline_auto::apply(stage, &mut spirv);
        }
        if matches!(resume, Resume::Full | Resume::FromInloopLca(_)) {
            if replay == Replay::FromInloopLca {
                checkpoint_inloop = Some((spirv.clone(), above_cap));
            }
            super::inloop_lca::apply(stage, &mut spirv, roles);
            super::inline_loops::apply(&mut spirv, above_cap);
            if stage != Stage::Mesh {
                super::inline_expand::apply(&mut spirv);
            }
        }
        if replay == Replay::FromLaneBatch {
            checkpoint_batch = Some(spirv.clone());
        }
        if super::lane_uniform::enabled() || super::wave_barrier_opt::enabled() {
            super::lane_batch::apply(&mut spirv);
        }
        super::reg_opt::apply(&mut spirv);
        super::const_branches::settle(&mut spirv);
        super::mem2reg::apply(&mut spirv);
        if super::image_query_cse::enabled() {
            spirv = super::image_query_cse::run(spirv);
        }
        if super::gvn::late_enabled() {
            spirv = super::gvn::run(spirv, roles);
        }
        super::compute_opt::apply_post(stage, &mut spirv);
        super::compute_opt::apply_speculate(stage, &mut spirv, roles);
        super::licm_cluster::apply(stage, &mut spirv, roles);
        super::compute_opt::apply_calls(stage, &mut spirv, roles);
        if super::dead_calls::fold_all()
            && let Some(folded) = super::dead_branches::fold(&spirv)
        {
            spirv = folded;
        }
        super::guard_coalesce::apply(&mut spirv);
        super::finite_flow_spv::apply(&mut spirv);
        if replay != Replay::None && super::lane_auto::holds(&spirv) {
            return super::lane_auto::matched(|| match (checkpoint_inloop, checkpoint_batch) {
                (Some((saved, cap)), _) => {
                    finish_with(stage, program, saved, roles, protected, interlock, hoisted, fresh, run_post, Resume::FromInloopLca(cap))
                }
                (_, Some(saved)) => {
                    finish_with(stage, program, saved, roles, protected, interlock, hoisted, fresh, run_post, Resume::FromLaneBatch)
                }
                (None, None) => {
                    finish_with(stage, program, spirv, roles, protected, interlock, hoisted, fresh, run_post, Resume::Tail)
                }
            });
        }
    }
    super::lane_ff1_reuse::apply(&mut spirv);
    super::lane_batch::apply(&mut spirv);
    super::wave_barrier_opt::apply(stage, &mut spirv);
    super::wave_split_slim::apply(stage, &mut spirv);
    super::wave_split_v3::apply(stage, &mut spirv);
    super::guard_coalesce::apply_post_lane_batch(&mut spirv);
    super::flag_pack::apply(&mut spirv, protected);
    super::fn_mem_opt::apply_post_flag_pack(&mut spirv);
    super::bitcast_opt::apply(&mut spirv);
    super::scalar_opt::apply(&mut spirv);
    super::cast_join::apply(&mut spirv);
    super::mem2reg_late::apply(&mut spirv);
    super::sampler_hoist::apply(&mut spirv);
    super::const_fold_late::apply(&mut spirv);
    super::private_promote::apply(&mut spirv);
    super::late_gvn::apply(&mut spirv);
    super::movrel_range::apply(&mut spirv);
    super::known_range::apply(&mut spirv);
    super::bounds_unswitch::apply(stage, &mut spirv);
    super::cfg_simplify::apply(&mut spirv);
    super::zero_redirect::apply(&mut spirv);
    super::resolve_batch::apply(stage, program, roles, interlock, &mut spirv);
    super::resolve_hoist::post_batch(&mut spirv);
    super::root_load_cse::apply(&mut spirv);
    if !fresh {
        super::read_load_cse::apply(&mut spirv);
        super::psb_load_hoist::apply(&mut spirv);
    }
    super::pick_reuse::apply(&mut spirv, fresh);
    super::wave_butterfly::apply(&mut spirv);
    super::call_free::apply(stage, &mut spirv);
    super::lca_hoist::apply(&mut spirv);
    super::lca_load_hoist::apply(&mut spirv, fresh);
    super::mesh_opt::apply(stage, &mut spirv);
    super::mesh_opt_v2::apply(stage, &mut spirv);
    super::guard_row_share::apply(&mut spirv);
    super::guard_range_coalesce::apply(&mut spirv);
    super::ptr_guard_hoist::apply(&mut spirv);
    super::guard_coalesce_v2::apply(&mut spirv);
    super::guard_slim_v3::apply(&mut spirv);
    super::branch_fuse::apply(&mut spirv);
    super::img_desc_cse::apply(&mut spirv);
    if std::env::var_os("VICTORY_LATE_DCE").is_some_and(|v| v == "1")
        && let Some(pruned) = super::guard_coalesce::pure_dce(&spirv)
    {
        spirv = pruned;
    }
    super::late_fold::apply(&mut spirv);
    // After it: `late_fold` would make a minimum or a maximum of some of these spellings again.
    super::sass_slim::apply(&mut spirv);
    super::legacy_mul_finite::apply(&mut spirv);
    super::compute_slim::apply(&mut spirv);
    super::cull_mesh_slim::apply(stage, &mut spirv, protected);
    // POST_PASS_BOUNDARY: every pass inside `apply_post_passes` is pure `(Stage, &mut Vec<u8>)`.
    if !run_post {
        return spirv;
    }
    apply_post_passes(stage, &mut spirv);
    if interlock {
        match super::interlock::wrap(&spirv) {
            Some(wrapped) => spirv = wrapped,
            None => tracing::warn!("a primitive-ordered pixel program has no entry function to put the interlock around"),
        }
    }
    spirv
}

/// Applies the enabled pure `Stage, &mut Vec<u8>` post-emit optimization passes
/// in the exact order run by full translation.
pub(crate) fn apply_post_passes(stage: Stage, spirv: &mut Vec<u8>) {
    let empty = victory_spirv::det::HashSet::default();
    super::compute_slim_v2::apply(spirv);
    super::pbr_slim::apply(spirv);
    super::rt_shadow_slim::apply(spirv);
    super::shadowmask_loop_opt::apply(stage, spirv);
    super::rt_gi_slim::apply(spirv);
    super::rtgi_loop_slim::apply(spirv);
    super::scattering_slim::apply(stage, spirv);
    super::tiled_taa_slim::apply(stage, spirv);
    super::pixel_4k_slim::apply(stage, spirv);
    super::mesh_gbuf_4k_slim::apply(stage, spirv, &empty);
    super::bvh_skin_slim::apply(spirv);
    super::skinning_slim::apply(stage, spirv);
    super::hair_sim_slim::apply(stage, spirv);
    super::screenprobes_slim::apply(stage, spirv);
    super::probes_slim::apply(stage, spirv);
    super::volumetrics_v2::apply(stage, spirv);
    super::hair_v2::apply(stage, spirv);
    super::rt_resolve_slim::apply(stage, spirv);
    super::pixel_pbr_v2::apply(stage, spirv);
    super::tail_slim::apply(stage, spirv);
    if super::tiled_dof_slim::enabled() {
        *spirv = super::tiled_dof_slim::apply(stage, std::mem::take(spirv));
    }
    super::reg_sink_mesh::apply(stage, spirv);
    super::reg_sink_compute::apply(stage, spirv);
    super::ftz_slim::apply(stage, spirv);
}
