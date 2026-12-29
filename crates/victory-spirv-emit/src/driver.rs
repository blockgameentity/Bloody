//! Running the three translation stages and emitting one module.
//!
//! `victory_shader` already turns a container into a bare `Program`, a
//! `Structured` form of it, its resources and its interface. This module
//! runs those stages in the order the emitter needs (structurisation first,
//! because tracing per-lane descriptors reads it) and hands the four to the
//! emitter.

use victory_shader::native::{HwStage, NativeProgram, StageIo};
use victory_shader::{io, ir, native, resource, structure};

#[path = "driver_cfg.rs"]
mod cfg_check;

use crate::Error;
use crate::emitter::barrier_flow::{BarrierFlow, classify};
use crate::module::{Module, Stage};
use crate::phases::Phases;

/// A translated shader: the module plus what a pipeline must bind for it.
#[derive(Debug, Clone)]
pub struct Translation {
    /// The SPIR-V module, ready for `vkCreateShaderModule`.
    pub spirv: Vec<u8>,
    /// Which stage this is.
    pub stage: HwStage,
    /// The user-data dwords the shader reads, with the root parameter that
    /// fills each (the push-constant block's layout).
    pub user_data: Vec<victory_shader::binding::UserData>,
    /// The immediate samplers, `s<n>` at position `n`.
    pub samplers: Vec<[u32; 4]>,
    /// Root CBVs the shader reads, by root parameter index.
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the shader reads.
    pub root_srvs: Vec<u8>,
    /// The vertex attribute locations a vertex shader declares, by row: what
    /// the pipeline must describe as inputs, in this order.
    pub vertex_inputs: Vec<(u32, u8)>,
    /// The `vec4` output locations a vertex shader writes besides its
    /// position: what a geometry stage between it and the pixel shader passes
    /// on (`crate::rect_gs`).
    pub vertex_outputs: Vec<u32>,
    /// The compute form of a mesh program, for the pull vertex shader and the host:
    /// `[max_vertices, max_primitives, output...]` with one entry per record after the
    /// position, in order: `location | FLAT << 31`. Empty for every other module.
    pub mesh_pull: Vec<u32>,
    /// The module is the per-lane state machine, not structured control flow.
    pub machine: bool,
}

impl Translation {
    /// The module's stage as the emitter's own.
    pub fn stage_model(&self) -> Stage {
        match self.stage {
            HwStage::Ps => Stage::Pixel,
            HwStage::Cs => Stage::Compute,
            HwStage::Ms | HwStage::Gs => Stage::Mesh,
            _ => Stage::Vertex,
        }
    }
}

/// Base translation stopped right before [`apply_post_passes`], with flags
/// telling callers whether replaying [`apply_post_passes`] reproduces [`translate`].
#[derive(Debug, Clone)]
pub struct BaseTranslation {
    pub translation: Translation,
    pub interlock: bool,
    pub vk_memory: bool,
    pub spirv_opt: bool,
}

impl BaseTranslation {
    pub fn is_post_cacheable(&self) -> bool {
        !self.interlock && !self.vk_memory && !self.spirv_opt
    }
}

/// Applies the enabled pure `Stage, &mut Vec<u8>` post-emit optimization passes in order.
pub fn apply_post_passes(stage: Stage, spirv: &mut Vec<u8>) {
    crate::emitter::post_licm::apply_post_passes(stage, spirv);
}

fn vk_memory_active() -> bool {
    victory_shader::spv_features::features() & victory_shader::spv_features::support::VULKAN_MEMORY_MODEL != 0
}

fn spirv_opt_active() -> bool {
    let v = std::env::var("VICTORY_SPIRV_OPT").ok();
    let k = std::env::var("VICTORY_SPIRV_OPT_MIN_KIB").ok();
    crate::opt::mode_of(v.as_deref(), k.as_deref()) != crate::opt::Mode::Off
}

fn parse_first_program(container: &[u8]) -> Result<(NativeProgram, Option<std::sync::Arc<victory_shader::psv::Psv>>), Error> {
    let c = victory_shader::Container::parse(container)?;
    let dxil = c.part(victory_shader::FourCC::DXIL).or_else(|| c.part(victory_shader::FourCC::ACCC))
        .ok_or(victory_shader::ShaderError::Malformed("no DXIL part"))?;
    let program: NativeProgram = native::native_programs(dxil.data)?
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms | HwStage::Gs))
        .ok_or(victory_shader::ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute, mesh or geometry program",
        })?;
    let psv = c.part(victory_shader::FourCC::PSV0).and_then(|p| victory_shader::psv::Psv::parse(p.data).ok()).map(std::sync::Arc::new);
    Ok((program, psv))
}

/// Translates the first vertex, pixel, compute or mesh program of `container` to SPIR-V.
pub fn translate(container: &[u8]) -> Result<Translation, Error> {
    let (program, psv) = parse_first_program(container)?;
    translate_full(&program, false, psv)
}

/// Translates the first program of `container` up to the base checkpoint before [`apply_post_passes`].
pub fn emit_base(container: &[u8]) -> Result<BaseTranslation, Error> {
    let (program, psv) = parse_first_program(container)?;
    emit_base_program(&program, psv)
}

/// Translates one native program up to the base checkpoint before [`apply_post_passes`].
pub fn emit_base_program(
    program: &NativeProgram,
    psv: Option<std::sync::Arc<victory_shader::psv::Psv>>,
) -> Result<BaseTranslation, Error> {
    let pack2 = victory_shader::pack2::program_second_rows(program, psv.as_deref());
    let psv = psv.filter(|p| p.is_stage(program.stage));
    let (translation, interlock) = crate::emitter::lane_exact_retrying(|| {
        crate::emitter::lds_falling_back(|| translate_once_mode(program, false, psv.clone(), &pack2, false))
    })?;
    Ok(BaseTranslation { translation, interlock, vk_memory: vk_memory_active(), spirv_opt: spirv_opt_active() })
}

/// Translates one native program.
pub fn translate_program(program: &NativeProgram) -> Result<Translation, Error> {
    translate_with(program, false)
}

/// [`translate_program`], optionally forcing the per-lane state machine (the
/// barrier census compares the two shapes of one program).
pub fn translate_with(program: &NativeProgram, force_machine: bool) -> Result<Translation, Error> {
    translate_full(program, force_machine, None)
}

/// [`translate_with`] with the container's `PSV0` part, which types the
/// signature rows (flat integers, unsigned render targets).
pub fn translate_full(
    program: &NativeProgram,
    force_machine: bool,
    psv: Option<std::sync::Arc<victory_shader::psv::Psv>>,
) -> Result<Translation, Error> {
    let pack2 = victory_shader::pack2::program_second_rows(program, psv.as_deref());
    // The signature rows' types and interpolation, when the part is the program's own (a merged
    // stage keeps its description elsewhere).
    let psv = psv.filter(|p| p.is_stage(program.stage));
    let (mut t, _) = crate::emitter::lane_exact_retrying(|| {
        crate::emitter::lds_falling_back(|| translate_once_mode(program, force_machine, psv.clone(), &pack2, true))
    })?;
    // `VICTORY_SPIRV_OPT` (off): `spirv-opt -O` over the giant compute modules (`crate::opt`).
    crate::opt::apply(program.stage, &mut t.spirv);
    Ok(t)
}

/// The program's blocks and the resources the tracer found, as a translation sees them (static
/// tools: `archdiff/view_accesses.rs`).
#[cfg(test)]
pub(crate) fn tracked(
    program: &NativeProgram,
) -> Result<(victory_shader::ir::Program, resource::Resources), Error> {
    let p = victory_shader::spill::build(program)?;
    let io = io::raise(&p, program)?;
    let st = crate::emitter::exact_structure(program, &p, &io);
    let res = resource::track(&p, &program.layout, program.stage, st.as_ref().ok())?;
    Ok((p, res))
}

fn translate_once_mode(
    program: &NativeProgram,
    force_machine: bool,
    psv: Option<std::sync::Arc<victory_shader::psv::Psv>>,
    pack2: &[(u8, Option<u8>)],
    run_post: bool,
) -> Result<(Translation, bool), Error> {
    let mut t = Phases::new("translate");
    let p = victory_shader::spill::build(program)?;
    t.tick("spill::build");
    let mut io = io::raise(&p, program)?;
    t.tick("io::raise");
    let mask = match &program.io {
        victory_shader::native::StageIo::Ps { cb_shader_mask, .. } => *cb_shader_mask,
        _ => 0,
    };
    io.set_targets(psv, mask);
    io.set_pack2_rows(pack2.to_vec());
    // Structurisation first: tracing per-lane descriptors needs it.
    let st = crate::emitter::exact_structure(program, &p, &io);
    t.tick("exact_structure");
    let res = resource::track(&p, &program.layout, program.stage, st.as_ref().ok())?;
    t.tick("resource::track");
    let st = st?;
    let interlock = crate::emitter::interlock::wanted(program, &p);
    let out = emit_with_mode(program, &p, &st, &io, &res, force_machine, run_post);
    t.tick("emit_with");
    // One line per program: a title that shows no image is usually a shader
    // that did not translate, and the *reason* is what a reader needs.
    match &out {
        Ok(t) => tracing::debug!(
            stage = ?program.stage,
            blocks = p.blocks.len(),
            words = t.spirv.len() / 4,
            "translated to SPIR-V"
        ),
        Err(e) => tracing::warn!(
            stage = ?program.stage,
            code = program.code.len(),
            "not translated: {e}"
        ),
    }
    out.map(|tr| (tr, interlock))
}

/// Returns `true` when `program` MUST run in state-machine mode for GPU
/// deadlock/safety invariants:
/// - `Stage::Mesh` with `GS_ALLOC_REQ` or `s_barrier` (relies on `mesh_sync_step`
///   + `export.rs`'s `mesh_sync` output bounds check to prevent `Xid 109` / `Xid 32`).
/// - Multi-block `Stage::Compute` with `s_barrier` (relies on `compute_sync_step`
///   so workgroup barriers execute at the uniform top-level loop even when lanes
///   take early `s_endpgm` or divergent scalar branches, preventing `Xid 13` / `Xid 109`).
fn requires_machine_sync(
    program: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
) -> bool {
    // A mesh program stays structured when its output allocation has a
    // workgroup-uniform point (`emitter::mesh_alloc`); only one without goes
    // to `mesh_sync_step`.
    if program.stage == HwStage::Ms {
        return crate::emitter::mesh_alloc::plan(p, st).is_err();
    }
    if program.stage == HwStage::Gs {
        return p.blocks.iter().any(|blk| {
            blk.insts.iter().any(|ins| {
                ins.name() == "s_barrier"
                    || matches!(
                        ins.fields,
                        victory_shader::gfx10::Fields::Sopp { imm }
                            if ins.name() == "s_sendmsg" && (imm & 0xf) == 9
                    )
            })
        });
    }
    if program.stage == HwStage::Cs && p.blocks.len() > 1 {
        // Structured emission keeps the barrier an `OpControlBarrier`, which
        // is only safe where every lane of the workgroup reaches it
        // (`emitter::barrier_flow`); the rest stay on the machine.
        // `VICTORY_BARRIER_STRUCTURED=0` restores "every barrier on the machine".
        return match classify(program, p, st) {
            BarrierFlow::None => false,
            BarrierFlow::Divergent => true,
            _ => std::env::var_os("VICTORY_BARRIER_STRUCTURED").is_some_and(|v| v == "0"),
        };
    }
    false
}

/// Emits a program whose earlier stages already ran.
pub fn emit(
    program: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<Translation, Error> {
    emit_with(program, p, st, io, res, false)
}

use crate::emitter::structure::{EARLY_JOIN, EARLY_JOIN_SPLIT, SINK_FIRST};

/// A very large graph already exceeds level zero's node cap. Route shared
/// tails directly before paying for up to 64 full graph rebuilds to clone
/// individual arms. All standard plans remain available if validation fails.
fn nesting_order(blocks: usize) -> &'static [u8] {
    if blocks >= 8192 { &[SINK_FIRST, 0, 1, 2] } else { &[0, 1, 2, EARLY_JOIN_SPLIT, EARLY_JOIN] }
}

/// [`emit`], optionally forcing the state machine.
pub fn emit_with(
    program: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    force_machine: bool,
) -> Result<Translation, Error> {
    emit_with_mode(program, p, st, io, res, force_machine, true)
}

fn emit_with_mode(
    program: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    force_machine: bool,
    run_post: bool,
) -> Result<Translation, Error> {
    // `VICTORY_NESTED_ONLY=<level>`: a debugging loop, one structured attempt at that
    // level and no fallback (the refusal is returned), for iterating on the structurer.
    if let Some(level) = std::env::var("VICTORY_NESTED_ONLY").ok().and_then(|v| v.parse::<u8>().ok()) {
        return match nested(program, p, st, io, res, level, run_post) {
            Ok(done) => Ok(done),
            Err(Err(e)) => Err(e),
            Err(Ok(why)) => Err(Error::Invalid(format!("nested level {level} refused: {why}"))),
        };
    }
    let why = if force_machine || requires_machine_sync(program, p, st) {
        "Stage::Mesh requires mesh_sync".to_owned()
    } else {
        // Structured first: it is what Vulkan likes best and what most programs
        // take. A module nothing has checked is only known to be a module; the
        // validator is what makes "emitted" mean "Vulkan will take it".
        let mut last = String::new();
        for &level in nesting_order(p.blocks.len()) {
            match nested(program, p, st, io, res, level, run_post) {
                Ok(done) => return Ok(done),
                Err(Err(_)) if matches!(level, SINK_FIRST | EARLY_JOIN | EARLY_JOIN_SPLIT) => continue,
                Err(Err(e)) => return Err(e),
                Err(Ok(why)) => last = why,
            }
        }
        if crate::emitter::lds_refuse() {
            return Err(Error::Invalid(last));
        }
        last
    };
    // The console's CFG is often not something SPIR-V can nest, and no
    // amount of merge analysis makes an irreducible graph legal. The retry
    // emits the same program as a per-lane state machine, which is
    // structured by construction; only a program that fails both is a gap.
    // The state machine is correct but slow on the GPU (one loop over a switch
    // of every block, per lane): a pixel shader taken there cost ~860 ms per
    // draw (`ps_light_proxy_conservative`, `target/loop/world-rel-161-skiptl`),
    // so which programs fall back, and why, is worth a line.
    tracing::info!(stage = ?program.stage, blocks = p.blocks.len(), why = %why, "structured emission refused: the program runs as a state machine");
    let (spirv, emitter) = assemble(program, p, st, io, res, true, 0, run_post);
    let spirv = spirv.unwrap_or_default();
    if let Some(gap) = &emitter.gap {
        return Err(gap_error(gap));
    }
    match crate::validate::validate(&spirv).reason() {
        None => Ok(translation(program, spirv, emitter)),
        // The reason reported is the state machine's: it is the shape that
        // decided, so what it cannot express is what there is left to fix.
        // (The structured attempt's message, "selection must be
        // structured", says nothing a reader can act on.)
        Some(second) => {
            let _ = why;
            Err(Error::Invalid(second.to_owned()))
        }
    }
}

/// One nested (structured) attempt: the translation, `Err(Ok(why))` when the
/// state machine may still take the program, or `Err(Err(e))` for a gap no
/// shape can express.
fn nested(
    program: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    level: u8,
    run_post: bool,
) -> Result<Translation, Result<String, Error>> {
    let (spirv, emitter) = assemble(program, p, st, io, res, false, level, run_post);
    let mut t = Phases::new("nested");
    let spirv = match emitter.gap.as_ref().map(gap_error) {
        Some(e @ Error::Unsupported { what, .. }) if !is_merge_gap(what) => return Err(Err(e)),
        Some(Error::Unsupported { what, .. }) => return Err(Ok(what.to_owned())),
        Some(other) => return Err(Err(other)),
        None => match spirv {
            Ok(s) => s,
            Err(why) => return Err(Ok(why)),
        },
    };
    match {
        let r = crate::validate::validate(&spirv);
        t.tick("validate");
        r
    }
    .reason()
    {
        None => Ok(translation(program, spirv, emitter)),
        Some(why) => {
            cfg_check::maybe_dump_structured(program.stage, p.blocks.len(), level, &spirv);
            Err(Ok(why.to_owned()))
        }
    }
}

/// A gap the structured shape has and the state machine does not.
fn is_merge_gap(what: &str) -> bool {
    what.ends_with("with no legal merge point")
}

/// The error a gap reports.
fn gap_error(gap: &Error) -> Error {
    match gap {
        Error::Unsupported { offset, what } => Error::Unsupported {
            offset: *offset,
            what,
        },
        other => Error::Invalid(other.to_string()),
    }
}

/// The translation an emitted module is.
fn translation(
    program: &NativeProgram,
    spirv: Vec<u8>,
    emitter: crate::emitter::Emitter<'_>,
) -> Translation {
    let mesh_pull = mesh_pull_of(&emitter);
    Translation {
        machine: emitter.use_machine,
        spirv,
        stage: program.stage,
        user_data: emitter.user_data,
        samplers: emitter.samplers,
        root_cbvs: emitter.root_cbvs,
        root_srvs: emitter.root_srvs,
        vertex_inputs: emitter.interface.attribute_locations(),
        vertex_outputs: emitter.interface.output_locations(),
        mesh_pull,
    }
}

/// Builds the module of `program`, either nested or as a state machine, and
/// hands back its bytes with the emitter that made it (which knows what the
/// pipeline must bind).
#[allow(clippy::too_many_arguments)]
fn assemble<'a>(
    program: &'a NativeProgram,
    p: &'a ir::Program,
    st: &'a structure::Structured,
    io: &'a io::Io,
    res: &'a resource::Resources,
    use_machine: bool,
    level: u8,
    run_post: bool,
) -> (Result<Vec<u8>, String>, crate::emitter::Emitter<'a>) {
    let stage = match program.stage {
        HwStage::Ps => Stage::Pixel,
        HwStage::Cs => Stage::Compute,
        HwStage::Ms | HwStage::Gs => Stage::Mesh,
        _ => Stage::Vertex,
    };
    let mut module = Module::new(stage);
    // A primitive-ordered pixel program runs its UAV section in primitive order (`emitter::interlock`).
    let interlock = crate::emitter::interlock::wanted(program, p);
    if interlock {
        module.set_interlock();
    }
    if crate::emitter::interlock::early_depth_wanted(program, io) {
        module.set_early_fragment_tests();
    }
    // `DB_SHADER_CONTROL.CONSERVATIVE_Z_EXPORT`: the exported depth is on one side of the fragment's own.
    if let StageIo::Ps { db_shader_control, .. } = &program.io
        && program.stage == HwStage::Ps && victory_shader::depth_mode::enabled() {
            module.set_depth_mode(victory_shader::depth_mode::mode(*db_shader_control));
        }
    // A compute or mesh program's workgroup is the console's thread group.
    match &program.io {
        StageIo::Cs(cs) => {
            module.set_local_size(cs.threads[0], cs.threads[1], cs.threads[2]);
        }
        StageIo::Ms(ms) => {
            module.set_local_size(ms.threads.clamp(1, 128), 1, 1);
            module.set_mesh_limits(ms.max_vertices, ms.max_primitives);
        }
        _ if stage == Stage::Mesh => {
            module.set_local_size(64, 1, 1);
            module.set_mesh_limits(256, 256);
        }
        _ => {}
    }
    // The console's denormal mode, as far as the device offers the execution modes for it.
    let bits = victory_shader::float_mode::float_controls();
    let plan = victory_shader::float_mode::plan(program.float_mode, bits);
    let flush32 = plan.flushes32();
    module.set_float_plan(plan, bits);
    let mut emitter = crate::emitter::Emitter::new(program, p, st, io, res);
    emitter.use_machine = use_machine;
    emitter.norm_level = level;
    emitter.flush32 = flush32;
    if let StageIo::Cs(cs) = &program.io {
        emitter.compute_derivs = crate::spv_features::compute_derivatives(victory_shader::spv_features::features(), cs.threads);
    }
    // The emitter declares into this module and then writes its function
    // into the same one: two id spaces shared nothing but their numbers.
    let mut t = Phases::new("assemble");
    emitter.declare(&mut module);
    t.tick("declare");
    let spirv = module.finish("main", |b, function| {
        emitter.run(b, function);
    });
    t.tick("emit+finish");
    if emitter.gap.is_some() { return (Ok(spirv), emitter); }
    if !use_machine && let Some(why) = cfg_check::illegal_selection_exit(&spirv) {
        return (Err(why), emitter);
    }
    crate::emitter::census_flush();
    let mut roles = crate::emitter::gvn::Roles::of(&emitter.helpers);
    if crate::emitter::gvn::smem_enabled(p) {
        roles.smem = std::mem::take(&mut emitter.smem_ids);
    }
    let mut spirv = crate::emitter::gvn::run(spirv, &roles);
    t.tick("gvn");
    crate::emitter::compute_opt::apply_lca(emitter.stage(), &mut spirv, &roles);
    let protected: victory_spirv::det::HashSet<u32> = if crate::emitter::flag_pack::enabled() {
        emitter.vars.values().map(|id| id.0).collect()
    } else {
        victory_spirv::det::HashSet::default()
    };
    let do_post = run_post || interlock || vk_memory_active();
    let spirv = if do_post {
        crate::emitter::post_licm::finish_all(
            emitter.stage(), p, spirv, &roles, &protected, interlock, crate::emitter::licm::enabled(), |name| t.tick(name),
        )
    } else {
        crate::emitter::post_licm::finish_base(
            emitter.stage(), p, spirv, &roles, &protected, interlock, crate::emitter::licm::enabled(), |name| t.tick(name),
        )
    };
    t.tick("inline");
    // A POPS program needs the primitive order over the whole program.
    let spirv = if interlock && crate::emitter::interlock_tight::on() && !crate::emitter::interlock::is_pops(program) {
        crate::emitter::interlock_tight::tighten(spirv)
    } else {
        spirv
    };
    // The interlock orders memory by rules of its own: such a program keeps the GLSL450 model.
    let spirv = if interlock { spirv } else { crate::vk_memory::apply(program, p, spirv) };
    (Ok(spirv), emitter)
}

/// How a mesh program would be emitted: the alloc plan (or why there is none),
/// the structured module's size in words (`None` if it did not nest or
/// validate) and the state machine's.
#[derive(Debug, Clone)]
pub struct MeshCensus {
    pub plan: String,
    pub blocks: usize,
    pub structured_words: Option<usize>,
    pub machine_words: Option<usize>,
}

/// Diagnostic for a mesh `program`: the data the structured/machine choice is
/// made on (`victory-shaders/examples/mesh_census.rs`).
pub fn mesh_census(program: &NativeProgram) -> Result<MeshCensus, Error> {
    let p = victory_shader::spill::build(program)?;
    let st = structure::structure(&p);
    let res = resource::track(&p, &program.layout, program.stage, st.as_ref().ok())?;
    let io = io::raise(&p, program)?;
    let st = st?;
    let plan = match crate::emitter::mesh_alloc::plan(&p, &st) {
        Ok(None) => "none".to_owned(),
        Ok(Some(a)) => format!("{:?}", a.kind),
        Err(why) => format!("machine: {why}"),
    };
    let size = |machine: bool| {
        let (spirv, emitter) = assemble(program, &p, &st, &io, &res, machine, 0, true);
        let spirv = spirv.ok()?;
        (emitter.gap.is_none() && crate::validate::validate(&spirv).reason().is_none())
            .then_some(spirv.len() / 4)
    };
    Ok(MeshCensus {
        plan,
        blocks: p.blocks.len(),
        structured_words: size(false),
        machine_words: size(true),
    })
}

/// The module of `program` (the nested form, no validator) and the function
/// variable that holds each register, for the tests that run it
/// (`emitter::sim`).
#[cfg(test)]
#[allow(clippy::type_complexity)] pub(crate) fn translate_with_registers(
    program: &NativeProgram,
) -> Result<(Vec<u8>, Vec<(victory_shader::ir::Reg, u32)>), Error> {
    crate::emitter::lane_exact_retrying(|| crate::emitter::lds_falling_back(|| registers_once(program)))
}

#[cfg(test)]
#[allow(clippy::type_complexity)] fn registers_once(
    program: &NativeProgram,
) -> Result<(Vec<u8>, Vec<(victory_shader::ir::Reg, u32)>), Error> {
    let p = victory_shader::spill::build(program)?;
    let io = io::raise(&p, program)?;
    let st = crate::emitter::exact_structure(program, &p, &io);
    let res = resource::track(&p, &program.layout, program.stage, st.as_ref().ok())?;
    let st = st?;
    let levels = nesting_order(p.blocks.len());
    let ok_spv = |s: &Result<Vec<u8>, String>, e: &crate::emitter::Emitter<'_>| {
        e.gap.is_none() && s.as_ref().is_ok_and(|b| crate::validate::validate(b).reason().is_none())
    };
    let (mut spirv, mut emitter) = assemble(program, &p, &st, &io, &res, false, levels[0], true);
    for &level in &levels[1..] {
        if ok_spv(&spirv, &emitter) { break; }
        let (retry, retried) = assemble(program, &p, &st, &io, &res, false, level, true);
        if ok_spv(&retry, &retried) { (spirv, emitter) = (retry, retried); }
    }
    if let Some(gap) = &emitter.gap {
        crate::emitter::lds_refuse();
        return Err(gap_error(gap));
    }
    let mut spirv = spirv.map_err(Error::Invalid)?;
    let registers = emitter.vars.iter().map(|(reg, id)| (*reg, id.0)).collect();
    // As a run: the optimized module when `VICTORY_SPIRV_OPT` asks (its registers are SSA
    // values then, so only memory effects stay comparable).
    crate::opt::apply(program.stage, &mut spirv);
    Ok((spirv, registers))
}

/// Which shape `emit` gives a program: `Some(level)` for the structured
/// retry level that succeeded (0 = default nesting, 2 = loop-exit routing, 3 = sink first, 4 and 5 = early joins),
/// `None` for the per-lane state machine. A census tool, not a hot path.
pub fn structured_level(program: &NativeProgram) -> Result<Option<u8>, Error> {
    let p = victory_shader::spill::build(program)?;
    let st = structure::structure(&p);
    let res = resource::track(&p, &program.layout, program.stage, st.as_ref().ok())?;
    let io = io::raise(&p, program)?;
    let st = st?;
    if requires_machine_sync(program, &p, &st) {
        return Ok(None);
    }
    for &level in nesting_order(p.blocks.len()) {
        match nested(program, &p, &st, &io, &res, level, true) {
            Ok(_) => return Ok(Some(level)),
            Err(Err(_)) if matches!(level, SINK_FIRST | EARLY_JOIN | EARLY_JOIN_SPLIT) => continue,
            Err(Err(e)) => return Err(e),
            Err(Ok(_)) => {}
        }
    }
    Ok(None)
}

/// [`Translation::mesh_pull`] of an emitter: empty unless the program was made as the compute form.
fn mesh_pull_of(emitter: &crate::emitter::Emitter<'_>) -> Vec<u32> {
    if !emitter.mesh_compute() {
        return Vec::new();
    }
    let (max_v, max_p) = emitter.mesh_limits;
    let flat = emitter.interface.mesh_flat_locations();
    let mut out = vec![max_v, max_p];
    out.extend(
        emitter
            .interface
            .output_locations()
            .into_iter()
            .map(|l| l | if flat.contains(&l) { crate::mesh_pull::FLAT } else { 0 }),
    );
    out
}
