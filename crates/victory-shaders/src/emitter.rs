//! The real translator: a console shader container to SPIR-V modules.
//!
//! This is the one place the pre-compiler meets the emitter. Everything the
//! emitter's output depends on goes into [`Emitter::key`]:
//!
//! * the emitter crate's own version, so a build of it invalidates the cache;
//! * every `VICTORY_*` switch the translator reads, by name and value, because
//!   a run with `VICTORY_WAVE_WIDE=0` must not be served the translations an
//!   earlier run cached with the switch unset;
//! * whether this machine's adapter can do what some programs need, since that
//!   decides the form of a program.
//!
//! # Correctness: an empty answer is never a failure
//!
//! Three things can happen to a container, and they are kept apart on purpose:
//!
//! | what it is | answer | recorded as |
//! |---|---|---|
//! | a shader that translates | the modules | `Translated` |
//! | not a shader container at all | no modules | `Empty` |
//! | a shader that does not translate | `Err` | `Refused` |
//!
//! Only the first two may answer `Ok(empty)`, and both are facts about the
//! bytes rather than about us. Everything that is *our* failure — a malformed
//! DXBC container, a missing `DXIL` part, an unreadable `XBCH` stream, an
//! instruction with no SPIR-V form, a module `spirv-val` refuses — has to come
//! back as `Err`, or "0 refusals" would be a number that measures nothing.
//!
//! The one deliberate exception is a file that is not a container: a title's
//! data files pass through the same walk, and calling every one of them a
//! refusal would drown the ones that matter.

use std::path::Path;

use victory_shader::dxbc::Container;
use victory_shader::{FourCC, native_programs};
use victory_spirv_emit::{Error, driver};

use crate::walk::Translator;

/// Every switch the translator reads, in the order it is hashed.
///
/// The list is deliberately explicit: a switch added to the emitter without
/// being added here would serve stale translations, so the tests check that the
/// list has no duplicates and that a value changes the key.
/// The switches the emitter key hashes.
pub fn key_vars() -> &'static [&'static str] {
    KEYED
}

const KEYED: &[&str] = &[
    "VICTORY_SPV_FEATURES",
    "VICTORY_MAX_RECONV",
    "VICTORY_QUAD_CONTROL",
    "VICTORY_COMPUTE_DERIV",
    "VICTORY_ARRAY_AS_2D",
    "VICTORY_SAMPLED_ARRAYS",
    "VICTORY_WAVE_WIDE",
    "VICTORY_WATER_VOLUME_PORTALS",
    "VICTORY_WAVE_DEEP_SKIPS",
    "VICTORY_WAVE_OWN_BITS",
    "VICTORY_WAVE_LOCAL",
    "VICTORY_LDS_WRITE_ONLY_OK",
    "VICTORY_LDS_LAST_RESORT",
    "VICTORY_WAVE_WIDE_FALLBACK",
    "VICTORY_WAVE_WIDE_FALLBACK_SKIP",
    "VICTORY_F16_NEAREST",
    "VICTORY_FILTER_3D",
    "VICTORY_HELPER_OWN",
    "VICTORY_FIRSTLANE_OWN",
    "VICTORY_FIRST_HALF",
    "VICTORY_STRICT_JOINS",
    "VICTORY_MESH_OUTPUT_STRICT",
    "VICTORY_BVH_FENCES",
    "VICTORY_BVH_BOUNDS",
    // `0`: an `idxen` access through a built root `V#` steps by its own size, not the stride (`built_stride.rs`).
    "VICTORY_BUILT_STRIDE",
    // `0`: `v_cndmask_b32` on a constant SGPR mask tests the word, not the lane's bit (`literal_mask.rs`).
    "VICTORY_LITERAL_MASK",
    "VICTORY_MASK_LANE_BITS",
    "VICTORY_MASK_HALVES",
    "VICTORY_UNSET_VGPR",
    "VICTORY_MASK_LANE_BITS_QUAD",
    "VICTORY_SAVEEXEC_EXEC",
    "VICTORY_WRITELANE_NO_EXEC",
    "VICTORY_STALE_LANES",
    // Keyed by the node test's answer (`victory_shader::bvh_miss::key_value`), which the builder
    // switches decide while it is unset.
    "VICTORY_BVH_MISS",
    "VICTORY_BVH_NODE_TEST",
    "VICTORY_BVH_LOAD4",
    "VICTORY_BVH_RAY_QUERY",
    "VICTORY_RAYTRACING",
    "VICTORY_NAN_SCRUB",
    "VICTORY_MEMORY_NEAR",
    "VICTORY_MESH_LINK",
    "VICTORY_QUAD_DIVERGENT",
    "VICTORY_THREAD_TICKET",
    "VICTORY_LDS_LOOP_ATOMICS",
    "VICTORY_LDS_BOUNDS",
    "VICTORY_LDS_BOUNDS_EXEMPT",
    "VICTORY_LOOPS_WAVE",
    "VICTORY_LDS_FIRST_INIT",
    "VICTORY_LDS_INIT_HOIST",
    "VICTORY_HDR_CLAMP",
    "VICTORY_SAMPLED_MARKS",
    "VICTORY_DEFRAG",
    "VICTORY_EARLY_DEPTH",
    "VICTORY_LIFT_LEGACY_MUL",
    "VICTORY_LIFT_LEGACY_POS",
    "VICTORY_LIFT_LEGACY_WIDE",
    "VICTORY_LEGACY_ASSUME_FINITE",
    "VICTORY_LEGACY_MUL_FACTS",
    // `1`: pixel and vertex programs drop the zero test beside a finite factor too (`emitter/legacy_facts.rs`).
    "VICTORY_LEGACY_MUL_OPT",
    // `1`: late SPIR-V finiteness pass removing provably-redundant legacy-mul guards (`emitter/legacy_mul_finite.rs`).
    "VICTORY_LEGACY_MUL_FINITE",
    "VICTORY_FINITE_FLOW",
    "VICTORY_PTR_FORM",
    "VICTORY_GUARD_TABLE_REGS",
    // `1`: buffer guard / range-check coalescing (`emitter/guard_coalesce.rs`).
    "VICTORY_GUARD_COALESCE",
    "VICTORY_PTR_PAGEDIR",
    "VICTORY_VIEW_BOUNDED_LOADS",
    "VICTORY_VIEW_DIRECT",
    // `1`: stamped title addresses are translated through the host page table (`emitter/title_addr.rs`).
    "VICTORY_TITLE_ADDR",
    "VICTORY_SOFFSET_RANGE",
    "VICTORY_BOUNDS_ROOT",
    // `1`: a by-slot descriptor resolve checks its table slot against the table's reach, one hoistable call per slot (`emitter/table_reach.rs`).
    "VICTORY_TABLE_REACH",
    "VICTORY_LDS_EXACT",
    "VICTORY_GVN_ROOT",
    "VICTORY_SPIRV_MEM2REG",
    "VICTORY_GVN_FORMAT",
    "VICTORY_GVN_SMEM",
    "VICTORY_BARRIER_SCALAR_CMP",
    "VICTORY_BARRIER_UNIFORM_VALU",
    "VICTORY_BARRIER_NO_SKIP",
    "VICTORY_LDS_NO_SKIP",
    "VICTORY_LDS_READ_FIRST",
    "VICTORY_UNSET_SGPR",
    "VICTORY_SDWA_SOURCES",
    "VICTORY_LDS_LOOP_BARRIERS",
    "VICTORY_LDS_TABLES",
    "VICTORY_WAVE_REDUCE_SMALL",
    // `1`: an `s_barrier` behind a uniform branch inside a divergent arm goes to the state machine (`emitter/barrier_flow.rs`).
    "VICTORY_BARRIER_CLOSED",
    "VICTORY_GVN_LATE",
    "VICTORY_ROTATED_LOOPS",
    "VICTORY_RESOLVE_LICM",
    // `1`: a store's descriptor resolve is an invariant call plus the bounds test (`resolve_write`).
    "VICTORY_RESOLVE_WRITE",
    // `1` (with `VICTORY_RESOLVE_LICM`, `VICTORY_GVN_SMEM`): invariant SMEM reads leave loops (`licm`).
    "VICTORY_LICM_SMEM",
    // `<n>`/`off`: the per-loop cap of live-in dwords the table-resolve hoist may reach (`licm_pressure`); default 96.
    "VICTORY_LICM_REGS",
    // `0`: every in-loop resolve site is priced and hoisted on its own (`emitter/licm_dedup.rs`).
    "VICTORY_LICM_DEDUP",
    "VICTORY_LICM_LITERALS",
    // `<n>`: a resolve class whose in-loop sites weigh less than `n` stays in the loop (`emitter/licm_budget.rs`).
    "VICTORY_LICM_MIN_SITES",
    // `1`: the register cap of the hoist also counts the register-file variables live into a loop (`emitter/licm_vars.rs`).
    "VICTORY_LICM_VARS",
    // `0`: a helper call whose result nothing reads is kept (`emitter/dead_calls.rs`).
    "VICTORY_DEAD_CALLS",
    // `0`: the guard snapshot stays when no instruction reads it (`emitter/private_dead.rs`).
    "VICTORY_PRIVATE_DEAD",
    // `0`: empty selections are folded only in modules from 512 KiB (`emitter/dead_calls.rs`).
    "VICTORY_DEAD_BRANCHES_ALL",
    // `0`: an unused subgroup vote / ballot stays (`emitter/dead_calls.rs`).
    "VICTORY_DEAD_SUBGROUP",
    // `1`: a wave64 mask exchanged once answers its later exchanges; `auto`: this, `VICTORY_LANE_UNIFORM` and
    // `VICTORY_INLOOP_RESOLVE_LCA` only in programs where one mask answers three or more (`emitter/lane_auto.rs`).
    "VICTORY_LANE_FF1_REUSE",
    // `1`: batch wave64 cross-half exact exchanges and fold reduction broadcasts (`emitter/lane_batch.rs`).
    "VICTORY_LANE_BATCH",
    // `1`: prove 32-lane shuffle-tree reductions uniform for `lane_batch` (`emitter/lane_uniform.rs`).
    "VICTORY_LANE_UNIFORM",
    // `1`: wave64-on-wave32 barrier/ballot optimizations (`emitter/wave_barrier_opt.rs`).
    "VICTORY_WAVE_BARRIER_OPT",
    // `1`: wave64-on-wave32 split-half ballot reuse and barrier fusion (`emitter/wave_split_slim.rs`).
    "VICTORY_WAVE_SPLIT_SLIM",
    // `1`: downstream wave64-on-wave32 split-half barrier, reduction collapse, and fusion (`emitter/wave_split_v3.rs`).
    "VICTORY_WAVE_SPLIT_V3",
    // `1`: host-FTZ FLT_MIN & denorm-guard elimination and safe algebraic folds (`emitter/ftz_slim.rs`).
    "VICTORY_FTZ_SLIM",
    // `1`: nested-guard sibling CSE for `OpImageQuery*` and derived ops (`emitter/image_query_nested.rs`).
    "VICTORY_IMAGE_QUERY_NESTED",
    // `1`: in-loop per-cluster dedup/hoist of speculable resolves before `inline_loops` (`emitter/inloop_lca.rs`).
    "VICTORY_INLOOP_RESOLVE_LCA",
    // `1`: bit-pack constant-only structured-CFG Function int flag variables into uint32 words (`emitter/flag_pack.rs`).
    "VICTORY_FLAG_PACK",
    // `0`: the parameter block is not declared `NonWritable` (`module.rs`).
    "VICTORY_ROOT_NONWRITABLE",
    "VICTORY_SAMPLER_HOIST",
    "VICTORY_CONST_FOLD_LATE",
    "VICTORY_PRIVATE_PROMOTE",
    "VICTORY_LATE_GVN",
    "VICTORY_CFG_SIMPLIFY",
    // `0`: an `exp mrtz` depth export is not stored to `gl_FragDepth` (`interface.rs`, the old behaviour).
    "VICTORY_FRAG_DEPTH_EXPORT",
    // `0`: a depth-writing pixel program gets no `DepthLess`/`DepthGreater` from `CONSERVATIVE_Z_EXPORT` (`victory_shader::depth_mode`).
    "VICTORY_CONSERVATIVE_DEPTH",
    // `0`: lane-condition diagrams keep their `OpSelect` chains and per-use bool loads (`emitter/lanes.rs`).
    "VICTORY_EXEC_SSA",
    "VICTORY_GUARD_INLINE",
    "VICTORY_GUARD_INLINE_MAX_KIB",
    "VICTORY_GUARD_INLINE_GFX_MAX_KIB",
    "VICTORY_GUARD_INLINE_LOOPS",
    "VICTORY_GUARD_INLINE_ABOVE_LOOPS",
    "VICTORY_NORM_ONCE_L1",
    "VICTORY_GUARD_SPLIT_SEARCH",
    "VICTORY_GUARD_DIR",
    "VICTORY_ELEMS_DIV",
    "VICTORY_CHEAP_BOUNDS",
    "VICTORY_WIDE_LOADS",
    "VICTORY_WIDE_STRUCTS",
    "VICTORY_SAT_FORMS",
    "VICTORY_GUARD_FLAT",
    "VICTORY_VK_MEMORY_MODEL",
    "VICTORY_BOUNDS_UNSWITCH",
    "VICTORY_BOUNDS_UNSWITCH_MIN_PCT",
    "VICTORY_LATE_DCE",
    // `1`: uncalled helpers dropped and range algebra folded in the finished module (`emitter/late_fold.rs`).
    "VICTORY_LATE_FOLD",
    // `1`: spellings the NVIDIA compiler expands badly, written another way (`emitter/sass_slim.rs`).
    "VICTORY_SASS_SLIM",
    // `1`: post-emit compute/mesh slimming (const dedup, root_load_cse, nonneg SMax, const/id/not/copy fold, extended GVN).
    "VICTORY_COMPUTE_SLIM",
    "VICTORY_KNOWN_RANGE",
    "VICTORY_MOVREL_NARROW",
    "VICTORY_ATOMIC_FOLD",
    "VICTORY_ZERO_REDIRECT",
    "VICTORY_ZERO_REDIRECT_MIN",
    "VICTORY_READ_LOAD_CSE",
    "VICTORY_PSB_LOAD_HOIST",
    "VICTORY_ROOT_LOAD_CSE",
    // `1`: the rows of a record behind one check share its guarded address (`emitter/guard_row_share.rs`).
    "VICTORY_GUARD_ROW_SHARE",
    // `1`: pointer-guard range coalescing, SMax(nonneg, 0) folding, dom-range implication, and same-nest address sharing (`emitter/guard_range_coalesce.rs`).
    "VICTORY_GUARD_RANGE_COALESCE",
    "VICTORY_PTR_GUARD_HOIST",
    "VICTORY_GUARD_COALESCE_V2",
    "VICTORY_GUARD_SLIM_V3",
    "VICTORY_SAMPLER_PICK_REUSE",
    "VICTORY_QUAD_SWIZZLE",
    "VICTORY_RESOLVE_BATCH",
    // `1`: hoist duplicate `ptr_check_root_reach`, reuse flattened resolve ops across groups, and clean up post-batch (`emitter/resolve_hoist.rs`).
    "VICTORY_RESOLVE_HOIST",
    "VICTORY_RESOLVE_REDIRECT",
    "VICTORY_REACH_SPLIT",
    "VICTORY_REACH_FUSE",
    "VICTORY_GUARD_INLINE_BUDGET",
    "VICTORY_GUARD_INLINE_GFX_BUDGET",
    "VICTORY_DEVMEM_BITMAP",
    "VICTORY_TEX_FEEDBACK",
    "VICTORY_DESC_HEAP",
    "VICTORY_DESC_HEAP_GFX",
    "VICTORY_LIFT_UDIV",
    "VICTORY_LANE_XCHG",
    "VICTORY_LANE_EXACT",
    "VICTORY_LANE_EXACT_LOOPS",
    // `0`: LDS barriers only at blocks post-dominating the entry (`emitter/lds_barrier.rs`).
    "VICTORY_LDS_BARRIER_UNIFORM",
    "VICTORY_LDS_TILE_LOOP", // Synchronize split-wave tile production and reuse in uniform loops.
    "VICTORY_LANE_EXACT_WAVES",
    // Default on, `0` off: the exact plan enters a region skipped by a far jump too (`victory_shader::structure::far_skip`).
    "VICTORY_LANE_EXACT_FAR",
    // `0`: a mesh position that is not finite is exported as is, not as NaN (`emitter/mesh_cull.rs`); `w`: also `|w|` < eps.
    "VICTORY_MESH_CULL",
    "VICTORY_MESH_PROBE", // The mesh counters and NaN writes (`emitter/mesh_probe.rs`).
    "VICTORY_CLASS_CONST",
    "VICTORY_READFIRST_PURE",
    "VICTORY_READFIRST_WIDE", // default on, `0`|`chains`: lane reads of loop-uniform words make no exchange (`victory_shader::lane_free_wide`).
    "VICTORY_FOLD_INT",
    "VICTORY_WAVE_REDUCE",
    "VICTORY_WAVE_BUTTERFLY",
    "VICTORY_WAVE_SCAN",
    // `0`: constant-shape cross-lane reads keep the generic shuffle (`emitter/lane_native.rs`).
    "VICTORY_LANE_NATIVE",
    // `0`: a lane read into an SGPR stays inside its lane guard (`emitter/scalar_uniform.rs`).
    "VICTORY_SGPR_UNIFORM",
    // `0`: `v_mov vN, sK` + `v_readfirstlane` is a shuffle again (`emitter/readfirst_mov.rs`); `1`: loop-limit hit counter (`emitter/loop_count.rs`).
    "VICTORY_READFIRST_MOV",
    "VICTORY_LOOP_LIMIT_COUNT",
    // `0`: a region switching to whole-wave mode keeps its per-lane `s_cbranch_execz` (`emitter/whole_wave.rs`).
    "VICTORY_WHOLE_WAVE_SKIP",
    "VICTORY_WAVE_BRANCHES",
    // `1`: an alpha-killed pixel runs on while its quad has a live one; `all`: to the export (`emitter/quad_kill.rs`).
    "VICTORY_QUAD_KILL",
    // `1`: a pixel program's position w is clip w, not its reciprocal (`emitter/pixel_inputs.rs`).
    "VICTORY_POS_W",
    // `1`: the exact plan keeps the mask skips of regions with no exchange (`emitter/exact_regions.rs`).
    "VICTORY_EXACT_REGIONS",
    // `0`: every exact exchange keeps its trailing barrier (`emitter/lane_exact.rs`, two banks).
    "VICTORY_XCHG_BANKS",
    // `0`: a wave64 mask count at a uniform point is made at the mask's writes (`emitter/bcnt_site.rs`).
    "VICTORY_BCNT_SITE",
    // `1`: an `image_sample*` picks its Vulkan sampler from its S# (`sampler_pick`).
    "VICTORY_SAMPLER_STATE",
    // `0`: sampler heap descriptors are read from root table 0, not from the heap (`victory_shader::emit::sampler_heap`).
    "VICTORY_SAMPLER_HEAP",
    // `1`: buffer loads range-checked against their descriptor (`emitter/load_bounds.rs`); default on since 2026-12-13 (=0 off; +1-3 % SPIR-V).
    "VICTORY_LOAD_BOUNDS",
    // `0`: an `offen`-only access through a structured view (stamped stride > a dword) is bounded by its byte length too (`emitter/load_bounds.rs`).
    "VICTORY_BOUNDS_STRUCT_OFFEN",
    // `zero`/`vsharp`: an untagged table slot reads 0 / its raw V# instead of the table own bytes (`emitter/untagged.rs`).
    "VICTORY_UNTAGGED",
    // `1`: MUBUF typed accesses convert by the stamped format code (`emitter/typed_format.rs`).
    "VICTORY_TYPED_FORMAT",
    "VICTORY_TYPED_STORE_NARROW",
    // `1`: an XYZW typed store into an `R8_UINT` view encodes X only (`emitter/typed_format/r8_store.rs`).
    "VICTORY_TYPED_STORE_R8",
    "VICTORY_TYPED_LOAD_R8",
    // `0` none, unset/`exposure` pixel-program typed stores only, `1` every typed access of compute and pixel
    // programs: a buffer-form access to a texture UAV becomes an image access (`emitter/texbuf.rs`).
    "VICTORY_UAV_TEX_BUFFER",
    // `1`: typed loads and stores dispatch once on the format kind, arms joined by `OpPhi` (`emitter/typed_format_branch.rs`).
    "VICTORY_TYPED_BRANCH",
    // `1`: `R11G11B10_FLOAT` typed-store subnormals round to nearest even (`emitter/typed_format_conv.rs`).
    "VICTORY_UF_SUBNORM_RTNE",
    // `0`: a typed access keeps its converting body at the site instead of one helper call (`emitter/typed_format_outline.rs`).
    "VICTORY_TYPED_OUTLINE",
    "VICTORY_TYPED_ALIGN_CALLEE",
    "VICTORY_TYPED_HOIST",
    // `1`: a loop- or program-constant typed view's format is decoded once, not per load (`emitter/typed_once.rs`).
    "VICTORY_TYPED_ONCE",
    "VICTORY_TYPED_ZERO_ST",
    "VICTORY_TYPED_UNSWITCH",
    "VICTORY_TYPED_UNSWITCH_MAX",
    "VICTORY_TYPED_UNSWITCH_CODES",
    "VICTORY_TYPED_UNSWITCH_MIN",
    // `0`: a giant compute module copies the typed converting bodies into its loops again (`emitter/typed_pin.rs`).
    "VICTORY_TYPED_COLD_PIN",
    "VICTORY_TYPED_COLD_PIN_MIN_KINSTR",
    // `0`: `s_buffer_load_*` through a table view reads past its byte length; `exact`: zero per dword (`emitter/smem_bounds.rs`).
    "VICTORY_SMEM_BOUNDS",
    "VICTORY_SMEM_WHOLE", "VICTORY_SMEM_ROWS",
    // `1`: every constant-lane SGPR spill slot is a function variable (`emitter/spill_lanes.rs`).
    "VICTORY_SPILL_LANES",
    "VICTORY_SPILL_MOVREL",
    // `1`: `spirv-opt -O` over compute modules >= `VICTORY_SPIRV_OPT_MIN_KIB` (`victory_spirv_emit::opt`).
    "VICTORY_SPIRV_OPT",
    "VICTORY_SPIRV_OPT_MIN_KIB",
    // `1`: opt-in compute SPIR-V optimizations (`emitter/compute_opt.rs`).
    "VICTORY_COMPUTE_OPT",
    // `1`: iterative dominator-tree LCA hoisting and deduplication of pure SPIR-V instructions (`emitter/lca_hoist.rs`).
    "VICTORY_LCA_HOIST",
    // `1`: deep pure LCA + guarded/clobber-free `PhysicalStorageBuffer` load LCA hoisting (`emitter/lca_load_hoist.rs`).
    "VICTORY_LCA_LOAD_HOIST",
    // `1`: mesh_sync forwarding, uncapped LCA hoist, non-speculative pure LICM, and branch sinking (`emitter/mesh_opt.rs`).
    "VICTORY_MESH_OPT",
    // `1`: nonneg SMax/UMin fold, read-only SB/PSB/AC/UMulExtended GVN+LCA, and mark-and-sweep DCE (`emitter/mesh_opt_v2.rs`).
    "VICTORY_MESH_OPT_V2",
    // `1`: const dedup/fold, nonneg SMax/UMin, scalar Function-var fwd+DSE, scoped SB/PSB GVN, zero-redir PSB hoist (`emitter/cull_mesh_slim.rs`).
    "VICTORY_CULL_MESH_SLIM",
    // `1`: late private_promote, u64 cmp narrowing, Select(c,v,0) canon, same-block align mask & UMulExtended.lo reuse, FP nonneg/half cleanups, live-gated loop-body invariant preheader hoist (`emitter/compute_slim_v2.rs`).
    "VICTORY_COMPUTE_SLIM_V2",
    // `1`: PBR/ScreenProbes/TAA exact algebraic folds, sign-bit finiteness, NR legacy-mul, FAbs drop, and pressure-gated GVN (`emitter/pbr_slim.rs`).
    "VICTORY_PBR_SLIM",
    // `1`: shadowmask/BVH-skinning exact bperm/med3/nonneg-SMax/fclamp folds, same-block ballot/broadcastFirst CSE, Function-local fwd/DSE, and local pure GVN (`emitter/rt_shadow_slim.rs`).
    "VICTORY_RT_SHADOW_SLIM",
    // `1`: shadowmask struct-OpPhi SROA, const-composite folding, PSB vector load narrowing, cross-block Function-var DSE+fwd, and exact boolean factoring (`emitter/shadowmask_loop_opt.rs`).
    "VICTORY_SHADOWMASK_LOOP_OPT",
    // `1`: ray-query & GI pass: hit-diamond collapse, single-arm diamond fusion, mutation-checked OpRayQueryGet* CSE, cap-break merge, IMul/UMul pairing, shared LogicalAnd tail factoring, and RT-aware pure DCE (`emitter/rt_gi_slim.rs`).
    "VICTORY_RT_GI_SLIM",
    // `1`: RTGI/lighting hot-loop pass: exact algebraic folds, pressure-gated loop-invariant hoisting, dominator-tree GVN + OpAccessChain/ConvertUToPtr CSE, and sound read-only PSB load CSE (`emitter/rtgi_loop_slim.rs`).
    "VICTORY_RTGI_LOOP_SLIM",
    // `1`: scattering/transmittance compute pass: exact algebraic folds + Function-local fwd/DSE, same-condition diamond fusion, both-arms hoisting, OpImageQuery* OpPhi reuse, GVN + UC descriptor/PSB load CSE, and pressure-gated LICM (`emitter/scattering_slim.rs`).
    "VICTORY_SCATTERING_SLIM",
    // `1`: Compute+Pixel tiled lighting & TAA pass: wave64-on-wave32 barrier batching/reuse, wave-base folding, cross-block Function-var DSE+fwd, read-only call/image CSE, and NoContraction-safe FP folds (`emitter/tiled_taa_slim.rs`).
    "VICTORY_TILED_TAA_SLIM",
    // `1`: 4K Pixel shader pass: cross-block Function-var liveness DSE+fwd, interproc read-only call/desc/image/load CSE, nonneg SMax/UMin/Select/Extract/Bitcast folds, and NoContraction-safe FP/legacy_mul folds (`emitter/pixel_4k_slim.rs`).
    "VICTORY_PIXEL_4K_SLIM",
    // `1`: interproc nonneg SMax/UMin, sel-sub-smax reuse, bitcast collapse, nested Select/FAbs/guard-range folds, and sibling LCA hoist (`emitter/mesh_gbuf_4k_slim.rs`).
    "VICTORY_MESH_GBUF_4K_SLIM",
    // `1`: BVH skinning bit-cascade collapse, duplicate waterfall descriptor-resolve hoisting/unwrap, typed_st ncomp gating, SMax-Select pushdown/CSE, and Function-local fwd/DSE (`emitter/bvh_skin_slim.rs`).
    "VICTORY_BVH_SKIN_SLIM",
    // `1`: skinning compute pass: cross-block Function-var fwd/DSE, R8/R16_UINT typed_st fast-path & typed_enc OpSwitch, bitcast-aware waterfall hoisting, cascade collapse, exact FP/SMax/GVN (`emitter/skinning_slim.rs`).
    "VICTORY_SKINNING_SLIM",
    // `1`: smh_sim hair physics monotone bool mask-tree factoring, exact NaN-preserving clamp collapse, PackHalf2x16 pair merge, exact FLT_MIN test elimination, scalar Function-var fwd/diamond-phi/liveness-DSE, dominated unsigned bounds & LICM, and pure GVN (`emitter/hair_sim_slim.rs`).
    "VICTORY_HAIR_SIM_SLIM",
    // `1`: ScreenProbes raybin/gather/resolve loop unswitching, descriptor/invariant hoisting, exact FP/int/select folds, immutable UC/NW-SB/PSB load CSE, and pure GVN (`emitter/screenprobes_slim.rs`).
    "VICTORY_SCREENPROBES_SLIM",
    // `1`: indirect_light_probes compute pass (`emitter/probes_slim.rs`).
    "VICTORY_PROBES_SLIM",
    // `1`: scattering/volumetrics Round 2 compute pass (`emitter/volumetrics_v2.rs`).
    "VICTORY_VOLUMETRICS_V2",
    // `1`: smh_sim hair physics & HairIB Round 2 compute pass (`emitter/hair_v2.rs`).
    "VICTORY_HAIR_V2",
    // `1`: CS_RaytracingResolve, FinalGather, ShadowMask & TAA2 compute pass (`emitter/rt_resolve_slim.rs`).
    "VICTORY_RT_RESOLVE_SLIM",
    // `1`: 4K Pixel/PBR Round 2 pass (`emitter/pixel_pbr_v2.rs`).
    "VICTORY_PIXEL_PBR_V2",
    // `1`: lightweight Compute/Pixel/Mesh tail slimming pass (`emitter/tail_slim.rs`).
    "VICTORY_TAIL_SLIM",
    // `1`: tiled lighting & DoF compute slimming pass (`emitter/tiled_dof_slim.rs`).
    "VICTORY_TILED_DOF_SLIM",
    // `1`: enable Vulkan ray-query + position-fetch reflections (`0f82c700`).
    "VICTORY_RT_REFLECTIONS_V2",
    // `0`: disable `VK_KHR_ray_tracing_position_fetch` cuts in `rt_sites/cut/listed.rs`.
    "VICTORY_RAY_QUERY_POSITION_FETCH",
    // `1`: pressure-driven sinking and split-range rematerialization for Mesh shaders (`emitter/reg_sink_mesh.rs`).
    "VICTORY_REG_SINK_MESH",
    // `1`: compute register-pressure sinking, constant composite folding, and pure rematerialization (`emitter/reg_sink_compute.rs`).
    "VICTORY_REG_SINK_COMPUTE",
    // `1`: two selections in a row on one condition are one (`emitter/branch_fuse.rs`).
    "VICTORY_BRANCH_FUSE",
    // `1`: image/sampler descriptor CSE, both-arms hoisting, structured same-cond region fusion, dominated fact folding, and canonical guarded PSB load CSE (`emitter/img_desc_cse.rs`).
    "VICTORY_IMG_DESC_CSE",
    // `1`: guarded `_root` resolves of sibling arms hoisted onto their dominator (`emitter/compute_opt.rs`).
    "VICTORY_RESOLVE_SPECULATE",
    // `psv`: colour exports numbered by the PSV0 targets, not CB_SHADER_MASK (`io::targets`).
    "VICTORY_MRT_RULE",
    // `0`: ds_swizzle/ds_bpermute read inactive source lanes as they are, not 0 (`lds.rs`).
    "VICTORY_SWIZZLE_EXEC",
    // `0`: dword 2 of a V# loaded from a table slot is what memory holds, not its record count (`counted_views.rs`).
    "VICTORY_COUNTED_VIEWS",
    // `0`: words 1..=5 of a T# a program reads as numbers are the stamp's, not the image's shape (`tsharp.rs`).
    "VICTORY_TSHARP_FIELDS",
    // `1`: proven `s_buffer_load_dwordx8` constants (f32, table index) are not rewritten as T#s (`tsharp_reads.rs`).
    "VICTORY_TSHARP_CONSTANTS",
    // `0`: no per-program GFX10 code replacements (`victory_shader::code_patch`); `all`: also the opt-in ones.
    "VICTORY_CODE_PATCH",
    // Default on, `0` off: water's temporal resolve takes no radiance of invalid rays (`code_patch/water_reject.rs`).
    "VICTORY_WATER_REJECT",
    // The width a non-16:9 output puts into the TAA resolve (`code_patch/taa_width.rs`); `1`: `code_patch/pyramid_4x3.rs`.
    "VICTORY_OUTPUT", "VICTORY_TAA_WIDTH", "VICTORY_PYRAMID_4X3",
    // `0`: v_rcp_f32 is the plain division even where a rounding reads it (`rcp_round.rs`).
    "VICTORY_RCP_ROUND",
    // `0`: v_mad_f32/madak/madmk/mad_legacy are fused (`Fma`), not product rounded then add (`emitter/mad_unfused.rs`).
    "VICTORY_MAD_UNFUSED",
    // `0`: v_cvt_rpi_i32_f32 rounds half to even, not `floor(x + 0.5)` (`emitter/trans.rs`).
    "VICTORY_CVT_RPI",
    // `0`: a `pack2` output's second row is `row + 1`, not the one `PSV0` leaves unnamed (`victory_shader::pack2`).
    "VICTORY_PACK2_PSV_ROW",
    // `0`: the high halves of a `pack2` row go to its second row, not to a private `Location`.
    "VICTORY_PACK2_CHANNELS",
    // `0`: 16-bit results always round to nearest even, whatever `MODE` the program set (`emitter/round16.rs`).
    "VICTORY_MODE_ROUND",
    // `0`: `image_gather4*` takes the old sample path instead of `OpImageGather` (`gather`).
    // `0`: `v_med3_f32` with a NaN operand is the plain median, not `v_min3_f32` (`trans.rs`).
    // `0`: `v_interp_p2_f16` writes a full f32 instead of a half in op_sel[3]'s half (`interp.rs`).
    "VICTORY_INTERP_F16",
    // `0`: `v_interp_p2_f16` with `op_sel[3] == 0` clears `VDST[31:16]` instead of keeping it (`interp.rs`).
    "VICTORY_INTERP_F16_KEEP",
    // `0`: `v_interp_mov_f32` of an `fp16` row writes a full f32 instead of its half (`interp.rs`).
    "VICTORY_INTERP_MOV_F16",
    "VICTORY_GATHER", "VICTORY_INFNAN_PRESERVE", "VICTORY_GATHER_LEVEL", "VICTORY_CS_SAMPLE_GRAD", "VICTORY_A16_BIAS", "VICTORY_CUBE_FACE_COORD", "VICTORY_SAMPLE_C_PCF", "VICTORY_SHARP_ALU", "VICTORY_POINT_SNAP", "VICTORY_POINT_SNAP_SKIP_OWN", "VICTORY_IMAGE_QUERY_CSE", "VICTORY_HW_PCF", "VICTORY_PCF_SHARED_TAIL", "VICTORY_FOLD_CONST_BRANCHES", "VICTORY_COMPARE_MASK",
    // `0`: a primitive-ordered pixel program (DB_SHADER_CONTROL bit 16) is not wrapped in the fragment shader interlock
    // (`emitter/interlock.rs`); the device bit itself is the `-il` folder suffix (`form_suffix`).
    "VICTORY_INTERLOCK",
    "VICTORY_NAN_MINMAX",
    // `0`: a guarded compare keeps the old mask bit in lanes EXEC leaves out, not 0 (`emitter/guard.rs`).
    "VICTORY_CMP_MASK_ZERO",
    // `0`: a guarded carry-out (`v_add_co_u32`, `_co_ci_`, `v_mad_u64_u32`) keeps the old mask bit there too.
    "VICTORY_CARRY_MASK_ZERO",
    // `0`: image atomics, `image_get_lod` take the old sample path (`image_atomic`, `image_lod`).
    "VICTORY_IMAGE_ATOMIC",
    // `0`: the 64-bit `image_atomic_umax` of pixel programs (glass prepass) is skipped, not run under the interlock (`image_atomic64`).
    "VICTORY_IMAGE_ATOMIC64",
    // `1`: its critical section is the atomics alone, unordered, not the whole program (`interlock_tight`).
    "VICTORY_ATOMIC64_TIGHT",
    "VICTORY_IMAGE_LOD",
];

/// The console's shaders, translated to SPIR-V.
pub struct Emitter {
    /// The `VICTORY_*` values as this process sees them, hashed into the key.
    key: [u8; 16],
    /// Whether the adapter's capabilities were folded into the key.
    adapter: Option<String>,
}

impl Default for Emitter {
    fn default() -> Self {
        Self::new()
    }
}

impl Emitter {
    /// An emitter whose key is the one this process's settings produce.
    pub fn new() -> Emitter {
        let vars: std::collections::HashMap<String, String> = std::env::vars().collect();
        Emitter {
            key: key_of(&vars, None),
            adapter: None,
        }
    }

    /// An emitter whose key also names the adapter it is translating for.
    ///
    /// Some programs take a different form depending on what the card can do,
    /// so a cache built against one adapter must not be served to another.
    pub fn for_adapter(adapter: &str) -> Emitter {
        let vars: std::collections::HashMap<String, String> = std::env::vars().collect();
        Emitter {
            key: key_of(&vars, Some(adapter)),
            adapter: Some(adapter.to_owned()),
        }
    }

    /// The adapter this emitter was built for, if any.
    pub fn adapter(&self) -> Option<&str> {
        self.adapter.as_deref()
    }
}

/// The key for a set of environment variables and an optional adapter.
///
/// Split out so a test can prove that a switch's value changes it without
/// mutating the process's environment.
pub fn key_of(vars: &std::collections::HashMap<String, String>, adapter: Option<&str>) -> [u8; 16] {
    let mut hasher = victory_core::hash::Hasher::new();
    hasher.update(b"victory-shaders emitter");
    hasher.update(env!("CARGO_PKG_VERSION").as_bytes());
    hasher.update(&[0]);
    hasher.update(env!("VICTORY_TRANSLATOR_HASH").as_bytes());
    hasher.update(&[0]);
    for name in KEYED {
        // Name and value both: an unset switch and a switch set to 0 are
        // different translations, and only naming one of them loses that.
        hasher.update(name.as_bytes());
        hasher.update(b"=");
        match victory_shader::bvh_miss::key_value(name, |n| vars.get(n).cloned()) {
            Some(value) => hasher.update(value.as_bytes()),
            None => hasher.update(b"-"),
        };
        hasher.update(&[0]);
    }
    hasher.update(adapter.unwrap_or("-").as_bytes());
    // The device's float controls (the denormal execution modes a module declares).
    hasher.update(victory_shader::float_mode::key_suffix().as_bytes());
    hasher.update(victory_shader::spv_features::key_suffix().as_bytes());
    *hasher.finalize().as_bytes()
}

/// Per-stage emitter key (`xxh3_128`), folding only enabled post-emit passes applicable to `stage`.
pub fn key_of_stage(
    vars: &std::collections::HashMap<String, String>,
    adapter: Option<&str>,
    stage: victory_spirv_emit::Stage,
) -> [u8; 16] {
    let sk = crate::fast_cache::stage_cache::stage_key_with(
        crate::fast_cache::stage_cache::post_passes(),
        crate::fast_cache::stage_cache::CORE_TRANSLATOR_HASH,
        stage,
        |n| vars.get(n).cloned(),
    );
    let mut hasher = victory_core::hash::Hasher::new();
    hasher.update(b"victory-shaders emitter stage");
    hasher.update(env!("CARGO_PKG_VERSION").as_bytes());
    hasher.update(&[0]);
    hasher.update(sk.effective_hash.as_bytes());
    hasher.update(&[0]);
    for name in KEYED {
        if crate::fast_cache::stage_cache::is_post_pass_var(name) {
            continue;
        }
        hasher.update(name.as_bytes());
        hasher.update(b"=");
        match victory_shader::bvh_miss::key_value(name, |n| vars.get(n).cloned()) {
            Some(value) => hasher.update(value.as_bytes()),
            None => hasher.update(b"-"),
        };
        hasher.update(&[0]);
    }
    hasher.update(adapter.unwrap_or("-").as_bytes());
    hasher.update(victory_shader::float_mode::key_suffix().as_bytes());
    hasher.update(victory_shader::spv_features::key_suffix().as_bytes());
    *hasher.finalize().as_bytes()
}

/// The emitter's reason for a program it could not translate, in words a reader
/// can act on: the instruction and its offset, or the validator's finding.
fn reason(error: Error) -> String {
    // Every refusal passes through here, so this is the one place a tally of
    // *why* can be complete: `--strict` reports how many, and `--report` can
    // now say which instruction, with how many containers it stopped.
    crate::gaps::note(&error);
    match &error {
        Error::Unsupported { offset, what } => format!("{what} at {offset:#x} has no SPIR-V form"),
        Error::Invalid(why) => format!("spirv-val: {why}"),
        Error::Panicked(why) => format!("translator panic: {why}"),
        Error::Shader(e) => e.to_string(),
    }
}

/// A refusal at the container level, counted under its reason's head so a
/// message that names a parse error is still one line in the tally.
fn refused(reason: String) -> String {
    let head = reason.split(':').next().unwrap_or("").trim();
    crate::gaps::record(if head.is_empty() { &reason } else { head });
    reason
}

/// Answers whether a DXBC header's total size is usable.
fn total_size(header: &[u8]) -> Option<usize> {
    let size =
        u32::from_le_bytes([header[0x18], header[0x19], header[0x1A], header[0x1B]]) as usize;
    (size >= 0x20).then_some(size)
}

/// Every DXBC container in `bytes`, in order.
///
/// A container is `DXBC`, a header, and a part table, and the total size in the
/// header says where the next one may start. A title's package files concatenate
/// them, so this walks the concatenation rather than guessing at an index.
///
/// A file that does not start with `DXBC` holds no container: `Ok(empty)`.
/// A file that **does** start with `DXBC` and then has a header we cannot
/// follow is `Err` — that is a shader we failed to read, and calling it "no
/// shader here" is exactly the silent failure this pre-compiler exists to
/// prevent. The same goes for trailing bytes that claim a container and do not
/// hold one.
pub fn split(bytes: &[u8]) -> Result<Vec<&[u8]>, String> {
    if !bytes.starts_with(b"DXBC") {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut at = 0usize;
    while at < bytes.len() {
        let rest = &bytes[at..];
        if !rest.starts_with(b"DXBC") {
            // Trailing bytes that are not a container: a package file may hold
            // an index after its shaders, so this is not an error, but it ends
            // the walk.
            break;
        }
        if rest.len() < 0x20 {
            // It said `DXBC` and then stopped: a header we cannot read.
            return Err(format!(
                "a DXBC container at {at:#x} is cut off after {} byte(s)",
                rest.len()
            ));
        }
        let size = total_size(rest).ok_or_else(|| {
            format!("a DXBC container at {at:#x} states an impossible total size")
        })?;
        if size > rest.len() {
            return Err(format!(
                "a DXBC container at {at:#x} states {size} bytes but only {} remain",
                rest.len()
            ));
        }
        out.push(&rest[..size]);
        at += size;
    }
    Ok(out)
}

impl Translator for Emitter {
    fn id(&self) -> &'static str {
        // The same id the runtime's own cache uses, and deliberately so: one
        // store, one name for "a console shader translated for this host". The
        // module is SPIR-V, and the name says which binary it holds.
        "shader.spirv"
    }

    fn version(&self) -> u32 {
        // The encoding version: bumped when the stored shape changes. The
        // translator's own identity is in the key, not here.
        3
    }

    fn key(&self) -> [u8; 16] {
        self.key
    }

    fn split<'a>(&self, bytes: &'a [u8]) -> Result<Vec<std::borrow::Cow<'a, [u8]>>, String> {
        // A file that starts with a container is a concatenation of them (a
        // loose `.cso` or a package of them): walked as one, so a cut-off
        // header is an error. Anything else is searched the way `victory
        // precompile` searches it -- SGD5 records unpacked, containers stored
        // as is found by their magic -- or the gate sees none of a title that
        // packs its shaders (this one: all of them, in `shaders.rpf`).
        if bytes.starts_with(b"DXBC") {
            return split(bytes)
                .map(|all| all.into_iter().map(std::borrow::Cow::Borrowed).collect());
        }
        // Unpacked in parallel: an archive's records are independent deflate
        // streams, ~26,000 of them in this title's `shaders.rpf`.
        use rayon::prelude::*;
        crate::sources::sources(bytes)
            .par_iter()
            .map(|source| {
                source.bytes().ok_or_else(|| {
                    format!("a packed shader record {} does not unpack", source.label())
                })
            })
            .collect()
    }

    fn cache_container(
        &self,
        _path: &Path,
        container: &[u8],
    ) -> Option<Result<(usize, Option<std::path::PathBuf>), String>> {
        // Non-containers and PC-layout containers (no native console program)
        // are empty rather than refusals.
        if !container.starts_with(b"DXBC") {
            return Some(Ok((0, None)));
        }
        let parsed = match Container::parse(container) {
            Ok(p) => p,
            Err(e) => return Some(Err(refused(format!("malformed container: {e}")))),
        };
        let Some(part) = parsed.parts.iter().find(|p| p.fourcc == FourCC::DXIL || p.fourcc == FourCC::ACCC) else {
            return Some(Err(refused("a container with no DXIL part".to_owned())));
        };
        let programs = match native_programs(part.data) {
            Ok(p) => p,
            Err(e) => return Some(Err(refused(format!("native programs: {e}")))),
        };
        if programs.is_empty() {
            return Some(Ok((0, None)));
        }
        Some(
            crate::fast_cache::precompile_container_entry(container)
                .map(|(entry_path, _hit)| (1, entry_path)),
        )
    }

    fn translate(&self, path: &Path, container: &[u8]) -> Result<Vec<Vec<u8>>, String> {
        // Not a container is the one `Ok(empty)`: a title's data files pass
        // through this walk, and "no shader in this file" is a fact about the
        // file. Everything below this line is a container, and everything that
        // goes wrong with one is this translator's failure.
        if !container.starts_with(b"DXBC") {
            return Ok(Vec::new());
        }
        let parsed =
            Container::parse(container).map_err(|e| format!("malformed container: {e}"))?;
        let part = parsed
            .parts
            .iter()
            .find(|part| part.fourcc == FourCC::DXIL || part.fourcc == FourCC::ACCC)
            .ok_or_else(|| "a container with no DXIL part".to_owned())?;
        let programs = native_programs(part.data).map_err(|e| format!("native programs: {e}"))?;
        if programs.is_empty() {
            // A DXIL part with no XDAT: the PC layout, which holds no console
            // program. Not a failure, and not a shader this translator can be
            // asked for.
            return Ok(Vec::new());
        }
        let total = programs.len();
        let mut modules = Vec::with_capacity(total);
        for (index, program) in programs.iter().enumerate() {
            let translated = driver::translate_program(program).map_err(|e| {
                format!(
                    "program {}/{total} ({:?}): {}",
                    index + 1,
                    program.stage,
                    reason(e)
                )
            })?;
            modules.push(translated.spirv);
        }
        tracing::debug!(
            path = %path.display(),
            programs = modules.len(),
            "shader container translated"
        );
        Ok(modules)
    }
}

#[cfg(test)]
#[path = "emitter/tests.rs"]
mod tests;
